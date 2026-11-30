"""Club tracking and the club checks coaches make: face angle at P2 and P4, and
the plane in the downswing (down-the-line clips).

Method
- P1: find the shaft as the brightest thin straight line that leaves the hands
  and points down (oriented ridge filter scored along candidate lines). The best
  few lines each prompt SAM 2.1; the most shaft-like mask wins.
- SAM 2.1 (facebookresearch/sam2, base_plus checkpoint) propagates that mask
  through the swing. Per frame: shaft = robust line through the mask with the
  head end removed, clubhead = centre of the far end of the mask.
- Face: the clubhead blob minus the shaft gives the leading edge direction. It is
  compared with the spine (P2) or the lead forearm (P4), the coaches' references.
- Plane (DTL only): white dashed lines fixed at address, from the clubhead at
  address through the hands (shaft plane) and through the belt buckle.

Every per-frame or per-position read carries a reason when it is "can't tell".
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from .kp import load
from .paths import SAM2_CKPT as SAM_CKPT
from .videos import BY_KEY, REFERENCE_KEY, read_frames

SAM_MODEL = "base_plus"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
MAX_SAM_FRAMES = 160  # longer windows (60 fps slow motion) are subsampled

GREEN = (40, 255, 80)  # BGR, as in render.py
WHITE = (255, 255, 255)
DARK = (20, 20, 20)
ORANGE = (0, 170, 255)
DASH, GAP = 26, 16

# Face read: the leading edge within this many degrees of the reference is square.
SQUARE_TOL = 15.0
POSITIONS = ["P1", "P2", "P4", "P6"]


# ----------------------------------------------------------------- clip setup

@dataclass
class Clip:
    key: str
    view: str
    path: Path
    out: Path
    track: object
    events: dict
    torso: float
    facing: int  # +1 golfer faces image right, -1 left (DTL only)
    n_frames: int = 0
    notes: list = field(default_factory=list)

    def ev(self, name: str) -> int | None:
        e = self.events.get(name)
        return None if not e else int(e["frame"])


def load_clip(key: str) -> Clip:
    v = BY_KEY[key]
    out = v.out / "club"
    out.mkdir(parents=True, exist_ok=True)
    track = load(v.out / "keypoints.json")
    # The reference swing's club data uses event frames checked by eye (tools/build_reference.py):
    # the detector's P2 and P6 land a few frames off on it.
    ev_dir = out if key in REFERENCE_KEY.values() else v.out
    events = json.loads((ev_dir / "events.json").read_text())["events"]
    sho = track.mid("left_shoulder", "right_shoulder")
    hip = track.mid("left_hip", "right_hip")
    torso = float(np.nanmedian(np.linalg.norm(sho - hip, axis=1)))
    p1 = int(events["P1"]["frame"])
    facing = 1 if track.p("nose")[p1][0] > hip[p1][0] else -1
    return Clip(key, v.view, v.path, out, track, events, torso, facing,
                n_frames=track.xy.shape[0])


# ------------------------------------------------------------ line geometry

def incl(v: np.ndarray, facing: int = 1) -> float:
    """Inclination of a line in degrees, 0..180, measured from the golfer's
    forward direction with image-up positive."""
    a = math.degrees(math.atan2(-v[1], v[0] * facing))
    return a % 180.0


def wrap90(a: float) -> float:
    return (a + 90.0) % 180.0 - 90.0


def signed_side(p, a, b) -> float:
    """Signed perpendicular distance of p from the line a->b (pixels)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d /= np.linalg.norm(d) + 1e-9
    w = np.asarray(p, float) - np.asarray(a, float)
    return float(d[0] * w[1] - d[1] * w[0])


# ------------------------------------------------- P1 shaft (classical, prompt)

def _sample(g: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.remap(g, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def p1_line_candidates(img_rgb: np.ndarray, hands: np.ndarray, torso: float,
                       k: int = 4) -> list[dict]:
    """Thin bright straight lines that start at the hands and point down.

    Each candidate line is scored by an oriented ridge (centre brighter than both
    sides 3 px away, perpendicular to the line), so brick mortar (dark) and
    trouser edges (a step, not a ridge) score low."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = g.shape
    w = max(2.0, torso / 50)
    s = np.arange(int(0.2 * torso), int(2.1 * torso))
    k0 = int(0.7 * torso)
    found = []
    for a in np.arange(-70, 70.1, 0.5):
        t = math.radians(a)
        d = np.array([math.sin(t), math.cos(t)])
        nrm = np.array([d[1], -d[0]])
        for off in np.linspace(-0.18 * torso, 0.18 * torso, 19):
            pts = hands + off * nrm + s[:, None] * d
            c = _sample(g, pts)
            v = np.clip(np.minimum(c - _sample(g, pts + w * nrm), c - _sample(g, pts - w * nrm)), 0, 40)
            v[(pts[:, 0] < 0) | (pts[:, 0] >= W) | (pts[:, 1] < 0) | (pts[:, 1] >= H)] = 0
            cs = np.cumsum(v)
            n = np.arange(1, len(v) + 1)
            sc = cs / np.sqrt(n)
            j = k0 + int(np.argmax(sc[k0:]))
            found.append((float(sc[j]), a, float(off), int(s[j])))
    found.sort(reverse=True)
    out = []
    for sc, a, off, L in found:
        if all(abs(a - o["angle"]) >= 4 for o in out):
            t = math.radians(a)
            d = np.array([math.sin(t), math.cos(t)])
            o0 = hands + off * np.array([d[1], -d[0]])
            out.append({"score": sc, "angle": a, "start": o0 + 0.2 * torso * d,
                        "end": o0 + L * d})
        if len(out) == k:
            break
    return out


# ------------------------------------------------------------ mask geometry

def mask_club(mask: np.ndarray, hands: np.ndarray, torso: float,
              p1_len: float | None) -> dict:
    """Shaft line, clubhead and confidence from one club mask."""
    # SAM can keep the ball (or a divot) as a separate blob once the club leaves
    # it; the club is the blob held in the hands. Dilating first keeps a blurred
    # shaft that SAM broke into pieces together.
    m8 = mask.astype(np.uint8)
    if m8.any():
        k = max(3, int(0.05 * torso)) | 1
        n, lab = cv2.connectedComponents(cv2.dilate(m8, np.ones((k, k), np.uint8)), connectivity=8)
        if n > 2:
            yy, xx = np.nonzero(m8)
            d = np.hypot(xx - hands[0], yy - hands[1])
            ll = lab[yy, xx]
            keep = min(set(ll.tolist()), key=lambda l: d[ll == l].min())
            m8 = m8 & (lab == keep).astype(np.uint8)
    ys, xs = np.nonzero(m8)
    P = np.column_stack([xs, ys]).astype(float)
    # SAM sometimes takes in the glove; the grip end is outside this radius.
    P = P[np.linalg.norm(P - hands, axis=1) > 0.15 * torso]
    if len(P) < max(30, 0.002 * torso ** 2):
        return {"confidence": "none", "reason": "club not found in this frame (hidden or blurred out)"}
    xs = P[:, 0]
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    ax = evec[:, 1]
    elong = math.sqrt(ev[1] / max(ev[0], 1e-6))
    # A thin dark shaft against trees or sky drops out of SAM's mask while the
    # clubhead blob stays tracked: a compact blob well clear of the hands. The
    # head is where it is; only the shaft line is missing, so the head stays
    # usable for the path (head_ok) while the shaft-angle readings say none.
    gap = float(np.linalg.norm(P - hands, axis=1).min())
    extent = float(np.ptp((P - c) @ ax))
    if gap > 0.35 * torso and extent < 0.5 * gap:
        H, W = mask.shape
        on_edge = bool(((P[:, 0] <= 2) | (P[:, 0] >= W - 3) | (P[:, 1] <= 2) | (P[:, 1] >= H - 3)).mean() > 0.05)
        v = c - hands
        a = round(math.degrees(math.atan2(-v[1], v[0])), 1)
        res = {"grip": np.asarray(hands, float).round(1).tolist(), "head": None if on_edge else c.round(1).tolist(),
               "angle_deg": a, "endpoint_angle_deg": a, "length_px": round(float(np.linalg.norm(v)), 1),
               "width_px": None, "elongation": None, "area_px": int(len(xs)), "head_only": True,
               "head_ok": not on_edge, "confidence": "none",
               "reason": "only the clubhead is in the mask (shaft lost against the background)"}
        if on_edge:
            res["head_reason"] = "clubhead is outside the frame"
        return res
    t = (P - c) @ ax
    lo, hi = np.percentile(t, [1, 99])
    e_lo, e_hi = c + lo * ax, c + hi * ax
    if np.linalg.norm(e_lo - hands) > np.linalg.norm(e_hi - hands):
        ax, t, lo, hi, e_lo, e_hi = -ax, -t, -hi, -lo, e_hi, e_lo
    length = hi - lo
    # Head = the far 10% of the mask along the axis.
    head_pts = P[t > hi - max(0.1 * length, 0.06 * torso)]
    head = head_pts.mean(0)
    # Shaft line from the pixels away from the head blob.
    sp = P[t < hi - max(0.15 * length, 0.1 * torso)]
    if len(sp) >= 20:
        vx, vy, x0, y0 = cv2.fitLine(sp.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy])
        if d @ ax < 0:
            d = -d
    else:
        d, x0, y0 = ax, c[0], c[1]
    tl = (P - [x0, y0]) @ d
    grip = np.array([x0, y0]) + np.percentile(tl, 1) * d
    # Width of the shaft part across the line, a blur measure.
    width = float(np.percentile(np.abs((sp - [x0, y0]) @ np.array([-d[1], d[0]])), 90) * 2) if len(sp) >= 20 else 0.0
    res = {
        "grip": grip.round(1).tolist(), "head": head.round(1).tolist(),
        "angle_deg": round(math.degrees(math.atan2(-d[1], d[0])), 1),
        # Grip-to-clubhead direction: the kill-test definition (two marked endpoints).
        "endpoint_angle_deg": round(math.degrees(math.atan2(-(head - grip)[1], (head - grip)[0])), 1),
        "length_px": round(float(length), 1), "width_px": round(width, 1),
        "elongation": round(elong, 1), "area_px": int(len(xs)),
    }
    reasons = []
    if p1_len and length < 0.2 * p1_len:
        reasons.append("shaft points nearly at the camera (foreshortened), angle unreliable")
        res["foreshortened"] = True
    if width > 0.14 * torso:
        reasons.append("club smeared by motion blur")
    if elong < 3:
        reasons.append("mask is not line-shaped")
    H, W = mask.shape
    edge = ((head_pts[:, 0] <= 2) | (head_pts[:, 0] >= W - 3) | (head_pts[:, 1] <= 2) | (head_pts[:, 1] >= H - 3))
    if edge.mean() > 0.05:
        res["head"] = None
        res["endpoint_angle_deg"] = res["angle_deg"]
        res["head_reason"] = "clubhead is outside the frame"
    if not reasons:
        res["confidence"] = "high"
    elif len(reasons) == 1 and "blur" in reasons[0]:
        res["confidence"] = "low"
        res["reason"] = reasons[0]
    else:
        res["confidence"] = "none"
        res["reason"] = "; ".join(reasons)
        # Foreshortening spoils the shaft angle, not where the head is.
        res["head_ok"] = bool(res["head"]) and res.get("foreshortened", False) and width <= 0.14 * torso
    return res


# ------------------------------------------------------------------- SAM 2.1

def _sam_predictor():
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return build_sam2_video_predictor(SAM_CFG, str(SAM_CKPT), device=dev)


def run_sam(clip: Clip, frame_ids: list[int], frames: dict[int, np.ndarray],
            log: list) -> tuple[dict[int, np.ndarray], dict]:
    """Prompt at P1 (frame_ids[0]) and propagate. Returns masks by frame index."""
    import torch
    p1 = frame_ids[0]
    hands = clip.track.hands()[p1]
    cands = p1_line_candidates(frames[p1], hands, clip.torso)
    tmp = Path(tempfile.mkdtemp(prefix="club_sam_"))
    try:
        for j, i in enumerate(frame_ids):
            cv2.imwrite(str(tmp / f"{j:05d}.jpg"), cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        pred = _sam_predictor()
        with torch.inference_mode():
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True)
            m0, ci, info = p1_mask(frames[p1], clip, cands, log)
            pred.reset_state(st)
            pred.add_new_mask(st, frame_idx=0, obj_id=1, mask=m0)
            masks = {}
            for fi, _, logits in pred.propagate_in_video(st):
                masks[frame_ids[fi]] = (logits[0, 0] > 0).cpu().numpy()
            # At address the thin lower shaft can vanish against pavers or a mat
            # and SAM only finds it once the club moves. Re-prompt from the
            # longest early-takeaway mask and track back to address.
            p2 = clip.ev("P2") or frame_ids[-1]
            early = [j for j, i in enumerate(frame_ids) if i <= p1 + (p2 - p1) // 2]
            hands_all = clip.track.hands()
            ln = {j: mask_club(masks[frame_ids[j]], hands_all[frame_ids[j]], clip.torso, None)
                  for j in early}
            ok = {j: c for j, c in ln.items() if c.get("confidence") == "high"}
            if 0 in ok and len(ok) > 1:
                js = max(ok, key=lambda j: ok[j]["length_px"])
                if ok[js]["length_px"] > 1.15 * ok[0]["length_px"]:
                    pred.reset_state(st)
                    pred.add_new_mask(st, frame_idx=js, obj_id=1, mask=masks[frame_ids[js]])
                    for fi, _, logits in pred.propagate_in_video(
                            st, start_frame_idx=js, max_frame_num_to_track=js, reverse=True):
                        masks[frame_ids[fi]] = (logits[0, 0] > 0).cpu().numpy()
                    log.append(f"address mask re-prompted from frame {frame_ids[js]} "
                               f"(club {ok[js]['length_px']:.0f}px vs {ok[0]['length_px']:.0f}px at P1)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return masks, {"candidate": ci, "line_angle": cands[ci]["angle"], **info}


def p1_mask(img_rgb: np.ndarray, clip: Clip, cands: list[dict], log: list):
    """P1 club mask: SAM's tightest multimask answer to points on a candidate
    line, cut to a band around that line (plus the clubhead at its end).

    SAM alone leaks into trousers and the mat the shaft runs past; the band keeps
    the prompt to the club. Candidates are tried in ridge order."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pr = SAM2ImagePredictor(build_sam2(SAM_CFG, str(SAM_CKPT), device=dev))
    H, W = img_rgb.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    with torch.inference_mode():
        pr.set_image(img_rgb)
        for ci, cand in enumerate(cands):
            a, b = cand["start"], cand["end"]
            L = np.linalg.norm(b - a)
            d = (b - a) / L
            pos = np.array([a + (b - a) * u for u in (0.1, 0.3, 0.5, 0.7)], np.float32)
            ms, _, _ = pr.predict(point_coords=pos, point_labels=np.ones(len(pos), np.int32),
                                  multimask_output=True)
            tt = (xx - a[0]) * d[0] + (yy - a[1]) * d[1]
            off = np.abs(-(xx - a[0]) * d[1] + (yy - a[1]) * d[0])
            band = ((off <= max(4.0, 0.04 * clip.torso)) & (tt >= -0.1 * L) & (tt <= L)) | \
                   (np.hypot(xx - b[0], yy - b[1]) <= 0.12 * clip.torso)
            best = None
            for m in ms:
                m = m > 0
                inside = (m & band).sum()
                if inside == 0:
                    continue
                leak = 1 - inside / m.sum()
                # Coverage: share of the line's length with mask pixels on it.
                samp = np.clip((a + np.outer(np.linspace(0, 1, 60), b - a)).round().astype(int), 0, [W - 1, H - 1])
                cover = float(np.mean([m[max(0, y - 2): y + 3, max(0, x - 2): x + 3].any() for x, y in samp]))
                if best is None or cover - 0.5 * leak > best[0]:
                    best = (cover - 0.5 * leak, cover, leak, m & band)
            if best is None:
                log.append(f"P1 candidate {ci}: line {cand['angle']:+.1f} deg, ridge {cand['score']:.0f}: no mask on the line")
                continue
            log.append(f"P1 candidate {ci}: line {cand['angle']:+.1f} deg, ridge {cand['score']:.0f}, "
                       f"coverage {best[1]:.2f}, leak outside band {best[2]:.2f}")
            if best[1] >= 0.6:
                return best[3], ci, {"p1_coverage": round(best[1], 2), "p1_leak": round(best[2], 2)}
    raise RuntimeError("no P1 line candidate is covered by a SAM mask")


def person_mask(img_rgb: np.ndarray, clip: Clip, i: int) -> np.ndarray | None:
    """Golfer silhouette at one frame (SAM 2.1 image mode), for the belt buckle."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pr = SAM2ImagePredictor(build_sam2(SAM_CFG, str(SAM_CKPT), device=dev))
    t = clip.track
    pos = [t.mid("left_shoulder", "right_shoulder")[i], t.mid("left_hip", "right_hip")[i],
           t.mid("left_knee", "right_knee")[i],
           (t.mid("left_shoulder", "right_shoulder")[i] + t.mid("left_hip", "right_hip")[i]) / 2]
    with torch.inference_mode():
        pr.set_image(img_rgb)
        m, s, _ = pr.predict(point_coords=np.array(pos, np.float32),
                             point_labels=np.ones(len(pos), np.int32), multimask_output=False)
    return m[0] > 0


# ------------------------------------------------------------------ face read

def face_read(mask: np.ndarray, club: dict, ref_vec: np.ndarray, ref_name: str,
              facing: int, torso: float) -> dict:
    """Leading edge from the clubhead, compared with a reference line.

    The hosel continues the shaft line, so the blade is the part of the mask that
    sticks out sideways from the shaft near its far end; heel-to-toe runs from the
    hosel to the blade's centre. A PCA over the whole head blob of 15-25 px is
    dominated by the hosel and just returns the shaft direction.

    Rotation is signed so that positive = toward toe-up/vertical (open), the
    coaches' rule at both P2 (spine) and P4 (lead forearm)."""
    # A shaft pointing at the camera still shows the clubhead square-on (at P2
    # down the line that is the ideal view), so only a lost club blocks the read.
    if club.get("confidence") == "none" and not (club.get("foreshortened") and club.get("area_px", 0) >= 40
                                                  and "blur" not in club.get("reason", "")):
        return {"read": "can't tell", "reason": club.get("reason", "club not tracked")}
    if not club.get("head"):
        return {"read": "can't tell", "reason": club["head_reason"]}
    ys, xs = np.nonzero(mask)
    P = np.column_stack([xs, ys]).astype(float)
    g = np.array(club["grip"])
    a = math.radians(club["angle_deg"])
    d = np.array([math.cos(a), -math.sin(a)])
    n = np.array([-d[1], d[0]])
    t, off = (P - g) @ d, (P - g) @ n
    L = float(np.percentile(t, 99))
    mid = (t > 0.3 * L) & (t < 0.7 * L)
    w = (np.percentile(np.abs(off[mid]), 90) if mid.sum() >= 10 else 2.0) + 1.5
    on_shaft = np.abs(off) <= w
    t_h = float(np.percentile(t[on_shaft], 98)) if on_shaft.sum() >= 10 else L
    hosel = g + t_h * d
    near = np.linalg.norm(P - hosel, axis=1) <= 0.3 * torso
    blade = P[near & ~on_shaft & (t > t_h - 0.15 * torso)]
    if len(blade) < 15:
        return {"read": "can't tell",
                "reason": f"only {len(blade)} clubhead pixels off the shaft line (too few to see the face)"}
    le = blade.mean(0) - hosel
    if np.linalg.norm(le) < 3:
        return {"read": "can't tell", "reason": "clubhead lies along the shaft in the picture; no edge direction"}
    a_le, a_ref = incl(le, facing), incl(ref_vec, facing)
    rot = wrap90(a_le - a_ref) * (1 if a_ref < 90 else -1)
    read = "square" if abs(rot) <= SQUARE_TOL else ("open" if rot > 0 else "closed")
    return {"read": read, "leading_edge_deg": round(a_le, 1), "reference": ref_name,
            "reference_deg": round(a_ref, 1), "rotation_deg": round(rot, 1),
            "blade_px": int(len(blade)),
            "edge": [hosel.round(1).tolist(), (hosel + 2 * le).round(1).tolist()]}


# -------------------------------------------------------------------- plane

def belt_buckle(pmask: np.ndarray | None, clip: Clip, i: int) -> tuple[np.ndarray, str]:
    hip = clip.track.mid("left_hip", "right_hip")[i]
    y = int(round(hip[1]))
    if pmask is not None:
        rows = pmask[max(0, y - 3): y + 4]
        xs = np.nonzero(rows.any(0))[0]
        if len(xs):
            x = xs.max() if clip.facing > 0 else xs.min()
            return np.array([float(x), float(y)]), "front of the golfer's silhouette at hip height"
    return hip + np.array([0.25 * clip.torso * clip.facing, 0]), "hip centre pushed forward 0.25 torso (no silhouette)"


def plane_checks(clip: Clip, per: dict, ball: np.ndarray, hands0: np.ndarray,
                 buckle: np.ndarray) -> dict:
    """Signed distances (torso units) of the clubhead from the address lines.

    Positive = above/outside the line (away from the golfer's feet)."""
    t = clip.track
    feet = t.mid("left_ankle", "right_ankle")[clip.ev("P1")]
    lines = {"shaft_plane": (ball, hands0), "buckle": (ball, buckle)}

    def dist(p, name):
        a, b = lines[name]
        s = signed_side(p, a, b)
        return -s / clip.torso if signed_side(feet, a, b) > 0 else s / clip.torso

    p4, p6 = clip.ev("P4"), clip.ev("P6")
    p5 = clip.ev("P5")

    def at(i):
        f = per.get(i)
        if not f or f.get("confidence") == "none" or not f.get("head"):
            return None
        return np.array(f["head"])

    def zone(i):
        h = at(i)
        if h is None:
            f = per.get(i, {})
            return {"read": "can't tell", "reason": f.get("reason", "club not tracked")}
        ds, db = dist(h, "shaft_plane"), dist(h, "buckle")
        if db > 0.1:
            read = "steep (clubhead above the belt-buckle line)"
        elif ds < -0.1:
            read = "shallow (clubhead under the shaft-plane line)"
        else:
            read = "on plane (between the lines)"
        out = {"read": read, "head_vs_shaft_plane": round(ds, 2), "head_vs_buckle_line": round(db, 2)}
        if per[i].get("confidence") == "low":
            out["note"] = per[i]["reason"]
        return out

    back = [i for i in sorted(per) if clip.ev("P1") < i <= p4 and at(i) is not None]
    back_d = [dist(at(i), "buckle") for i in back]
    down = [i for i in sorted(per) if p4 < i <= p6]
    # P6 itself is often the frame where the shaft turns toward the camera; the
    # coaches' read then uses the last measurable frame of the P5-P6 stretch.
    lo = p5 if p5 is not None else p4
    usable = [i for i in sorted(per) if lo <= i <= p6 and per[i].get("confidence") in ("high", "low")]
    p6_used = usable[-1] if usable else None
    res = {
        "lines": {k: [np.round(a, 1).tolist(), np.round(b, 1).tolist()] for k, (a, b) in lines.items()},
        "backswing_head_vs_buckle_line": {
            "frames": len(back),
            "median": round(float(np.median(back_d)), 2) if back_d else None,
            "max_abs": round(float(np.max(np.abs(back_d))), 2) if back_d else None,
        },
        "P5": zone(p5) if p5 is not None and p5 in per else None,
        "P6": ({**zone(p6_used), "frame": p6_used, "frames_before_P6": p6 - p6_used}
               if p6_used is not None else {"read": "can't tell", "reason": per.get(p6, {}).get("reason", "club not tracked")}),
        "downswing_track": [{"i": i, **({"vs_shaft_plane": round(dist(at(i), "shaft_plane"), 2),
                                        "vs_buckle": round(dist(at(i), "buckle"), 2)}
                                       if at(i) is not None else {"cant_tell": True})}
                            for i in down],
        "loop": loop_check(clip, per, at),
    }
    # Butt-end check: where the shaft line passes the ball.
    f6 = per.get(p6_used, {}) if p6_used is not None else {}
    if f6.get("confidence") in ("high", "low"):
        g = np.array(f6["grip"])
        a6 = math.radians(f6["angle_deg"])
        h = g + 100 * np.array([math.cos(a6), -math.sin(a6)])
        s_ball = signed_side(ball, h, g)
        s_feet = signed_side(feet, h, g)
        dball = abs(s_ball) / clip.torso
        # Line between the ball and the feet = it points inside the ball.
        inside = np.sign(s_ball) != np.sign(s_feet)
        if inside and dball > 0.1:
            read = "steep (shaft points inside the ball)"
        else:
            read = "shallow (shaft points at or beyond the ball)"
        res["P6_shaft_points"] = {"read": read, "frame": p6_used,
                                  "ball_off_line_torso": round(dball * (-1 if inside else 1), 2)}
        if f6.get("confidence") == "low":
            res["P6_shaft_points"]["note"] = f6["reason"]
    else:
        res["P6_shaft_points"] = {"read": "can't tell", "reason": per.get(p6, {}).get("reason", "club not tracked")}
    return res


def loop_check(clip: Clip, per: dict, at) -> dict:
    """Downswing clubhead path vs backswing path at the same image heights.

    Positive = downswing outside (above) the backswing = steeper coming down
    (over the top); negative = under it = shallower. Both paths come from the
    same camera, so an off-line camera bends both alike."""
    p1, p4, p6 = clip.ev("P1"), clip.ev("P4"), clip.ev("P6")
    hip_y = clip.track.mid("left_hip", "right_hip")[p1][1]
    back = [at(i) for i in sorted(per) if p1 < i <= p4 and at(i) is not None]
    down = [at(i) for i in sorted(per) if p4 < i <= p6 and at(i) is not None]
    if len(back) < 4 or len(down) < 3:
        return {"read": "can't tell", "reason": "too few tracked downswing frames"}
    back, down = np.array(back), np.array(down)
    # Heights from the top of the downswing track to hip height.
    ys = np.linspace(max(down[:, 1].min(), back[:, 1].min()), hip_y, 8)
    diffs = []
    for y in ys:
        xb = _x_at(back, y)
        xd = _x_at(down, y)
        if xb is not None and xd is not None:
            diffs.append((xd - xb) * clip.facing / clip.torso)
    if len(diffs) < 3:
        return {"read": "can't tell", "reason": "paths do not overlap in height"}
    m = float(np.median(diffs))
    read = ("steeper coming down (downswing above the backswing path)" if m > 0.1 else
            "shallower coming down (downswing under the backswing path)" if m < -0.1 else
            "downswing retraces the backswing path")
    return {"read": read, "median_torso": round(m, 2), "samples": [round(d, 2) for d in diffs]}


def _x_at(path: np.ndarray, y: float) -> float | None:
    """x where a path first crosses height y, walking from its start."""
    for a, b in pairwise(path):
        if (a[1] - y) * (b[1] - y) <= 0 and a[1] != b[1]:
            return float(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    return None


# ------------------------------------------------------------------ drawing

def _dashed(img, a, b, col, th):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    u = (b - a) / (L + 1e-9)
    for s0 in np.arange(0, L, DASH + GAP):
        p, q = a + u * s0, a + u * min(L, s0 + DASH)
        cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), col, th, cv2.LINE_AA)


def _line(img, a, b, col, th=4, dashed=False):
    for c, w in ((DARK, th + 3), (col, th)):
        if dashed:
            _dashed(img, a, b, c, w)
        else:
            cv2.line(img, tuple(np.asarray(a, int)), tuple(np.asarray(b, int)), c, w, cv2.LINE_AA)


def _extend(a, b, H, W):
    """Segment through a and b clipped to the image."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
    ts = []
    for k, lim in ((0, W), (1, H)):
        if abs(d[k]) > 1e-9:
            ts += [(0 - a[k]) / d[k], (lim - 1 - a[k]) / d[k]]
    pts = [a + t * d for t in ts]
    pts = [p for p in pts if -1 <= p[0] <= W and -1 <= p[1] <= H]
    if len(pts) < 2:
        return a, b
    pts.sort(key=lambda p: (p - a) @ d)
    return pts[0], pts[-1]


def _text(img, lines, y0):
    sc = img.shape[1] / 720
    for j, s in enumerate(lines):
        y = int(y0 + j * 34 * sc)
        cv2.putText(img, s, (int(20 * sc), y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * sc, DARK, int(5 * sc), cv2.LINE_AA)
        cv2.putText(img, s, (int(20 * sc), y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * sc, WHITE, max(1, int(2 * sc)), cv2.LINE_AA)


def draw_position(img_rgb, clip, name, club, face, plane, address, txt):
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    H, W = img.shape[:2]
    th = max(3, int(round(4 * W / 720)))
    if address is not None and clip.view == "dtl":
        for a, b in address.values():
            p, q = _extend(a, b, H, W)
            p = np.asarray(a)  # start at the ball, run up past the hands
            _line(img, p, q if (q - p) @ (np.asarray(b) - p) > 0 else p, WHITE, th - 1, dashed=True)
    if club.get("confidence") in ("high", "low") and not club.get("head"):
        g = np.array(club["grip"])
        a = math.radians(club["angle_deg"])
        _line(img, g, g + club["length_px"] * np.array([math.cos(a), -math.sin(a)]), GREEN, th)
    elif club.get("confidence") in ("high", "low"):
        g, h = np.array(club["grip"]), np.array(club["head"])
        _line(img, g, h, GREEN, th)
        r = max(8, int(0.06 * clip.torso))
        cv2.circle(img, tuple(h.astype(int)), r, DARK, th + 3, cv2.LINE_AA)
        cv2.circle(img, tuple(h.astype(int)), r, GREEN, th, cv2.LINE_AA)
    if face and "edge" in face:
        e0, e1 = np.array(face["edge"][0]), np.array(face["edge"][1])
        c = (e0 + e1) / 2
        u = (e1 - e0) / (np.linalg.norm(e1 - e0) + 1e-9)
        L = max(0.18 * clip.torso, np.linalg.norm(e1 - e0))
        _line(img, c - u * L / 2, c + u * L / 2, ORANGE, max(2, th - 1))
    _text(img, [f"{clip.key} {name}"] + txt, int(H * 0.82))
    return img


# ----------------------------------------------------------------- main run

def analyse(key: str, reuse: bool = False) -> dict:
    clip = load_clip(key)
    log: list[str] = []
    p1, p4, p6, p7 = clip.ev("P1"), clip.ev("P4"), clip.ev("P6"), clip.ev("P7")
    end = min(clip.n_frames - 1, (p7 if p7 is not None else p6) + 3)
    ids = list(range(p1, end + 1))
    key_frames = {clip.ev(p) for p in POSITIONS + ["P3", "P5", "P7"] if clip.ev(p) is not None}
    if len(ids) > MAX_SAM_FRAMES:
        step = math.ceil(len(ids) / MAX_SAM_FRAMES)
        ids = sorted(set(ids[::step]) | key_frames)
        log.append(f"window {p1}-{end} subsampled every {step} frames (+ key frames) for SAM")
    frames = read_frames(clip.path, set(ids))
    cache = clip.out / "masks.npz"
    if reuse and cache.exists():
        z = np.load(cache)
        masks = {int(k): z[k] for k in z.files if k.isdigit()}
        prompt = json.loads(str(z["prompt"]))
    else:
        masks, prompt = run_sam(clip, ids, frames, log)
        np.savez_compressed(cache, prompt=json.dumps(prompt), **{str(k): v for k, v in masks.items()})
    hands_all = clip.track.hands()

    first = mask_club(masks[p1], hands_all[p1], clip.torso, None)
    p1_len = first.get("length_px")
    per = {i: mask_club(masks[i], hands_all[i], clip.torso, p1_len) for i in ids}

    # Continuity: a clubhead far off the line between its two neighbours is a
    # mask error. The club itself can move over a torso length per frame at 24 fps.
    seq = [i for i in ids if per[i].get("confidence") != "none" and per[i].get("head")]
    for j in range(1, len(seq) - 1):
        a, b, c = (np.array(per[x]["head"]) for x in seq[j - 1: j + 2])
        if np.linalg.norm(b - (a + c) / 2) > max(0.6 * clip.torso, 1.5 * np.linalg.norm(a - c)):
            per[seq[j]]["confidence"] = "none"
            per[seq[j]]["reason"] = "clubhead jumps away from its neighbours (mask error)"
    # In the backswing a mask that suddenly loses half its length lost the
    # clubhead against the background: the club moves slowly enough there that
    # foreshortening changes length smoothly. Near impact the shaft really does
    # swing toward the camera within a few frames, so the downswing is exempt.
    # Phone clips repeat frames, so a lone bad frame can come in a pair and pass
    # the check above.
    seq = [i for i in ids if i <= p4 and per[i].get("confidence") != "none" and per[i].get("head")]
    lens = {i: per[i]["length_px"] for i in seq}
    for j, i in enumerate(seq):
        nb = [lens[x] for x in seq[max(0, j - 4): j + 5] if x != i and lens[x] != lens[i]]
        if len(nb) >= 4 and lens[i] < 0.6 * float(np.median(nb)):
            per[i]["confidence"] = "none"
            per[i]["reason"] = "mask suddenly much shorter than its neighbours (clubhead lost)"

    t = clip.track
    ball = np.array(per[p1]["head"]) if per[p1].get("confidence") != "none" and per[p1].get("head") else None
    address, plane, buckle_src = None, None, None
    if clip.view == "dtl" and ball is not None:
        pm = person_mask(frames[p1], clip, p1)
        buckle, buckle_src = belt_buckle(pm, clip, p1)
        address = {"shaft_plane": (ball, hands_all[p1]), "buckle": (ball, buckle)}
        plane = plane_checks(clip, per, ball, hands_all[p1], buckle)
        plane["belt_buckle"] = {"xy": buckle.round(1).tolist(), "how": buckle_src}

    positions = {}
    for name in POSITIONS:
        i = clip.ev(name)
        if i is None or i not in per:
            continue
        club = per[i]
        pos = {"frame": i, "club": club}
        if clip.view == "dtl" and name in ("P2", "P4"):
            if name == "P2":
                ref = t.mid("left_shoulder", "right_shoulder")[i] - t.mid("left_hip", "right_hip")[i]
                ref_name = "spine (hip centre to shoulder centre)"
            else:
                ref = t.p("left_wrist")[i] - t.p("left_elbow")[i]
                ref_name = "lead forearm (elbow to wrist)"
            pos["face"] = face_read(masks[i], club, ref, ref_name, clip.facing, clip.torso)
        positions[name] = pos

    for name, pos in positions.items():
        i = pos["frame"]
        club, face = pos["club"], pos.get("face")
        title = name
        if name == "P6" and plane and plane["P6"].get("frame") not in (None, i):
            i = plane["P6"]["frame"]
            club = per[i]
            title = f"P6 (frame {i}, {pos['frame'] - i} before P6)"
        txt = []
        if club.get("confidence") == "none":
            txt.append("club: can't tell")
            txt.append(f"  ({club['reason'][:60]})")
        else:
            txt.append(f"shaft {club['angle_deg']:+.0f} deg" + ("" if club["confidence"] == "high" else " (low confidence: blur)"))
            if not club.get("head"):
                txt.append(f"clubhead: can't tell ({club['head_reason']})")
        if face:
            txt.append(f"face: {face['read']}" + (f", {face['rotation_deg']:+.0f} deg vs {face['reference'].split(' (')[0]}" if "rotation_deg" in face else f" ({face.get('reason', '')[:50]})"))
        if plane and name == "P6":
            txt.append(f"club: {plane['P6']['read'].split(' (')[0]} vs address lines")
            txt.append(f"shaft: {plane['P6_shaft_points']['read']}")
            txt.append(f"loop: {plane['loop']['read'].split(' (')[0]}")
        if name in ("P2", "P4", "P6"):
            cv2.imwrite(str(clip.out / f"{name}.png"),
                        draw_position(frames[i], clip, title, club, face, plane, address, txt))

    if clip.view == "dtl" and ball is not None:
        draw_path(clip, frames[p1], per, address)

    doc = {
        "clip": key, "view": clip.view, "fps": clip.track.fps, "torso_px": round(clip.torso, 1),
        "facing": "right" if clip.facing > 0 else "left",
        "method": f"SAM 2.1 {SAM_MODEL} video propagation, prompted at P1 by the ridge-line search",
        "prompt": prompt, "log": log,
        "events": {p: clip.ev(p) for p in ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]},
        "frames": [{"i": i, **per[i]} for i in ids],
        "positions": positions,
        "plane": plane,
        "standards": STANDARDS,
    }
    (clip.out / "club.json").write_text(json.dumps(doc, indent=1))
    return doc


def draw_path(clip: Clip, img_rgb, per, address):
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    H, W = img.shape[:2]
    th = max(3, int(round(4 * W / 720)))
    for a, b in address.values():
        _, q = _extend(a, b, H, W)
        _line(img, a, q, WHITE, th - 1, dashed=True)
    p4 = clip.ev("P4")
    for col, sel in ((GREEN, lambda i: i <= p4), (ORANGE, lambda i: i > p4)):
        pts = [np.array(per[i]["head"]) for i in sorted(per) if sel(i) and per[i].get("confidence") != "none" and per[i].get("head")]
        for a, b in pairwise(pts):
            _line(img, a, b, col, th - 1)
        for p in pts:
            cv2.circle(img, tuple(p.astype(int)), th, col, -1, cv2.LINE_AA)
    _text(img, [f"{clip.key} clubhead path",
                "green = backswing (P1-P4), orange = downswing",
                "white dashed = set at address: shaft plane, belt buckle"], int(H * 0.84))
    cv2.imwrite(str(clip.out / "path.png"), img)


STANDARDS = {
    "P2_face_dtl": ("Square = leading edge parallel to the spine angle; open = toward vertical (toe up, "
                    "pointing at the sky); closed = flatter than the spine (face toward the ground). "
                    "brycemooneygolf, 'How to Ball Strike So Consistently...', ksi_01a225a1-a8a3-76e3-a0d1-4b08dc35e5ce, ~191-235 s."),
    "P4_face_dtl": ("Closed = face pointing up to the sky (ksi_01a225a2-edeb-7c91-9021-a9e8b2ec8016 ~9-19 s, "
                    "ksi_01a225a2-953e-7013-b41a-0926170f8c7b ~9-17 s); open = toe hanging down toward the ground "
                    "(ksi_01a225a0-953f-7921-b2ec-9740fff01f2a ~33-42 s). Square = face matching the lead forearm "
                    "(the reference line drawn in those clips)."),
    "P6_shaft_dtl": ("Shallow if the shaft points at or just beyond the ball, steep if it points inside the ball. "
                     "AthleticMotionGolf ksi_01a2259e-a48d-7640-96cb-59bb1178476f ~41-51 s."),
}
