"""The golfer vs the reference swing, same view, same lines.

For each view (face-on, down-the-line) both clips go through render.py's own
geometry: address anchors from person masks, then the same line primitives.
Each panel is scaled so the body at address (top of head to ground) has the same
height, so a line that sits further off in one panel is further off on the body.

Without the reference clip on disk, the reference panel of a still is drawn from his
measured body points (reference/<key>/) on a plain background, with the same lines, and
the synced video is not made.

Outputs in the report's assets/_cmp/:
  cmp_<view>_<P>.jpg   still pair at one position, with each card's metric
                       printed under both panels
  sbs_<view>.mp4       synced side-by-side: both clips time-warped piecewise
                       linearly so P1..P10 land on the same output frame
                       (needs the reference clip)
  sbs.json             output frame of each held position, per view

"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import captions
from . import render as R
from .kp import load
from .videos import BY_KEY, frames, read_frames

# The pipeline fills these per run: view -> (golfer key, reference key), panel names, output folder.
PAIRS: dict[str, tuple[str, str]] = {}
WHO = {"rory_fo": "Rory McIlroy", "rory_dtl": "Rory McIlroy"}
STILLS = {"fo": ["P4", "P7"], "dtl": ["P1", "P7"]}
BODY_FRAC, HEAD_Y = 0.60, 0.17  # body height and head top as fractions of the panel
PW, PH = R.OUT_W, R.OUT_H  # drawing size; downscaled 2x for output
ALIGN = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10"]
HOLD = {"P1": 0.6, "P4": 0.6, "P7": 0.8, "P10": 0.5}  # seconds
LEAD_S, TAIL_S = 0.5, 0.6
OUT: Path | None = None


def prepare(key: str):
    """render.py's measured clip, then a body-height-normalised view box."""
    v, clip = R.measured_clip(key) if BY_KEY[key].available else R.stored_clip(key)
    p1 = clip.ev["P1"]
    A = clip.anchors
    s = BODY_FRAC * PH / (A["ground"] - A["head_top"])
    if clip.view == "fo":
        cx = (A["foot_left"] + A["foot_right"]) / 2
    else:
        bb = clip.body.track.meta["bboxes"][p1]
        cx = (bb[0] + bb[2]) / 2
    x0, y0 = cx - PW / 2 / s, A["head_top"] - HEAD_Y * PH / s
    clip.box = (x0, y0, x0 + PW / s, y0 + PH / s)
    clip.scale = s
    return v, clip


def view_frame(img_rgb: np.ndarray, clip) -> np.ndarray:
    x0, y0 = clip.box[:2]
    s = clip.scale
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return cv2.warpAffine(bgr, M, (PW, PH), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(24, 24, 24))


def lines_at(clip, k: str | None, f: float) -> list:
    """Address anchors (white dashed) + the current-position lines (green).

    k names a held position so its extras (P4 lead arm, P7 hands) are drawn;
    between positions the generic per-frame lines are drawn at frame f."""
    ev = clip.ev
    clip.ev = dict(ev, _now=f)
    try:
        now = R.freeze_prims(clip, k if k and k != "P1" else "_now")
    finally:
        clip.ev = ev
    return R.anchor_prims(clip) + now


def posture_prims(clip, f: int) -> list:
    """Shoulders to hips to knees to ankles at address: the shape the setup-posture check reads."""
    b, o = clip.body, clip.o
    joints = [b.sho(f), b.hip(f), b.mid("left_knee", "right_knee", f), b.mid("left_ankle", "right_ankle", f)]
    return [R.Prim("poly", [o(p) for p in joints])]


# ---------------------------------------------------------------- drawn figure

PAPER = (238, 245, 243)  # BGR of the report's page colour (243, 245, 238)
FILL, INK = (205, 198, 190), (120, 108, 96)  # BGR: torso and head fill, limbs
LIMBS = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
         ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
FEET = [("ankle", "heel"), ("heel", "big_toe"), ("big_toe", "ankle")]


def club_at(key: str, f: int) -> tuple | None:
    """Grip and clubhead at frame f from the clip's club study, when both were seen."""
    path = BY_KEY[key].out / "club" / "club.json"
    if not path.exists():
        return None
    for c in json.loads(path.read_text())["frames"]:
        if c["i"] == f and c.get("grip") and c.get("head"):
            return np.array(c["grip"], float), np.array(c["head"], float)
    return None


def figure(clip, key: str, f: int, size: tuple[int, int] = (PW, PH), o=None, scale: float | None = None) -> np.ndarray:
    """The clip's body at frame f drawn on a plain panel. By default it is placed where view_frame
    would put it; o maps source pixels to the panel's, at scale panel pixels per source pixel."""
    W, H = size
    o, scale = o or clip.o, scale or clip.scale
    img = np.full((H, W, 3), PAPER, np.uint8)
    b, A = clip.body, clip.anchors
    w = max(6, int(round(0.1 * clip.T * scale)))

    def pt(p):
        return R._pt(o(p))

    def seg(a, c, col, width):
        cv2.line(img, pt(a), pt(c), col, width, cv2.LINE_AA, 4)

    gy = o((0, A["ground"]))[1]
    cv2.line(img, (0, int(gy)), (W, int(gy)), (214, 222, 220), max(2, w // 6), cv2.LINE_AA)
    # Hull, not the four points in order: turned shoulders cross over the hips and the quad would twist.
    torso = cv2.convexHull(np.array([pt(b.p(n, f)) for n in ("left_shoulder", "right_shoulder", "right_hip", "left_hip")], np.int32))
    cv2.fillPoly(img, [torso], FILL, cv2.LINE_AA, 4)
    cv2.polylines(img, [torso], True, INK, w // 3, cv2.LINE_AA, 4)
    seg(b.sho(f), b.head(f), INK, w)
    rtmw = BY_KEY[key].out / "keypoints_rtmw.json"
    feet = load(rtmw) if rtmw.exists() else None
    for side in ("left", "right") if feet is not None else ():
        foot = {n: feet.p(f"{side}_{n}")[int(round(f))] for n in ("heel", "big_toe")}
        foot["ankle"] = b.p(f"{side}_ankle", f)
        if all(np.isfinite(p).all() for p in foot.values()):
            for a, c in FEET:
                seg(foot[a], foot[c], INK, w // 2)
    for a, c in LIMBS:
        seg(b.p(a, f), b.p(c, f), INK, w)
    hands = clip.grip(f)
    for s in ("left", "right"):
        seg(b.p(f"{s}_wrist", f), hands, INK, w // 2)
    club = club_at(key, int(round(f)))
    if club is not None:  # from the hands: the club study's grip end is where the mask leaves the hands
        seg(hands, club[1], (60, 60, 60), max(4, w // 3))
        cv2.circle(img, pt(club[1]), int(w * 0.8) * 16, (60, 60, 60), -1, cv2.LINE_AA, 4)
    r = 0.5 * A["head_w"] * scale
    cv2.circle(img, pt(b.head(f)), int(r * 16), FILL, -1, cv2.LINE_AA, 4)
    cv2.circle(img, pt(b.head(f)), int(r * 16), INK, w // 3, cv2.LINE_AA, 4)
    return img


def youtube_at(key: str, f: float, fps: float) -> dict:
    """Where frame f is on YouTube: a reference clip is the whole video, saved under its YouTube id."""
    return {"yt": BY_KEY[key].path.stem, "s": round(f / fps, 1)}


POSTURE_CAPTION = {"you": ["Green: your shoulders, hips, knees and ankles at address."],
                   "ref": ["The same points on Rory, for reference."]}


def label(img: np.ndarray, text: str, y: int, size: int = 52, align="left"):
    ov = Image.new("RGBA", (img.shape[1], img.shape[0]), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = R.font(size, "Bold")
    w = d.textlength(text, font=f)
    x = 36 if align == "left" else (img.shape[1] - w) / 2 - 24
    d.rounded_rectangle([x, y, x + w + 48, y + size + 34], 20, fill=(0, 0, 0, 160))
    d.text((x + 24, y + 14), text, font=f, fill=(255, 255, 255, 255))
    R.blend(img, np.array(ov))


def caption_band(text_lines: list[str], w: int, h: int) -> np.ndarray:
    im = Image.new("RGB", (w, h), (250, 248, 243))
    d = ImageDraw.Draw(im)
    f = R.font(31, "Semibold")
    y = 16
    for t in text_lines:
        for ln in R.wrap(d, t, f, w - 32):
            d.text((16, y), ln, font=f, fill=(29, 35, 32))
            y += f.size + 9
        y += 8
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- metrics

def metrics(key: str) -> dict:
    return json.loads((BY_KEY[key].out / "metrics.json").read_text())["positions"]


def body_heights(clip, f: int) -> dict:
    """Head, shoulder-centre and pelvis-centre height change from address, torso units (+ = up)."""
    b, p1, T = clip.body, clip.ev["P1"], clip.T
    return {"head": float((b.head(p1)[1] - b.head(f)[1]) / T),
            "chest": float((b.sho(p1)[1] - b.sho(f)[1]) / T),
            "pelvis": float((b.hip(p1)[1] - b.hip(f)[1]) / T)}


def numbers(key: str, clip) -> dict:
    m = metrics(key)
    g = lambda P, n: ((m.get(P) or {}).get("metrics", {}).get(n) or {}).get("value")
    out = {f"{P}_heights": body_heights(clip, clip.ev[P]) if P in clip.ev else None for P in ("P7", "P4")}
    if clip.view == "fo":
        out |= {"P7_pelvis_vs_feet_stance": g("P7", "pelvis_vs_feet_center_stance_widths"),
                "P7_pelvis_sway_torso": g("P7", "pelvis_sway_toward_target"),
                "P1_pelvis_vs_feet_stance": g("P1", "pelvis_vs_feet_center_stance_widths"),
                "P4_lead_elbow_deg": g("P4", "lead_elbow_angle_deg"),
                "P4_lead_elbow_conf": (((m.get("P4") or {}).get("metrics") or {}).get("lead_elbow_angle_deg") or {}).get("min_conf"),
                "P7_head_dy_up": g("P7", "head_dy_up"),
                "P7_hands_vs_pelvis": (clip.numbers.get("P7") or {}).get("hands_vs_pelvis")}
    else:
        out |= {"P7_head_dy_up": g("P7", "head_dy_up"),
                "P7_head_dx_toward_ball": g("P7", "head_dx_toward_ball")}
    return out


# ---------------------------------------------------------------- stills

def still_pair(view: str, clips: dict) -> dict:
    """Writes the stills; returns, per position whose reference panel was drawn, where the
    reference swing is on YouTube at that moment."""
    keys = PAIRS[view]
    drawn = {}
    for k in STILLS[view]:
        if any(k not in clips[key][1].ev for key in keys):
            continue  # a position one of the clips doesn't have gets no still
        fr = {key: read_frames(clips[key][0].path, {clips[key][1].ev[k]})[clips[key][1].ev[k]]
              for key in keys if clips[key][0].available}
        tiles = []
        for key in keys:
            v, clip = clips[key]
            img = view_frame(fr[key], clip) if key in fr else figure(clip, key, clip.ev[k])
            posture = view == "dtl" and k == "P1"
            R.draw_prims(img, posture_prims(clip, clip.ev[k]) if posture else lines_at(clip, k, clip.ev[k]))
            label(img, f"{WHO[key].split()[0]} · {R.NAMES[k]}", 40, 96)
            if key not in fr:
                label(img, "drawn from his measured body points", PH - 150, 50, "center")
                drawn[k] = youtube_at(key, clip.ev[k], clip.fps)
            img = cv2.resize(img, (PW // 2, PH // 2), interpolation=cv2.INTER_AREA)
            ref = None if key == keys[1] else clips[keys[1]][1].numbers
            if posture:
                text = POSTURE_CAPTION["ref" if key == keys[1] else "you"]
            else:
                text = captions.build(view, k, clip.numbers, ref)[2]
            band = caption_band(text, PW // 2, 240)
            tiles.append(np.vstack([img, band]))
        gap = np.full((tiles[0].shape[0], 12, 3), (243, 245, 238), np.uint8)
        out = np.hstack([tiles[0], gap, tiles[1]])
        cv2.imwrite(str(OUT / f"cmp_{view}_{k}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return drawn


# ---------------------------------------------------------------- synced video

def timeline(ca, cb, fps_out: int = R.OUT_FPS):
    """Output frames -> (source frame a, source frame b, held position or None).

    The golfer's clip is the clock: each segment between positions lasts as long as
    it does in that file; Rory's frames are stretched or squeezed to fit."""
    ev = [k for k in ALIGN if k in ca.ev and k in cb.ev]
    if len(ev) < 3:
        raise RuntimeError(f"only {', '.join(ev)} could be placed in both clips; need at least three to line them up")
    ta = np.array([ca.ev[k] / ca.fps for k in ev])
    out, hold_frames = [], {}

    def add(fa, fb, k=None, n=1):
        for _ in range(n):
            out.append((fa, fb, k))

    lead = int(LEAD_S * fps_out)
    for j in range(lead):  # both still at address
        add(ca.ev["P1"] - (lead - j) * ca.fps / fps_out, cb.ev["P1"] - (lead - j) * cb.fps / fps_out)
    for i, k in enumerate(ev):
        if k in HOLD:
            hold_frames[k] = len(out)
            add(ca.ev[k], cb.ev[k], k, int(HOLD[k] * fps_out))
        if i + 1 == len(ev):
            break
        n = max(1, int(round((ta[i + 1] - ta[i]) * fps_out)))
        a0, a1, b0, b1 = ca.ev[k], ca.ev[ev[i + 1]], cb.ev[k], cb.ev[ev[i + 1]]
        for j in range(n):
            w = j / n
            add(a0 + (a1 - a0) * w, b0 + (b1 - b0) * w)
    last = ev[-1]
    for j in range(int(TAIL_S * fps_out)):
        add(ca.ev[last] + j * ca.fps / fps_out, cb.ev[last] + j * cb.fps / fps_out)
    return out, hold_frames


class Stream:
    """Forward-only frame reader: get(i) for non-decreasing i."""

    def __init__(self, path, n):
        self.it, self.i, self.cur, self.n = frames(path), -1, None, n

    def get(self, i: int):
        i = int(np.clip(i, 0, self.n - 1))
        while self.i < i:
            self.cur = next(self.it)
            self.i += 1
        return self.cur


def synced_video(view: str, clips: dict) -> dict:
    ka, kb = PAIRS[view]
    (va, ca), (vb, cb) = clips[ka], clips[kb]
    tl, holds = timeline(ca, cb)
    sa = Stream(va.path, len(ca.body.xy))
    sb = Stream(vb.path, len(cb.body.xy))
    W, H = PW, PH // 2  # two half-size panels side by side
    dst = OUT / f"sbs_{view}.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(R.OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    for fa, fb, k in tl:
        panels = []
        for s, clip, f, key in ((sa, ca, fa, ka), (sb, cb, fb, kb)):
            fi = int(round(f))
            img = view_frame(s.get(fi), clip)
            R.draw_prims(img, lines_at(clip, k, float(np.clip(f, 0, len(clip.body.xy) - 1))))
            label(img, WHO[key].split()[0], 40, 100)  # shown ~4x smaller on a phone
            if k:
                label(img, f"{R.NAMES[k]} · {k}", PH - 230, 100, "center")
            panels.append(cv2.resize(img, (PW // 2, PH // 2), interpolation=cv2.INTER_AREA))
        frame = np.hstack(panels)
        frame[:, PW // 2 - 2: PW // 2 + 2] = (243, 245, 238)
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
    ff.stdin.close()
    ff.wait()
    return {"frames": len(tl), "fps": R.OUT_FPS, "holds": holds}
