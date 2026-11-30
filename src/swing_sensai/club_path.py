"""Clubhead path on a side view (down-the-line) clip, backswing and downswing.

Raw per-frame clubhead detections (club.py, SAM 2.1) are about 90% right. The head is
lost when it passes the legs, hides behind the hands near impact, leaves the frame,
or smears into a ghost. A smoothed curve through every detection keeps the wrong
ones. Here a person's two tricks are used instead.

  1. The club is rigid. Where the head is not visible the shaft still is, so the
     head lies on the shaft line (SAM mask principal axis) at the length the club
     has just before and just after (foreshortening included).
  2. Motion between clear frames is smooth, like inter-frames between I-frames. A
     blurred frame shows the angular range the club swept (the streak), which
     bounds the angle at that frame.

Model. Head(t) = hands(t) + v(t), v = L * (cos th, sin th) in the image. Hands come
from the pose wrists (kp.py). Foreshortening is not a function of the shaft angle
alone (at the top of the swing the angle holds still while the projected length
halves), so L(t) is a free smooth function of time, capped by the unforeshortened
length L0 (98th percentile of the clear frames). v(t) is fitted in x and y rather
than in (L, th) because when the shaft points at the camera the polar angle
sweeps through half a turn in one frame while the head hardly moves.

Fit (one convex least-squares problem on a 0.25-frame grid, torso units):
  - clear frames (audit "right") are near-hard anchors on the head position
  - audit "wrong" and "cant_see" frames get no head anchor
  - a visible shaft (mask line) puts the head on that line (angle known, length free)
  - a blurred shaft's angular extent about the hands bounds the angle (wedge)
  - "head above the top edge" puts the head outside the frame
  - minimum-curvature smoothness; the angle is then checked for monotonicity
Phone clips repeat frames; capture times are re-estimated from the repeats.

Validation: hide each clear frame and predict it; hide blocks of 3 downswing
frames; hide the head but keep the shaft line (the "head behind the legs" case).
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import make_smoothing_spline

from . import club
from .videos import read_frames

GRID = 0.25  # frames; the reconstruction is sampled at 4x the frame rate
SIG_ANCHOR = 0.04  # torso (~6 px), noise of a clear head detection; keeps the path from zigzagging
SIG_LINE = 0.03  # torso, distance of the head from the mask line
SMOOTH_W = 3.0  # weight of the curvature rows; leave-out error is flat from about 3 to 10
DUP_THRESH = 0.2  # mean abs grey difference between consecutive frames: a repeat
AFTER_P7 = 3  # frames past the P7 label that still belong to the downswing
MID_FRAC = 0.5  # sigma of the mid-exposure pull as a fraction of the half-width of the wedge
BLUR_DEG = 8.0  # angular extent above this = the club is smeared

GREEN, ORANGE, WHITE, DARK = club.GREEN, club.ORANGE, club.WHITE, club.DARK
BACK_LIGHT = (190, 255, 190)  # lighter shade of GREEN, BGR
DOWN_LIGHT = (150, 215, 255)  # lighter shade of ORANGE, BGR


# ----------------------------------------------------------------- inputs

@dataclass
class Capture:
    """One distinct camera image (a run of repeated frames is one capture)."""
    g: int
    frames: list[int]
    t: float = 0.0  # capture time in display-frame units
    hands: np.ndarray = None  # raw pose hands, px
    mark: str = ""  # audit mark of the group: right / wrong / cant_see / ""
    note: str = ""
    head: np.ndarray | None = None  # tracker head (px), only meaningful when mark == right
    line: dict | None = None  # {"g": point, "ang": rad, "conf": ..} shaft line from the mask
    wedge: tuple | None = None  # (lo, hi) radians about the hands, unwrapped later
    off_top: bool = False  # head is above the top edge of the frame
    lmin: float | None = None  # px: the visible club reaches at least this far from the hands


@dataclass
class Data:
    key: str
    clip: club.Clip
    ids: list[int]
    caps: list[Capture]
    frames: dict[int, np.ndarray]
    masks: dict[int, np.ndarray]
    torso: float
    notes: list = field(default_factory=list)


def load(key: str, audit_file: str = "audit.json") -> Data:
    clip = club.load_clip(key)
    doc = json.loads((clip.out / "club.json").read_text())
    audit = {f["frame"]: f for f in json.loads((clip.out / audit_file).read_text())["frames"]}
    per = {f["i"]: f for f in doc["frames"]}
    p1, p7 = clip.ev("P1"), clip.ev("P7")
    # The P7 label is the frame before contact, not contact: the head is still knee
    # high there. The audit stops at P7, so the next AFTER_P7 frames come from the
    # club.json detections (high confidence only) and are not audited.
    for i in range(p7 + 1, p7 + 1 + AFTER_P7):
        f = per.get(i)
        if f is not None and i not in audit:
            ok = (f.get("confidence") == "high" or f.get("head_ok")) and f.get("head")
            audit[i] = {"frame": i, "mark": "right" if ok else "cant_see", "note": "after P7, not audited"}
    ids = [i for i in range(p1, p7 + 1 + AFTER_P7) if i in audit]
    frames = read_frames(clip.path, set(ids))
    z = np.load(clip.out / "masks.npz")
    masks = {i: z[str(i)] for i in ids if str(i) in z.files}
    hands = clip.track.hands()

    # Group repeated frames into captures.
    gray = {i: cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)[::4, ::4].astype(np.float32) for i in ids}
    groups: list[list[int]] = [[ids[0]]]
    for a, b in pairwise(ids):
        if float(np.abs(gray[a] - gray[b]).mean()) < DUP_THRESH:
            groups[-1].append(b)
        else:
            groups.append([b])
    caps = []
    for g, fr in enumerate(groups):
        c = Capture(g, fr)
        c.hands = np.mean([hands[i] for i in fr], axis=0)
        marks = {audit[i]["mark"] for i in fr}
        c.mark = marks.pop() if len(marks) == 1 else "mixed"
        c.note = audit[fr[0]]["note"]
        if c.mark == "right":
            hs = [per[i]["head"] for i in fr if per[i].get("head")]
            c.head = np.mean(hs, axis=0) if hs else None
        c.off_top = "above the top edge" in c.note
        caps.append(c)
    # Capture times. A repeat-free clip is at display time. With repeats the source
    # is slower than the display and not always steady, so a capture's time is the
    # local straight-line fit (window of 17 captures) through the mean display index
    # of each group, which smooths the stagger the repeats cause.
    m = np.array([np.mean(c.frames) for c in caps])
    if len(groups) < len(ids):
        for k, c in enumerate(caps):
            lo, hi = max(0, k - 8), min(len(caps), k + 9)
            a_, b_ = np.polyfit(np.arange(lo, hi), m[lo:hi], 1)
            c.t = float(a_ * k + b_)
        notes = [f"{len(ids)} frames are {len(caps)} distinct captures (repeated frames)"]
    else:
        for k, c in enumerate(caps):
            c.t = float(m[k])
        notes = []
    d = Data(key, clip, ids, caps, frames, masks, clip.torso, notes)
    for c in caps:
        attach_shaft(d, c, per, audit)
    return d


# ------------------------------------------------- shaft line and streak per capture

def mask_component(mask: np.ndarray, hands: np.ndarray, torso: float) -> np.ndarray:
    """Pixels (x, y) of the largest mask blob that starts within 0.6 torso of the hands.

    club.mask_club keeps the blob nearest the hands; in a smear the glove can be a
    small blob nearer the hands than the club, so the size decides here."""
    m8 = mask.astype(np.uint8)
    if not m8.any():
        return np.zeros((0, 2))
    k = max(3, int(0.05 * torso)) | 1
    n, lab = cv2.connectedComponents(cv2.dilate(m8, np.ones((k, k), np.uint8)), connectivity=8)
    yy, xx = np.nonzero(m8)
    if n > 2:
        d = np.hypot(xx - hands[0], yy - hands[1])
        ll = lab[yy, xx]
        cands = [(int((ll == l).sum()), l) for l in set(ll.tolist()) if d[ll == l].min() <= 0.6 * torso]
        if cands:
            keep = max(cands)[1]
            sel = ll == keep
            return np.column_stack([xx[sel], yy[sel]]).astype(float)
    return np.column_stack([xx, yy]).astype(float)


def attach_shaft(d: Data, c: Capture, per: dict, audit: dict) -> None:
    """Shaft line (head lies on it) and streak wedge for a capture with no clear head."""
    f = per[c.frames[0]]
    torso = d.torso
    ok_line = (f.get("confidence") in ("high", "low") and f.get("grip") is not None
               and not f.get("foreshortened") and f.get("elongation", 0) >= 3)
    if ok_line:
        c.line = {"g": np.array(f["grip"], float), "ang": math.radians(f["angle_deg"]),
                  "conf": f["confidence"], "width": f["width_px"]}
    m = d.masks.get(c.frames[0])
    if m is None:
        return
    P = mask_component(m, c.hands, torso)
    if len(P) < 400:
        return
    r = np.hypot(P[:, 0] - c.hands[0], P[:, 1] - c.hands[1])
    if np.percentile(r, 95) < 0.35 * torso:  # a blob at the glove has no direction
        return
    far = r >= 0.6 * np.percentile(r, 95)
    if far.sum() < 25:
        return
    ang = np.arctan2(-(P[far, 1] - c.hands[1]), P[far,0] - c.hands[0])
    ref = np.arctan2(-(P[far, 1] - c.hands[1]).mean(), (P[far, 0] - c.hands[0]).mean())
    rel = (ang - ref + math.pi) % (2 * math.pi) - math.pi
    lo, hi = np.percentile(rel, [3, 97])
    c.wedge = (ref + float(lo), ref + float(hi))
    # Visible reach: the farthest mask pixels along the swept directions. A smear can
    # fade at its far end, so this only bounds the length from below.
    ys, xs = np.nonzero(m)
    Q = np.column_stack([xs, ys]).astype(float)
    rq = np.hypot(Q[:, 0] - c.hands[0], Q[:, 1] - c.hands[1])
    aq = np.arctan2(-(Q[:, 1] - c.hands[1]), Q[:, 0] - c.hands[0])
    off = np.abs((aq - ref + math.pi) % (2 * math.pi) - math.pi)
    near = (off <= (hi - lo) / 2 + math.radians(15)) & (rq >= 0.2 * torso)
    if near.sum() >= 60:
        c.lmin = float(0.85 * np.percentile(rq[near], 97))


# ------------------------------------------------------------------ the fit

def uvec(a: float) -> np.ndarray:
    """Image-space unit vector for an angle measured counter-clockwise on screen."""
    return np.array([math.cos(a), -math.sin(a)])


def nvec(a: float) -> np.ndarray:
    return np.array([math.sin(a), math.cos(a)])


class HeadPath:
    """Reconstructed head path: grid times, hands, and head-minus-hands, in px."""

    def __init__(self, t, hands, v, torso, info):
        self.t, self.hands, self.v, self.torso, self.info = t, hands, v, torso, info

    def at(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        h = np.column_stack([np.interp(t, self.t, self.hands[:, k]) for k in range(2)])
        v = np.column_stack([np.interp(t, self.t, self.v[:, k]) for k in range(2)])
        return h + v

    @property
    def head(self):
        return self.hands + self.v

    def theta(self):
        """Unwrapped shaft angle (radians) along the grid."""
        return np.unwrap(np.arctan2(-self.v[:, 1], self.v[:, 0]))


def hands_spline(d: Data):
    """Smoothed hands(t) from the pose wrists, one value per capture."""
    t = np.array([c.t for c in d.caps])
    H = np.array([c.hands for c in d.caps])
    sx = make_smoothing_spline(t, H[:, 0])
    sy = make_smoothing_spline(t, H[:, 1])
    return lambda q: np.column_stack([sx(q), sy(q)])


def clear_caps(d: Data) -> list[Capture]:
    return [c for c in d.caps if c.mark == "right" and c.head is not None]


def shaft_length(d: Data) -> float:
    """L0: unforeshortened hands-to-head length, from the clear frames. The shaft is
    never longer in the image than in life, so a high percentile of the clear frames
    (where the shaft lies across the image plane) is the real length."""
    hs = hands_spline(d)
    L = [np.linalg.norm(c.head - hs(c.t)[0]) for c in clear_caps(d)]
    return float(np.percentile(L, 98))


def fit(d: Data, hide_head=(), hide_shaft=(), w_smooth: float | None = None, hs=None, L0=None,
        iters: int = 8, use_offtop: bool = True, sig_anchor: float | None = None) -> HeadPath:
    """Solve for v(t) on the grid. hide_head: capture indices whose clear head is
    withheld; hide_shaft: captures whose mask line and streak are withheld as well."""
    w_smooth = SMOOTH_W if w_smooth is None else w_smooth
    sig_anchor = SIG_ANCHOR if sig_anchor is None else sig_anchor
    hs = hs or hands_spline(d)
    L0 = L0 or shaft_length(d)
    T = d.torso
    t0, t1 = d.caps[0].t - 1.0, d.caps[-1].t + 1.0
    G = np.arange(t0, t1 + 1e-9, GRID)
    n = len(G)
    hg = hs(G)

    def interp_row(t):
        k = min(max(int((t - t0) / GRID), 0), n - 2)
        w = (t - G[k]) / GRID
        r = np.zeros(n)
        r[k], r[k + 1] = 1 - w, w
        return r

    # rows: (coeff_x (n), coeff_y (n), target, weight)
    rows: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    zero = np.zeros(n)

    t_p4 = phase_time(d, "P4")
    for c in d.caps:
        r = interp_row(c.t)
        h = hs(c.t)[0]
        if c.head is not None and c.mark == "right" and c.g not in hide_head and c.g not in hide_shaft:
            tgt = (c.head - h) / T
            rows.append((r, zero, tgt[0], 1 / sig_anchor))
            rows.append((zero, r, tgt[1], 1 / sig_anchor))
            continue
        if c.g in hide_shaft:
            continue
        if c.wedge is not None and c.mark != "right" and c.t > t_p4:
            # A smear is an exposure of the club turning: the mid-exposure head lies near
            # the middle of the swept angles. Weak pull (half the wedge width), the hard
            # wedge limits below still apply.
            mid = 0.5 * (c.wedge[0] + c.wedge[1])
            half = max(0.5 * (c.wedge[1] - c.wedge[0]), math.radians(4))
            reach = (c.lmin or 0.5 * T) / T
            nn = nvec(mid)
            rows.append((nn[0] * r, nn[1] * r, 0.0, 1 / (MID_FRAC * half * reach)))
        if c.line is not None:
            nn = nvec(c.line["ang"])
            tgt = nn @ (c.line["g"] - h) / T
            sg = SIG_LINE * (1.5 if c.line["conf"] == "low" else 1.0)
            rows.append((nn[0] * r, nn[1] * r, tgt, 1 / sg))

    # Curvature rows.
    # Smoothness is on the HEAD's acceleration (hands + v), so a swing transition is one
    # curve; the hands' own second difference is subtracted from the target.
    sw = w_smooth / GRID ** 2
    hn = hg / T
    for k in range(1, n - 1):
        acc = hn[k - 1] - 2 * hn[k] + hn[k + 1]
        for axis in (0, 1):
            r = np.zeros(n)
            r[k - 1], r[k], r[k + 1] = 1, -2, 1
            rows.append((r, zero, -acc[0], sw) if axis == 0 else (zero, r, -acc[1], sw))

    def solve(extra):
        allr = rows + extra
        A = np.zeros((len(allr), 2 * n))
        b = np.zeros(len(allr))
        for j, (cx, cy, tg, w) in enumerate(allr):
            A[j, :n] = w * cx
            A[j, n:] = w * cy
            b[j] = w * tg
        A_ = A.T @ A + 1e-10 * np.eye(2 * n)
        z = np.linalg.solve(A_, A.T @ b)
        return np.column_stack([z[:n], z[n:]])

    extra: list = []
    HARD = 1 / 0.004
    wedges = [(c, c.wedge) for c in d.caps if c.wedge and c.mark != "right" and c.g not in hide_shaft]
    offtop = [c for c in d.caps if c.off_top and c.g not in hide_shaft] if use_offtop else []
    cap_len = 1.08 * L0 / T
    lows = [c for c in d.caps if c.lmin and c.mark != "right" and c.g not in hide_shaft]
    V = solve(extra)
    for _ in range(iters):
        new = []
        # Streak wedge: the club swept from lo to hi about the hands.
        for c, (lo, hi) in wedges:
            lo, hi = lo - math.radians(2), hi + math.radians(2)
            v = np.array([np.interp(c.t, G, V[:, 0]), np.interp(c.t, G, V[:, 1])])
            r = interp_row(c.t)
            for a, sign in ((lo, -1), (hi, 1)):
                s = nvec(a) @ v
                if s * sign < 0:  # outside on this side: pull onto the boundary ray
                    nn = nvec(a)
                    key = ("wedge", c.g, a)
                    if not any(e[4] == key for e in extra):
                        new.append((nn[0] * r, nn[1] * r, 0.0, HARD, key))
        # Head above the top edge of the frame.
        for c in offtop:
            r = interp_row(c.t)
            hh = hs(c.t)[0]
            v = np.array([np.interp(c.t, G, V[:, 0]), np.interp(c.t, G, V[:, 1])])
            if hh[1] + v[1] * T > -0.01 * T:
                tgt = (-0.03 * T - hh[1]) / T
                key = ("top", c.g)
                if not any(e[4] == key for e in extra):
                    new.append((zero, r, tgt, HARD, key))
        # At least as long as the visible club reaches.
        for c in lows:
            v = np.array([np.interp(c.t, G, V[:, 0]), np.interp(c.t, G, V[:, 1])])
            ln = np.linalg.norm(v)
            lo_ = c.lmin / T
            if ln < lo_:
                key = ("low", c.g)
                if not any(e[4] == key for e in extra):
                    if ln < 1e-6:
                        u = uvec(0.5 * (c.wedge[0] + c.wedge[1]) if c.wedge else c.line["ang"])
                    else:
                        u = v / ln
                    r = interp_row(c.t)
                    new.append((r, zero, u[0] * lo_, HARD, key))
                    new.append((zero, r, u[1] * lo_, HARD, key))
        # Never longer than the club.
        for k in range(n):
            ln = np.linalg.norm(V[k])
            if ln > cap_len:
                key = ("cap", k)
                if not any(e[4] == key for e in extra):
                    e = np.zeros(n)
                    e[k] = 1
                    tg = V[k] * cap_len / ln
                    new.append((e, zero, tg[0], HARD, key))
                    new.append((zero, e, tg[1], HARD, key))
        if not new:
            break
        extra += new
        V = solve([e[:4] for e in extra])
    return HeadPath(G, hg, V * T, T, {"L0": L0, "constraints": len(extra)})


# ------------------------------------------------------- audit guard, phases, flags

CONFLICT_TORSO = 0.8


def drop_audit_conflicts(d: Data, hs, L0) -> list[dict]:
    """A clear frame that the frames around it cannot predict (the audit and the
    detection disagree with the shaft line and the neighbours) is withheld. Edge
    frames are not judged: they have nothing on one side to predict from."""
    out = []
    cl = clear_caps(d)
    first, last = cl[0].g, cl[-1].g
    for c in cl:
        if c.g in (first, last):
            continue
        P = fit(d, hide_head={c.g}, hide_shaft={c.g}, hs=hs, L0=L0)
        e = float(np.linalg.norm(P.at(c.t)[0] - c.head) / d.torso)
        if e > CONFLICT_TORSO:
            out.append({"frame": c.frames[0], "error_torso": round(e, 2)})
            c.mark = "conflict"
    return out


def phase_time(d: Data, ev: str) -> float:
    f = d.clip.ev(ev)
    for c in d.caps:
        if f in c.frames:
            return c.t
    return float(f)


def inferred_flags(d: Data, t: np.ndarray) -> np.ndarray:
    """True where a path sample lies in a stretch with no clear head on both sides
    within one capture interval: blurred, hidden or off-frame, so reconstructed."""
    ts = np.array([c.t for c in clear_caps(d)])
    gap = np.median(np.diff([c.t for c in d.caps])) * 1.5
    out = np.zeros(len(t), bool)
    for k, x in enumerate(t):
        j = np.searchsorted(ts, x)
        if j == 0 or j == len(ts):
            out[k] = True
        else:
            out[k] = ts[j] - ts[j - 1] > gap
    return out


def monotone_report(d: Data, P: HeadPath) -> dict:
    """The shaft angle should keep one sense of rotation from P1 to P3 and from P5 to
    P7. The top (P3 to P5) is the pause at the top: no direction is required there.
    Reports the largest run of rotation against each stretch's own direction."""
    th = np.degrees(P.theta())
    t = P.t
    ph = {k: phase_time(d, k) for k in ("P1", "P3", "P5", "P7")}

    def stretch(lo, hi):
        m = (t >= lo) & (t <= hi)
        x = th[m]
        net = x[-1] - x[0]
        sgn = 1.0 if net > 0 else -1.0
        run = worst = 0.0
        for dx in np.diff(x) * sgn:
            run = run - dx if dx < 0 else 0.0
            worst = max(worst, run)
        return {"net_deg": round(float(net), 0), "largest_reversal_deg": round(float(worst), 1)}

    return {"P1_to_P3": stretch(ph["P1"], ph["P3"]), "P5_to_P7": stretch(ph["P5"], ph["P7"])}


def validate(d: Data, hs, L0, w: float | None = None) -> dict:
    """Head error in torso lengths, hiding captures and predicting them back."""
    T = d.torso
    p4 = phase_time(d, "P4")
    cl = clear_caps(d)

    def summ(e):
        e = np.array(e, float)
        if not len(e):
            return None
        return {"n": int(len(e)), "median": round(float(np.median(e)), 3),
                "p90": round(float(np.percentile(e, 90)), 3), "max": round(float(e.max()), 3)}

    ins, loo_b, loo_d, keep_d, blk = [], [], [], [], []
    worst = []
    P0 = fit(d, hs=hs, L0=L0, w_smooth=w)
    for c in cl:
        ins.append(np.linalg.norm(P0.at(c.t)[0] - c.head) / T)
    for c in cl:
        P = fit(d, hide_head={c.g}, hide_shaft={c.g}, hs=hs, L0=L0, w_smooth=w)
        e = float(np.linalg.norm(P.at(c.t)[0] - c.head) / T)
        (loo_b if c.t <= p4 else loo_d).append(e)
        worst.append((e, c.frames[0]))
        if c.t > p4:
            Pk = fit(d, hide_head={c.g}, hs=hs, L0=L0, w_smooth=w)
            keep_d.append(float(np.linalg.norm(Pk.at(c.t)[0] - c.head) / T))
    dn = [c for c in cl if c.t > p4]
    for j in range(len(dn) - 2):
        tri = dn[j:j + 3]
        if tri[2].g - tri[0].g != 2:
            continue
        h = {c.g for c in tri}
        P = fit(d, hide_head=h, hide_shaft=h, hs=hs, L0=L0, w_smooth=w)
        blk += [float(np.linalg.norm(P.at(c.t)[0] - c.head) / T) for c in tri]
    worst.sort(reverse=True)
    interior = [e for e, f in worst if f not in (cl[0].frames[0], cl[-1].frames[0])]
    return {"in_sample": summ(ins), "leave_one_out_backswing": summ(loo_b),
            "leave_one_out_downswing": summ(loo_d),
            "leave_one_out_downswing_shaft_kept": summ(keep_d),
            "leave_three_out_downswing": summ(blk),
            "leave_one_out_all": summ(loo_b + loo_d),
            "leave_one_out_all_without_the_two_end_frames": summ(interior),
            "largest_leave_one_out": [(round(e, 2), f) for e, f in worst[:5]]}


# ------------------------------------------------------------------ drawing

def plane_lines(d: Data) -> dict:
    """The two address lines club.py set: head at address through the hands (shaft
    plane) and through the belt buckle (belly-button line)."""
    doc = json.loads((d.clip.out / "club.json").read_text())
    return {k: (np.array(a, float), np.array(b, float)) for k, (a, b) in doc["plane"]["lines"].items()}


class Canvas:
    """Frame plus a margin where the path leaves the picture (the head goes off the
    top of the frame at the top of the swing)."""

    def __init__(self, W, H, pts, margin=0.04):
        lo = np.minimum(pts.min(0) - margin * W, [0, 0])
        hi = np.maximum(pts.max(0) + margin * W, [W, H])
        self.ox, self.oy = int(math.ceil(-lo[0])), int(math.ceil(-lo[1]))
        self.W = (self.ox + int(math.ceil(hi[0])) + 1) // 2 * 2
        self.H = (self.oy + int(math.ceil(hi[1])) + 1) // 2 * 2
        self.fw, self.fh = W, H

    @property
    def padded(self):
        return (self.ox, self.oy) != (0, 0) or (self.fw, self.fh) != (self.W, self.H)

    def img(self, frame_rgb):
        out = np.full((self.H, self.W, 3), 32, np.uint8)
        out[self.oy:self.oy + self.fh, self.ox:self.ox + self.fw] = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if self.padded:
            cv2.rectangle(out, (self.ox, self.oy), (self.ox + self.fw - 1, self.oy + self.fh - 1), (90, 90, 90), 1)
        return out

    def p(self, xy):
        return np.asarray(xy, float) + [self.ox, self.oy]


def draw_lines(img, cv, lines, th):
    """White dashed address lines from the head at address, running through the
    second point to the edge of the canvas."""
    for a, b in lines.values():
        a, b = cv.p(a), cv.p(b)
        u = (b - a) / np.linalg.norm(b - a)
        far = np.hypot(cv.W, cv.H)
        club._line(img, a, a + u * far, WHITE, th - 1, dashed=True)


HIDE_INFERRED = False  # hide the tails no clear anchor brackets (auto-audit paths); bracketed gaps stay, lighter


def tail_flags(t: np.ndarray, down: np.ndarray, inferred: np.ndarray) -> np.ndarray:
    """True where a sample lies before the first or after the last clear sample of its own half: the fit
    is extrapolating there. Between clear anchors it is a validated reconstruction (findings.club_support
    counts the same stretch)."""
    out = np.ones(len(t), bool)
    for h in (~down, down):
        ta = t[h & ~inferred]
        if len(ta):
            out[h & (t >= ta.min()) & (t <= ta.max())] = False
    return out


def draw_trail(img, cv, pts, phase, inferred, th, hide=None, tail=None):
    """pts: (n,2) px; phase: bool (True = downswing); inferred, tail: bool per point (tail_flags).
    With hide, unbracketed tails are left out; inferred stretches between anchors are drawn lighter."""
    hide = HIDE_INFERRED if hide is None else hide
    tail = inferred if tail is None else tail
    pts = [cv.p(p) for p in pts]
    segs = []
    for i in range(len(pts) - 1):
        down = bool(phase[i + 1])
        inf = bool(inferred[i] or inferred[i + 1])
        if hide and (tail[i] or tail[i + 1]):
            continue
        col = (DOWN_LIGHT if inf else ORANGE) if down else (BACK_LIGHT if inf else GREEN)
        segs.append((pts[i], pts[i + 1], col))
    for a, b, _ in segs:
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), DARK, th + 3, cv2.LINE_AA)
    for a, b, col in segs:
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), col, th, cv2.LINE_AA)


def trail_arrays(d: Data, P: HeadPath):
    t1, t4, tend = phase_time(d, "P1"), phase_time(d, "P4"), d.caps[-1].t
    sel = (P.t >= t1) & (P.t <= tend)
    t = P.t[sel]
    return t, P.head[sel], t > t4, inferred_flags(d, t)


def render_png(d: Data, P: HeadPath, out: Path) -> None:
    t, head, down, inf = trail_arrays(d, P)
    H, W = d.frames[d.ids[0]].shape[:2]
    cv = Canvas(W, H, head)
    img = cv.img(d.frames[d.clip.ev("P1")])
    th = max(3, int(round(4 * W / 720)))
    draw_lines(img, cv, plane_lines(d), th)
    draw_trail(img, cv, head, down, inf, th, tail=tail_flags(t, down, inf))
    club._text(img, [f"{d.key} clubhead path (reconstructed)",
                     "green = backswing, orange = downswing, lighter = inferred",
                     "white dashed = shaft plane and belly-button line at address"],
               int(cv.H * 0.80))
    cv2.imwrite(str(out), img)


OUT_FPS, SLOW = 30, 0.25
CLEAN = False


def render_mp4(d: Data, P: HeadPath, out: Path) -> int:
    """Slow motion (0.25x, frames held, never blended) with the trail growing as
    the club moves. Address lines fixed. Returns the number of output frames."""
    clip = d.clip
    p1, p7 = clip.ev("P1"), clip.ev("P7")
    lo, hi = max(0, p1 - 3), min(clip.n_frames - 1, p7 + 3)
    frames = read_frames(clip.path, set(range(lo, hi + 1)))
    t, head, down, inf = trail_arrays(d, P)
    tl = tail_flags(t, down, inf)
    H, W = frames[lo].shape[:2]
    cv = Canvas(W, H, head)
    th = max(3, int(round(4 * W / 720)))
    lines = plane_lines(d)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cv.W}x{cv.H}",
         "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    step = clip.track.fps * SLOW / OUT_FPS
    r = max(8, int(0.06 * d.torso))
    f, n = float(lo), 0
    hold = int(1.2 * OUT_FPS)
    base_cache: dict[int, np.ndarray] = {}
    while f <= hi + 1e-9 or hold > 0:
        j = min(int(math.floor(f)), hi)
        if j not in base_cache:
            base_cache.clear()
            base = cv.img(frames[j])
            draw_lines(base, cv, lines, th)
            base_cache[j] = base
        img = base_cache[j].copy()
        t_now = f - 0.5  # a held frame is at its true capture time halfway through its hold
        m = int(np.searchsorted(t, t_now, side="right"))
        if m >= 1:
            pts = head[:m]
            if m < len(t):
                w = (t_now - t[m - 1]) / (t[m] - t[m - 1])
                pts = np.vstack([pts, head[m - 1] + w * (head[m] - head[m - 1])])
                dn, ifr, tf = np.append(down[:m], down[m]), np.append(inf[:m], inf[m]), np.append(tl[:m], tl[m])
            else:
                dn, ifr, tf = down[:m], inf[:m], tl[:m]
            if len(pts) >= 2:
                draw_trail(img, cv, pts, dn, ifr, th, tail=tf)
            h = cv.p(pts[-1])
            col = (DOWN_LIGHT if ifr[-1] else ORANGE) if dn[-1] else (BACK_LIGHT if ifr[-1] else GREEN)
            if not (HIDE_INFERRED and tf[-1]):
                cv2.circle(img, tuple(np.round(h).astype(int)), r, DARK, th + 3, cv2.LINE_AA)
                cv2.circle(img, tuple(np.round(h).astype(int)), r, col, th, cv2.LINE_AA)
        if not CLEAN:
            club._text(img, [f"{d.key} clubhead path   {SLOW:g}x   frame {j}",
                             "lighter = inferred (hidden or blurred)"], int(cv.H * 0.88))
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
        n += 1
        if f > hi:
            hold -= 1
        f = lo + n * step  # not accumulated: sbs timeline() counts frames the same way
    ff.stdin.close()
    ff.wait()
    return n


# ------------------------------------------------------ what the path says about plane

def side_dist(d: Data, p: np.ndarray, line: tuple) -> float:
    """Signed distance of p from a line in torso units; positive = on the side away
    from the golfer's feet (above/outside, the steep side)."""
    a, b = line
    feet = d.clip.track.mid("left_ankle", "right_ankle")[d.clip.ev("P1")]
    s = club.signed_side(p, a, b)
    return (-s if club.signed_side(feet, a, b) > 0 else s) / d.torso


def plane_report(d: Data, P: HeadPath, supported_only: bool = False) -> dict:
    """Head distance from the two address lines, backswing vs downswing, over the
    stretch where the head is above the hands at address (where a plane means
    something) and at the same image heights in both halves."""
    t, head, down, inf = trail_arrays(d, P)
    if supported_only:  # only samples a clear detection vouches for
        t, head, down, inf = t[~inf], head[~inf], down[~inf], inf[~inf]
    lines = plane_lines(d)
    hands0 = d.clip.track.hands()[d.clip.ev("P1")]
    out = {}
    up = head[:, 1] < hands0[1]
    for name, ln in lines.items():
        dist = np.array([side_dist(d, p, ln) for p in head])
        row = {"backswing_median": None, "downswing_median": None}
        mb, md = up & ~down, up & down
        if mb.any():
            row["backswing_median"] = round(float(np.median(dist[mb])), 2)
        if md.any():
            row["downswing_median"] = round(float(np.median(dist[md])), 2)
        # same heights: for each downswing height find the backswing point at that height
        ys = np.linspace(max(head[mb, 1].min(), head[md, 1].min()) if mb.any() and md.any() else 0,
                         hands0[1], 8)
        diffs = []
        for y in ys[:-1]:
            ib, id_ = np.nonzero(mb)[0], np.nonzero(md)[0]
            if not len(ib) or not len(id_):
                break
            kb = ib[np.argmin(np.abs(head[ib, 1] - y))]
            kd = id_[np.argmin(np.abs(head[id_, 1] - y))]
            if abs(head[kb, 1] - y) < 0.1 * d.torso and abs(head[kd, 1] - y) < 0.1 * d.torso:
                diffs.append(dist[kd] - dist[kb])
        row["downswing_minus_backswing_same_height"] = round(float(np.median(diffs)), 2) if diffs else None
        row["n_same_height_pairs"] = len(diffs)
        out[name] = row
    return out


# --------------------------------------------------------------------- main run

def run(key: str, video: bool = True, audit_file: str = "audit.json", tag: str = "path_v2",
        gate: bool = False) -> dict:
    d = load(key, audit_file)
    hs = hands_spline(d)
    L0 = shaft_length(d)
    conflicts = drop_audit_conflicts(d, hs, L0)
    L0 = shaft_length(d)
    P = fit(d, hs=hs, L0=L0)
    val = validate(d, hs, L0)
    mono = monotone_report(d, P)
    plane = plane_report(d, P, supported_only=gate)
    t, head, down, inf = trail_arrays(d, P)
    cl = clear_caps(d)
    Lc = [float(np.linalg.norm(c.head - hs(c.t)[0])) for c in cl]
    p12 = [l for c, l in zip(cl, Lc, strict=True) if d.clip.ev("P1") <= c.frames[0] <= d.clip.ev("P2")]
    shaft = {"L0_px": round(L0, 1), "L0_torso": round(L0 / d.torso, 2),
             "P1_P2_median_px": round(float(np.median(p12)), 1) if p12 else None,
             "P1_P2_share_of_L0": round(float(np.median(p12)) / L0, 2) if p12 else None,
             "shortest_clear_px": round(min(Lc), 1),
             "note": "projected length is not a function of shaft angle alone"}
    out_dir = d.clip.out
    render_png(d, P, out_dir / f"{tag}.png")
    nout = render_mp4(d, P, out_dir / f"{tag}.mp4") if video else 0
    doc = {
        "clip": key, "fps": d.clip.track.fps, "torso_px": round(d.torso, 1), "notes": d.notes,
        "method": __doc__.split("Model.")[0].strip().splitlines()[0],
        "shaft": shaft, "audit_conflicts_withheld": conflicts,
        "clear_frames_used": len(cl),
        "blurred_or_hidden_frames": [c.frames[0] for c in d.caps if c.mark != "right"],
        "streak_wedges": {str(c.frames[0]): [round(math.degrees(c.wedge[0]), 1), round(math.degrees(c.wedge[1]), 1)]
                          for c in d.caps if c.wedge and c.mark != "right"},
        "monotone": mono, "validation": val, "plane": plane,
        "downswing_supported_share": round(float((~inf[down]).mean()), 3) if down.any() else 0.0,
        "backswing_supported_share": round(float((~inf[~down]).mean()), 3) if (~down).any() else 0.0,
        "gated": gate,
        "output_frames": nout,
        "samples": {"t_frame": t.round(2).tolist(), "head_xy": head.round(1).tolist(),
                    "downswing": down.tolist(), "inferred": inf.tolist()},
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(doc, indent=1))
    return doc
