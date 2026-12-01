"""Swing breakdown video: reference lines set at address, then the swing plays.

Output per clip, 1080x1920 at 30 fps:
  title card -> swing at real speed with the address lines -> swing at 0.25x,
  freezing at P1 P2 P4 P6 P7 P10 while that position's lines grow on and a
  caption says in plain words what to notice -> end card with a plain-language summary.
Plus breakdown_poster.png: the six freeze frames in a 3x2 grid.

Every line comes from geometry: smoothed pose keypoints, plus a person mask
(MediaPipe pose landmarker segmentation) for the edges keypoints cannot give:
top of head, outside of each foot, and the back of the rear for the butt line.

Units: torso = mid-hip to mid-shoulder at address. Directions follow
metrics.py: face-on +x is toward the target, side view +x is toward the ball.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import captions
from .kp import HEAD, load
from .paths import MP_POSE_MODEL as MP_MODEL
from .videos import BY_KEY, REFERENCE_KEY, read_frames

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30
SLOW = 0.25
FREEZES = ["P1", "P2", "P4", "P6", "P7", "P10"]
NAMES = captions.NAMES
GREEN = (40, 255, 80)  # BGR
WHITE = (255, 255, 255)
REF_ALPHA, TRACE_ALPHA = 0.7, 0.45
DASH, GAP = 26, 16  # output px
DARK = (15, 15, 15)
LINE_W, OUTLINE_W = 6, 3
GROW_S, STAGGER_S, FREEZE_LEAD_S = 0.4, 0.25, 0.25
FONT_PATH = "/System/Library/Fonts/SFNS.ttf"


# ---------------------------------------------------------------- keypoints

def savgol(x: np.ndarray, win: int = 7, order: int = 2) -> np.ndarray:
    """Savitzky-Golay along axis 0; NaN gaps are linearly filled first."""
    x = np.asarray(x, float).copy()
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        if ok.sum() >= 2:
            flat[:, j] = np.interp(t, t[ok], flat[ok, j])
    h = win // 2
    A = np.vander(np.arange(-h, h + 1), order + 1, increasing=True)
    coef = np.linalg.pinv(A)[0]
    pad = np.pad(flat, ((h, h), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, j], coef[::-1], mode="valid")
                    for j in range(flat.shape[1])], 1)
    return out.reshape(x.shape)


class Body:
    """Smoothed keypoints with linear interpolation at fractional frames."""

    def __init__(self, track):
        self.track = track
        self.xy = savgol(track.xy)
        self.head_xy = savgol(track.head())
        self.names = track.names

    def _at(self, arr, f: float):
        i = int(np.floor(f))
        j = min(i + 1, len(arr) - 1)
        w = f - i
        return arr[i] * (1 - w) + arr[j] * w

    def p(self, name: str, f: float) -> np.ndarray:
        return self._at(self.xy[:, self.names.index(name)], f)

    def mid(self, a: str, b: str, f: float) -> np.ndarray:
        return (self.p(a, f) + self.p(b, f)) / 2

    def hip(self, f):
        return self.mid("left_hip", "right_hip", f)

    def sho(self, f):
        return self.mid("left_shoulder", "right_shoulder", f)

    def hands(self, f):
        return self.mid("left_wrist", "right_wrist", f)

    def head(self, f):
        return self._at(self.head_xy, f)


# ---------------------------------------------------------------- segmentation

def person_masks(frames: dict[int, np.ndarray], box) -> dict[int, np.ndarray]:
    """Full-frame boolean person masks from the pose landmarker, run on the crop."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    x0, y0, x1, y1 = box
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_MODEL)),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        output_segmentation_masks=True)
    out = {}
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for f, img in frames.items():
            sub = np.ascontiguousarray(img[y0:y1, x0:x1])
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub))
            full = np.zeros(img.shape[:2], bool)
            if res.segmentation_masks:
                m = res.segmentation_masks[0].numpy_view()[..., 0] > 0.5
                n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
                if n > 1:  # keep the largest blob: the golfer
                    m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                full[y0:y1, x0:x1] = m
            out[f] = full
    return out


def row_extent(mask, y0, y1, side: str):
    """Per-row leftmost/rightmost mask x over rows y0..y1, robust percentile."""
    xs = []
    for y in range(int(y0), int(y1) + 1):
        cols = np.flatnonzero(mask[y])
        if len(cols):
            xs.append(cols[0] if side == "left" else cols[-1])
    if not xs:
        return None
    return float(np.percentile(xs, 5 if side == "left" else 95))


def head_geometry(mask, face_xy, T):
    """Head center x and top-of-head y from the mask.

    Top: first mask row above the face, in a narrow column over the face.
    Center: middle of the head blob at forehead height. Eye height is too low:
    a golfer bent over at address has his shoulders level with his eyes."""
    fx, fy = face_xy
    band = mask[:, int(fx - 0.08 * T): int(fx + 0.08 * T) + 1].any(1)
    if not band[int(fy)]:
        return None
    top = int(fy)
    while top > 0 and band[top - 1]:
        top -= 1
    centers = []
    for y in np.linspace(top + 0.25 * (fy - top), top + 0.6 * (fy - top), 6).astype(int):
        lo = max(0, int(fx - 0.6 * T))
        cols = np.flatnonzero(mask[y, lo: int(fx + 0.6 * T)]) + lo
        if not len(cols):
            continue
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        run = min(runs, key=lambda r: 0 if r[0] <= fx <= r[-1]
                  else min(abs(r[0] - fx), abs(r[-1] - fx)))
        centers.append(((run[0] + run[-1]) / 2, run[-1] - run[0] + 1))
    if not centers:
        return None
    c = np.median(np.array(centers), 0)
    return float(c[0]), float(top), float(c[1])


# ---------------------------------------------------------------- drawing

@dataclass
class Prim:
    kind: str  # line | poly | dcircle | cross | dot
    pts: list
    r: float = 0
    width: int = LINE_W
    delay: float = 0.0  # seconds into the freeze before it starts growing
    sweep: float = 1.0  # drawn fraction of a dashed circle
    ref: bool = False  # address reference (white dashed) vs current position (green)


def grow(prim: Prim, prog: float) -> Prim | None:
    if prog <= 0:
        return None
    prog = min(1.0, prog)
    e = 1 - (1 - prog) ** 3  # ease-out
    if prim.kind == "line":
        a, b = np.array(prim.pts[0]), np.array(prim.pts[1])
        return Prim("line", [a, a + (b - a) * e], width=prim.width, ref=prim.ref)
    if prim.kind == "poly":
        pts = np.array(prim.pts)
        n = max(2, int(round(len(pts) * e)))
        return Prim("poly", list(pts[:n]), width=prim.width, ref=prim.ref)
    if prim.kind == "dcircle":
        return Prim("dcircle", prim.pts, r=prim.r, width=prim.width, sweep=e, ref=prim.ref)
    if prim.kind == "cross":
        return Prim("cross", prim.pts, r=prim.r * e, width=prim.width, ref=prim.ref)
    return prim


def _pt(p):
    return (int(round(p[0] * 16)), int(round(p[1] * 16)))


def _segments(pr: Prim):
    """Line pieces to stroke; reference lines are cut into dashes."""
    if pr.kind == "line":
        a, b = np.array(pr.pts[0], float), np.array(pr.pts[1], float)
        if not pr.ref:
            return [(a, b)]
        L = np.linalg.norm(b - a)
        if L < 1:
            return []
        u = (b - a) / L
        return [(a + u * s0, a + u * min(L, s0 + DASH)) for s0 in np.arange(0, L, DASH + GAP)]
    if pr.kind == "cross":
        c = np.array(pr.pts[0])
        return [(c - d, c + d) for d in (np.array((pr.r, 0)), np.array((0, pr.r)))]
    return []


def _stroke(img, prims, outline: bool):
    for pr in prims:
        col = DARK if outline else (WHITE if pr.ref else GREEN)
        w = pr.width + (2 * OUTLINE_W if outline else 0)
        if pr.kind in ("line", "cross"):
            for a, b in _segments(pr):
                cv2.line(img, _pt(a), _pt(b), col, w, cv2.LINE_AA, 4)
        elif pr.kind == "poly":
            pts = np.array([_pt(p) for p in pr.pts], np.int32)
            cv2.polylines(img, [pts], False, col, w, cv2.LINE_AA, 4)
        elif pr.kind == "dcircle":
            c, r = _pt(pr.pts[0]), int(pr.r * 16)
            for a0 in range(0, int(360 * pr.sweep), 24):
                a1 = min(a0 + 14, 360 * pr.sweep)
                cv2.ellipse(img, c, (r, r), -90, a0, a1, col, w, cv2.LINE_AA, 4)


def draw_prims(img: np.ndarray, prims: list[Prim], alpha: float = 1.0) -> None:
    """Address references go down first as white dashes at REF_ALPHA, then the
    current-position lines in solid green. Each layer: dark outline, then colour."""
    refs = [p for p in prims if p.ref]
    nows = [p for p in prims if not p.ref]
    for group, a in ((refs, REF_ALPHA * alpha), (nows, alpha)):
        if not group:
            continue
        layer = img.copy()
        _stroke(layer, group, True)
        _stroke(layer, group, False)
        if a >= 1:
            img[:] = layer
        else:
            cv2.addWeighted(layer, a, img, 1 - a, 0, dst=img)


def font(size: int, weight: str = "Bold"):
    try:
        f = ImageFont.truetype(FONT_PATH, size)
        f.set_variation_by_name(weight)
        return f
    except (OSError, ValueError):  # no system font here, or one without named weights
        pass
    bold = weight == "Bold"
    for path, index in (("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
                        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 0)):
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size)


def wrap(draw, text, fnt, width):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def caption_overlay(title: str, tag: str, body: list[str], y_anchor: int) -> np.ndarray:
    """RGBA overlay: position name (small P-number after it) and one or two plain
    lines on a dark translucent box whose bottom edge is y_anchor."""
    ov = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    ft, fp, fb = font(50, "Bold"), font(32, "Semibold"), font(36, "Semibold")
    margin, pad = 40, 28
    maxw = OUT_W - 2 * margin - 2 * pad
    lines = [ln for b in body for ln in wrap(d, b, fb, maxw)]
    h_title, h_line = ft.size + 14, fb.size + 12
    h = 2 * pad + h_title + len(lines) * h_line - 12
    y0 = y_anchor - h
    d.rounded_rectangle([margin, y0, OUT_W - margin, y_anchor], 24, fill=(0, 0, 0, 165))
    x, y = margin + pad, y0 + pad
    d.text((x, y), title, font=ft, fill=(255, 255, 255, 255))
    d.text((x + d.textlength(title, font=ft) + 14, y + 14), f"· {tag}", font=fp, fill=(190, 190, 190, 255))
    y += h_title
    for ln in lines:
        d.text((x, y), ln, font=fb, fill=(255, 255, 255, 255))
        y += h_line
    return np.array(ov)


def tag_overlay(text: str) -> np.ndarray:
    ov = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(40, "Bold")
    w = d.textlength(text, font=f)
    d.rounded_rectangle([40, 48, 40 + w + 48, 48 + 72], 20, fill=(0, 0, 0, 150))
    d.text((64, 60), text, font=f, fill=(255, 255, 255, 255))
    return np.array(ov)


def blend(img_bgr: np.ndarray, ov_rgba: np.ndarray, alpha: float = 1.0) -> None:
    a = ov_rgba[..., 3:4].astype(np.float32) / 255 * alpha
    ys, xs = np.nonzero(ov_rgba[..., 3])
    if not len(ys):
        return
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = ov_rgba[y0:y1, x0:x1, 2::-1].astype(np.float32)  # RGBA -> BGR
    aa = a[y0:y1, x0:x1]
    reg = img_bgr[y0:y1, x0:x1].astype(np.float32)
    img_bgr[y0:y1, x0:x1] = (reg * (1 - aa) + rgb * aa).astype(np.uint8)


# ---------------------------------------------------------------- the clip

@dataclass
class Clip:
    key: str
    view: str
    body: Body
    ev: dict
    fps: float
    T: float
    box: tuple  # source crop x0, y0, x1, y1
    scale: float
    grip_xy: np.ndarray | None = None  # RTMW knuckles + hand roots, smoothed
    anchors: dict = field(default_factory=dict)
    numbers: dict = field(default_factory=dict)

    def grip(self, f) -> np.ndarray:
        """Center of the hands on the grip. The wrists sit above the hands, so
        RTMW hand points are used when present."""
        if self.grip_xy is None:
            return self.body.hands(f)
        return self.body._at(self.grip_xy, f)

    def o(self, p) -> np.ndarray:
        """Source pixel -> output pixel."""
        return np.array([(p[0] - self.box[0]) * self.scale, (p[1] - self.box[1]) * self.scale])


def crop_box(track, p1, W, H):
    """Fixed crop sized on the golfer at address: body fills ~64% of the height,
    with headroom for the hands at the top and finish, and room below the feet
    for the captions."""
    x0, y0, x1, y1 = track.meta["bboxes"][p1]
    bh = y1 - y0
    top, bot_m = y0 - 0.32 * bh, 0.17
    hc = min(H, (y1 - top) / (1 - bot_m))
    wc = min(W, hc * OUT_W / OUT_H)
    cx = (x0 + x1) / 2
    cx0 = float(np.clip(cx - wc / 2, 0, W - wc))
    cy0 = float(np.clip(top, 0, H - hc))
    return int(round(cx0)), int(round(cy0)), int(round(cx0 + wc)), int(round(cy0 + hc))


def placed(ev: dict) -> list[str]:
    """FREEZES the detector placed, without a second position on a frame an earlier one already holds."""
    out, seen = [], set()
    for k in FREEZES:
        if k in ev and ev[k] not in seen:
            out.append(k)
            seen.add(ev[k])
    return out


def setup(key: str):
    v = BY_KEY[key]
    track = load(v.out / "keypoints.json")
    ev = {k: e["frame"] for k, e in json.loads((v.out / "events.json").read_text())["events"].items() if e}
    fps = track.fps
    n = len(track.xy)
    f0 = max(0, ev["P1"] - int(round(fps)))
    f1 = min(n - 1, max(ev.values()) + int(round(0.5 * fps)))
    W, H = track.meta["width"], track.meta["height"]
    box = crop_box(track, ev["P1"], W, H)
    body = Body(track)
    p1 = ev["P1"]
    T = float(np.linalg.norm(body.sho(p1) - body.hip(p1)))
    clip = Clip(key, v.view, body, ev, fps, T, box, OUT_H / (box[3] - box[1]))
    rtmw_path = v.out / "keypoints_rtmw.json"
    if rtmw_path.exists():
        r = load(rtmw_path)
        pts = np.stack([r.p(n) for n in ("left_hand_root", "left_middle_mcp",
                                         "right_hand_root", "right_middle_mcp")], 1)
        clip.grip_xy = savgol(np.nanmean(pts, 1))
    return v, clip, f0, f1


def measured_clip(key: str):
    """setup + person masks + address anchors + per-position numbers for one clip."""
    v, clip, f0, f1 = setup(key)
    p1 = clip.ev["P1"]
    seg = sorted({*range(max(0, p1 - 4), p1 + 1), *(clip.ev[k] for k in placed(clip.ev))})
    masks = person_masks(read_frames(v.path, set(seg)), clip.box)
    compute_anchors(clip, masks)
    measure(clip, masks)
    return v, clip


def stored_clip(key: str):
    """measured_clip for the reference swing without its footage: the anchors and numbers
    tools/build_reference.py stored from the person masks."""
    v, clip, _, _ = setup(key)
    clip.anchors = json.loads((v.out / "anchors.json").read_text())
    clip.numbers = json.loads((v.out / "numbers.json").read_text())
    return v, clip


def reference_numbers(view: str) -> dict:
    """The reference swing's per-position numbers (measure()), stored by tools/build_reference.py
    so the breakdown needs no reference footage."""
    path = BY_KEY[REFERENCE_KEY[view]].out / "numbers.json"
    return json.loads(path.read_text())


def compute_anchors(clip: Clip, masks: dict[int, np.ndarray]):
    """Address lines from the P1 masks (median over the still frames before P1)."""
    b, T, p1 = clip.body, clip.T, clip.ev["P1"]
    addr_frames = [f for f in masks if p1 - 4 <= f <= p1]
    hip, sho = b.hip(p1), b.sho(p1)
    heads = [head_geometry(masks[f], b.head(p1), T) for f in addr_frames]
    heads = [h for h in heads if h]
    cx, top = np.median([h[0] for h in heads]), np.median([h[1] for h in heads])
    width = np.median([h[2] for h in heads])
    # Circle center: mean of the confident head keypoints (eyes, nose, ears) over
    # the address frames. In a side view the ears pull it back to mid-head.
    tr = clip.body.track
    hk = []
    for f in addr_frames:
        pts = [tr.p(n)[f] for n in HEAD if tr.c(n)[f] >= 0.3]
        if pts:
            hk.append(np.mean(pts, 0))
    head_c = np.mean(hk, 0) if hk else b.head(p1)
    eye_y = b.head(p1)[1]
    ankle_y = min(b.p("left_ankle", p1)[1], b.p("right_ankle", p1)[1])
    feet_bottom = np.median([np.percentile(np.flatnonzero(masks[f].any(1)), 99.5) for f in addr_frames])
    A = {"head_cx": float(cx), "head_top": float(top), "eye_y": float(eye_y),
         "head_w": float(width), "head_kx": float(head_c[0]), "head_ky": float(head_c[1]),
         "hip_y": float(hip[1]), "sho_y": float(sho[1]), "ground": float(feet_bottom),
         "pelvis_x": float(hip[0])}
    if clip.view == "fo":
        A["foot_left"] = float(np.median([row_extent(masks[f], ankle_y - 0.05 * T, feet_bottom, "left") for f in addr_frames]))
        A["foot_right"] = float(np.median([row_extent(masks[f], ankle_y - 0.05 * T, feet_bottom, "right") for f in addr_frames]))
    else:
        A["butt_x"] = float(np.median([rear_x(masks[f], b.hip(f)[1], T) for f in addr_frames]))
    clip.anchors = A


def rear_x(mask, hip_y, T):
    """Back of the rear in a side view (golfer faces +x): leftmost mask pixel in
    the rows just below the hip joint. Rows start below hip height so a club
    shaft held at hip height (P2) behind the body does not count."""
    return row_extent(mask, hip_y + 0.03 * T, hip_y + 0.30 * T, "left")


def angle_from_vertical(v):
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))


def joint_flex(a, b, c):
    u, w = a - b, c - b
    cos = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return 180 - float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def measure(clip: Clip, masks):
    b, T, p1, A = clip.body, clip.T, clip.ev["P1"], clip.anchors
    out = {}
    for k in placed(clip.ev):
        f = clip.ev[k]
        d = (b.head(f) - b.head(p1)) / T
        m = {"head_dx": float(d[0]), "head_dy": float(-d[1])}
        if clip.view == "fo":
            m["pelvis_dx"] = float((b.hip(f)[0] - b.hip(p1)[0]) / T)
            m["hip_tilt"] = float(np.degrees(np.arctan2(
                b.p("right_hip", f)[1] - b.p("left_hip", f)[1],
                abs(b.p("left_hip", f)[0] - b.p("right_hip", f)[0]))))
            arm = b.p("left_wrist", f) - b.p("left_shoulder", f)
            m["lead_arm_above_horiz"] = float(np.degrees(np.arctan2(abs(arm[0]), arm[1]))) - 90
            m["hands_vs_pelvis"] = float((clip.grip(f)[0] - b.hip(f)[0]) / T)
            m["lead_elbow"] = 180 - joint_flex(b.p("left_shoulder", f), b.p("left_elbow", f), b.p("left_wrist", f))
            if k == "P1":
                m["stance"] = (A["foot_right"] - A["foot_left"]) / T
        else:
            m["spine"] = angle_from_vertical(b.sho(f) - b.hip(f))
            m["trail_knee"] = joint_flex(b.p("right_hip", f), b.p("right_knee", f), b.p("right_ankle", f))
            m["lead_knee"] = joint_flex(b.p("left_hip", f), b.p("left_knee", f), b.p("left_ankle", f))
            rx = rear_x(masks[f], b.hip(f)[1], T) if f in masks else None
            m["rear_vs_line"] = None if rx is None else float((rx - A["butt_x"]) / T)
        out[k] = m
    clip.numbers = out


def caption_text(clip: Clip, k: str, ref: dict | None = None) -> tuple[str, str, list[str]]:
    return captions.build(clip.view, k, clip.numbers, ref)


def anchor_prims(clip: Clip) -> list[Prim]:
    """Lines fixed at address; they stay on for the rest of the video."""
    A, T, o = clip.anchors, clip.T, clip.o
    cx, top = A["head_cx"], A["head_top"]
    pr = [
        Prim("line", [o((cx - 0.45 * T, top)), o((cx + 0.45 * T, top))]),
        Prim("line", [o((cx, top - 0.25 * T)), o((cx, A["eye_y"] + 0.3 * T))]),
    ]
    if clip.view == "fo":
        for x in (A["foot_left"], A["foot_right"]):
            pr.append(Prim("line", [o((x, A["ground"])), o((x, A["hip_y"]))]))
        pr.append(Prim("line", [o((A["pelvis_x"], A["hip_y"] - 0.35 * T)), o((A["pelvis_x"], A["ground"]))]))
    else:
        pr.append(Prim("line", [o((A["butt_x"], A["ground"])), o((A["butt_x"], A["hip_y"] - 0.6 * T))]))
        pr += spine_prims(clip, clip.ev["P1"], circles=True)
    for p in pr:
        p.ref = True
    return pr


def spine_prims(clip: Clip, f, circles=False) -> list[Prim]:
    b, T, o = clip.body, clip.T, clip.o
    hip, sho = b.hip(f), b.sho(f)
    u = (sho - hip) / np.linalg.norm(sho - hip)
    pr = [Prim("line", [o(hip - 0.12 * T * u), o(sho + 0.45 * T * u)])]
    if circles:
        A = clip.anchors
        pr.append(Prim("dcircle", [o((A["head_kx"], A["head_ky"]))],
                       r=0.6 * A["head_w"] * clip.scale, width=4))
        pr.append(Prim("dcircle", [o(hip)], r=0.16 * T * clip.scale, width=4))
    return pr


def extend(a, b, by):
    u = (b - a) / np.linalg.norm(b - a)
    return a - u * by, b + u * by


def freeze_prims(clip: Clip, k: str) -> list[Prim]:
    """Lines for one position, drawn on during its freeze."""
    b, T, o, f = clip.body, clip.T, clip.o, clip.ev[k]
    pr: list[Prim] = []
    if k == "P1":
        pr += anchor_prims(clip)
    if clip.view == "fo":
        for s in ("left", "right"):
            pr.append(Prim("line", [o(b.p(f"{s}_hip", f)), o(b.p(f"{s}_ankle", f))]))
        pr.append(Prim("line", list(map(o, extend(b.p("right_hip", f), b.p("left_hip", f), 0.2 * T)))))
        # No shoulder line face-on: bent over at address and impact the head
        # hangs in front of the shoulders, so a line through the shoulder
        # joints reads as sitting on the chin; from P2 the trail shoulder hides.
        if k == "P4":
            pr.append(Prim("line", [o(b.p("left_shoulder", f)), o(b.p("left_wrist", f))]))
        if k == "P7":
            h, hp = clip.grip(f), b.hip(f)
            pr.append(Prim("line", [o(hp), o((hp[0], h[1] + 0.2 * T))]))
            pr.append(Prim("line", [o((hp[0], h[1])), o(h)], width=4))
            pr.append(Prim("cross", [o(h)], r=0.1 * T * clip.scale))
    else:
        if k != "P1":
            pr += spine_prims(clip, f)
        if k != "P10":
            pr.append(Prim("poly", [o(b.p("right_hip", f)), o(b.p("right_knee", f)), o(b.p("right_ankle", f))]))
    for i, p in enumerate(pr):
        p.delay = FREEZE_LEAD_S + i * STAGGER_S
    return pr


def trace_prim(clip: Clip, f_now: float) -> Prim | None:
    """Backswing hand path, P1 to P4."""
    b, p1 = clip.body, clip.ev["P1"]
    f_now = min(f_now, clip.ev["P4"])
    if f_now <= p1 + 1:
        return None
    fs = np.arange(p1, f_now, 0.5)
    return Prim("poly", [clip.o(b.hands(x)) for x in fs] + [clip.o(b.hands(f_now))], width=3)


# ---------------------------------------------------------------- frames

class Source:
    def __init__(self, frames: dict[int, np.ndarray], box):
        x0, y0, x1, y1 = box
        self.crops = {i: f[y0:y1, x0:x1] for i, f in frames.items()}
        self.cache: dict[int, np.ndarray] = {}

    def scaled(self, i: int) -> np.ndarray:
        if i not in self.cache:
            if len(self.cache) > 4:
                self.cache.pop(next(iter(self.cache)))
            bgr = cv2.cvtColor(self.crops[i], cv2.COLOR_RGB2BGR)
            self.cache[i] = cv2.resize(bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        return self.cache[i]

    def at(self, f: float) -> np.ndarray:
        i = int(np.floor(f))
        w = f - i
        a = self.scaled(i)
        if w < 1e-3 or i + 1 not in self.crops:
            return a.copy()
        return cv2.addWeighted(a, 1 - w, self.scaled(i + 1), w, 0)


def card_background(src: Source, f: int) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(src.scaled(f), cv2.COLOR_BGR2RGB)).filter(ImageFilter.GaussianBlur(18))
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR).astype(np.float32) * 0.35
    return arr.astype(np.uint8)


def title_card(bg: np.ndarray, view: str) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    f1, f2 = font(84, "Bold"), font(44, "Medium")
    t1 = "Swing breakdown:"
    t2 = "face-on" if view == "fo" else "side view"
    sub = "Lines are set at address, then the swing plays"
    y = OUT_H // 2 - 140
    for t, f, col in ((t1, f1, (255, 255, 255)), (t2, f1, (60, 255, 100))):
        d.text(((OUT_W - d.textlength(t, font=f)) / 2, y), t, font=f, fill=col)
        y += 110
    for ln in wrap(d, sub, f2, OUT_W - 160):
        d.text(((OUT_W - d.textlength(ln, font=f2)) / 2, y + 30), ln, font=f2, fill=(220, 220, 220))
        y += 58
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def end_card(bg: np.ndarray, clip: Clip, ref: dict | None = None) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    fh, fl, fn = font(64, "Bold"), font(46, "Semibold"), font(32, "Regular")
    lines, note = captions.summary(clip.view, clip.numbers, ref)
    d.text((64, 260), "Your swing against Rory's" if ref else "Your swing", font=fh, fill=(255, 255, 255))
    y = 400
    for ln in lines:
        d.ellipse([64, y + 18, 84, y + 38], fill=(60, 255, 100))
        for w in wrap(d, ln, fl, OUT_W - 64 - 56 - 64):
            d.text((112, y), w, font=fl, fill=(255, 255, 255))
            y += 62
        y += 40
    y += 20
    for w in wrap(d, note, fn, OUT_W - 128):
        d.text((64, y), w, font=fn, fill=(200, 200, 200))
        y += 42
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def freeze_seconds(n_prims: int) -> float:
    return float(np.clip(FREEZE_LEAD_S + (n_prims - 1) * STAGGER_S + GROW_S + 1.6, 2.5, 3.5))


def render(key: str):
    v, clip, f0, f1 = setup(key)
    p1 = clip.ev["P1"]
    need = set(range(f0, f1 + 2))
    frames = read_frames(v.path, need)
    f1 = min(f1, max(frames) - 1)
    seg_frames = sorted({*range(max(0, p1 - 4), p1 + 1), *(clip.ev[k] for k in placed(clip.ev))})
    masks = person_masks({f: frames[f] for f in seg_frames}, clip.box)
    compute_anchors(clip, masks)
    measure(clip, masks)
    ref = None if key in REFERENCE_KEY.values() else reference_numbers(clip.view)
    src = Source(frames, clip.box)
    del frames

    out_path = v.out / "breakdown.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{OUT_W}x{OUT_H}", "-r", str(OUT_FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
    n_out = [0]

    def write(img):
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
        n_out[0] += 1
    freeze_out = {}

    caption_y = OUT_H - 40
    tag_real, tag_slow = tag_overlay("Real speed"), tag_overlay("0.25x")
    anchors = anchor_prims(clip)

    # a. title
    tc = title_card(card_background(src, p1), clip.view)
    for _ in range(int(1.5 * OUT_FPS)):
        write(tc)

    # b. real speed, address lines on
    n_real = int((f1 - f0) / clip.fps * OUT_FPS)
    for k in range(n_real):
        fr = f0 + int(k * clip.fps / OUT_FPS)
        img = src.scaled(fr).copy()
        draw_prims(img, anchors)
        tr = trace_prim(clip, fr) if clip.view == "dtl" else None
        if tr:
            draw_prims(img, [tr], TRACE_ALPHA)
        blend(img, tag_real)
        write(img)

    # c. 0.25x with freezes
    poster_tiles = {}
    freeze_at = {clip.ev[k]: k for k in placed(clip.ev)}
    start = max(0.0, p1 - 0.25 * clip.fps)
    step = clip.fps * SLOW / OUT_FPS
    f = start
    anchored_on = False
    done = set()
    while f <= f1:
        fi = int(round(f)) if abs(f - round(f)) < step / 2 else None
        if fi in freeze_at and fi not in done:
            k = freeze_at[fi]
            done.add(fi)
            prims = freeze_prims(clip, k)
            cap = caption_overlay(*caption_text(clip, k, ref), caption_y)
            n = int(freeze_seconds(len(prims)) * OUT_FPS)
            base = src.scaled(fi)
            for j in range(n):
                t = j / OUT_FPS
                img = base.copy()
                live = [] if not anchored_on else list(anchors)
                live += [g for g in (grow(p, (t - p.delay) / GROW_S) for p in prims) if g]
                draw_prims(img, live)
                blend(img, tag_slow)
                blend(img, cap, min(1.0, max(0.0, (t - 0.3) / 0.3)))
                write(img)
            poster_tiles[k] = img
            freeze_out[k] = n_out[0] - 1
            anchored_on = True
            f = fi + step
            continue
        img = src.at(f)
        live = list(anchors) if anchored_on else []
        draw_prims(img, live)
        blend(img, tag_slow)
        write(img)
        f += step

    # d. end card
    last = next(clip.ev[k] for k in ("P10", "P8", "P7", "P4") if k in clip.ev)
    ec = end_card(card_background(src, last), clip, ref)
    for _ in range(int(4.0 * OUT_FPS)):
        write(ec)
    ff.stdin.close()
    ff.wait()

    tiles = [cv2.resize(poster_tiles[k], (OUT_W // 2, OUT_H // 2), interpolation=cv2.INTER_AREA)
             for k in placed(clip.ev) if k in poster_tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(v.out / "breakdown_poster.png"), grid)
    (v.out / "breakdown.json").write_text(json.dumps(
        {"events": {k: clip.ev[k] for k in placed(clip.ev)}, "torso_px": round(clip.T, 1),
         "freeze_last_output_frame": freeze_out,
         "crop": clip.box, "anchors": {k: round(x, 1) for k, x in clip.anchors.items()},
         "numbers": {k: {n: (None if x is None else round(x, 3)) for n, x in m.items()}
                     for k, m in clip.numbers.items()}}, indent=2))
    print(key, "->", out_path)
