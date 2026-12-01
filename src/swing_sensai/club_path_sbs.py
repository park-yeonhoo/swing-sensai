"""The golfer's vs Rory's clubhead paths side by side, for the report's "Club path / vs Rory" view.

Same drawing as club_path.py (its Canvas, address lines and trail, read back from
path_v2.json), minus the text, on a body-height-normalised panel as in
compare_pro.py. The golfer's clip is the clock, at club_path's 0.25x: Rory's source
frame comes from the golfer's by a piecewise-linear map through P1..P7, so P1, P4 and P7
(and the positions between) happen together.

Without Rory's clip on disk his panel is drawn from his measured body points (compare_pro.figure)
under the same lines and path, and only the stills are made.

Outputs in the report's assets/_club/:
  sbs_club_dtl.mp4         golfer left, Rory right (needs his clip)
  cmp_club_P6.jpg          the same two at P6, paths drawn up to that moment
  you_club_P6.jpg          the golfer's panel alone, for the card thumbnail
  poster_sbs.jpg           first frame
  frames.json              output frame of each position (mid-hold), for the page's chips,
                           for this video and for the golfer's own path video

"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import club
from . import club_path as CP
from . import compare_pro as C
from .videos import read_frames

WHO = {"rory_dtl": "Rory"}
ALIGN = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
CHIPS = ["P1", "P2", "P4", "P6", "P7"]
# Window around each golfer in body heights (head top to ground at address).
LEFT, RIGHT, TOP, BOTTOM = 0.83, 0.30, 0.49, 0.15
PANEL_W = 540
PANEL_H = int(round(PANEL_W / (LEFT + RIGHT) * (1 + TOP + BOTTOM) / 2)) * 2
LINE_PX = 4  # trail width in the panel
HOLD_S = 1.2


class Side:
    """One golfer: clip, path samples, canvas, and the window mapping."""

    def __init__(self, key: str, tag: str = "path_v2", label: str | None = None, hide_inferred: bool = False):
        self.key = key
        self.label, self.hide = label or WHO.get(key, "You"), hide_inferred
        self.clip = club.load_clip(key)
        self.drawn = not self.clip.path.exists()
        self.doc = json.loads((self.clip.out / f"{tag}.json").read_text())
        s = self.doc["samples"]
        self.t = np.array(s["t_frame"])
        self.head = np.array(s["head_xy"])
        self.down = np.array(s["downswing"], bool)
        self.inf = np.array(s["inferred"], bool)
        self.tail = CP.tail_flags(self.t, self.down, self.inf)
        self.fps = self.clip.track.fps
        self.ev = {k: int(self.clip.ev(k)) for k in ALIGN}
        self.lo = max(0, self.ev["P1"] - 3)
        self.hi = min(self.clip.n_frames - 1, self.ev["P7"] + 3)
        self.step = self.fps * CP.SLOW / CP.OUT_FPS
        self.lines = CP.plane_lines(SimpleNamespace(clip=self.clip))
        self.torso = self.doc["torso_px"]
        self.frames: dict[int, np.ndarray] = {}
        self.cv = None
        self._base: dict[int, np.ndarray] = {}

    def fit_window(self):
        """The panel window around the golfer, from render.py's address anchors (reads the clip's frames)."""
        _, self.prepared = C.prepare(self.key)
        a = self.prepared.anchors
        self.cx, self.top, self.ground = a["head_cx"], a["head_top"], a["ground"]
        self.B = self.ground - self.top
        self.s = (PANEL_W / (LEFT + RIGHT)) / self.B

    def load(self, lo: int, hi: int):
        if self.drawn:
            self.span = (max(0, lo), hi)
            W, H = self.clip.track.meta["width"], self.clip.track.meta["height"]
        else:
            self.frames = read_frames(self.clip.path, set(range(max(0, lo), hi + 1)))
            self.span = (min(self.frames), max(self.frames))
            H, W = next(iter(self.frames.values())).shape[:2]
        self.cv = CP.Canvas(W, H, self.head)
        self.th = max(3, int(round(LINE_PX / self.s)))

    def canvas(self, f: float) -> np.ndarray:
        """club_path.render_mp4's frame at float source frame f, without its text."""
        j = int(math.floor(f))
        j = min(max(j, self.span[0]), self.span[1])
        if j not in self._base:
            self._base.clear()
            if self.drawn:
                base = C.figure(self.prepared, self.key, j, (self.cv.W, self.cv.H), self.cv.p, 1.0)
            else:
                base = self.cv.img(self.frames[j])
            CP.draw_lines(base, self.cv, self.lines, self.th)
            self._base[j] = base
        img = self._base[j].copy()
        t_now = f - 0.5
        m = int(np.searchsorted(self.t, t_now, side="right"))
        if m >= 1:
            pts = self.head[:m]
            if m < len(self.t):
                w = (t_now - self.t[m - 1]) / (self.t[m] - self.t[m - 1])
                pts = np.vstack([pts, self.head[m - 1] + w * (self.head[m] - self.head[m - 1])])
                dn = np.append(self.down[:m], self.down[m])
                ifr = np.append(self.inf[:m], self.inf[m])
                tf = np.append(self.tail[:m], self.tail[m])
            else:
                dn, ifr, tf = self.down[:m], self.inf[:m], self.tail[:m]
            if len(pts) >= 2:
                CP.draw_trail(img, self.cv, pts, dn, ifr, self.th, self.hide, tf)
            h = self.cv.p(pts[-1])
            col = (CP.DOWN_LIGHT if ifr[-1] else CP.ORANGE) if dn[-1] else (CP.BACK_LIGHT if ifr[-1] else CP.GREEN)
            r = max(8, int(0.06 * self.torso))
            if not (self.hide and tf[-1]):
                cv2.circle(img, tuple(np.round(h).astype(int)), r, CP.DARK, self.th + 3, cv2.LINE_AA)
                cv2.circle(img, tuple(np.round(h).astype(int)), r, col, self.th, cv2.LINE_AA)
        return img

    def panel(self, f: float) -> np.ndarray:
        img = self.canvas(f)
        s = self.s
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        x0 = int(round((self.cx + self.cv.ox - LEFT * self.B) * s))
        y0 = int(round((self.top + self.cv.oy - TOP * self.B) * s))
        out = np.full((PANEL_H, PANEL_W, 3), C.PAPER if self.drawn else 32, np.uint8)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + PANEL_W, small.shape[1]), min(y0 + PANEL_H, small.shape[0])
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = small[sy0:sy1, sx0:sx1]
        tag(out, self.label)
        if self.drawn:
            C.label(out, "drawn from his measured body points", PANEL_H - 56, 20, "center")
        return out


def tag(img: np.ndarray, text: str, size: int = 38):
    """Name pill in the top-right corner (the path runs through the top-left)."""
    ov = Image.new("RGBA", (img.shape[1], img.shape[0]), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = C.R.font(size, "Bold")
    w = d.textlength(text, font=f)
    x = img.shape[1] - w - 36 - 16
    d.rounded_rectangle([x, 16, x + w + 36, 16 + size + 24], 16, fill=(0, 0, 0, 160))
    d.text((x + 18, 16 + 10), text, font=f, fill=(255, 255, 255, 255))
    C.R.blend(img, np.array(ov))


def a_frame(a: Side, n: int) -> float:
    return a.lo + n * a.step


def rory_frame(a: Side, b: Side, fa: float) -> float:
    xa = [a.ev[k] for k in ALIGN]
    xb = [b.ev[k] for k in ALIGN]
    if fa < xa[0]:
        return xb[0] + (fa - xa[0]) * b.fps / a.fps
    if fa > xa[-1]:
        return xb[-1] + (fa - xa[-1]) * b.fps / a.fps
    return float(np.interp(fa, xa, xb))


def timeline(a: Side) -> int:
    n_main = int(math.floor((a.hi - a.lo) / a.step + 1e-9)) + 1
    return n_main + int(HOLD_S * CP.OUT_FPS)


def chip_frames(a: Side, b: Side) -> dict:
    """Output frame in the middle of each position's hold (a source frame is held
    1/step output frames), checked to show each golfer's own P-frame there."""
    hold = int(round(1 / a.step))
    out = {}
    for k in CHIPS:
        n0 = int(math.ceil((a.ev[k] - a.lo) / a.step - 1e-9))
        # Prefer the middle of the hold; when the other golfer's tempo is much slower the
        # middle can already be past their own P-frame, so fall back to the nearest frame that
        # shows both.
        cands = [n0 + hold // 2] + list(range(n0, n0 + hold))
        for n in cands:
            fa = a_frame(a, n)
            fb = rory_frame(a, b, fa)
            if int(math.floor(fa)) == a.ev[k] and int(math.floor(fb)) == b.ev[k]:
                break
        else:
            continue  # no output frame shows both golfers on their own P-frame: leave this chip out
        out[k] = n
    return out


def hstack(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.hstack([p, q])
    out[:, PANEL_W - 2:PANEL_W + 2] = (243, 245, 238)
    return out


def main(keys: tuple[str, str], out_dir: Path, tag: str = "path_v2", label: str | None = None,
         hide_inferred: bool = False) -> dict:
    """Writes frames.json (the chips for the golfer's own path video), the stills, and, when the
    reference clip is on disk, the side-by-side video."""
    OUT = out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = Side(keys[0], tag, label, hide_inferred), Side(keys[1])
    n_out = timeline(a)
    chips = chip_frames(a, b)
    info = {"you_path_v2": {"fps": CP.OUT_FPS, "frames": a.doc["output_frames"], "at": chips,
                            "hold_frames": int(round(1 / a.step))},
            "events": {a.key: a.ev, b.key: b.ev}, "lo": {a.key: a.lo, b.key: b.lo},
            "aligned": n_out == a.doc["output_frames"]}  # the page scrubs both videos with one set of chips
    if b.drawn:
        a.fit_window()
        b.fit_window()
        a.load(a.ev["P6"], a.ev["P6"] + 1)
        b.load(b.ev["P6"], b.ev["P6"] + 1)
        stills(a, b, OUT)
        info["drawn"] = C.youtube_at(b.key, b.ev["P6"], b.fps)
    else:
        info["sbs"] = {"fps": CP.OUT_FPS, "frames": n_out, "at": chips, "size": [2 * PANEL_W, PANEL_H]}
        render_sbs(a, b, n_out, OUT)
    (OUT / "frames.json").write_text(json.dumps(info, indent=1))
    return info


def render_sbs(a: Side, b: Side, n_out: int, OUT: Path):
    a.fit_window()
    b.fit_window()
    fb_all = [rory_frame(a, b, min(a_frame(a, n), a.hi + 0.5)) for n in range(n_out)]
    a.load(a.lo, a.hi + 1)
    b.load(int(math.floor(min(fb_all))) - 1, int(math.ceil(max(fb_all))) + 1)

    dst = OUT / "sbs_club_dtl.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * PANEL_W}x{PANEL_H}",
         "-r", str(CP.OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    for n in range(n_out):
        fa = a_frame(a, n)
        fb = rory_frame(a, b, min(fa, a.hi + 0.5))
        frame = hstack(a.panel(fa), b.panel(fb))
        if n == 0:
            cv2.imwrite(str(OUT / "poster_sbs.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
    ff.stdin.close()
    ff.wait()
    stills(a, b, OUT)


def stills(a: Side, b: Side, OUT: Path):
    """Both panels at P6, the path drawn up to that moment."""
    fa, fb = a.ev["P6"] + 0.5, b.ev["P6"] + 0.5
    pa, pb = a.panel(fa), b.panel(fb)
    cv2.imwrite(str(OUT / "cmp_club_P6.jpg"), hstack(pa, pb), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(OUT / "you_club_P6.jpg"), pa, [cv2.IMWRITE_JPEG_QUALITY, 90])
