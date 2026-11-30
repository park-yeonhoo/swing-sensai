"""Collapse frame-duplicated (slowed-down) video so event detection sees real motion.

A replay slowed by repeating frames has runs of identical frames; the per-frame speed thresholds in
events.py then see motion only every n-th frame. Detection: after almost every clearly new frame the
next one is a near-exact copy. The tuning clips and normal footage never do that (at most 15% of
their new frames are followed by a copy; the duplicated ones are at 64% to 100%), so the test is
"at least 40% of new frames are followed by a copy". Slowed clips whose frames were blended or
interpolated are not duplicates and are left alone.

The collapsed video keeps the original fps: it plays at the speed of its distinct frames, and the
per-frame thresholds apply unchanged (the same convention events.subsample uses for strided clips).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .videos import frames, probe

COPY_DIFF = 0.06  # mean abs gray difference (0-255, 90x160 thumbnails) below which a frame is a copy
NEW_DIFF = 0.3  # ... above which it is clearly new content
MIN_COPY_AFTER_NEW = 0.4


def frame_diffs(path: Path) -> np.ndarray:
    prev, d = None, []
    for f in frames(path):
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (90, 160), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            d.append(float(np.abs(g - prev).mean()))
        prev = g
    return np.array(d)


def analyse(path: Path) -> dict:
    d = frame_diffs(path)
    copy, new = d < COPY_DIFF, d >= NEW_DIFF
    followed = np.r_[copy[1:], False] & new
    share = float(followed.sum() / max(1, new.sum()))
    dup = bool(share >= MIN_COPY_AFTER_NEW and new.sum() >= 5)
    keep = [0] + [i + 1 for i in range(len(d)) if not (dup and copy[i])]
    return {"duplicated": dup, "copy_after_new_share": round(share, 2), "frames": len(d) + 1,
            "kept": len(keep), "factor": round((len(d) + 1) / len(keep), 2), "keep": keep}


def collapse(src: Path, dst: Path, keep: list[int]) -> None:
    info = probe(src)
    w, h = info["width"], info["height"]
    want = set(keep)
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(info["fps"]), "-i", "-", "-an", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(dst)],
        stdin=subprocess.PIPE)
    for i, f in enumerate(frames(src)):
        if i in want:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def prepare(src: Path, work: Path) -> tuple[Path, dict]:
    """The video the pipeline should read, and what was done. The verdict is cached in work/dedup.json."""
    work.mkdir(parents=True, exist_ok=True)
    cache, out = work / "dedup.json", work / "collapsed.mp4"
    if cache.exists():
        res = json.loads(cache.read_text())
    else:
        res = analyse(src)
        keep = res.pop("keep")
        if res["duplicated"]:
            collapse(src, out, keep)
        res["file"] = str(src)
        cache.write_text(json.dumps(res))
    if res["duplicated"] and out.exists():
        return out, res
    return src, res
