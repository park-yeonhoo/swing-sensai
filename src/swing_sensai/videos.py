"""Clips and frame decoding.

Frames are decoded with ffmpeg so the display-matrix rotation of phone clips is applied: every
frame handed to a model is upright.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import REFERENCE, REFERENCE_CLIPS


@dataclass(frozen=True)
class Video:
    key: str  # unique within a run; names the clip in logs and comparisons
    path: Path
    view: str  # "dtl" (down the line, the side view) or "fo" (face on, the front view)
    out: Path  # where this clip's derived data (keypoints, events, club masks, ...) lives

    @property
    def available(self) -> bool:
        return self.path.exists()


# The reference swing each view is compared with. Its derived data ships in reference/; the
# source clips are only needed for the image side-by-sides (scripts/fetch_reference.sh).
REFERENCE_KEY = {"fo": "rory_fo", "dtl": "rory_dtl"}
REFERENCE_VIDEOS = [
    Video("rory_fo", REFERENCE_CLIPS / "cIzCvY3478U.mp4", "fo", REFERENCE / "rory_fo"),  # iron, face-on
    Video("rory_dtl", REFERENCE_CLIPS / "DYC9k0SICao.mp4", "dtl", REFERENCE / "rory_dtl"),  # iron, down-the-line
]

# Every clip a run can touch, by key: the reference swings, plus the uploads the pipeline registers.
BY_KEY: dict[str, Video] = {v.key: v for v in REFERENCE_VIDEOS}


def register(v: Video) -> Video:
    v.out.mkdir(parents=True, exist_ok=True)
    BY_KEY[v.key] = v
    return v


def probe(path: Path) -> dict:
    """Display (post-rotation) size, fps and frame count."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:stream_side_data=rotation",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    rot = 0
    for sd in s.get("side_data_list", []):
        rot = int(sd.get("rotation", 0))
    w, h = s["width"], s["height"]
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = s["r_frame_rate"].split("/")
    return {"width": w, "height": h, "fps": float(num) / float(den),
            "n_frames": int(s["nb_frames"]), "rotation": rot}


def frames(path: Path) -> Iterator[np.ndarray]:
    """Yield upright RGB frames (H, W, 3) uint8."""
    info = probe(path)
    w, h = info["width"], info["height"]
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-"],
        stdout=subprocess.PIPE,
    )
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        if proc.poll() is None:  # caller stopped early; SIGTERM would make ffmpeg flush into the closed pipe
            proc.kill()
        proc.stdout.close()
        proc.wait()


def read_frames(path: Path, indices: set[int]) -> dict[int, np.ndarray]:
    want = set(indices)
    got = {}
    for i, f in enumerate(frames(path)):
        if i in want:
            got[i] = f.copy()
            if len(got) == len(want):
                break
    return got
