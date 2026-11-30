"""Load keypoints.json into arrays and derive the body points every step uses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEAD = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]


@dataclass
class Track:
    meta: dict
    names: list[str]
    xy: np.ndarray  # (T, K, 2) pixels, NaN when missing
    conf: np.ndarray  # (T, K)

    @property
    def fps(self) -> float:
        return self.meta["fps"]

    def p(self, name: str) -> np.ndarray:
        return self.xy[:, self.names.index(name)]

    def c(self, name: str) -> np.ndarray:
        return self.conf[:, self.names.index(name)]

    def mid(self, a: str, b: str) -> np.ndarray:
        return (self.p(a) + self.p(b)) / 2

    def hands(self) -> np.ndarray:
        return self.mid("left_wrist", "right_wrist")

    def head(self, min_conf: float = 0.3) -> np.ndarray:
        """Median of the confident face points (all of them if none is).

        Median, not mean: a hidden ear is sometimes placed far off in the
        background, hundreds of pixels from the face."""
        pts = np.stack([self.p(n) for n in HEAD], 1)  # T,5,2
        cf = np.stack([self.c(n) for n in HEAD], 1)
        ok = cf >= min_conf
        ok[~ok.any(1)] = True
        masked = np.where(ok[..., None], pts, np.nan)
        return np.nanmedian(masked, axis=1)


def load(path: Path) -> Track:
    d = json.loads(Path(path).read_text())
    T, K = len(d["frames"]), len(d["keypoint_names"])
    arr = np.full((T, K, 3), np.nan)
    for f in d["frames"]:
        arr[f["i"]] = np.array([[np.nan if v is None else v for v in row]
                                for row in f["kpts"]], float)
    meta = {k: v for k, v in d.items() if k != "frames"}
    meta["bboxes"] = [f["bbox"] for f in d["frames"]]
    return Track(meta, d["keypoint_names"], arr[..., :2], arr[..., 2])


def smooth(x: np.ndarray, win: int = 5) -> np.ndarray:
    """Centered moving average along axis 0, NaN-aware, edges shrink."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    h = win // 2
    for i in range(len(x)):
        out[i] = np.nanmean(x[max(0, i - h): i + h + 1], axis=0)
    return out
