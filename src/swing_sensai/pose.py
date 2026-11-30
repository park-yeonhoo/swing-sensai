"""Per-frame 2D keypoints for each swing video.

Backends (CPU, ONNX via rtmlib):
  rtmpose   YOLOX-x person box per frame -> RTMPose-x (body7, 384x288), COCO-17.
  rtmw      same box -> RTMW-x-l wholebody (384x288); keeps the COCO-17 body part
            plus hand roots/finger points, which help locate the grip.

Output: <clip out>/keypoints_<backend>.json with pixel coords in the upright display frame
and a per-keypoint confidence; the canonical keypoints.json is the RTMPose one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .paths import MODELS
from .videos import frames, probe

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
# RTMW 133: 0-16 body, 17-22 feet, 91 left hand root, 112 right hand root,
# 100 / 121 = middle-finger MCP.
RTMW_EXTRA = {
    "left_big_toe": 17, "left_heel": 19, "right_big_toe": 20, "right_heel": 22,
    "left_hand_root": 91, "left_middle_mcp": 100,
    "right_hand_root": 112, "right_middle_mcp": 121,
}

DET_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
           "yolox_x_8xb8-300e_humanart-a39d44ed.zip")
RTMPOSE_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip")
RTMW_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
            "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip")
# Prefer local copies (fetched from rtmlib's Hugging Face mirror) over the slow
# OpenMMLab host.
_local = {u: next((MODELS / "rtm").glob(f"{Path(u).stem}/**/end2end.onnx"), None)
          for u in (RTMPOSE_URL, RTMW_URL)}
RTMPOSE_URL, RTMW_URL = (str(_local[u]) if _local[u] else u for u in (RTMPOSE_URL, RTMW_URL))


# ---------------------------------------------------------------- person boxes

def detect_boxes(video) -> np.ndarray:
    """One golfer box per frame (xyxy), cached as boxes.json in the clip's folder.

    The golfer is the largest person; when several are found the one nearest the
    previous box wins. Missing frames are interpolated, then a 5-frame median
    removes flicker.
    """
    cache = video.out / "boxes.json"
    if cache.exists():
        return np.array(json.loads(cache.read_text())["boxes"], float)
    from rtmlib import YOLOX

    det = YOLOX(DET_URL, model_input_size=(640, 640), score_thr=0.3)
    raw, prev = [], None
    for f in frames(video.path):
        bgr = f[:, :, ::-1]
        b = det(bgr)
        b = np.asarray(b, float).reshape(-1, 4)
        if len(b) == 0:
            raw.append(None)
            continue
        if prev is None:
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            pick = b[int(np.argmax(area))]
        else:
            c = (b[:, :2] + b[:, 2:]) / 2
            pc = (prev[:2] + prev[2:]) / 2
            pick = b[int(np.argmin(np.linalg.norm(c - pc, axis=1)))]
        raw.append(pick)
        prev = pick
    n = len(raw)
    arr = np.full((n, 4), np.nan)
    for i, b in enumerate(raw):
        if b is not None:
            arr[i] = b
    idx = np.arange(n)
    for k in range(4):
        ok = ~np.isnan(arr[:, k])
        arr[:, k] = np.interp(idx, idx[ok], arr[ok, k])
    sm = arr.copy()
    for i in range(n):
        sm[i] = np.median(arr[max(0, i - 2): i + 3], axis=0)
    cache.write_text(json.dumps({"boxes": sm.round(1).tolist(),
                                 "detected": [b is not None for b in raw]}))
    return sm


# ---------------------------------------------------------------- backends

def run_rtm(video, boxes: np.ndarray, which: str) -> tuple[list[str], list]:
    from rtmlib import RTMPose

    url = RTMPOSE_URL if which == "rtmpose" else RTMW_URL
    model = RTMPose(url, model_input_size=(288, 384))
    names = COCO17 + ([] if which == "rtmpose" else list(RTMW_EXTRA))
    sel = list(range(17)) + ([] if which == "rtmpose" else list(RTMW_EXTRA.values()))
    out = []
    for i, f in enumerate(frames(video.path)):
        k, s = model(f[:, :, ::-1], bboxes=[boxes[i].tolist()])
        k, s = k[0][sel], s[0][sel]
        out.append(np.column_stack([k, s]))
    return names, out


# ---------------------------------------------------------------- keypoints file

def process(video, backend: str, canonical: str | None) -> Path:
    info = probe(video.path)
    t0 = time.time()
    boxes = detect_boxes(video)
    names, kp = run_rtm(video, boxes, backend)
    doc = {
        "video": video.key, "file": video.path.name, "view": video.view,
        "backend": backend, "fps": info["fps"], "width": info["width"],
        "height": info["height"], "n_frames": len(kp),
        "keypoint_names": names,
        "frames": [
            {"i": i, "t": round(i / info["fps"], 4),
             "bbox": boxes[i].round(1).tolist(),
             "kpts": [[None if np.isnan(v) else round(float(v), 2 if j < 2 else 3)
                       for j, v in enumerate(row)] for row in k]}
            for i, k in enumerate(kp)
        ],
    }
    path = video.out / f"keypoints_{backend}.json"
    path.write_text(json.dumps(doc))
    if canonical == backend:
        (video.out / "keypoints.json").write_text(json.dumps(doc))
    print(f"{video.key} {backend}: {len(kp)} frames in {time.time() - t0:.0f}s -> {path}")
    return path
