"""Event stills with skeleton + keypoint confidences.

Left-side limbs are drawn blue and right-side limbs orange, so a left/right swap
by the pose model is visible at a glance. Dot colour is confidence:
green >= 0.7, yellow >= 0.4, red below. A limb is drawn only when both ends
are >= 0.3, so a guessed point shows as a lone red dot, not a bone.
"""

from __future__ import annotations

import cv2
import numpy as np

EDGES = [
    ("left_shoulder", "right_shoulder", "c"), ("left_hip", "right_hip", "c"),
    ("left_shoulder", "left_hip", "l"), ("right_shoulder", "right_hip", "r"),
    ("left_shoulder", "left_elbow", "l"), ("left_elbow", "left_wrist", "l"),
    ("right_shoulder", "right_elbow", "r"), ("right_elbow", "right_wrist", "r"),
    ("left_hip", "left_knee", "l"), ("left_knee", "left_ankle", "l"),
    ("right_hip", "right_knee", "r"), ("right_knee", "right_ankle", "r"),
    ("nose", "left_ear", "l"), ("nose", "right_ear", "r"),
]
SIDE_BGR = {"l": (255, 140, 30), "r": (30, 140, 255), "c": (230, 230, 230)}
LABELED = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
           "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
           "right_knee", "left_ankle", "right_ankle"]
NAMES = {"P1": "address", "P2": "takeaway", "P3": "lead arm par.", "P4": "top",
         "P5": "down, arm par.", "P6": "down, shaft par.", "P7": "impact",
         "P8": "post-impact", "P10": "finish"}
SCALE = 2.0


def conf_bgr(c: float):
    if not np.isfinite(c):
        return (128, 128, 128)
    if c >= 0.7:
        return (60, 200, 60)
    if c >= 0.4:
        return (0, 210, 230)
    return (40, 40, 230)


def crop_box(track, frames_used, W, H):
    b = np.array([track.meta["bboxes"][f] for f in frames_used], float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w, h = x1 - x0, y1 - y0
    return (int(max(0, x0 - 0.45 * w)), int(max(0, y0 - 0.45 * h)),
            int(min(W, x1 + 0.45 * w)), int(min(H, y1 + 0.08 * h)))


def render(frame_rgb, track, f, box, title):
    x0, y0, x1, y1 = box
    img = cv2.cvtColor(frame_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)

    def pt(name):
        p = track.p(name)[f]
        if not np.all(np.isfinite(p)):
            return None
        return (int((p[0] - x0) * SCALE), int((p[1] - y0) * SCALE))

    for a, b, side in EDGES:
        pa, pb = pt(a), pt(b)
        if pa and pb and min(track.c(a)[f], track.c(b)[f]) >= 0.3:
            cv2.line(img, pa, pb, SIDE_BGR[side], 3, cv2.LINE_AA)
    for name in LABELED:
        p = pt(name)
        if not p:
            continue
        c = float(track.c(name)[f])
        cv2.circle(img, p, 6, conf_bgr(c), -1, cv2.LINE_AA)
        cv2.circle(img, p, 6, (0, 0, 0), 1, cv2.LINE_AA)
        txt = f"{c:.2f}"
        dx = 10 if name.startswith("left") or name == "nose" else -52
        cv2.putText(img, txt, (p[0] + dx, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (p[0] + dx, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    conf_bgr(c), 1, cv2.LINE_AA)
    h = track.hands()[f]
    if np.all(np.isfinite(h)):
        hp = (int((h[0] - x0) * SCALE), int((h[1] - y0) * SCALE))
        cv2.drawMarker(img, hp, (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(img, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255),
                2, cv2.LINE_AA)
    return img
