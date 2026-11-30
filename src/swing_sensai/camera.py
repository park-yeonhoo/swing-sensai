"""The side camera's angle off the target line, from body widths.

A width seen at yaw psi off down-the-line shrinks to sin(psi) of its face-on value, against a leg
length (hip to ankle, near vertical at address) that looks about the same from any side. With a front
clip the face-on widths come from it (pipeline.camera_off_line); with the side clip alone they come
from the golfer's own 3D proportions (side_yaw).
"""

from __future__ import annotations

import json

import numpy as np

from .kp import load


def address_points(video, names: list[str], rtmw: bool = False) -> dict:
    """Median position over the half second before P1 (the golfer is still)."""
    tr = load(video.out / ("keypoints_rtmw.json" if rtmw else "keypoints.json"))
    f1 = json.loads((video.out / "events.json").read_text())["events"]["P1"]["frame"]
    sl = slice(max(0, f1 - 12), f1 + 1)
    return {n: np.nanmedian(tr.p(n)[sl], 0) for n in names}


def width_ratios(video) -> dict:
    """Projected shoulder / hip / ankle width over leg length at address.
    Leg length (hip to ankle, near vertical at address) is about the same
    from any side, so a width seen at yaw psi from down-the-line shrinks to
    sin(psi) of its face-on value."""
    names = [f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "hip", "ankle")]
    P = address_points(video, names)
    leg = np.mean([np.linalg.norm(P[f"{s}_hip"] - P[f"{s}_ankle"]) for s in ("left", "right")])
    return {j: float(np.linalg.norm(P[f"left_{j}"] - P[f"right_{j}"]) / leg)
            for j in ("shoulder", "hip", "ankle")}


def side_yaw(video, det: dict) -> dict:
    """Side camera's angle off the target line from the side clip alone.

    A width seen at yaw psi off down-the-line shrinks to sin(psi) of its face-on value, against a leg
    length that looks the same from anywhere (width_ratios). With both clips the face-on value comes
    from the front clip. Alone, it comes from the golfer's own 3D body at address (NLF, pose3d.
    address_nlf): monocular 3D gets body proportions far better than which way the body faces (NLF's
    own facing direction read Rory's 18 degree clip as 0-5 degrees). NLF's joints are not the 2D
    model's (its hip joints sit inside the pelvis), so each 3D ratio is scaled by camera_gate
    nlf_to_2d_width, the 2D-over-3D ratio on the two front tuning clips. The median of shoulder, hip and
    ankle is used, as the two-view estimate does."""
    from . import pose3d

    k = det["camera_gate"]["nlf_to_2d_width"]
    r3 = pose3d.body_ratios(pose3d.address_nlf(video))
    r2 = width_ratios(video)
    per = {j: float(np.degrees(np.arcsin(min(1.0, r2[j] / (r3[j] * k[j]))))) for j in k}
    return {"deg": round(float(np.median(list(per.values()))), 1), "by_segment": {j: round(x, 1) for j, x in per.items()},
            "how": "side clip alone: body widths against the golfer's own 3D proportions (NLF)",
            "uncertainty_deg": det["camera_band"]["yaw_error_deg"]}
