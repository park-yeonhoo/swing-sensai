"""Body measurements at each swing position.

Units: every distance is in torso lengths, where one torso = mid-hip to
mid-shoulder distance at address (P1). Angles in degrees. Image y points down;
every "up" value below is flipped so up is positive.

Frame conventions for a right-handed golfer on these clips:
  DTL: golfer faces frame-right, so the ball is +x.  "toward ball" is +x.
  FO:  golfer faces the camera, his lead (left) side is frame-right, so the
       target is +x.  "toward target" is +x.

Each value carries `min_conf`: the lowest keypoint confidence it depends on.
"""

from __future__ import annotations

import numpy as np

from .kp import HEAD


def ang_from_vertical(v: np.ndarray) -> float:
    """Angle of 2D vector v from straight up, positive when leaning to +x."""
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def joint_angle(a, b, c) -> float:
    """Interior angle at b (degrees, 180 = straight)."""
    u, w = a - b, c - b
    cos = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def tilt(lead, trail) -> float:
    """Line trail->lead vs horizontal; positive when the lead point is higher."""
    return float(np.degrees(np.arctan2(trail[1] - lead[1], abs(lead[0] - trail[0]))))


def val(x, *confs):
    return {"value": None if x is None or not np.isfinite(x) else round(float(x), 3),
            "min_conf": round(float(np.nanmin(confs)), 3)}


def measure(track, events: dict) -> dict:
    ev = {k: e["frame"] for k, e in events["events"].items() if e}
    f1 = ev["P1"]
    P = track.p
    C = track.c
    hip = track.mid("left_hip", "right_hip")
    sho = track.mid("left_shoulder", "right_shoulder")
    head = track.head()
    hands = track.hands()
    head_c = np.nanmax(np.stack([C(n) for n in HEAD], 1), 1)
    torso = float(np.linalg.norm(sho[f1] - hip[f1]))

    def c_of(*names):
        return [C(n) for n in names]

    out = {}
    for name, f in ev.items():
        m = {}
        hip_c = c_of("left_hip", "right_hip")
        sho_c = c_of("left_shoulder", "right_shoulder")
        wr_c = c_of("left_wrist", "right_wrist")
        hc = [c[f] for c in hip_c]
        sc = [c[f] for c in sho_c]
        wc = [c[f] for c in wr_c]
        if track.meta["view"] == "dtl":
            m["spine_angle_deg"] = val(ang_from_vertical(sho[f] - hip[f]), *hc, *sc)
            d = (head[f] - head[f1]) / torso
            m["head_dx_toward_ball"] = val(d[0], head_c[f], head_c[f1])
            m["head_dy_up"] = val(-d[1], head_c[f], head_c[f1])
            tr = (P("right_hip")[f, 0] - P("right_hip")[f1, 0]) / torso
            m["trail_hip_dx_toward_ball"] = val(tr, C("right_hip")[f], C("right_hip")[f1])
            mh = (hip[f, 0] - hip[f1, 0]) / torso
            m["mid_hip_dx_toward_ball"] = val(mh, *hc)
            for side, s in (("lead", "left"), ("trail", "right")):
                a = joint_angle(P(f"{s}_hip")[f], P(f"{s}_knee")[f], P(f"{s}_ankle")[f])
                m[f"{side}_knee_flex_deg"] = val(
                    180 - a, C(f"{s}_hip")[f], C(f"{s}_knee")[f], C(f"{s}_ankle")[f])
            m["hand_height_above_hips"] = val((hip[f, 1] - hands[f, 1]) / torso, *hc, *wc)
            m["hand_height_vs_address"] = val((hands[f1, 1] - hands[f, 1]) / torso, *wc)
        else:
            d = (head[f] - head[f1]) / torso
            m["head_sway_toward_target"] = val(d[0], head_c[f], head_c[f1])
            m["head_dy_up"] = val(-d[1], head_c[f], head_c[f1])
            m["pelvis_sway_toward_target"] = val((hip[f, 0] - hip[f1, 0]) / torso, *hc)
            m["shoulder_tilt_deg"] = val(
                tilt(P("left_shoulder")[f], P("right_shoulder")[f]), *sc)
            m["hip_tilt_deg"] = val(tilt(P("left_hip")[f], P("right_hip")[f]), *hc)
            v = P("left_wrist")[f] - P("left_shoulder")[f]
            # 0 = hanging straight down, 90 = horizontal, 180 = straight up.
            m["lead_arm_from_down_deg"] = val(
                180 - abs(ang_from_vertical(v)), C("left_wrist")[f], C("left_shoulder")[f])
            m["lead_elbow_angle_deg"] = val(
                joint_angle(P("left_shoulder")[f], P("left_elbow")[f], P("left_wrist")[f]),
                C("left_shoulder")[f], C("left_elbow")[f], C("left_wrist")[f])
            feet = track.mid("left_ankle", "right_ankle")
            stance = abs(P("left_ankle")[f1, 0] - P("right_ankle")[f1, 0])
            ac = [C("left_ankle")[f], C("right_ankle")[f]]
            m["pelvis_vs_feet_center"] = val((hip[f, 0] - feet[f, 0]) / torso, *hc, *ac)
            m["pelvis_vs_feet_center_stance_widths"] = val(
                (hip[f, 0] - feet[f, 0]) / stance, *hc, *ac)
            m["hand_height_above_hips"] = val((hip[f, 1] - hands[f, 1]) / torso, *hc, *wc)
        out[name] = {"frame": f, "t": round(f / track.fps, 3), "metrics": m}
    return {"video": track.meta["video"], "view": track.meta["view"],
            "backend": track.meta["backend"], "torso_px_at_address": round(torso, 1),
            "units": "distances in torso lengths at address; angles in degrees",
            "positions": out}
