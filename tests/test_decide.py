"""Golden tests of the detectors' decision rules (findings.decide) on hand-worked readings.

Each case feeds one reading to the real rule from detectors.json and pins the verdict worked out by
hand from that rule's numbers, so a changed threshold or a changed rule shows up here. No models, no
video: the context holds only what decide() reads (camera angle, how sure each position is, keypoint
confidence).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from swing_sensai import findings
from swing_sensai.kp import Track
from swing_sensai.paths import DETECTORS

DET = json.loads(DETECTORS.read_text())
RULES = {d["id"]: d for d in DET["detectors"]}
POSITIONS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10"]
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
         "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
         "left_knee", "right_knee", "left_ankle", "right_ankle"]


def context(view: str, cam: dict | None = None, unsure: tuple[str, ...] = (), keypoint_conf: float = 0.9):
    """A findings.Ctx for one view with every position placed (frame i for the i-th), the positions in
    `unsure` at low confidence, and every keypoint at `keypoint_conf`."""
    c = findings.Ctx({}, None, cam or {}, DET)
    c.ev[view] = {"events": {p: {"frame": i} for i, p in enumerate(POSITIONS)},
                  "confidence": {"level": {p: "low" if p in unsure else "high" for p in POSITIONS}}}
    T, K = len(POSITIONS), len(NAMES)
    c.track[view] = Track({"fps": 30.0}, NAMES, np.zeros((T, K, 2)), np.full((T, K), keypoint_conf))
    return c


def decide(check: str, value, view: str | None = None, **ctx_args) -> tuple[str, str]:
    d = RULES[check]
    view = view or d["views"][0]
    res = {"value": value, "vals": {}, "flags": {}}
    return findings.decide(context(view, **ctx_args), d, view, res)


@pytest.mark.parametrize(("check", "value", "verdict"), [
    # flag_below 148 deg: a lead elbow bent to 140 deg at the top is the fault, 160 deg is not.
    ("lead_arm_top", 140.0, "work"),
    ("lead_arm_top", 160.0, "fine"),
    # flag_above 0.145 torso: the club comes down 0.88 torso outside its backswing.
    ("club_outside", 0.88, "work"),
    ("club_outside", -0.39, "fine"),
    # flag_below -0.78 torso: stuck means coming down far under the backswing.
    ("too_shallow_or_stuck", -0.9, "work"),
    ("too_shallow_or_stuck", 0.88, "fine"),
    # limits, high 0.72 torso, Rory 0.48: past the line is work; half his amount or more his way is
    # "Rory does it too" (0.30 >= 0.24); less than that is plain fine.
    ("hip_slide", 0.9, "work"),
    ("hip_slide", 0.30, "fine_rory"),
    ("hip_slide", 0.10, "fine"),
    # limits, low -0.244 torso, Rory -0.1624: hands at -0.15 trail the hips about as Rory's do
    # (0.15 >= 0.081); hands ahead (+0.05) are fine; past the line the rule can't call it.
    ("hands_behind_hips", -0.15, "fine_rory"),
    ("hands_behind_hips", 0.05, "fine"),
    ("hands_behind_hips", -0.30, "cant"),
    # unflagged, Rory 57.3 deg, same_side_min 0.4, max_ratio 1.5:
    ("face_p2", 37.7, "fine_rory"),  # ratio 0.66, same side
    ("face_p2", 10.0, "fine"),  # ratio 0.17: small
    ("face_p2", 100.0, "cant"),  # ratio 1.75: beyond "about as much as Rory"
    ("face_p2", -30.0, "cant"),  # the other way from Rory
    # info checks never give a verdict.
    ("hip_line_impact", 12.0, "cant"),
])
def test_rule_verdicts(check, value, verdict):
    assert decide(check, value)[0] == verdict


def test_no_reading_says_why():
    d = RULES["lead_arm_top"]
    res = {"value": None, "vals": {}, "flags": {}, "why": "The lead arm was hidden at the top."}
    assert findings.decide(context("fo"), d, "fo", res) == ("cant", "The lead arm was hidden at the top.")


def test_unsure_timing_holds_back_a_flag_only():
    verdict, why = decide("lead_arm_top", 140.0, unsure=("P4",))
    assert verdict == "cant" and "P4" in why
    assert decide("lead_arm_top", 160.0, unsure=("P4",))[0] == "fine"


def test_weak_keypoints_hold_back_a_flag_only():
    # quality_gate.keypoint_conf_min is 0.55.
    verdict, why = decide("lead_arm_top", 140.0, keypoint_conf=0.4)
    assert verdict == "cant" and "0.40" in why
    assert decide("lead_arm_top", 160.0, keypoint_conf=0.4)[0] == "fine"


@pytest.mark.parametrize(("share", "verdict"), [(0.95, "work"), (0.6, "cant"), (None, "cant")])
def test_feet_apart_needs_a_square_front_camera(share, verdict):
    # flag_below 0.875 stance; camera_gate.front_min_share 0.8.
    assert decide("feet_apart", 0.7, cam={"front_width_share": share})[0] == verdict


@pytest.mark.parametrize(("value", "verdict"), [
    # Camera straight behind (0 deg, +-5): the band is about 0.36..0.45 torso, all past 0.203.
    (0.40, "work"),
    # 0.01..0.09 torso: all under the line.
    (0.05, "fine"),
])
def test_camera_band_agrees_across_the_angle(value, verdict):
    assert decide("early_extension", value, cam={"deg": 0.0})[0] == verdict


def test_camera_band_too_wide_to_call():
    # 30 deg +-5: 0.163 spreads to about -0.15..0.55 torso, both sides of 0.203.
    verdict, why = decide("early_extension", 0.163, cam={"deg": 30.0})
    assert verdict == "cant" and "too wide a range" in why


@pytest.mark.parametrize(("cam", "phrase"), [({}, "can't tell how your side camera"),
                                             ({"deg": 58.0}, "too far round")])
def test_camera_dependent_check_needs_a_usable_side_angle(cam, phrase):
    verdict, why = decide("early_extension", 0.40, cam=cam)
    assert verdict == "cant" and phrase in why


def test_setup_posture_names_the_part_that_fired():
    # flag_parts: bend above 140 deg fires "too_upright"; knee flex 25 deg and hands 0.07 torso don't.
    d = RULES["poor_setup_posture"]
    readings = {"bend_deg": 150.0, "knee_flex_deg": 25.0, "hands_out": 0.07}
    res = {"value": 150.0, "readings": readings, "recompute": lambda _angle: readings, "vals": {}, "flags": {}}
    verdict, _ = findings.decide(context("dtl", cam={"deg": 0.0}), d, "dtl", res)
    assert verdict == "work"
    assert res["flags"] == {"too_upright": True, "knees_straight": False, "hands_out": False}
