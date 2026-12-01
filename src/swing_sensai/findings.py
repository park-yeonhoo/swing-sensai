"""Detectors -> findings.json, plus the media the report page needs.

Each check is a small detector declared in detectors.json (id, view, metric, Rory's value, decision
rule, catalogue slug); this file holds the measure functions that read the pipeline's outputs and the
one decision function. Verdicts:

  work       "Work on this": a flagged detector fired. Gets a card in "What to work on" only if
             cards/<slug>.json has a 'work' variant; otherwise it is a row only.
  fine_rory  "Fine (Rory does it too)"      fine  "Fine"      cant  "Can't tell from this video"

Rules (detectors.json explains where each threshold comes from):
  flag_below / flag_above  a threshold implied by the demo report; never tuned on new videos
  unflagged                the demo never flagged this, so it is only ever Fine or Can't tell:
                           under half of Rory's amount is Fine; the same direction at 0.5-1.5x of
                           Rory's is Fine (Rory does it too); anything else is Can't tell
  needs_camera             as unflagged, corrected for the side camera's angle
  limits                   a work line on each fault side (rule.high / rule.low): a coach number from the
                           catalogue where one exists, else 1.5x Rory; null = not a fault direction;
                           'unsteady' = Rory's own dev copies fall outside the margin, so Can't tell
  flag_parts               flagged when any named reading passes its own threshold (rule.parts)
  info                     always Can't tell; the numbers are shown
A flagged rule with "camera": true is corrected for the side camera's angle and decided at both ends
of that angle's uncertainty band (camera_band); "camera": "front" is Can't tell when the front view
looks clearly angled (camera_gate in detectors.json).
A flagged detector whose position timing is low-confidence becomes Can't tell; a Fine verdict keeps
its verdict and says the timing is approximate.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import captions
from .kp import HEAD, load
from .paths import CARDS, DETECTORS
from .videos import probe, read_frames

TORSO_CM = captions.TORSO_CM
FREEZES = ["P1", "P2", "P4", "P6", "P7", "P10"]
VIEW_NAME = {"fo": "front view", "dtl": "side view"}
ALL_POSITIONS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10"]
GROUP_ORDER = ["front", "side", "club", "face"]
GROUP_TITLE = {"front": "Front view", "side": "Side view", "club": "Club path", "face": "Club face"}
GROUP_SUB = {"club": "side view", "face": "read from the clubhead's leading edge"}


def cm(x) -> int:
    return int(round(abs(x) * TORSO_CM))


def inch(c) -> int:
    return int(round(c / 2.54))


def both(prefix: str, x, vals: dict):
    vals[f"{prefix}_cm"] = cm(x)
    vals[f"{prefix}_in"] = inch(cm(x))


def sgn_cm(x) -> str:
    return ("−" if x < 0 else "") + str(cm(x))


def frac(x, signed=False) -> str:
    s = f"{abs(x):.2f}"
    return ("−" if x < 0 else "") + s if signed or x < 0 else s


# ------------------------------------------------------------------ inputs

def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class Ctx:
    """Everything the detectors read. A view whose outputs are missing has None for them; the checks
    that need them say they can't tell (see run_detectors)."""

    def __init__(self, vids, assets, cam, det):
        self.vids, self.assets, self.cam, self.det = vids, assets, cam, det
        self.ev, self.m, self.bd, self.track, self.club, self.path = {}, {}, {}, {}, {}, {}
        for view, v in vids.items():
            self.ev[view] = read_json(v.out / "events.json")
            self.m[view] = (read_json(v.out / "metrics.json") or {}).get("positions", {})
            self.bd[view] = (read_json(v.out / "breakdown.json") or {}).get("numbers", {})
            self.track[view] = load(v.out / "keypoints.json") if (v.out / "keypoints.json").exists() else None
            if view == "dtl":
                self.club[view] = read_json(v.out / "club" / "club.json")
                self.path[view] = read_json(v.out / "club" / "path_auto.json")
                self.audit = read_json(v.out / "club" / "audit_auto.json") or {}

    def found(self, view) -> dict:
        """Positions event detection placed in this view: {name: frame}."""
        ev = self.ev.get(view)
        return {} if not ev else {k: e["frame"] for k, e in ev["events"].items() if e}

    def missing(self, view, positions) -> list[str]:
        have = self.found(view)
        return [p for p in positions if p not in have]

    def kp_conf(self, view, names, positions) -> tuple[float | None, str]:
        """Lowest keypoint confidence the check reads, over its positions; where it was lowest.

        "head" stands for the face points, of which the best one counts (as in metrics.py)."""
        tr, have = self.track.get(view), self.found(view)
        if tr is None or any(p not in have for p in positions):
            return None, ""
        worst, where = None, ""
        for p in positions:
            f = have[p]
            for n in names:
                x = (max(tr.c(h)[f] for h in HEAD) if n == "head" else tr.c(n)[f])
                if np.isfinite(x) and (worst is None or x < worst):
                    worst, where = float(x), f"{n.replace('_', ' ')} at {p}"
        return worst, where

    def metric(self, view, pos, name):
        return ((self.m[view].get(pos) or {}).get("metrics", {}).get(name) or {}).get("value")

    def low_positions(self, view, positions):
        lvl = (self.ev.get(view) or {}).get("confidence", {}).get("level", {})
        return [p for p in positions if lvl.get(p, "low") == "low"]

    def stance(self, view="fo"):
        t, p1 = self.track[view], self.found(view)["P1"]
        torso = self.ev[view]["torso_px"]
        return abs(t.p("left_ankle")[p1, 0] - t.p("right_ankle")[p1, 0]) / torso

    def front_ok(self) -> tuple[bool, str]:
        share = self.cam.get("front_width_share")
        if share is None:
            return False, "We can't tell how your front camera is placed from this video."
        if share < self.det["camera_gate"]["front_min_share"]:
            return False, ("Your front camera looks angled: your shoulders and hips read much narrower than in a "
                           "square-on view, which would shrink the gap between your feet.")
        return True, ""

    def camera_ok(self) -> tuple[bool, str]:
        deg = self.cam.get("deg")
        if deg is None:
            return False, "We can't tell how your side camera is placed from this video alone."
        if deg > self.det["camera_ok_deg"]:
            return False, (f"Your side camera is about {deg:.0f}° off straight behind you, "
                           "which shifts every distance.")
        return True, ""


# ------------------------------------------------------------------ measure functions
# Each returns {"value": number or None, "vals": {...}, "flags": {...}, "why": reason if no value}.

def m_hip_slide(c, view, d):
    x = c.metric("fo", "P7", "pelvis_sway_toward_target")
    r = d["rory"]["fo"]
    ex = c.det["rory_extra"]
    vals = {}
    both("you", x, vals)
    both("rory", r, vals)
    ps = c.metric("fo", "P7", "pelvis_vs_feet_center_stance_widths")
    st = c.stance()
    if ps is not None:
        past = ps * st
        both("past", past, vals)
        vals["past_frac"] = f"{abs(ps):.2f}"
    else:
        vals.update(past_cm="?", past_in="?", past_frac="?")
    rpast = ex["past_feet_stance"] * ex["stance_torso"]
    both("rpast", rpast, vals)
    vals["rpast_frac"] = f"{ex['past_feet_stance']:.2f}"
    vals["you_frac"], vals["rory_frac"] = frac(x), frac(r)
    both("stance", st, vals)
    vals["stance_frac"], vals["rstance_frac"] = f"{st:.2f}", f"{ex['stance_torso']:.2f}"
    both("rstance", ex["stance_torso"], vals)
    tilt = c.metric("fo", "P7", "hip_tilt_deg")
    vals["you_tilt"], vals["rory_tilt"] = (round(tilt) if tilt is not None else "?"), round(ex["hip_tilt_p7"])
    vals["more_less"] = "more than" if r > x else "about as much as"
    flags = {"narrow_stance": st < 0.8 * ex["stance_torso"],
             "tilt_less": tilt is not None and tilt < 0.5 * ex["hip_tilt_p7"]}
    return {"value": x, "vals": vals, "flags": flags}


def m_feet_apart(c, view, d):
    st = c.stance()
    vals = {}
    both("you", st, vals)
    both("rory", d["rory"]["fo"], vals)
    return {"value": st, "vals": vals, "flags": {}}


def m_lead_arm_top(c, view, d):
    x = c.metric("fo", "P4", "lead_elbow_angle_deg")
    r = d["rory"]["fo"]
    vals = {"you_deg": round(x), "rory_deg": round(r), "gap_deg": round(r - x)}
    return {"value": x, "vals": vals, "flags": {}}


def m_head_drop(c, view, d):
    dy = c.metric(view, "P7", "head_dy_up")
    r = d["rory"][view]
    vals = {"view_name": VIEW_NAME[view], "view": view}
    drop = None if dy is None else -dy
    if drop is not None:
        both("you", drop, vals)
        vals["you_signed_cm"] = sgn_cm(dy)
        vals["you_frac_signed"] = frac(dy, True)
        vals["as_much"] = "as much as or more than" if r >= drop * 0.99 else "about as much as"
    both("rory", r, vals)
    vals["rory_signed_cm"] = sgn_cm(-r)
    vals["rory_frac_signed"] = frac(-r, True)
    return {"value": drop, "vals": vals, "flags": {}}


def phrase_updown(x):
    return f"{cm(x)} cm ({inch(cm(x))} in) {'higher' if x >= 0 else 'lower'}"


def m_head_drift_top(c, view, d):
    sway = c.metric("fo", "P4", "head_sway_toward_target")
    up = c.metric("fo", "P4", "head_dy_up")
    r = d["rory"]["fo"]
    vals = {}
    both("you", sway, vals)
    both("rory", r, vals)
    vals["up_phrase"] = phrase_updown(up)
    vals["rup_phrase"] = phrase_updown(c.det["rory_extra"]["head_up_p4"])
    vals["sway_phrase"] = (f"about {cm(sway)} cm ({inch(cm(sway))} in) {'toward' if sway >= 0 else 'away from'} the target"
                           if cm(sway) >= 1 else "about where it started side to side")
    return {"value": sway, "vals": vals, "flags": {}}


def m_hips_backswing(c, view, d):
    x = c.metric("fo", "P4", "pelvis_sway_toward_target")
    r = d["rory"]["fo"]
    vals = {}
    both("you", x, vals)
    both("rory", r, vals)
    vals["abs_cm"] = max(1, cm(x)) if cm(x) else "0.5"
    vals["dir_phrase"] = "toward the target" if x >= 0 else "away from the target"
    return {"value": x, "vals": vals, "flags": {}}


def m_hip_line_impact(c, view, d):
    ex = c.det["rory_extra"]
    t7, t4 = c.metric("fo", "P7", "hip_tilt_deg"), c.metric("fo", "P4", "hip_tilt_deg")
    ph = lambda t: (f"{abs(round(t))}° {'higher' if t >= 0 else 'lower'}")  # noqa: E731
    vals = {"you_tilt": round(t7), "rory_tilt": round(ex["hip_tilt_p7"]),
            "top_phrase": ph(t4) + " than your trail hip", "rtop_phrase": f"{abs(round(ex['hip_tilt_p4']))}°"}
    return {"value": t7, "vals": vals, "flags": {}}


def m_hands_behind_hips(c, view, d):
    x = c.bd["fo"]["P7"]["hands_vs_pelvis"]
    r = d["rory"]["fo"]
    vals = {}
    both("you", x, vals)
    both("rory", r, vals)
    vals["you_phrase"] = f"about {cm(x)} cm ({inch(cm(x))} in) {'ahead of' if x > 0 else 'behind'}"
    return {"value": x, "vals": vals, "flags": {}}


def m_hips_toward_ball(c, view, d):
    x = c.metric("dtl", "P7", "trail_hip_dx_toward_ball")
    vals = {}
    both("you", x, vals)
    both("rory", d["rory"]["dtl"], vals)
    return {"value": x, "vals": vals, "flags": {}}


def m_posture(c, view, d):
    a1, a7 = c.metric("dtl", "P1", "spine_angle_deg"), c.metric("dtl", "P7", "spine_angle_deg")
    ex = c.det["rory_extra"]
    vals = {"a1": round(a1), "a7": round(a7), "r1": round(ex["spine_p1"]), "r7": round(ex["spine_p7"]),
            "lost": round(a1 - a7)}
    return {"value": a7 - a1, "vals": vals, "flags": {}}


def m_head_toward_ball(c, view, d):
    x = c.metric("dtl", "P7", "head_dx_toward_ball")
    vals = {"dir_phrase": "toward the ball" if x >= 0 else "away from the ball"}
    both("you", x, vals)
    both("rory", d["rory"]["dtl"], vals)
    return {"value": x, "vals": vals, "flags": {}}


def club_numbers(c, d):
    """Downswing minus backswing at the same height, from the gated path (supported samples only)."""
    p = c.path["dtl"]
    gate = c.det["club_gate"]
    plane = p["plane"]
    row = plane["shaft_plane"]
    belly = plane["buckle"]
    value = row.get("downswing_minus_backswing_same_height")
    why = None
    if p["downswing_supported_share"] < gate["downswing_supported_share"]:
        why = (f"The club was hidden or blurred for too much of your downswing to trace its path "
               f"({round(100 * p['downswing_supported_share'])}% of it was clearly visible).")
    elif row.get("n_same_height_pairs", 0) < gate["same_height_pairs"] or value is None:
        why = "The clearly visible parts of your backswing and downswing don't overlap enough in height to compare them."
    return value, belly.get("downswing_minus_backswing_same_height"), why


def club_support(c, value: float, thr: float) -> str | None:
    """Why a club verdict (either way) is not backed by the picture, or None when it is.

    Both halves of the fitted path must cover every height from the shoulders down to the hips at address,
    in 0.1-torso steps, counting only samples bracketed in time by clear anchors of the same half: the fit
    between anchors is a validated reconstruction, beyond the first or last anchor it is extrapolation.
    The reading must also sit further from the line than the path's leave-one-out error there (90th
    percentile over the clear frames whose head is in that band)."""
    p, tr, f1 = c.path["dtl"], c.track["dtl"], c.found("dtl")["P1"]
    T = c.ev["dtl"]["torso_px"]
    y_sho = float(tr.mid("left_shoulder", "right_shoulder")[f1][1])
    y_hip = float(tr.mid("left_hip", "right_hip")[f1][1])
    s = p["samples"]
    t, y = np.array(s["t_frame"], float), np.array(s["head_xy"])[:, 1]
    down, inf = np.array(s["downswing"], bool), np.array(s["inferred"], bool)
    halves = []
    for h in (~down, down):
        ta = t[h & ~inf]
        halves.append(h & (t >= ta.min()) & (t <= ta.max()) if len(ta) else np.zeros(len(t), bool))
    edges = np.arange(y_sho, y_hip + 1e-6, 0.1 * T)
    spans = []  # height covered by each step between consecutive samples: a fast head skips whole bins per sample
    for m in halves:
        k = np.nonzero(m[:-1] & m[1:])[0]
        spans.append((np.minimum(y[k], y[k + 1]), np.maximum(y[k], y[k + 1])))
    seen = [tuple(bool(((lo < b) & (hi >= a)).any()) for lo, hi in spans) for a, b in pairwise(edges)]
    cov = [bk and dn for bk, dn in seen]
    run = best = 0
    for k in cov:
        run = run + 1 if k else 0
        best = max(best, run)
    need, got = (y_hip - y_sho) / T, best * 0.1
    heads = {f["i"]: f.get("head") for f in c.club["dtl"]["frames"]}
    loo = [f["loo_torso"] for f in c.audit.get("frames", []) if f["mark"] == "right" and f.get("loo_torso") is not None
           and heads.get(f["frame"]) and y_sho <= heads[f["frame"]][1] <= y_hip]
    err = float(np.percentile(loo, 90)) if loo else None
    margin = abs(value - thr)
    c.club_support = {"overlap_torso": round(got, 2), "needed_torso": round(need, 2),
                      "loo_torso": None if err is None else round(err, 3), "margin_torso": round(margin, 3)}
    if not all(cov):
        lost = [h for h, k in (("backswing", 0), ("downswing", 1)) if not all(b[k] for b in seen)]
        where = (f"traced over only {cm(got)} cm of the {cm(need)} cm" if got else "not traced anywhere")
        return (f"The clubhead's path is {where} between your shoulders and hips in both halves of the swing "
                f"(the {' and '.join(lost)} {'are' if len(lost) > 1 else 'is'} hidden there), so the comparison "
                f"rests on too short a stretch to call.")
    if err is None:
        return ("No clearly checked frame puts the clubhead between your shoulders and hips, so we can't say how "
                "accurate the traced path is there.")
    if margin <= err:
        c.club_support["close_call"] = True
        return (f"You are {cm(margin)} cm from our line, and the traced path can be off by up to {cm(err)} cm at those "
                f"heights.")
    return None


def m_club_outside(c, view, d):
    value, belly, why = club_numbers(c, d)
    r = d["rory"]["dtl"]
    vals = {"gate_reason": ""}
    if why:
        return {"value": None, "vals": {"gate_reason": why}, "flags": {}, "why": why}
    both("you", value, vals)
    both("rory", r, vals)
    vals["you_cm_signed"], vals["you_frac"] = sgn_cm(value), frac(value)
    vals["rory_cm_signed"], vals["rory_frac"] = sgn_cm(r), frac(r)
    b = belly if belly is not None else value
    vals["you2_cm_signed"], vals["you2_frac"] = sgn_cm(b), frac(b)
    rb = c.det["rory_extra"]["club_belly"]
    vals["rory2_cm_signed"], vals["rory2_frac"] = sgn_cm(rb), frac(rb)
    vals["side_word"] = "outside" if value > 0 else "inside"
    block = club_support(c, value, d["rule"]["threshold"])
    vals["gate_reason"] = block or ""
    ok, reason = c.camera_ok()
    vals["conf_text"] = ("Fairly sure: " + ("your side camera is off to the side, so we compare your downswing with your own backswing"
                                            if not ok else "the club path is traced from the side"))
    vals["camera_note"] = (reason + " Both halves are seen from the same spot, so the difference between them is less affected. "
                           if not ok else "")
    return {"value": value, "vals": vals, "flags": {}, "support_block": block, "close_call": bool(block and c.club_support.get("close_call")),
            "support": dict(c.club_support)}


def m_plane(c, view, d):
    return {"value": None, "vals": {}, "flags": {}}


def m_face_p2(c, view, d):
    f = (c.club["dtl"]["positions"].get("P2") or {}).get("face") or {}
    r = d["rory"]["dtl"]
    if "rotation_deg" not in f:
        why = "The clubhead is too small or turned away to read the face at the start of the backswing."
        return {"value": None, "vals": {"face_reason": why}, "flags": {}, "why": why}
    vals = {"you_deg": round(f["rotation_deg"]), "rory_deg": round(r),
            "face_reason": "Our rough read for you points the opposite way from Rory's (the face reads closed), "
                           "which is too uncertain to call."}
    return {"value": f["rotation_deg"], "vals": vals, "flags": {}}


def m_face_p4(c, view, d):
    return {"value": None, "vals": {}, "flags": {}}


def no_path() -> dict:
    return {"value": None, "vals": {}, "flags": {},
            "why": "The club's path could not be traced in this clip, so this can't be measured."}


def side_dist(p, a, b, feet) -> float:
    """Signed distance (px) of p from the line a->b; positive on the side away from the feet (the steep side)."""
    d = np.subtract(b, a, dtype=float)
    d /= np.linalg.norm(d) + 1e-9
    s = d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])
    sf = d[0] * (feet[1] - a[1]) - d[1] * (feet[0] - a[0])
    return float(-s if sf > 0 else s)


def m_takeaway_club_inside(c, view, d):
    """Clubhead against the two address lines from P1 to P3, over the stretches the path vouches for."""
    if not (c.path.get("dtl") and c.club.get("dtl")):
        return no_path()
    p, cj, tr, ev = c.path["dtl"], c.club["dtl"], c.track["dtl"], c.found("dtl")
    s = p["samples"]
    t, head, inf = np.array(s["t_frame"]), np.array(s["head_xy"]), np.array(s["inferred"], bool)
    win = (t >= ev["P1"]) & (t <= ev["P3"])
    share = float((~inf[win]).mean()) if win.any() else 0.0
    need = c.det["club_gate"]["takeaway_supported_share"]
    if share < need:
        why = (f"The club was hidden or blurred for too much of the stretch from setup to halfway back to trace it "
               f"({round(100 * share)}% of it was clearly visible).")
        return {"value": None, "vals": {"gate_reason": why}, "flags": {}, "why": why}
    feet = tr.mid("left_ankle", "right_ankle")[ev["P1"]]
    torso = c.ev["dtl"]["torso_px"]
    med = {name: float(np.median([side_dist(q, a, b, feet) / torso for q in head[win & ~inf]]))
           for name, (a, b) in cj["plane"]["lines"].items()}
    x = max(med.values())  # inside means inside both lines
    r = d["rory"]["dtl"]
    vals = {"side_word": "outside" if x > 0 else "inside", "rory_side": "outside" if r > 0 else "inside",
            "shaft_cm_signed": sgn_cm(med["shaft_plane"]), "belly_cm_signed": sgn_cm(med["buckle"]),
            "shaft_frac": frac(med["shaft_plane"]), "belly_frac": frac(med["buckle"]),
            "rory_cm_signed": sgn_cm(r), "rory_frac": frac(r), "you_cm_signed": sgn_cm(x), "you_frac": frac(x),
            "seen_pct": round(100 * share)}
    ex = c.det["rory_extra"]
    vals.update({"rshaft_cm_signed": sgn_cm(ex["takeaway_shaft"]), "rshaft_frac": frac(ex["takeaway_shaft"]),
                 "rbelly_cm_signed": sgn_cm(ex["takeaway_belly"]), "rbelly_frac": frac(ex["takeaway_belly"])})
    both("you", x, vals)
    both("rory", r, vals)
    return {"value": x, "vals": vals, "flags": {}}


def m_too_shallow_or_stuck(c, view, d):
    """The club_outside number, read from the other side: how far inside its backswing the downswing comes."""
    if not c.path.get("dtl"):
        return no_path()
    value, belly, why = club_numbers(c, d)
    if why:
        return {"value": None, "vals": {"gate_reason": why}, "flags": {}, "why": why}
    r = d["rory"]["dtl"]
    vals = {"side_word": "outside" if value > 0 else "inside", "you_cm_signed": sgn_cm(value), "you_frac": frac(value),
            "rory_cm_signed": sgn_cm(r), "rory_frac": frac(r)}
    block = club_support(c, value, d["rule"]["threshold"])
    vals["gate_reason"] = block or ""
    b = belly if belly is not None else value
    vals["you2_cm_signed"], vals["you2_frac"] = sgn_cm(b), frac(b)
    rb = c.det["rory_extra"]["club_belly"]
    vals["rory2_cm_signed"], vals["rory2_frac"] = sgn_cm(rb), frac(rb)
    both("you", value, vals)
    both("rory", r, vals)
    ok, reason = c.camera_ok()
    vals["conf_text"] = ("Fairly sure: " + ("your side camera is off to the side, so we compare your downswing with your own backswing"
                                            if not ok else "the club path is traced from the side"))
    vals["camera_note"] = (reason + " Both halves are seen from the same spot, so the difference between them is less affected. "
                           if not ok else "")
    return {"value": value, "vals": vals, "flags": {}, "support_block": block, "close_call": bool(block and c.club_support.get("close_call")),
            "support": dict(c.club_support)}


def hands_phrase(x: float) -> str:
    if cm(x) < 1:
        return "directly under your shoulders"
    return f"{cm(x)} cm ({inch(cm(x))} in) {'out past' if x > 0 else 'back from'} your shoulders"


def club_kind(c) -> dict:
    """Long club (driver or wood) or iron, from the shaft's angle to the ground at address.

    With the hands at about the same height, a longer shaft sits flatter: a 37 in iron at 60 degrees
    puts the hands 0.81 m up, and a 45 in driver at that height lies at 45 degrees. The image angle is
    steepened by the side camera's angle (the horizontal part shrinks to cos(psi)), so it is corrected
    first. Thresholds: detectors.json club_type."""
    cfg = c.det["club_type"]
    cj = c.club.get("dtl")
    if not cj:
        return {"kind": None, "why": "the club was not tracked at address"}
    p1 = cj["events"].get("P1")
    f = next((x for x in cj["frames"] if x["i"] == p1), None)
    if not f or f.get("confidence") != "high":
        return {"kind": None, "why": "the club was not clear at address"}
    psi = np.radians(c.cam.get("deg") or 0.0)
    phi = float(np.degrees(np.arctan(abs(np.tan(np.radians(f["angle_deg"]))) * np.cos(psi))))
    kind = "long" if phi < cfg["long_below_deg"] else "iron" if phi > cfg["iron_above_deg"] else None
    return {"kind": kind, "shaft_deg": round(phi, 1),
            "why": None if kind else f"the shaft's {phi:.0f}° to the ground at address sits between an iron's and a driver's"}


def m_poor_setup_posture(c, view, d):
    """Address shape from body points, median of the still frames up to P1 (as render.py sets its address lines).

    At address the shoulders, hips, knees, ankles and hands all sit in the upright plane through the
    golfer toward the ball, so seen from psi off the target line every horizontal offset between them
    shrinks to cos(psi) and nothing leaks in from the target line: dividing image x offsets by
    cos(psi) gives what a camera straight behind would see. `recompute` does that for any angle
    (decide() runs it at the ends of the camera angle's band); the values shown are at the estimate."""
    tr, f1 = c.track["dtl"], c.found("dtl")["P1"]
    sl = slice(max(0, f1 - 4), f1 + 1)
    pt = lambda n: np.nanmedian(tr.p(n)[sl], 0)  # noqa: E731
    mid = lambda a, b: (pt(a) + pt(b)) / 2  # noqa: E731
    P = {"sho": mid("left_shoulder", "right_shoulder"), "hip": mid("left_hip", "right_hip"),
         "kn": mid("left_knee", "right_knee"), "hands": mid("left_wrist", "right_wrist"),
         "ear": np.nanmean([pt("left_ear"), pt("right_ear")], 0)}
    for s_ in ("left", "right"):
        for j in ("hip", "knee", "ankle"):
            P[f"{s_}_{j}"] = pt(f"{s_}_{j}")
    torso = c.ev["dtl"]["torso_px"]

    def angle(a, b, e):
        u, w = a - b, e - b
        return float(np.degrees(np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1))))

    def shape(psi: float) -> dict:
        x0 = P["hip"][0]
        Q = {k: np.array([x0 + (p[0] - x0) / np.cos(psi), p[1]]) for k, p in P.items()}
        bend = angle(Q["sho"], Q["hip"], Q["kn"])
        knee = float(np.mean([180 - angle(Q[f"{s_}_hip"], Q[f"{s_}_knee"], Q[f"{s_}_ankle"]) for s_ in ("left", "right")]))
        out = float((Q["hands"][0] - Q["sho"][0]) / torso)  # + = hands out toward the ball past the shoulders
        neck = angle(Q["hip"], Q["sho"], Q["ear"])  # 180 = head, neck and back in one line
        lean = float(np.degrees(np.arctan2(Q["sho"][0] - Q["hip"][0], -(Q["sho"][1] - Q["hip"][1]))))
        return {"bend_deg": bend, "knee_flex_deg": knee, "hands_out": out, "neck": neck, "lean": lean}

    deg = c.cam.get("deg")
    r = shape(np.radians(deg) if deg is not None else 0.0)
    ex = {p["reading"]: p["rory"] for p in d["rule"]["parts"]}
    vals = {"bend": round(r["bend_deg"]), "knee": round(r["knee_flex_deg"]), "rbend": round(ex["bend_deg"]),
            "rknee": round(ex["knee_flex_deg"]), "hands_phrase": hands_phrase(r["hands_out"]),
            "rhands_phrase": hands_phrase(ex["hands_out"]), "neck": round(180 - r["neck"]), "lean": round(abs(r["lean"])),
            "coach_lo": 135, "coach_hi": 140}
    readings = {k: r[k] for k in ("bend_deg", "knee_flex_deg", "hands_out")}
    # The hands-out line is set from irons (Rory, about a hand's width at the grip); no coach gives one for
    # a driver, where the longer shaft puts the hands further out. With a driver, or when the club type is
    # unclear, that part says nothing.
    ck = club_kind(c)
    vals["club_note"] = ""
    if ck["kind"] != "iron":
        readings.pop("hands_out")
        vals["club_note"] = (" With a driver the hands sit further out and no coach gives a number, so they are not judged."
                             if ck["kind"] == "long" else
                             f" We could not tell the club ({ck['why']}), so the hands are not judged.")
    return {"value": r["bend_deg"], "vals": vals, "flags": {}, "readings": readings, "club": ck,
            "recompute": lambda psi: {k: v for k, v in shape(psi).items() if k in readings}}


def m_early_extension(c, view, d):
    """Rearmost mask point at hip height at impact against the butt line set at address (render.py's rear_vs_line)."""
    n = c.bd["dtl"]
    x = (n.get("P7") or {}).get("rear_vs_line")
    if x is None:
        why = "The outline of your body could not be found at impact."
        return {"value": None, "vals": {}, "flags": {}, "why": why}
    p4 = (n.get("P4") or {}).get("rear_vs_line")
    vals = {"dir_word": "toward the ball" if x >= 0 else "away from the ball", "you_cm_signed": sgn_cm(x), "you_frac": frac(x),
            "p4_cm": cm(p4) if p4 is not None else "?", "rory_cm": cm(d["rory"]["dtl"])}
    both("you", x, vals)
    both("coach", d["rule"]["threshold"], vals)
    vals["rory_in"] = inch(vals["rory_cm"])
    return {"value": x, "vals": vals, "flags": {}}


MEASURE = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


# ------------------------------------------------------------------ decision

# Body points each check reads, at the check's positions ("head" = the face points).
READS = {
    "hip_slide": ["left_hip", "right_hip"],
    "feet_apart": ["left_ankle", "right_ankle"],
    "lead_arm_top": ["left_shoulder", "left_elbow", "left_wrist"],
    "head_drop": ["head"],
    "head_drift_top": ["head"],
    "hips_backswing": ["left_hip", "right_hip"],
    "hip_line_impact": ["left_hip", "right_hip"],
    "hands_behind_hips": ["left_wrist", "right_wrist", "left_hip", "right_hip"],
    "hips_toward_ball": ["right_hip"],
    "posture": ["left_hip", "right_hip", "left_shoulder", "right_shoulder"],
    "head_toward_ball": ["head"],
    "club_outside": ["left_wrist", "right_wrist", "left_hip", "right_hip"],
    "too_shallow_or_stuck": ["left_wrist", "right_wrist", "left_hip", "right_hip"],
    "takeaway_club_inside": ["left_wrist", "right_wrist"],
    "poor_setup_posture": ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
                           "left_ankle", "right_ankle", "left_wrist", "right_wrist"],
    "early_extension": ["left_hip", "right_hip"],
}


def weak_keypoints(c: Ctx, view: str, d: dict) -> str:
    """Why a reading that would flag can't be trusted: the body points behind it were weak.

    Only a flag is held back; a reading that doesn't flag is not made less true by weak points."""
    thr = c.det["quality_gate"]["keypoint_conf_min"]
    x, where = c.kp_conf(view, READS.get(d["id"], []), d["positions"][view])
    if x is not None and x < thr:
        return (f"The pose model was unsure where your {where} is in this video "
                f"(confidence {x:.2f}, below the {thr} needed to flag it).")
    return ""


def camera_dependent(d: dict, view: str) -> bool:
    return view == "dtl" and (d["rule"]["kind"] == "needs_camera" or bool(d["rule"].get("camera")))


def camera_band(c: Ctx, d: dict, res: dict) -> tuple[list, str]:
    """The reading corrected for the side camera's angle, at the ends of what the angle allows.

    A distance toward the ball seen from psi off the target line shrinks to cos(psi) of itself, and the
    same body point's movement along the target line leaks in at sin(psi). The leak bound per check
    (detectors.json camera_band.leak) is the largest such movement seen on the front clips; the angle
    is known to camera_band.yaw_error_deg. Returns the corrected readings at the band's ends (numbers,
    or readings dicts for flag_parts) and a plain sentence on what the angle does, or ([], reason)
    when the angle is unknown or too far off for a side view."""
    deg = c.cam.get("deg")
    if deg is None:
        return [], "We can't tell how your side camera is placed from this video."
    band = c.det["camera_band"]
    err = c.cam.get("uncertainty_deg") or band["yaw_error_deg"]
    if deg + err >= c.det["camera_gate"]["side_max_deg"]:
        return [], f"Your side camera is about {deg:.0f}° off the target line, too far round for a side view."
    angles = [np.radians(max(0.0, deg - err)), np.radians(deg + err)]
    if "recompute" in res:
        return [res["recompute"](a) for a in angles], ""
    v, leak = res["value"], band["leak"][d["id"]]
    ends = [(v + s * leak * np.sin(a)) / np.cos(a) for a in angles for s in (-1, 1)]
    return [min(ends), max(ends)], ""


def rule_verdict(c: Ctx, d: dict, view: str, res: dict, v, low: list) -> tuple[str, str]:
    """The decision rule on one reading `v` (a readings dict for flag_parts)."""
    kind = d["rule"]["kind"]
    r = d["rory"].get(view)
    cfg = c.det["unflagged"]
    if kind == "needs_camera":
        kind = "unflagged"
    if kind == "limits":
        return limits_verdict(c, d, view, res, v, low)
    if kind in ("flag_below", "flag_above", "flag_parts"):
        cam = d["rule"].get("camera")
        if cam == "front":
            ok, reason = c.front_ok()
            res["vals"]["camera_reason"] = reason
            if not ok:
                return "cant", reason
        if kind == "flag_parts":
            parts = [p for p in d["rule"]["parts"] if p["reading"] in v]  # a measure may drop a part it can't judge
            fired = [p["key"] for p in parts if (v[p["reading"]] > p["threshold"]) == (p["op"] == "above")]
            res["flags"] = {p["key"]: p["key"] in fired for p in parts}
            res["vals"]["faults"] = " and ".join(p["phrase"] for p in d["rule"]["parts"] if p["key"] in fired)
            fired = bool(fired)
        else:
            thr = d["rule"]["threshold"]
            fired = v < thr if kind == "flag_below" else v > thr
        if res.get("support_block"):
            return "cant", res["support_block"]
        if fired and low:
            return "cant", f"The timing of {', '.join(low)} is uncertain in this video."
        if fired:
            weak = weak_keypoints(c, view, d)
            if weak:
                return "cant", weak
        return ("work" if fired else "fine"), ""
    # unflagged
    if abs(r) < 1e-9:
        return "cant", ""
    ratio = abs(v) / abs(r)
    if ratio < d["rule"].get("same_side_min", cfg["same_side_min"]):
        return "fine", ""
    if v * r > 0 and ratio <= cfg["max_ratio"]:
        return "fine_rory", ""
    return "cant", ""


def limits_verdict(c: Ctx, d: dict, view: str, res: dict, v: float, low: list) -> tuple[str, str]:
    """rule.high / rule.low: past a side's threshold is Work (with the flagged rules' timing and keypoint
    gates), or Can't tell with the side's 'unsteady' reason when the pipeline can't reproduce Rory's own
    reading on that side. A side set to null is not a fault direction. Inside both thresholds the reading
    is Fine (Rory does it too) when it goes Rory's way at least same_side_min of his amount, else Fine."""
    r = d["rory"].get(view) or 0.0
    for side in ("high", "low"):
        s = d["rule"].get(side)
        if not s:
            continue
        thr = s["threshold"][view] if isinstance(s["threshold"], dict) else s["threshold"]
        if not (v > thr if side == "high" else v < thr):
            continue
        if s.get("unsteady"):
            return "cant", s["unsteady"]
        if low:
            return "cant", f"The timing of {', '.join(low)} is uncertain in this video."
        weak = weak_keypoints(c, view, d)
        if weak:
            return "cant", weak
        res["vals"]["fault_side"] = side
        return "work", ""
    same = d["rule"].get("same_side_min", c.det["unflagged"]["same_side_min"])
    # A clear move the other way from Rory's that is not a fault gets its own wording (rows.fine_other).
    other = abs(r) > 1e-9 and v * r < 0 and abs(v) >= same * abs(r)
    res["vals"]["_row"] = "fine_other" if other and "fine_other" in d["rows"] else None
    if abs(r) > 1e-9 and v * r > 0 and abs(v) >= same * abs(r):
        return "fine_rory", ""
    return "fine", ""


def decide(c: Ctx, d: dict, view: str, res: dict) -> tuple[str, str]:
    """(verdict, why)"""
    kind = d["rule"]["kind"]
    v = res.get("value")
    low = c.low_positions(view, d["positions"][view])
    res["vals"].setdefault("camera_reason", "")
    if kind == "info":
        return "cant", ""
    if v is None:
        return "cant", res.get("why", "not measurable in this video")
    if kind == "flag_parts":
        v = res["readings"]
    if not camera_dependent(d, view):
        return rule_verdict(c, d, view, res, v, low)
    ends, reason = camera_band(c, d, res)
    if not ends:
        res["vals"]["camera_reason"] = reason
        return "cant", reason
    out = [rule_verdict(c, d, view, res, e, low) for e in ends]
    deg = c.cam["deg"]
    err = c.cam.get("uncertainty_deg") or c.det["camera_band"]["yaw_error_deg"]
    how = "from the side clip alone" if "alone" in c.cam.get("how", "") else "from your two clips"
    verdicts = {o[0] for o in out}
    mid = res["recompute"](np.radians(deg)) if "recompute" in res else v / np.cos(np.radians(deg))
    at_mid = rule_verdict(c, d, view, res, mid, low)  # also leaves flags and faults as at the estimated angle
    if verdicts <= {"fine", "fine_rory"}:
        return at_mid if len(verdicts) > 1 else out[0]
    if len(verdicts) == 1 and (out[0][0] != "cant" or out[0][1] or at_mid[0] == "cant"):
        if out[0][0] == "cant" and not out[0][1]:
            res["vals"]["camera_reason"] = ("This check only ever says fine: the reading is neither small nor about "
                                            "Rory's, so it says no more.")
        return out[0]
    if any(o[0] == "cant" and o[1] for o in out):  # a timing or keypoint reason holds whatever the angle
        return next(o for o in out if o[0] == "cant" and o[1])
    if isinstance(ends[0], dict):
        span = ""
    else:
        span = f" At that angle the reading could be anywhere from {fmt_band(ends[0], d)} to {fmt_band(ends[1], d)},"
    reason = (f"Your side camera is about {deg:.0f}° off the target line (±{err:.0f}°, worked out {how})."
              f"{span} which is too wide a range to call.")
    res["vals"]["camera_reason"] = reason
    return "cant", reason


def fmt_band(x: float, d: dict) -> str:
    if "deg" in d["metric"] or "degrees" in d["metric"]:
        return f"{x:+.0f}°"
    return f"{sgn_cm(x)} cm"


def card_variant(slug, verdict):
    if not slug:
        return None
    p = CARDS / f"{slug}.json"
    if not p.exists():
        return None
    doc = json.loads(p.read_text())
    if verdict == "work" and "work" in doc:
        return "work"
    if verdict in ("fine", "fine_rory") and "fine" in doc:
        return "fine"
    return None


def fmt(t: str, vals: dict) -> str:
    class D(dict):
        def __missing__(self, k):
            return "?"
    return t.format_map(D(vals))


def run_detectors(c: Ctx) -> list[dict]:
    out = []
    for d in c.det["detectors"]:
        views = [v for v in d["views"] if v in c.vids]
        if not views:
            continue
        view = views[0]  # first listed view that exists (head drop prefers the side view)
        gone = c.missing(view, d["positions"][view])
        if gone:
            res = {"value": None, "vals": {}, "flags": {}, "why": f"{', '.join(gone)} could not be found in this "
                   f"{VIEW_NAME[view]} clip, so this can't be measured."}
        else:
            try:
                res = MEASURE[d["id"]](c, view, d)
            except Exception as e:  # noqa: BLE001 - a missing input is "can't tell", not a crash
                res = {"value": None, "vals": {}, "flags": {},
                       "why": f"The numbers this check needs are missing from this clip ({type(e).__name__}: {e})."}
        verdict, why = ("cant", res["why"]) if gone else decide(c, d, view, res)
        vals = res["vals"]
        rows = d["rows"]
        close = verdict == "cant" and res.get("close_call") and why == res.get("support_block")
        row = ((verdict == "fine" and vals.get("_row") and rows.get(vals["_row"])) or (close and rows.get("close"))
               or rows.get(verdict) or rows.get("cant"))
        detail = " ".join(fmt(row["d"], vals).split())
        low = c.low_positions(view, d["positions"][view])
        if low and verdict in ("fine", "fine_rory"):
            detail += f" The timing of {', '.join(low)} is approximate in this video."
        if verdict == "cant" and why and not row["d"].strip("{}_a-z") and not detail.strip():
            detail = why
        flagging = d["rule"]["kind"] in ("flag_below", "flag_above", "flag_parts", "limits")
        if verdict == "cant" and why and (gone or res.get("value") is None or (flagging and (low or "pose model" in why))):
            detail = why
        out.append({
            "id": d["id"], "group": d["group"], "view": view, "metric": d["metric"],
            "value": None if res.get("value") is None else round(float(res["value"]), 3),
            "rory": d["rory"].get(view), "rule": d["rule"], "slug": d["slug"],
            "verdict": verdict, "name": fmt(row["n"], vals), "detail": detail, **({"support": res["support"]} if res.get("support") else {}),
            **({"close_call": True} if close else {}),
            "positions": d["positions"][view], "positions_low": low,
            "card": card_variant(d["slug"], verdict), "vals": vals, "flags": res["flags"],
        })
    return out


# ------------------------------------------------------------------ media

def grab_frame(video: Path, n: int, dst: Path, width: int = 720):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return False
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return True


def make_media(c: Ctx, assets: Path, club_ok: bool) -> dict:
    """Copy or cut every file the page links. Returns the page's video modes.

    A video whose step didn't finish is left out of the modes, and the page shows less."""
    modes = {}
    cmpj = read_json(assets / "_cmp" / "compare.json") or {}
    for view, v in c.vids.items():
        src, bd = v.out / "breakdown.mp4", read_json(v.out / "breakdown.json")
        if not src.exists() or not bd:
            continue
        shutil.copy(src, assets / f"{view}_breakdown.mp4")
        at = {}
        for k in FREEZES:
            if k not in bd["freeze_last_output_frame"]:
                continue
            n = bd["freeze_last_output_frame"][k] - 10
            grab_frame(src, n, assets / f"{view}_{k}.jpg")
            at[k] = n
        body = {"you": {"src": f"assets/{view}_breakdown.mp4", "poster": f"assets/{view}_P1.jpg", "at": at}}
        cmp_video = (cmpj.get(view) or {}).get("video")
        if cmp_video and (assets / "_cmp" / f"sbs_{view}.mp4").exists():
            shutil.copy(assets / "_cmp" / f"sbs_{view}.mp4", assets / f"sbs_{view}.mp4")
            grab_frame(assets / f"sbs_{view}.mp4", 0, assets / f"sbs_{view}_poster.jpg", 1080)
            body["rory"] = {"src": f"assets/sbs_{view}.mp4", "poster": f"assets/sbs_{view}_poster.jpg",
                            "at": {k: n + 5 for k, n in cmp_video["holds"].items()}}
        modes[view] = {"body": body}
    for src in list((assets / "_cmp").glob("cmp_*.jpg")) + list((assets / "_club").glob("*club_P6.jpg")):
        shutil.copy(src, assets / src.name)
    clubdir = assets / "_club"
    fr = read_json(clubdir / "frames.json")
    if "dtl" in modes and club_ok and fr and fr.get("aligned", True):
        pdir = c.vids["dtl"].out / "club"
        shutil.copy(pdir / "path_auto.mp4", assets / "clubpath.mp4")
        grab_frame(assets / "clubpath.mp4", 0, assets / "clubpath_poster.jpg", 724)
        modes["dtl"]["club"] = {
            "you": {"src": "assets/clubpath.mp4", "poster": "assets/clubpath_poster.jpg", "at": fr["you_path_v2"]["at"]}}
        if "sbs" in fr:  # the side-by-side needs Rory's source clip
            shutil.copy(clubdir / "sbs_club_dtl.mp4", assets / "sbs_club_dtl.mp4")
            shutil.copy(clubdir / "poster_sbs.jpg", assets / "sbs_club_dtl_poster.jpg")
            modes["dtl"]["club"]["rory"] = {
                "src": "assets/sbs_club_dtl.mp4", "poster": "assets/sbs_club_dtl_poster.jpg", "at": fr["sbs"]["at"]}
    # P4 body points, front view (the lead-arm card's image)
    ev = c.found("fo")
    if "fo" in c.vids and "P4" in ev and c.track.get("fo") is not None:
        from . import stills
        v = c.vids["fo"]
        tr = c.track["fo"]
        box = stills.crop_box(tr, list(ev.values()), tr.meta["width"], tr.meta["height"])
        fr4 = read_frames(v.path, {ev["P4"]})
        img = stills.render(fr4[ev["P4"]], tr, ev["P4"], box, "")[40:]
        cv2.imwrite(str(assets / "p4_keypoints.jpg"), cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 86])
    return modes


def rory_drawn(assets: Path) -> dict:
    """Comparison pictures whose Rory panel was drawn from his body points -> where that moment
    of his swing is on YouTube."""
    out = {}
    for view, r in (read_json(assets / "_cmp" / "compare.json") or {}).items():
        for k, at in (r.get("drawn") or {}).items():
            out[f"cmp_{view}_{k}"] = at
    at = (read_json(assets / "_club" / "frames.json") or {}).get("drawn")
    if at:
        out["cmp_club_P6"] = at
    return out


# ------------------------------------------------------------------ build

def build(name: str, files: dict, vids: dict, assets: Path, cam: dict, timings: dict,
          failed: dict | None = None, slowed: dict | None = None, upload: dict | None = None,
          youtube_clips: bool = False) -> dict:
    det = json.loads(DETECTORS.read_text())
    c = Ctx(vids, assets, cam, det)
    checks = run_detectors(c)
    from . import upload_check
    upload_issues, upload_line = upload_check.apply(checks, upload or {}, det)
    club_ok = any(x["id"] == "club_outside" and x["value"] is not None for x in checks)
    try:
        modes = make_media(c, assets, club_ok)
    except Exception as e:  # noqa: BLE001 - the findings stand without the page's videos
        modes = {}
        failed = {**(failed or {}), "both.media": f"{type(e).__name__}: {e}"}
    from . import coach_moments
    coach = coach_moments.fetch(checks, assets, youtube=youtube_clips)
    zoom = {}
    for view, v in vids.items():
        bd = read_json(v.out / "breakdown.json")
        tr = c.track.get(view)
        if bd and tr is not None:
            x0, y0, x1, y1 = bd["crop"]
            zoom[view] = tr.meta["height"] / (y1 - y0)
    events, low, fps = {}, [], {}
    for view, v in vids.items():
        ev = c.ev.get(view)
        found = c.found(view)
        conf = (ev or {}).get("confidence") or {"level": {p: "low" for p in ALL_POSITIONS}, "notes": {}}
        fps[view] = (ev or {}).get("fps") or probe(v.path)["fps"]
        missing = [p for p in ALL_POSITIONS if p not in found]
        events[view] = {"frames": {p: found.get(p) for p in ALL_POSITIONS}, "confidence": conf,
                        "missing": missing,
                        "why_missing": (ev or {}).get("no_swing") or ("events step did not finish" if ev is None else None),
                        "partial_swing": bool((ev or {}).get("partial_swing"))}
        for p, lv in conf["level"].items():
            if lv == "low" and p in found:
                low.append({"view": view, "position": p, "note": conf["notes"].get(p, "")})
    counts = {k: sum(1 for x in checks if x["verdict"] == k) for k in ("work", "fine_rory", "fine", "cant")}
    counts["close"] = sum(1 for x in checks if x.get("close_call"))  # a subset of "cant": read clearly, too near the line
    first = next(iter(files.values()))
    when = datetime.fromtimestamp(first.stat().st_mtime)
    doc = {
        "name": name,
        "files": {k: p.name for k, p in files.items()},
        "date": when.strftime("%A, %-d %B %Y"),
        "fps": fps,
        "views": list(vids),
        "camera": cam,
        "camera_ok_deg": det["camera_ok_deg"],
        "zoom": {k: round(x, 2) for k, x in zoom.items()},
        "events": events,
        "low_confidence_positions": low,
        "steps_not_finished": failed or {},
        "slowed_down": {v: {k: s[k] for k in ("frames", "kept", "factor")} for v, s in (slowed or {}).items() if s["duplicated"]},
        "slow_motion": {v: sm for v in vids if (sm := upload_check.slow_motion(c.ev.get(v)))},
        "upload_check": {"line": upload_line, "issues": upload_issues},
        "modes": modes,
        "rory_drawn": rory_drawn(assets),
        "coach": coach,
        "counts": counts,
        "checks": checks,
        "timings": timings,
    }
    return json.loads(json.dumps(doc, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
