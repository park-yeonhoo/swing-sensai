"""Automatic club-path audit: the right / wrong / cant_see mark per frame that club_path.py
used to read from an agent's by-eye audit.json, built from signals we already have.

Per frame P1..P7 (club.json from club.py, SAM masks, pose hands):
  0. head located but no shaft line (head-only blob, or shaft pointing at the camera) -> right
     unless over the club-length bound in 4 or the leave-one-out check in 5 rejects it
  1. no detection or low confidence                  -> cant_see (blur, hidden, off frame)
  2. mask truncated or head jumps (club.py reasons)   -> wrong (the head was lost)
  3. smear: mask much wider than the clear frames', or barely elongated -> cant_see
  4. hands-to-head longer than the club can be (L0 is the 98th percentile of the clear
     frames' hands-to-head length; the club is rigid)              -> wrong
  5. club_path's own leave-one-out residual: hide the frame (head and shaft), refit from the
     neighbours, and ask where they say the head is. Over LOO_TORSO and the worst within two
     captures either side -> wrong. Repeated with those frames removed (a bad frame spoils its
     neighbours' predictions, so they are judged again without it) until stable.
     The first and last captures have nothing on one side and are not judged.
A head outside the frame is reported in the note as "above the top edge of the frame", which
club_path reads as a bound on the head position.
"""

from __future__ import annotations

import json

import numpy as np

from . import club
from . import club_path as cp

LOO_TORSO = 0.2
SMEAR_WIDTH = 2.0  # x the median mask width of the confident frames
SMEAR_ELONG = 4.0
MAX_ITER = 15


def _frame_marks(clip, per: dict, ids: list[int], hands: np.ndarray) -> dict:
    T = clip.torso
    conf = [per[i] for i in ids if per[i].get("confidence") == "high" and per[i].get("head")]
    w_med = float(np.median([f["width_px"] for f in conf])) if conf else 8.0
    d_all = [np.linalg.norm(np.array(per[i]["head"]) - hands[i]) for i in ids
             if per[i].get("confidence") == "high" and per[i].get("head")]
    L0 = float(np.percentile(d_all, 98)) if d_all else 2.5 * T
    out = {}
    for i in ids:
        f = per.get(i, {})
        reason = (f.get("reason") or f.get("head_reason") or "")
        conf_ = f.get("confidence")
        head = f.get("head")
        top = False
        if "outside the frame" in reason or "not found" in reason:
            top = True
        if f.get("head_ok") and head:
            # Head located but no usable shaft line (club.py): only the length bound applies.
            if np.linalg.norm(np.array(head) - hands[i]) > 1.08 * L0:
                out[i] = ("wrong", "hands-to-head longer than the club", False)
            else:
                out[i] = ("right", "", False)
        elif conf_ == "none" and not head:
            out[i] = ("cant_see", reason or "no club found", top)
        elif conf_ == "low":
            out[i] = ("cant_see", "low confidence (motion blur)", False)
        elif "suddenly much shorter" in reason or "jumps away" in reason:
            out[i] = ("wrong", reason, False)
        elif not head:
            out[i] = ("cant_see", f.get("head_reason") or "head not located", top)
        elif f.get("width_px", 0) > SMEAR_WIDTH * w_med and f.get("elongation", 99) < SMEAR_ELONG * 2:
            out[i] = ("cant_see", "club smeared by motion blur", False)
        elif f.get("elongation", 99) < SMEAR_ELONG:
            out[i] = ("cant_see", "mask not line-shaped", False)
        elif np.linalg.norm(np.array(head) - hands[i]) > 1.08 * L0:
            out[i] = ("wrong", "hands-to-head longer than the club", False)
        else:
            out[i] = ("right", "", False)
    return out


def build(key: str) -> dict:
    clip = club.load_clip(key)
    doc = json.loads((clip.out / "club.json").read_text())
    per = {f["i"]: f for f in doc["frames"]}
    p1, p4, p7 = clip.ev("P1"), clip.ev("P4"), clip.ev("P7")
    ids = [i for i in range(p1, p7 + 1) if i in per]
    hands = clip.track.hands()
    marks = _frame_marks(clip, per, ids, hands)

    stage = {i: m[0] for i, m in marks.items()}
    loo: dict[int, float] = {}
    for _ in range(MAX_ITER):
        _write(clip, per, ids, marks, stage, p4, loo, "audit_auto_tmp.json")
        d = cp.load(key, "audit_auto_tmp.json")
        hs, L0 = cp.hands_spline(d), cp.shaft_length(d)
        changed = False
        cl = cp.clear_caps(d)
        if len(cl) < 5:
            break
        first, last = cl[0].g, cl[-1].g
        err = {}
        for c in cl:
            if c.g in (first, last):
                continue
            P = cp.fit(d, hide_head={c.g}, hide_shaft={c.g}, hs=hs, L0=L0)
            err[c.g] = e = float(np.linalg.norm(P.at(c.t)[0] - c.head) / d.torso)
            for i in c.frames:
                loo[i] = round(e, 3)
        # Reject only the worst frame of each run: one bad detection drags its neighbours'
        # predictions off too, and they are judged again once it is gone.
        order = [c.g for c in cl]
        for k, c in enumerate(cl):
            e = err.get(c.g)
            if e is None or e <= LOO_TORSO:
                continue
            if any(err.get(g, 0) > e for g in order[max(0, k - 2): k + 3]):
                continue
            for i in c.frames:
                if i not in marks:
                    continue
                stage[i] = "wrong"
                marks[i] = ("wrong", f"leave-one-out error {e:.2f} torso", marks[i][2])
            changed = True
        if not changed:
            break
    (clip.out / "audit_auto_tmp.json").unlink(missing_ok=True)
    return _write(clip, per, ids, marks, stage, p4, loo, "audit_auto.json")


def _write(clip, per, ids, marks, stage, p4, loo, name):
    frames = []
    for i in ids:
        note = marks[i][1] if stage[i] == marks[i][0] else "leave-one-out outlier"
        if stage[i] != "right" and marks[i][2]:
            note = "head above the top edge of the frame (auto): " + note
        frames.append({"frame": i, "segment": "backswing" if i <= p4 else "downswing",
                       "mark": stage[i], "note": note, "loo_torso": loo.get(i)})
    cnt = {"backswing": {}, "downswing": {}}
    for f in frames:
        cnt[f["segment"]][f["mark"]] = cnt[f["segment"]].get(f["mark"], 0) + 1
    doc = {"video": clip.key, "how": __doc__.split("\n\n")[0], "counts": cnt, "frames": frames}
    (clip.out / name).write_text(json.dumps(doc, indent=1))
    return doc
