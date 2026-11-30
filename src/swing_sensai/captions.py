"""Plain-language captions for the swing positions (render.py, compare_pro.py).

A caption is a short position name plus one or two lines saying what to notice,
in words. Each line compares the golfer with their own setup, and with the model
swing when one is given. At most one number per caption, in cm or degrees.

Inputs are render.py's `Clip.numbers[k]` dicts: distances in torso lengths at
address (torso is taken as about 50 cm), directions as in metrics.py. Wording
follows the measurement: a difference below the tolerances here is "about the
same", never a verdict.
"""

from __future__ import annotations

TORSO_CM = 50
NAMES = {"P1": "Setup", "P2": "Takeaway", "P4": "Top", "P6": "Downswing",
         "P7": "Impact", "P10": "Finish"}

MOVE = 0.07  # head / hip shift smaller than this reads as "still where it started"
CLOSE = 0.12  # P2: still counts as close to the setup position
SAME = 0.06  # two clips differ by less than this in torso units: "like Rory's"
LINE = 0.06  # rear within this of the dashed butt line counts as on it


def about_cm(v: float) -> str:
    return f"about {max(1, round(abs(v) * TORSO_CM))} cm"


def versus(a: float, r: float) -> str:
    """How an amount a (same direction as r, both beyond MOVE) compares with r."""
    q = a / r
    if q >= 1.15:
        return "more than"
    if q >= 0.85:
        return "about as much as"
    if q >= 0.6:
        return "a little less than"
    return "less than"


def elbow_state(deg: float) -> str:
    return "nearly straight" if deg >= 155 else "slightly bent" if deg >= 140 else "quite bent"


def height_phrase(dy: float) -> str:
    if abs(dy) < MOVE:
        return "about as high as at setup"
    return "higher than at setup" if dy > 0 else "lower than at setup"


def head_height(m, r) -> str:
    dy = m["head_dy"]
    if abs(dy) < MOVE:
        s = "Head stays about as high as at setup"
    else:
        what = ("higher" if dy > 0 else "lower") + " than at setup"
        s = f"Head is {about_cm(dy)} {what}"
    if r is None:
        return s + "."
    rdy = r["head_dy"]
    if abs(dy - rdy) < SAME:
        return s + ", like Rory's."
    if dy * rdy > 0 and abs(dy) >= MOVE and abs(rdy) >= MOVE:
        way = "higher" if dy > 0 else "lower"
        return s + (f"; Rory's is {way} still." if abs(rdy) > abs(dy)
                    else f"; Rory's is not as {'high' if dy > 0 else 'low'}.")
    return s + f"; Rory's is {height_phrase(rdy)}."


def fo_hips(m, r) -> str:
    pd = m["pelvis_dx"]
    if abs(pd) < MOVE:
        s = "Hips are still near where they started"
        if r is not None and abs(r["pelvis_dx"]) < MOVE:
            return s + ", like Rory's."
        return s + "."
    s = "Hips have moved " + ("toward" if pd > 0 else "away from") + " the target"
    if r is None:
        return s + "."
    rpd = r["pelvis_dx"]
    if abs(rpd) < MOVE:
        return s + "; Rory's have barely moved."
    if pd * rpd < 0:
        return s + f"; Rory's moved {'toward' if rpd > 0 else 'away from'} it."
    return s + f", {versus(abs(pd), abs(rpd))} Rory's."


def fo_head_slide(m, r) -> str:
    dx = m["head_dx"]
    if abs(dx) < MOVE:
        s = "Head is still close to where it started"
        if r is not None and abs(r["head_dx"]) < MOVE:
            return s + ", like Rory's."
        return s + "."
    way = "toward" if dx > 0 else "away from"
    s = f"Head has slid {about_cm(dx)} {way} the target"
    if r is None:
        return s + "."
    rdx = r["head_dx"]
    if abs(rdx) < MOVE:
        return s + "; Rory's has barely moved."
    if dx * rdx > 0 and abs(dx - rdx) < SAME:
        return s + ", like Rory's."
    return s + f"; Rory's moved {'toward' if rdx > 0 else 'away from'} it."


def fo_arm(m, r) -> str | None:
    e = m.get("lead_elbow")
    if e is None:
        return None
    s = elbow_state(e)
    if r is None or r.get("lead_elbow") is None:
        return f"Lead arm is {s}."
    rs = elbow_state(r["lead_elbow"])
    return f"Lead arm is {s}, like Rory's." if s == rs else f"Lead arm is {s}; Rory's is {rs}."


def rear(m, r) -> str | None:
    rv = m.get("rear_vs_line")
    if rv is None:
        return None
    if abs(rv) < LINE:
        s = "Rear is still on the dashed line"
    elif rv > 0:
        s = ("Rear has moved a little off the dashed line toward the ball" if rv < 0.12
             else "Rear has moved off the dashed line toward the ball")
    else:
        s = "Rear has moved behind the dashed line"
    if r is None or r.get("rear_vs_line") is None:
        return s + "."
    rr = r["rear_vs_line"]
    if abs(rv) < LINE and abs(rr) < LINE:
        return s + ", like Rory's."
    if abs(rr) < LINE:
        return s + "; Rory's is still on it."
    if rv * rr > 0 and abs(rv - rr) < SAME:
        return s + ", like Rory's."
    return s + f"; Rory's has moved {'toward the ball' if rr > 0 else 'behind it'}."


def spine(m, m1) -> str:
    d = m["spine"] - m1["spine"]
    if abs(d) < 4:
        return "Back angle is about the same as at setup."
    return "Back is more upright than at setup." if d < 0 else "Back is bent over more than at setup."


def lead_leg(m, r) -> str:
    s = "Lead leg is nearly straight" if m["lead_knee"] < 12 else "Lead knee is still bent"
    if r is not None and (m["lead_knee"] < 12) == (r["lead_knee"] < 12):
        return s + ", like Rory's."
    return s + "."


def finish_head(m, r) -> str:
    """Head height at the finish: direction only, the pose is far from setup."""
    s = "Head is " + height_phrase(m["head_dy"])
    if r is None:
        return s + "."
    rh = height_phrase(r["head_dy"])
    return s + (", as in Rory's finish." if rh == height_phrase(m["head_dy"]) else f"; Rory's is {rh}.")


def lines_fo(k: str, m: dict, m1: dict, r: dict | None, r1: dict | None) -> list[str]:
    if k == "P1":
        out = ["Your starting position. The white dashed lines mark it."]
        if r1 is not None and m["stance"] < 0.8 * r1["stance"]:
            out.append("Your feet are closer together than Rory's.")
        return out
    if k == "P2":
        if all(abs(m[n]) < CLOSE for n in ("head_dx", "head_dy", "pelvis_dx")):
            same = r is not None and all(abs(r[n]) < CLOSE for n in ("head_dx", "head_dy", "pelvis_dx"))
            return ["Head and hips are still close to where they started" + (", like Rory's." if same else ".")]
        return [fo_head_slide(m, r), fo_hips(m, r)]
    if k == "P4":
        return [x for x in (fo_arm(m, r), fo_head_slide(m, r)) if x]
    if k in ("P6", "P7"):
        return [fo_hips(m, r), head_height(m, r)]
    # P10
    return [fo_hips(m, r), finish_head(m, r)]


def lines_dtl(k: str, m: dict, m1: dict, r: dict | None, r1: dict | None) -> list[str]:
    if k == "P1":
        return ["Your starting position. The white dashed lines mark your head and rear."]
    if k == "P2":
        if abs(m["head_dx"]) < CLOSE and abs(m["head_dy"]) < CLOSE and abs(m["rear_vs_line"] or 0) < LINE:
            same = (r is not None and abs(r["head_dx"]) < CLOSE and abs(r["head_dy"]) < CLOSE
                    and abs(r["rear_vs_line"] or 0) < LINE)
            return ["Head and rear are still close to where they started" + (", like Rory's." if same else ".")]
        return [head_height(m, None), rear(m, r)]
    if k == "P4":
        return [x for x in (spine(m, m1), rear(m, r)) if x]
    if k in ("P6", "P7"):
        return [x for x in (head_height(m, r), rear(m, r)) if x]
    return [finish_head(m, r), lead_leg(m, r)]


def build(view: str, k: str, numbers: dict, ref: dict | None = None) -> tuple[str, str, list[str]]:
    """(position name, P tag, lines). `ref` is the model swing's numbers, or None."""
    f = lines_fo if view == "fo" else lines_dtl
    if k not in numbers or "P1" not in numbers or (ref is not None and (k not in ref or "P1" not in ref)):
        return NAMES[k], k, []  # a position that wasn't placed has no numbers to describe
    lines = f(k, numbers[k], numbers["P1"], None if ref is None else ref[k],
              None if ref is None else ref["P1"])
    return NAMES[k], k, lines


def summary(view: str, numbers: dict, ref: dict | None = None) -> tuple[list[str], str]:
    """Four plain lines for the end card, plus a small note on how far to trust them."""
    f = lines_fo if view == "fo" else lines_dtl
    r = (lambda k: None) if ref is None else (lambda k: ref[k])

    def at(when: str, k: str, i: int) -> str | None:
        if k not in numbers or "P1" not in numbers or (ref is not None and (k not in ref or "P1" not in ref)):
            return None
        ls = f(k, numbers[k], numbers["P1"], r(k), None if ref is None else ref["P1"])
        return None if i >= len(ls) else f"{when}, {ls[i][0].lower()}{ls[i][1:]}"

    if view == "fo":
        picks = [("At the top", "P4", 0), ("At the top", "P4", 1), ("At impact", "P7", 0), ("At impact", "P7", 1)]
        note = "Distances use your shoulder-to-hip length as about 50 cm."
    else:
        picks = [("At the top", "P4", 0), ("At impact", "P7", 0), ("At impact", "P7", 1), ("At the finish", "P10", 1)]
        note = ("Your side camera is about 30\u00b0 off straight behind you, so treat side-view "
                "movements as rough. Distances use your shoulder-to-hip length as about 50 cm.")
    return [x for x in (at(*p) for p in picks) if x], note
