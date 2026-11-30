"""Upload check: can each clip be read at all? Run before any measuring step (analyze.py).

Product rule: the best result comes from a clear side view of one full swing at normal speed.
Five questions per clip (the view question applies to the view the clip was given as):

  side_view   the body looks the right way round for the view (width over leg length, camera_gate)
  setup       a setup position (P1) was found
  full_swing  the swing runs through impact (no swing, or the clip ends before impact, fails). "The clip
              ends" is said only when it does: no more than a quarter second at normal-clip tempo
              after the last position found, or the hands still moving in the last frames. Otherwise
              the clip runs on and the position simply could not be placed, and the failure says that.
  speed       the clip was not slowed down by repeating frames (dedup.py collapsed it). Genuine
              slow motion (events.detect_auto's tempo) is not a failure: positions are found at the
              clip's tempo, and the report says how much slower than real speed it plays.
  in_frame    head, ankles and the shoulder, hip and knee points stay clear of the frame edge, P1 to P7

A failure says what could not be seen and carries the checks it touches:
  mode "all"   those checks can't be read: they say can't tell, whatever the numbers said
  mode "hold"  those checks may still say fine, but a flag is held back
apply() turns the failures into check changes and one plain opening line for the report; the rest of
the report is built as usual from whatever can be read. Thresholds: detectors.json camera_gate, upload.
"""

from __future__ import annotations

import json

import numpy as np

from .kp import HEAD, load

VIEW_NAME = {"fo": "front", "dtl": "side"}
BODY = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle"]


def width_share(v, det: dict) -> float | None:
    """Shoulder and hip width over leg length at address, as a share of Rory's front-view value."""
    from . import camera

    try:
        r = camera.width_ratios(v)
    except Exception:  # noqa: BLE001 - no setup position or no keypoints: the view can't be judged
        return None
    ref = det["camera_gate"]["rory_front_width_over_leg"]
    return float(np.median([r[j] / ref[j] for j in ("shoulder", "hip")]))


def cut_off_edges(v, ev: dict, margin: float) -> list[str]:
    """Edges ('top', 'bottom', 'side') the golfer's head or body points touch between P1 and P7."""
    tr = load(v.out / "keypoints.json")
    W, H = tr.meta["width"], tr.meta["height"]
    found = {k: e["frame"] for k, e in ev["events"].items() if e}
    f0 = found["P1"]
    f1 = found.get("P7", max(found.values()))
    sl = slice(f0, f1 + 1)
    top = np.nanmin(np.stack([tr.p(h)[sl, 1] for h in HEAD]))
    bottom = np.nanmax(np.stack([tr.p(n)[sl, 1] for n in ("left_ankle", "right_ankle")]))
    xs = np.stack([tr.p(n)[sl, 0] for n in BODY])
    edges = []
    if top < margin * H:
        edges.append("top")
    if bottom > (1 - margin) * H:
        edges.append("bottom")
    if np.nanmin(xs) < margin * W or np.nanmax(xs) > (1 - margin) * W:
        edges.append("side")
    return edges


def clip_ends_after(v, ev: dict, last: int) -> bool:
    """Whether the clip really stops soon after frame `last`: a quarter second or less at normal-clip
    tempo after it, or the hands still moving over the final frames."""
    from .events import REF_FPS, STILL_SPEED
    from .kp import smooth

    n = ev.get("stride") or 1
    T = ev["n_frames"]
    if T - 1 - last <= 0.25 * REF_FPS * n:
        return True
    tr = load(v.out / "keypoints.json")
    hands = smooth(tr.hands(), 3)
    tail = hands[-max(3, n * 3):]
    sp = np.linalg.norm(np.diff(tail, axis=0), axis=1) / n / ev["torso_px"]
    return bool(np.nanmedian(sp) >= STILL_SPEED)


def slow_motion(ev: dict | None) -> dict | None:
    """How much slower than real speed the clip plays, from its backswing time (events.detect_auto)."""
    t = (ev or {}).get("tempo") or {}
    if not t.get("slow_factor") or t["slow_factor"] < 1.5:
        return None
    return {"slow_factor": t["slow_factor"], "range": t["slow_factor_range"], "stride": t["stride"],
            "backswing_s": t["backswing_s"]}


def check_view(view: str, v, ev: dict | None, slow: dict, det: dict) -> list[dict]:
    """The failures for one clip (empty when it passes)."""
    gate = det["camera_gate"]
    found = {} if not ev else {k: e["frame"] for k, e in ev["events"].items() if e}
    out = []

    if "P1" in found:
        share = width_share(v, det)
        if share is not None:
            if view == "dtl" and np.degrees(np.arcsin(min(1.0, share))) > gate["side_max_deg"]:
                out.append({"id": "side_view", "mode": "all", "scope": "view",
                            "what": "a side-on view of you", "because": "it looks filmed from the front"})
            if view == "fo" and share < gate["front_min_share"]:
                out.append({"id": "front_view", "mode": "all", "scope": "view",
                            "what": "a front-on view of you", "because": "it looks filmed from the side"})
    if "P1" not in found:
        out.append({"id": "setup", "mode": "all", "scope": "view",
                    "what": "your setup position", "because": "no still moment before the club moves was found"})
    elif not {"P4", "P7"} <= set(found) or (
            ev["confidence"]["level"].get("P7") == "low" and "clip ends" in ev["confidence"]["notes"].get("P7", "")):
        missing = [p for p in ("P4", "P7") if p not in found]
        if not missing:
            because = "the clip ends right at impact"
        elif clip_ends_after(v, ev, max(found.values())):
            because = "the clip ends before impact"
        else:
            because = (f"the clip runs on after {max(found, key=found.get)}, but {' and '.join(missing)} "
                       "could not be placed in it")
        out.append({"id": "full_swing", "mode": "all", "scope": "positions",
                    "positions": [p for p in ("P4", "P5", "P6", "P7", "P8", "P10") if p not in found] or ["P7"],
                    "what": "the swing through impact", "because": because})
    if slow.get("duplicated"):
        out.append({"id": "speed", "mode": "hold", "scope": "groups", "groups": det["upload"]["club_groups"],
                    "what": "the swing at normal speed", "because": "it is slowed down by repeated frames, which can bend the traced club"})
    if "P1" in found:
        edges = cut_off_edges(v, ev, det["upload"]["edge_margin"])
        if edges:
            part = {"top": "your head", "bottom": "your feet", "side": "your sides"}
            out.append({"id": "in_frame", "mode": "hold", "scope": "edges", "edges": edges,
                        "what": "all of you in the frame", "because": " and ".join(part[e] for e in edges) + " reach the edge"})
    return out


def run(vids: dict, slow: dict, det: dict) -> dict:
    """{view: [failures]}, with the checks that passed implied by their absence."""
    res = {}
    for view, v in vids.items():
        p = v.out / "events.json"
        ev = json.loads(p.read_text()) if p.exists() else None
        res[view] = check_view(view, v, ev, slow.get(view, {}), det)
    return res


def _scope_ids(issue: dict, view: str, checks: list[dict], det: dict) -> list[str]:
    rows = [c for c in checks if c["view"] == view and c["rule"]["kind"] != "info"]
    if issue["scope"] == "view":
        return [c["id"] for c in rows]
    if issue["scope"] == "positions":
        return [c["id"] for c in rows if set(c["positions"]) & set(issue["positions"])]
    if issue["scope"] == "groups":
        return [c["id"] for c in rows if c["group"] in issue["groups"]]
    ids = {i for e in issue["edges"] for i in det["upload"]["edge_checks"][e]}
    return [c["id"] for c in rows if c["id"] in ids]


def apply(checks: list[dict], upload: dict, det: dict) -> tuple[list[dict], str | None]:
    """Change the checks the failures touch (in place) and write the opening line."""
    label = {d["id"]: d["label"] for d in det["detectors"]}
    rows = {d["id"]: d["rows"] for d in det["detectors"]}
    by_id = {c["id"]: c for c in checks}
    sentences, record = [], []
    for view, issues in upload.items():
        if not issues:
            continue
        hit = {"all": [], "hold": []}
        for it in issues:
            it["affects"] = _scope_ids(it, view, checks, det)
            for cid in it["affects"]:
                c = by_id[cid]
                if it["mode"] == "all" and (c["verdict"] != "cant" or c.get("close_call")):
                    c.pop("close_call", None)
                    c["verdict"], c["card"] = "cant", None
                    c["name"] = rows[cid]["cant"]["n"].format_map(_Blank())
                    c["detail"] = f"We couldn't see {it['what']} ({it['because']})."
                elif it["mode"] == "hold" and c["verdict"] == "work":
                    c["verdict"], c["card"] = "cant", None
                    c["name"] = rows[cid]["cant"]["n"].format_map(_Blank())
                    c["detail"] = f"This would be flagged, but we couldn't see {it['what']} ({it['because']}), so it is held back."
                if cid not in hit[it["mode"]]:
                    hit[it["mode"]].append(cid)
            record.append({"view": view, **{k: v for k, v in it.items() if k != "scope"}})
        what = _join([it["what"] for it in issues])
        because = "; ".join(it["because"] for it in issues)
        parts = []
        if hit["all"]:
            parts.append(_join([label[i] for i in hit["all"]], 5) + " can't be read")
        held = [i for i in hit["hold"] if i not in hit["all"]]
        if held:
            parts.append(_join([label[i] for i in held], 5) + " can only come out fine, never as something to work on")
        effect = " and ".join(parts) if parts else "nothing else changes"
        sentences.append(f"We couldn't see {what} in your {VIEW_NAME[view]} clip ({because}), so {effect}")
    return record, ("; ".join(sentences) + ".") if sentences else None


class _Blank(dict):
    def __missing__(self, k):
        return "?"


def _join(items: list[str], limit: int | None = None) -> str:
    if limit and len(items) > limit:
        items = items[:limit] + [f"{len(items) - limit} more"]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
