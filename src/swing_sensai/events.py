"""Swing positions (P1..P10) from the hand trajectory. No ML.

Hands = midpoint of the two wrists, so a left/right label swap by the pose model
does not move them. Heights are measured against the golfer's own hips and
shoulders in the same frame and scaled by torso length, so camera distance and
the camera's tilt matter less than raw pixels.

A full swing is: still hands low (address) -> hands rise above the shoulders
(top) -> hands fall back near the address spot (impact) -> hands rise again and
settle (finish). Waggles never take the hands above the shoulders, so they are
skipped; if there are several full swings, the one whose top is highest wins.

  P1  address: last still frame before the takeaway. The clubhead starts back
      a few frames before the hands move, so when RTMW hand points exist the
      lead hand's grip angle (wrist root -> middle knuckle) is used too: it
      rotates with the club from the first frame of the takeaway.
  P2  hands have covered 20% of their address-to-top rise (shaft parallel).
      "Hands at hip height" fired 2-5 frames early in every clip.
  P3  hands first reach shoulder height on the way back (lead-arm-parallel proxy)
      (P2..P8 hip/shoulder heights are the lines at address, held fixed)
  P4  top: hands highest before the downswing
  P5  lead arm (shoulder -> wrist) back down to horizontal. Hand height fired
      during a pause at the top, where the hands sink slowly before the
      downswing starts; the arm angle does not reach horizontal until it does.
  P6  hands within 3% of their address-to-top rise from address height
      (shaft parallel on the way down). Hip height fired 2-5 frames early.
      Many golfers (often with a driver) return their hands higher than at
      address; then "address height" is the lowest point of the downswing
      arc, so the 3% is measured from there instead.
  P7  impact: hands at the bottom of their arc during the downswing
  P8  hands back up to hip height after impact
  P10 finish: hands first reach (within 0.1 torso) their highest point after P8
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .kp import Track, smooth

STILL_SPEED = 0.012  # torso lengths per frame (~0.3 torso/s at 24 fps)
STILL_RUN = 5  # frames
P2_RISE = 0.20  # fraction of the address-to-top hand rise
P6_RISE = 0.03
POSITIONS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10"]
GRIP_TURN_DEG = 3.0  # lead-hand grip rotation that marks the takeaway
LOW_BAND = 0.03  # torso lengths: hand heights this close to the lowest before the top count as "still low"

# Tempo. Every per-frame number above was tuned on the four tuning clips (24 fps phone slow motion). Their
# hands take 14-15 frames to fall from 80% to 20% of the top-to-bottom height in the downswing; how many
# frames another clip takes says how much slower (in frames) it plays, whatever its frame rate or slow-
# motion factor, and needs no speed threshold to measure. A clip taking 1.5x as many frames or more is
# strided back to the tuning clips' tempo (detect_strided).
REF_FALL_FRAMES = 14.0
TRUE_BACKSWING_S = (0.7, 0.95, 1.2)  # real-speed backswing, takeaway to top: low, typical, high


def grip_angle(rtmw) -> np.ndarray:
    v = rtmw.p("left_middle_mcp") - rtmw.p("left_hand_root")
    return smooth(np.degrees(np.arctan2(v[:, 0], v[:, 1])), 3)


def takeaway_by_grip(rtmw, p1_hands: int, p2: int) -> int:
    """Last frame before the lead-hand grip starts rotating for good."""
    a = grip_angle(rtmw)
    base = np.nanmedian(a[max(0, p1_hands - 10): max(1, p1_hands - 2)])
    turned = np.abs(a - base) > GRIP_TURN_DEG
    for g in range(max(1, p1_hands - 10), p2):
        if np.all(turned[g: g + 4]):
            return min(p1_hands, g - 1)
    return p1_hands


def first_true(mask: np.ndarray, start: int, stop: int) -> int | None:
    for i in range(start, stop):
        if mask[i]:
            return i
    return None


def no_swing(track, T: int, why: str) -> dict:
    """Nothing placed: every position None, so every check says it can't tell."""
    return {
        "video": track.meta["video"], "view": track.meta["view"], "backend": track.meta["backend"],
        "fps": track.fps, "events": {k: None for k in POSITIONS}, "partial_swing": False,
        "p1_note": None, "n_frames": int(T), "no_swing": f"no full swing found: {why}",
        "candidate_swings": [], "impact_hand_dist_to_address_torso": None,
        "torso_px": round(float(np.nanmedian(np.linalg.norm(
            track.mid("left_shoulder", "right_shoulder") - track.mid("left_hip", "right_hip"), axis=1))), 1),
        "p1_by_hands": None,
    }


def detect(track, rtmw=None) -> dict:
    hands = smooth(track.hands(), 3)
    hip = smooth(track.mid("left_hip", "right_hip"), 5)
    sho = smooth(track.mid("left_shoulder", "right_shoulder"), 5)
    torso = np.nanmedian(np.linalg.norm(sho - hip, axis=1))

    # Height above hips, in torso lengths; 0 = hip height, 1 = shoulder height.
    h = (hip[:, 1] - hands[:, 1]) / torso
    h_sho = (hip[:, 1] - sho[:, 1]) / torso
    speed = np.r_[0, np.linalg.norm(np.diff(hands, axis=0), axis=1)] / torso
    speed = smooth(speed, 3)
    T = len(h)

    high = h > h_sho  # hands above the shoulder line
    # Runs of "high" frames.
    runs, i = [], 0
    while i < T:
        if high[i]:
            j = i
            while j + 1 < T and high[j + 1]:
                j += 1
            if j - i >= 1:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    # A swing = a high run (backswing top) followed by a high run (finish),
    # with a dip in between where the hands drop below the hips (impact zone).
    swings = []
    for (a0, a1), (b0, b1) in pairwise(runs):
        dip = a1 + int(np.argmin(h[a1: b0 + 1]))
        if h[dip] > 0.3:  # never dropped near the hips: not a downswing
            continue
        top = a0 + int(np.argmax(h[a0: a1 + 1]))
        swings.append({"top": top, "dip": dip, "finish_run": (b0, b1),
                       "top_h": float(h[top])})
    partial = False
    if not swings and runs:
        # Clip ends before the finish (or the downswing): the highest run is the best guess at the
        # top, and whatever follows it is used only if the hands do come back down.
        a0, a1 = max(runs, key=lambda r: h[r[0]: r[1] + 1].max())
        top = a0 + int(np.argmax(h[a0: a1 + 1]))
        tail = h[a1:]
        dip = a1 + int(np.argmin(tail))
        swings.append({"top": top, "dip": dip if h[dip] <= 0.3 else None, "finish_run": None,
                       "top_h": float(h[top])})
        partial = True
    if not swings:
        return no_swing(track, T, "hands never rise above the shoulders")
    sw = max(swings, key=lambda s: s["top_h"])
    p4 = sw["top"]

    # P1: walk back from the top to the lowest hand point, then back again while
    # the hands keep moving; address is where they were last still.
    lo0 = max(0, p4 - 4 * int(track.fps))
    low = lo0 + int(np.nanargmin(h[lo0: p4 + 1]))
    p1 = low
    k = low
    p1_note = None
    while k > STILL_RUN:
        if np.all(speed[k - STILL_RUN: k + 1] < STILL_SPEED):
            p1 = k
            break
        k -= 1
    else:
        # Fewer than STILL_RUN frames before the takeaway: address is the still stretch at the start
        # of the clip, if there is one.
        still = 0
        while still + 1 < min(low, T - 1) and speed[still + 1] < STILL_SPEED:
            still += 1
        p1 = still if still >= 2 else None
        p1_note = ("clip starts within a few frames of the takeaway: address is the first still frames"
                   if p1 is not None else "hands are already moving in the first frames: address is not in the clip")
    if p1 is not None:
        # Hands resting at one height for a second or more put the lowest frame anywhere in the rest;
        # address is the end of it, so carry on while they stay still and that low.
        while p1 + 1 < p4 and speed[p1 + 1] < STILL_SPEED and h[p1 + 1] <= h[low] + LOW_BAND:
            p1 += 1
    ref = 0 if p1 is None else p1
    addr = hands[ref]

    # From here on, heights are against the hip and shoulder lines as they were
    # at address. The body's own lines move during the swing (hips rise and
    # turn through impact), which made "hands at hip height" fire too early
    # after impact when measured against the moving hip.
    h = (hip[ref, 1] - hands[:, 1]) / torso
    h_sho = np.full(T, (hip[ref, 1] - sho[ref, 1]) / torso)

    with np.errstate(divide="ignore", invalid="ignore"):
        rise = (hands[ref, 1] - hands[:, 1]) / (hands[ref, 1] - hands[p4, 1])
    p2 = first_true(rise >= P2_RISE, ref + 1, p4 + 1) if p1 is not None else None
    p3 = first_true(h >= h_sho, ref + 1, p4 + 1) if p1 is not None else None
    arm = smooth(track.p("left_wrist"), 3) - smooth(track.p("left_shoulder"), 3)
    arm_from_down = np.degrees(np.arctan2(np.abs(arm[:, 0]), arm[:, 1]))
    p5 = first_true(arm_from_down <= 90, p4 + 1, T)
    p6 = None
    if p1 is not None:
        a6 = (p5 or p4) + 1
        # Two seconds at the tuning clips' tempo after the top is past impact in every clip (their downswings take
        # 36-40 frames), and the follow-through only raises the hands again.
        b6 = min(p4 + 2 * int(track.fps), T)
        bottom = float(np.nanmin(rise[a6:b6])) if b6 > a6 else np.nan
        p6 = first_true(rise <= max(P6_RISE, bottom + P6_RISE), a6, b6) if np.isfinite(bottom) else None
    # Impact: closest to the address spot between P6 and the next rise to hip height.
    p7 = p8 = p10 = None
    d_addr = np.linalg.norm(hands - addr, axis=1) / torso
    if p6 is not None:
        # Hands that come back above the hip line by P6 (see P6) must rise clearly past where they
        # were at P6 before the search stops.
        search_end = first_true(h >= max(0.0, h[p6] + 0.05), p6 + 1, T) or min(T, p4 + 2 * int(track.fps))
        win = range(p6, min(search_end, T - 1) + 1)
        # Bottom of the hand arc. "Closest to the address spot" ran 2-4 frames late
        # because the hands come back ~0.15 torso further out (DTL) / further
        # forward (FO) than where they started.
        p7 = max(win, key=lambda i: hands[i, 1])
        # Hands that are already at hip height at impact (see P6) must first rise past it.
        p8 = first_true(h >= max(0.0, h[p7] + 0.05), p7 + 1, T)
        # Finish: hands first get within 0.1 torso of their highest point after
        # impact. "First still frame" drifted 1 s late on slow finishes where the
        # club keeps sinking behind the head after the body has stopped.
        a = (p8 or p7) + 1
        b = min(T, a + 3 * int(track.fps))
        if b > a and sw["finish_run"] is not None:
            p10 = first_true(h >= np.nanmax(h[a:b]) - 0.1, a, b)

    p1_hands = p1
    if rtmw is not None and p1 is not None and p2 is not None:
        p1 = takeaway_by_grip(rtmw, p1_hands, p2)

    ev = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6,
          "P7": p7, "P8": p8, "P10": p10}
    return {
        "video": track.meta["video"], "view": track.meta["view"],
        "backend": track.meta["backend"], "fps": track.fps,
        "events": {k: (None if v is None else {"frame": int(v), "t": round(v / track.fps, 3)})
                   for k, v in ev.items()},
        "partial_swing": partial, "p1_note": p1_note, "n_frames": int(T),
        "candidate_swings": [{"top": s["top"], "dip": s["dip"],
                              "top_height_torso": round(s["top_h"], 2)} for s in swings],
        "impact_hand_dist_to_address_torso": None if p7 is None else round(float(d_addr[p7]), 3),
        "torso_px": round(float(torso), 1),
        "p1_by_hands": None if p1_hands is None else int(p1_hands),
    }


REF_FPS = 24.0  # frame rate of the tuning clips


def subsample(track, n: int):
    """Every n-th frame, labelled at the tuning clips' frame rate.

    The thresholds above are per frame and were tuned on the 24 fps tuning clips.
    A slow-motion pro clip is strided so its downswing spans about as many
    frames as theirs do; detection then runs unchanged on the strided track."""
    if track is None:
        return None
    return Track(dict(track.meta, fps=REF_FPS), track.names, track.xy[::n], track.conf[::n])


def detect_strided(track, rtmw, n: int) -> dict:
    res = detect(subsample(track, n), subsample(rtmw, n))
    hands = smooth(track.hands(), 3)
    T = len(hands)
    for k, e in res["events"].items():
        if not e:
            continue
        f = e["frame"] * n
        lo, hi = max(0, f - n), min(T, f + n + 1)
        if k == "P4":  # highest hands, back at full rate
            f = lo + int(np.argmin(hands[lo:hi, 1]))
        elif k == "P7":  # bottom of the hand arc
            f = lo + int(np.argmax(hands[lo:hi, 1]))
        res["events"][k] = {"frame": int(f), "t": round(f / track.fps, 3)}
    res["fps"], res["stride"], res["n_frames"] = track.fps, n, T
    if res["p1_by_hands"] is not None:
        res["p1_by_hands"] *= n
    for c in res["candidate_swings"]:
        c["top"] *= n
        if c["dip"] is not None:
            c["dip"] *= n
    return res


def fall_frames(track, res: dict) -> int | None:
    """Frames the hands take to fall from 80% to 20% of the top-to-bottom height in the downswing.

    Read from the candidate swing's top and dip, which come from hand heights alone, so it does not
    depend on any per-frame speed threshold."""
    sw = [c for c in res["candidate_swings"] if c["dip"] is not None]
    if not sw:
        return None
    c = max(sw, key=lambda c: c["top_height_torso"])
    hands = smooth(track.hands(), 3)
    hip = smooth(track.mid("left_hip", "right_hip"), 5)
    sho = smooth(track.mid("left_shoulder", "right_shoulder"), 5)
    h = (hip[:, 1] - hands[:, 1]) / np.nanmedian(np.linalg.norm(sho - hip, axis=1))
    top, dip = c["top"], c["dip"]
    lo, r = h[dip], h[top] - h[dip]
    if not r > 0:
        return None
    a = max(i for i in range(top, dip + 1) if h[i] >= lo + 0.8 * r)
    b = next(i for i in range(a, dip + 1) if h[i] <= lo + 0.2 * r)
    return b - a


def detect_auto(track, rtmw=None) -> dict:
    """detect(), strided first when the clip plays much slower than the tuning clips (see REF_FALL_FRAMES).

    Also says how much slower than real speed the clip plays, from the takeaway-to-top time against
    a real backswing (TRUE_BACKSWING_S); every frame window and threshold is in reference frames, i.e.
    original frames divided by the stride."""
    res = detect(track, rtmw)
    ff = fall_frames(track, res)
    n = max(1, int(round(ff / REF_FALL_FRAMES))) if ff else 1
    if n >= 2:
        res = detect_strided(track, rtmw, n)
    ev = {k: e["frame"] for k, e in res["events"].items() if e}
    tempo = {"fall_frames": ff, "ref_fall_frames": REF_FALL_FRAMES, "stride": n}
    if "P1" in ev and "P4" in ev:
        bs = (ev["P4"] - ev["P1"]) / track.fps
        lo, mid, hi = TRUE_BACKSWING_S
        tempo.update({"backswing_s": round(bs, 2), "slow_factor": round(bs / mid, 1),
                      "slow_factor_range": [round(bs / hi, 1), round(bs / lo, 1)]})
    res["tempo"] = tempo
    res.setdefault("stride", 1)
    return res
