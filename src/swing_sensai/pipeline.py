"""From a front-view and a side-view phone video to a report page.

Writes out/reports/<name>/index.html (+ assets/) and findings.json. Either view alone also works:
the missing view's checks are left out, and checks that need both say so.

Before any measuring beyond pose and events, upload_check.py asks whether each clip can be read (side view,
setup found, a full swing through impact, normal speed, golfer in frame); a failure opens the report with
one line on what could not be seen and which checks that touches.

Steps (each cached under out/reports/<name>/work/<view>/, keyed by the input file's size and mtime,
so a re-run only does the report step):
  pose      RTMPose-x body + RTMW feet/hands            pose.py
  events    P1..P10 and how sure each is                events.py detect_auto (+ confidence here)
  metrics   body numbers at each position               metrics.py
  render    overlay breakdown video                     render.py, captions.py
  compare   stills + synced video against Rory          compare_pro.py (the video needs his source clips)
  club      SAM 2.1 club masks (side view)              club.py
  audit     automatic right/wrong/cant_see per frame    auto_audit.py
  path      rigid-club clubhead path, gated             club_path.py
  clubsbs   club path against Rory                      club_path_sbs.py (the video needs his source clip)
  camera    side camera's angle off the target line     camera.py (two clips' widths, or side_yaw: NLF address pass)
  report    detectors -> findings.json -> index.html    findings.py, report.py
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import events as events_mod
from .paths import DETECTORS, REPORTS
from .videos import BY_KEY, REFERENCE_KEY, Video
from .videos import register as register_video

VIEW_OF = {"front": "fo", "side": "dtl"}
VIEW_NAME = {"fo": "front", "dtl": "side"}
REFERENCE_NOTE = ("Rory's source clips are not downloaded, so his side of each comparison picture is drawn from his "
                  "measured body points and the side-by-side videos with him are left out. "
                  "Run scripts/fetch_reference.sh to add them.")


# ------------------------------------------------------------------ registration

def register(name: str, files: dict[str, Path]) -> tuple[dict[str, Video], dict[str, dict]]:
    """Video objects for the uploads, with their outputs under out/reports/<name>/work/<view>/.

    A clip slowed down by repeating frames is read from a collapsed copy (dedup.py), so every later
    step sees real motion; the second return value says what was collapsed, per view."""
    from . import dedup

    vids, slow = {}, {}
    for kind, path in files.items():
        view = VIEW_OF[kind]
        work = REPORTS / name / "work" / view
        path, slow[view] = dedup.prepare(path, work)
        vids[view] = register_video(Video(f"reports/{name}/work/{view}", path, view, work))
    return vids, slow


def fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"file": str(path), "size": st.st_size, "mtime": int(st.st_mtime)}


# ------------------------------------------------------------------ steps

class Skip(Exception):
    """A step that cannot run on this clip, with the plain-language reason for the report."""


class Timer:
    """Runs steps and times them. A step that fails or cannot run is recorded in `failed` and the
    pipeline goes on: later steps and the report treat what it would have made as missing."""

    def __init__(self, path: Path):
        self.path = path
        self.t = json.loads(path.read_text()) if path.exists() else {}
        self.failed: dict[str, str] = {}

    def run(self, view: str, step: str, outputs: list[Path], fn, after: tuple[str, ...] = ()):
        key = f"{view}.{step}"
        bad = [a for a in after if a in self.failed]
        if bad:
            self.failed[key] = f"not run: {bad[0]} did not finish"
            print(f"[{key}] skipped ({self.failed[key]})", flush=True)
            return
        if outputs and all(p.exists() for p in outputs):
            print(f"[{key}] cached")
            return
        t0 = time.time()
        print(f"[{key}] ...", flush=True)
        try:
            fn()
        except Skip as e:
            self.failed[key] = str(e)
            print(f"[{key}] skipped: {e}", flush=True)
            return
        except Exception as e:  # noqa: BLE001 - every step degrades; the reason goes in the report
            import traceback

            traceback.print_exc()
            self.failed[key] = f"{type(e).__name__}: {e}"
            print(f"[{key}] FAILED, continuing: {self.failed[key]}", flush=True)
            return
        self.t[key] = {"seconds": round(time.time() - t0, 1)}
        self.path.write_text(json.dumps(self.t, indent=1))
        print(f"[{key}] {self.t[key]['seconds']}s", flush=True)


def has_positions(v: Video, *names: str) -> list[str]:
    """Positions among `names` that event detection did not place (all of them if events.json is missing)."""
    p = v.out / "events.json"
    if not p.exists():
        return list(names)
    ev = json.loads(p.read_text())["events"]
    return [n for n in names if not ev.get(n)]


def need(v: Video, why: str, *names: str):
    miss = has_positions(v, *names)
    if miss:
        raise Skip(f"{why} needs {', '.join(miss)}, which was not found in the {VIEW_NAME[v.view]} clip")


ALL_POSITIONS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P10"]


def event_confidence(track, rtmw, res: dict) -> dict:
    """How far apart independent estimates of each position are, in seconds.

    P4 and P7 are re-found from each wrist alone (the detector uses the wrist midpoint);
    P1 from the hands alone against the grip-angle takeaway. Spread up to 2 frames at 24 fps
    is high; up to 7 (the widest seen in the four tuning clips, whose events were checked by hand) is
    medium; beyond that is low. Positions between anchors inherit the weaker end.

    A clip events.py strided n-fold because it plays n times slower than the tuning clips (events.detect_auto)
    is measured in reference frames: its windows are n times as many frames and its spreads count 1/n,
    so a slow-motion clip's wrists hovering at the top for many frames is not read as disagreement."""
    from .kp import smooth

    n = res.get("stride") or 1
    fps = track.fps if n == 1 else events_mod.REF_FPS * n
    ev = {k: e["frame"] for k, e in res["events"].items() if e}
    notes = {}
    lw, rw = smooth(track.p("left_wrist"), 3), smooth(track.p("right_wrist"), 3)
    hands = smooth(track.hands(), 3)

    def spread_frames(frames):
        return (max(frames) - min(frames)) / fps

    def apart(sec):
        txt = f"{sec * fps:.0f} frames apart"
        return txt if n == 1 else txt + f" ({sec * fps / n:.0f} at normal-clip tempo; the clip plays {n}x slower)"

    def level(sec, sane=True):
        if not sane:
            return "low"
        return "high" if sec <= 2 / 24 + 1e-9 else "medium" if sec <= 7 / 24 + 1e-9 else "low"

    conf = {}
    T = len(hands)
    if "P4" in ev:
        w = range(max(0, ev["P4"] - int(0.5 * fps)), min(T, ev["P4"] + int(0.5 * fps) + 1))
        fr = [ev["P4"]] + [w.start + int(np.nanargmin(a[w.start:w.stop, 1])) for a in (lw, rw)]
        s = spread_frames(fr)
        top_ok = res["candidate_swings"] and max(c["top_height_torso"] for c in res["candidate_swings"]) >= 0.5
        conf["P4"] = level(s, bool(top_ok))
        notes["P4"] = f"top found by the wrist midpoint and each wrist alone: {apart(s)}"
    if "P7" in ev:
        w = range(max(0, ev["P7"] - int(0.33 * fps)), min(T, ev["P7"] + int(0.33 * fps) + 1))
        fr = [ev["P7"]] + [w.start + int(np.nanargmax(a[w.start:w.stop, 1])) for a in (lw, rw)]
        s = spread_frames(fr)
        sane = res.get("impact_hand_dist_to_address_torso", 0) <= 0.6
        conf["P7"] = level(s, sane)
        notes["P7"] = f"impact found by the wrist midpoint and each wrist alone: {apart(s)}"
        if not sane:
            notes["P7"] += "; hands are far from where they started at impact"
    if "P1" in ev:
        s = abs(ev["P1"] - (res.get("p1_by_hands") or ev["P1"])) / fps
        conf["P1"] = level(s)
        notes["P1"] = f"address from the hands and from the club grip: {apart(s)}"
    order = {"high": 2, "medium": 1, "low": 0}
    for k in ALL_POSITIONS:
        if k not in ev:
            conf[k] = "low"
            notes[k] = res.get("no_swing") or "not found in this clip"

    def weaker(*ks):
        return min((conf[k] for k in ks if k in conf), key=order.get, default="low")

    if "P1" in ev and res.get("p1_note"):
        conf["P1"] = min(conf["P1"], "medium", key=order.get)
        notes["P1"] = res["p1_note"]
    if "P4" in ev and res.get("partial_swing") and T - 1 - ev["P4"] <= 3:
        conf["P4"] = "low"
        notes["P4"] = "the clip ends at the top, so it can't be seen whether the hands keep rising"
    for k in ev:
        if T - 1 - ev[k] <= 1:
            conf[k] = "low"
            notes[k] = "the clip ends here, so the movement after this position can't be checked"
    for k, srcs in (("P2", ("P1", "P4")), ("P3", ("P1", "P4")), ("P5", ("P4", "P7")), ("P6", ("P4", "P7")),
                    ("P8", ("P7",)), ("P10", ("P7",))):
        if k in ev:
            conf[k] = weaker(*srcs)
    if len(res["candidate_swings"]) > 1:
        notes["swings"] = f"{len(res['candidate_swings'])} swings found in the clip; the one with the highest top was used"
    return {"level": conf, "notes": notes}


def step_pose(v: Video):
    from . import pose

    if not (v.out / "keypoints_rtmpose.json").exists():
        pose.process(v, "rtmpose", "rtmpose")
    elif not (v.out / "keypoints.json").exists():
        shutil.copy(v.out / "keypoints_rtmpose.json", v.out / "keypoints.json")
    if not (v.out / "keypoints_rtmw.json").exists():
        pose.process(v, "rtmw", None)


def step_events(v: Video):
    from . import events
    from .kp import load

    track = load(v.out / "keypoints.json")
    rtmw = load(v.out / "keypoints_rtmw.json")
    res = events.detect_auto(track, rtmw)
    res["confidence"] = event_confidence(track, rtmw, res)
    (v.out / "events.json").write_text(json.dumps(res, indent=2))


def step_metrics(v: Video):
    from . import metrics
    from .kp import load

    need(v, "body measurements", "P1")
    ev = json.loads((v.out / "events.json").read_text())
    res = metrics.measure(load(v.out / "keypoints.json"), ev)
    (v.out / "metrics.json").write_text(json.dumps(res, indent=2))


def step_render(v: Video):
    from . import render

    need(v, "the overlay video", "P1", "P4")
    render.render(v.key)


def step_compare(vids: dict[str, Video], assets: Path):
    from . import compare_pro as C

    C.OUT = assets / "_cmp"
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.PAIRS = {view: (v.key, REFERENCE_KEY[view]) for view, v in vids.items()}
    for v in vids.values():
        C.WHO[v.key] = "You"
    report = {}
    for view, keys in C.PAIRS.items():
        try:
            need(vids[view], "the side-by-side with Rory", "P1", "P4")
            clips = {k: C.prepare(k) for k in keys}
            nums = {k: C.numbers(k, clips[k][1]) for k in keys}
            drawn = C.still_pair(view, clips)
            report[view] = {"numbers": nums, "events": {k: clips[k][1].ev for k in keys}, "drawn": drawn}
            if all(clips[k][0].available for k in keys):
                report[view]["video"] = C.synced_video(view, clips)
        except Exception as e:  # noqa: BLE001 - one view failing must not take the other's comparison with it
            print(f"[compare {view}] {type(e).__name__}: {e}", flush=True)
            report[view] = {"error": str(e) if isinstance(e, Skip) else f"{type(e).__name__}: {e}"}
    (C.OUT / "compare.json").write_text(json.dumps(report, indent=2))
    if all("error" in r for r in report.values()):
        raise Skip("; ".join(f"{VIEW_NAME[k]}: {r['error']}" for k, r in report.items()))


def step_club(v: Video):
    from . import club

    need(v, "the club path", "P1", "P2", "P4", "P6", "P7")
    club.analyse(v.key)


def step_audit(v: Video):
    from . import auto_audit

    auto_audit.build(v.key)


def step_path(v: Video):
    from . import club_path as cp

    if not json.loads((v.out / "club" / "club.json").read_text()).get("plane"):
        raise Skip("the club's swing plane could not be fitted from this clip (club hidden or too blurred)")
    cp.CLEAN = True
    cp.HIDE_INFERRED = True
    cp.run(v.key, video=True, audit_file="audit_auto.json", tag="path_auto", gate=True)


def step_clubsbs(v: Video, assets: Path):
    from . import club_path_sbs as S

    S.main(keys=(v.key, REFERENCE_KEY["dtl"]), out_dir=assets / "_club", tag="path_auto", label="You",
           hide_inferred=True)


def camera_off_line(vids: dict[str, Video]) -> dict:
    """Side camera yaw from body widths against the front clip (camera.py's width-ratio cue), or, with
    the side clip alone, against the golfer's own 3D proportions (camera.side_yaw); and how square the
    front clip looks against Rory's front widths (upload_check.width_share)."""
    from . import camera, upload_check

    det = json.loads(DETECTORS.read_text())
    front = {}
    if "fo" in vids:
        front = {"front_width_share": upload_check.width_share(vids["fo"], det)}
    if "dtl" not in vids:
        return {"deg": None, "how": "no side clip", **front}
    if has_positions(vids["dtl"], "P1"):
        return {"deg": None, "how": "no setup position found in the side clip", **front}
    if "fo" not in vids or has_positions(vids["fo"], "P1"):
        return {**camera.side_yaw(vids["dtl"], det), **front}

    fo, dtl = camera.width_ratios(vids["fo"]), camera.width_ratios(vids["dtl"])
    per = {j: float(np.degrees(np.arcsin(min(1.0, dtl[j] / fo[j])))) for j in fo}
    return {"deg": round(float(np.median(list(per.values()))), 1),
            "by_segment": {j: round(x, 1) for j, x in per.items()},
            "how": "body widths in the side clip against the front clip, front taken as square", **front}


# ------------------------------------------------------------------ main

def run(front: Path | None, side: Path | None, name: str | None = None, youtube_clips: bool = False) -> Path:
    """Analyse one swing filmed from the front and/or the side; returns the report page.

    youtube_clips: lesson moments play as YouTube embeds instead of clips cut from the coaching store."""
    files = {k: p.expanduser().resolve() for k, p in (("front", front), ("side", side)) if p}
    if not files:
        raise ValueError("give a front and/or a side video")
    for p in files.values():
        if not p.exists():
            raise FileNotFoundError(p)
    name = name or "_".join(p.stem for p in files.values())[:60]
    root = REPORTS / name
    work, assets = root / "work", root / "assets"
    work.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    # A changed input invalidates that view's cache (before register, which writes into it).
    fp_path = work / "inputs.json"
    old = json.loads(fp_path.read_text()) if fp_path.exists() else {}
    new = {k: fingerprint(p) for k, p in files.items()}
    for kind, view in VIEW_OF.items():
        if kind in new and old.get(kind) != new[kind] and (work / view).exists():
            print(f"{kind}: input changed, clearing its cache")
            shutil.rmtree(work / view)
            shutil.rmtree(assets, ignore_errors=True)
            assets.mkdir(parents=True, exist_ok=True)
    fp_path.write_text(json.dumps(new, indent=1))
    vids, slow = register(name, files)
    for view, s in slow.items():
        if s["duplicated"]:
            print(f"{VIEW_NAME[view]}: slowed-down clip, {s['frames']} frames collapsed to {s['kept']} (x{s['factor']})")
    ref_clip = {view: BY_KEY[REFERENCE_KEY[view]].available for view in vids}

    T = Timer(work / "timings.json")
    t_all = time.time()
    for view, v in vids.items():
        o = v.out
        T.run(view, "pose", [o / "keypoints.json", o / "keypoints_rtmw.json"], lambda v=v: step_pose(v))
        T.run(view, "events", [], lambda v=v: step_events(v), after=(f"{view}.pose",))  # instant, so never cached
    from . import upload_check

    det = json.loads(DETECTORS.read_text())
    upload = upload_check.run(vids, slow, det)
    (work / "upload_check.json").write_text(json.dumps(upload, indent=1))
    for view, issues in upload.items():
        for it in issues:
            print(f"[upload check] {VIEW_NAME[view]}: could not see {it['what']} ({it['because']})")
    for view, v in vids.items():
        o = v.out
        T.run(view, "metrics", [], lambda v=v: step_metrics(v), after=(f"{view}.events",))
        T.run(view, "render", [o / "breakdown.mp4", o / "breakdown.json"], lambda v=v: step_render(v),
              after=(f"{view}.events",))
    T.run("both", "compare", [assets / "_cmp" / "compare.json"] + [assets / "_cmp" / f"sbs_{view}.mp4" for view in vids if ref_clip[view]],
          lambda: step_compare(vids, assets), after=tuple(f"{view}.events" for view in vids))
    if "dtl" in vids:
        v = vids["dtl"]
        c = v.out / "club"
        T.run("dtl", "club", [c / "club.json", c / "masks.npz"], lambda: step_club(v), after=("dtl.events",))
        T.run("dtl", "audit", [c / "audit_auto.json"], lambda: step_audit(v), after=("dtl.club",))
        T.run("dtl", "path", [c / "path_auto.json", c / "path_auto.mp4"], lambda: step_path(v), after=("dtl.audit",))
        sbs = [assets / "_club" / "sbs_club_dtl.mp4"] if ref_clip["dtl"] else []
        T.run("dtl", "clubsbs", [assets / "_club" / "frames.json", assets / "_club" / "cmp_club_P6.jpg"] + sbs,
              lambda: step_clubsbs(v, assets), after=("dtl.path",))

    try:
        cam = camera_off_line(vids)
    except Exception as e:  # noqa: BLE001
        cam = {"deg": None, "how": f"not worked out: {type(e).__name__}: {e}"}
    (work / "camera.json").write_text(json.dumps(cam, indent=1))

    from . import findings, report

    t0 = time.time()
    doc = findings.build(name, files, vids, assets, cam, T.t, T.failed, slow, upload, youtube_clips)
    if not all(ref_clip.values()):
        doc["reference_note"] = REFERENCE_NOTE
    (root / "findings.json").write_text(json.dumps(doc, indent=1))
    page = report.write(root, doc)
    T.t["both.report"] = {"seconds": round(time.time() - t0, 1)}
    T.t["last_run_wall_seconds"] = round(time.time() - t_all, 1)
    (work / "timings.json").write_text(json.dumps(T.t, indent=1))
    work_cards = [c["id"] for c in doc["checks"] if c.get("card") == "work"]
    print(f"\nreport: {page}\nWork on this: {work_cards or 'nothing'}")
    return page
