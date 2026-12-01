"""Rebuild the reference swing's data in reference/ from Rory McIlroy's source clips.

    ./scripts/fetch_reference.sh
    uv run python tools/build_reference.py                  # every step
    uv run python tools/build_reference.py metrics numbers  # some steps

Inputs checked by eye, kept as they are:
  reference/<key>/events.json       swing positions P1..P10; on the slow-motion front clip the
                                    detector misses address and impact, so those were set by eye
  reference/rory_dtl/club/events.json  the club study's positions (P2 and P6 moved by eye)
  reference/rory_dtl/club/audit.json   which frames show the clubhead clearly
Everything else is derived from them with the code the pipeline runs on an upload:
  pose     keypoints.json, keypoints_rtmw.json        (pose.py)
  metrics  metrics.json                               (metrics.py)
  numbers  numbers.json, the breakdown captions' side, and anchors.json, the address lines
           from the person masks (render.measured_clip), so Rory can be drawn without his footage
  club     club/club.json, club/path_v2.json          (club.py, club_path.py; side view only)
Footage-derived images and caches written along the way (frames, masks, boxes) are gitignored.
"""

from __future__ import annotations

import json
import sys

from swing_sensai import club, club_path, metrics, pose, render
from swing_sensai.kp import load
from swing_sensai.videos import REFERENCE_VIDEOS

STEPS = ("pose", "metrics", "numbers", "club")


def build(steps: tuple[str, ...]) -> None:
    for v in REFERENCE_VIDEOS:
        if not v.available:
            sys.exit(f"{v.path} is missing: run scripts/fetch_reference.sh first")
        if "pose" in steps:
            pose.process(v, "rtmpose", "rtmpose")
            pose.process(v, "rtmw", None)
        if "metrics" in steps:
            events = json.loads((v.out / "events.json").read_text())
            doc = metrics.measure(load(v.out / "keypoints.json"), events)
            (v.out / "metrics.json").write_text(json.dumps(doc, indent=2))
        if "numbers" in steps:
            clip = render.measured_clip(v.key)[1]
            (v.out / "numbers.json").write_text(json.dumps(clip.numbers, indent=1))
            (v.out / "anchors.json").write_text(json.dumps(clip.anchors, indent=1))
        if "club" in steps and v.view == "dtl":
            club.analyse(v.key)
            club_path.run(v.key, audit_file="audit.json", tag="path_v2")
        print(f"{v.key}: {', '.join(steps)} done")


if __name__ == "__main__":
    asked = tuple(sys.argv[1:]) or STEPS
    unknown = set(asked) - set(STEPS)
    if unknown:
        sys.exit(f"unknown step(s) {', '.join(sorted(unknown))}; steps are {', '.join(STEPS)}")
    build(asked)
