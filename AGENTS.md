# AGENTS.md

Swing SensAI, an AI golf swing coach: phone video of a swing in, an HTML coach's report out. Body pose (RTMPose via
rtmlib), club tracking (SAM 2.1) and the side camera's angle feed fault detectors; each check says
*Work on this*, *Fine*, *Fine (Rory does it too)* or *Can't tell*, explained from a cited fault catalogue.
Lesson clips come from the user's own TwelveLabs Jockey store, when one is set.

## Architecture

`sensai analyze` (cli.py) calls `pipeline.run`, which runs these steps per view, each cached under
`out/reports/<name>/work/<view>/` and keyed by the input file. A step that can't run records a plain
reason and the rest go on.

| Step | Module | Output |
|---|---|---|
| slow-motion collapse | dedup.py | a clip of distinct frames |
| pose | pose.py | keypoints.json (RTMPose), keypoints_rtmw.json |
| events | events.py | P1..P10 frames and how sure each is |
| upload check | upload_check.py | what could not be seen, for the report's first line |
| metrics | metrics.py | body numbers at each position |
| render | render.py, captions.py | breakdown.mp4 with lines set at address |
| compare | compare_pro.py | stills against Rory (his side drawn from his body points without his clips); synced video needs his clips |
| club, audit, path | club.py, auto_audit.py, club_path.py | SAM masks, per-frame audit, gated clubhead path |
| clubsbs | club_path_sbs.py | path chips; P6 still against Rory (drawn without his clip); side-by-side video if his clip is there |
| camera | camera.py, pose3d.py | side camera's angle off the target line |
| report | findings.py, report.py | findings.json and index.html |

Data lives at the repo root and is found through `paths.py` only: `detectors.json` (one entry per
check), `catalogue/faults/` (30 cited faults, schema in `catalogue/SCHEMA.md`), `cards/` (report copy),
`templates/`, `reference/` (Rory's measured swing) and `models/` (weights, gitignored).

## Commands

```bash
uv sync && ./scripts/fetch_models.sh                 # setup
uv run sensai analyze --side S.mp4 [--front F.mp4] [--name N] [--youtube-clips]  # YouTube players, no cut coaching footage
uv run pytest                                        # golden tests of findings.decide; seconds, no models
uv run ruff check .
./scripts/fetch_reference.sh                         # Rory's clips: photo stills and side-by-side videos
```

## Invariants

- Claims come only from the cited catalogue and `cards/`, never from search results. Jockey search
  picks which lesson clip to play; it never writes a sentence in the report.
- *Can't tell* beats guessing. A missing position, weak keypoints (`quality_gate`), uncertain timing or
  an unusable camera turns a flag into *Can't tell* with the reason in plain words. Never loosen a gate
  to get a verdict.
- Side-view distances depend on the camera angle. Camera-dependent checks (`rule.camera`) are judged at
  both ends of the angle's uncertainty band (`camera_band`) and answer only when both ends agree.
- A drawn trace is verified frame by frame before it is trusted: auto_audit.py marks every club frame
  right, wrong or can't-see, and club_path.py draws and measures only the stretches clear frames support.
- No footage in git: uploads, Rory's clips and frames drawn from them are gitignored. Never commit an API
  key; the store id and `TL_API_KEY` come from the environment.

## Adding a detector

1. Add an entry to `detectors.json` `detectors`: `id`, `views`, `positions` per view, `metric`, `rory`
   (his value, measured on `reference/`), `rule` (`flag_above`, `flag_below`, `flag_parts`, `limits`,
   `unflagged` or `info`, with a `basis` saying where each number comes from), `rows` (copy per verdict)
   and `slug` (the catalogue fault it cites; the fault must exist in `catalogue/faults/`).
2. Write `m_<id>(c, view, d)` in findings.py returning `{"value", "vals", "flags"}` (or `"why"` when it
   can't measure); `MEASURE` finds it by name. List the body points it reads in `READS`.
3. For a side-view distance, set `rule.camera` and give `camera_band.leak[<id>]`.
4. Add hand-worked rows to `tests/test_decide.py`, then run the pipeline on a clip and read the card.

## Regenerating the reference data

`reference/rory_{fo,dtl}` is Rory McIlroy's swing measured by this pipeline. Event frames
(`events.json`, `club/events.json`) and the club audit (`club/audit.json`) were checked by eye and are
inputs; everything else is derived:

```bash
./scripts/fetch_reference.sh
uv run python tools/build_reference.py                 # pose, metrics, numbers, club
```

If his numbers change, re-derive the `rory` values and Rory-relative thresholds in `detectors.json`.
