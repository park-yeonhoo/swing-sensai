# Swing SensAI

**An AI golf swing coach: one phone video in, a coach's breakdown out.** It finds what to fix in your swing, explains why, compares you with a tour pro, and plays the lessons that fix it. The lessons come from your own coaching library through [TwelveLabs Jockey](https://www.twelvelabs.io/jockey).

<p align="center">
  <img src="docs/assets/demo.gif" width="300" alt="A side-view swing, the lines drawn on it, and the report's verdict">
  &nbsp;&nbsp;
  <img src="docs/assets/report_card.png" width="300" alt="A report card: club comes down outside its backswing, about 41 cm, with the coach's explanation">
</p>

<p align="center"><b><a href="https://park-yeonhoo.github.io/swing-sensai/">See a full sample report →</a></b></p>

## Quickstart

With a coding agent (Claude Code, Codex, Cursor and others), paste this:

```text
Fetch and follow https://raw.githubusercontent.com/park-yeonhoo/swing-sensai/main/docs/agent-setup.md to set me up with Swing SensAI.
```

It walks through the install, your first report, the optional lesson clips and connecting Jockey to your agent. By hand:

```bash
uv sync
./scripts/fetch_models.sh
uv run sensai analyze --side swing_side.mp4 --name my_swing
```

Open `out/reports/my_swing/index.html`. Add `--front swing_front.mp4` for the front-view checks. Without Rory's clips his side of each comparison picture is drawn from his measured body points; for photos and the side-by-side videos, also run `./scripts/fetch_reference.sh` (needs [yt-dlp](https://github.com/yt-dlp/yt-dlp)).

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg, on macOS or Linux.

## What you get

- **What to work on**: each check says *Work on this*, *Fine*, or *Can't tell from this video*, with the number behind it ("about 41 cm outside your backswing").
- **Why it matters**: coaches' explanations, causes and drills, each citing the video and the second it comes from.
- **Coach lines**: address lines, hip and leg lines and the clubhead path, drawn on your swing.
- **Pro comparison**: Rory McIlroy in the same view, with the same lines. His measured numbers ship in [`reference/`](reference); his footage is fetched on your machine, never committed.
- **Lesson clips**: the moments in your coaching library that teach your fix, found by Jockey.

## How it works

```mermaid
flowchart LR
  V[Phone video] --> P[Pose + club tracking<br/>RTMPose, SAM 2.1]
  P --> D[Fault detectors<br/>geometry, camera-angle aware]
  C[(Fault catalogue<br/>30 faults, cited)] --> D
  D --> R[Report]
  S[(Your coaching store<br/>on Jockey)] -->|search + clip| R
```

Your swing is measured locally. Jockey searches your coaching videos for the lessons. The report's claims come from the cited catalogue, never from search results.

### Code map

All code is in [`src/swing_sensai/`](src/swing_sensai).

| Step | Module |
|---|---|
| Entry point: video in, report out (each step cached) | [`cli.py`](src/swing_sensai/cli.py), [`pipeline.py`](src/swing_sensai/pipeline.py) |
| Upload check: is the clip readable? | [`upload_check.py`](src/swing_sensai/upload_check.py) |
| Body keypoints | [`pose.py`](src/swing_sensai/pose.py) |
| Swing positions P1–P10, tempo, slow-motion handling | [`events.py`](src/swing_sensai/events.py), [`dedup.py`](src/swing_sensai/dedup.py) |
| Body measurements at each position | [`metrics.py`](src/swing_sensai/metrics.py) |
| Club tracking and the clubhead path | [`club.py`](src/swing_sensai/club.py), [`club_path.py`](src/swing_sensai/club_path.py), [`auto_audit.py`](src/swing_sensai/auto_audit.py) |
| Camera angle from one side view | [`camera.py`](src/swing_sensai/camera.py), [`pose3d.py`](src/swing_sensai/pose3d.py) |
| Detectors: measure → decide → verdict | [`findings.py`](src/swing_sensai/findings.py), [`detectors.json`](detectors.json) |
| Line overlays and the pro comparison | [`render.py`](src/swing_sensai/render.py), [`compare_pro.py`](src/swing_sensai/compare_pro.py), [`club_path_sbs.py`](src/swing_sensai/club_path_sbs.py) |
| Lesson clips from your Jockey store | [`coach_moments.py`](src/swing_sensai/coach_moments.py), [`coach_store.py`](src/swing_sensai/coach_store.py) |
| Report page | [`report.py`](src/swing_sensai/report.py), [`templates/report.html`](templates/report.html), [`cards/`](cards) |

## Design choices

- **SAM 2.1 for the club.** It tracks a thin, fast, blurred shaft through the swing from one prompt at address, and its weights are Apache 2.0 and download without sign-up. SAM 3's weights are gated on Hugging Face under Meta's own licence, which would block a stranger's first run.
- **RTMPose for the body.** Apache 2.0, accurate on the COCO body points the checks read, and fast on a laptop CPU through ONNX. RTMW adds the hand and foot points that locate the grip.
- **NLF for the camera angle.** With only a side clip, the angle off the target line comes from the golfer's own 3D proportions at address, which NLF reads from one view. Its weights are for non-commercial research only, so it runs only when there is no front clip to measure against.
- **A cited catalogue, not a model, makes the claims.** Every explanation comes from [`catalogue/faults`](catalogue/faults), each line tied to a coach's video and second. Search only finds lesson clips to play.

## Coverage

| Side view | Front view |
|---|---|
| Over the top · Stuck (too shallow) · Takeaway inside · Club face at takeaway · Setup posture · Early extension | Lead arm at the top · Head movement · Hip slide |

The [catalogue](catalogue/faults) has 30 faults. The 9 above have detectors so far.

**Limitations**

- Built for clear phone clips. Slow motion, overlays and steep camera angles turn checks into *Can't tell*.
- Detectors were tuned on a small set of swings. On swings cut from coaching videos, it did not yet match the coach's call.

## Coaching library

The report works without one. To add lesson clips, build a Jockey store under your TwelveLabs account from [`config/videos-starter.tsv`](config/videos-starter.tsv) (the 18 lessons the cards play, about 2 hours of video), the full library in [`config/videos.tsv`](config/videos.tsv) (299 lessons) or coaching videos you pick, then set `COACH_STORE_ID`. See [docs/coaching-store.md](docs/coaching-store.md).

## Development

```bash
uv run pytest           # golden tests of the detector rules; no models needed
uv run ruff check .
```

[`AGENTS.md`](AGENTS.md) has the architecture, the invariants, how to add a detector and how to rebuild the reference data.

## License

MIT. Model weights keep their own licences: RTMPose, MediaPipe and SAM 2.1 are Apache 2.0. The NLF weights, used to read the camera angle, are for **non-commercial research only**. No coaching videos or pro footage are included in this repo; [`reference/`](reference) holds only numbers measured on Rory's clips.
