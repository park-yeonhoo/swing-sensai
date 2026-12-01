# Set up Swing SensAI (instructions for a coding agent)

You are a coding agent setting up Swing SensAI for the user: an AI golf swing coach that turns one phone video of
a swing into an HTML report. Follow these steps in order. Ask the user before you install anything, and before any
step that costs money.

## 1. Ask what they want

Ask which of these the user wants. Each level includes the ones before it.

1. **Swing report.** The analysis, the verdicts and the comparison with Rory McIlroy. No account needed.
2. **Lesson clips.** Adds coaching video clips to each card. Needs a TwelveLabs account, and indexing the lesson
   videos is billed to that account.
3. **Ask Jockey.** Connects the user's agent to the Jockey MCP server, so they can ask questions about their
   lesson library ("find a drill for early extension").

## 2. Install and run the swing report

Check for `git`, `uv`, `ffmpeg` and Python 3.12 (uv can provide Python). On macOS, Homebrew has the missing ones
(`brew install uv ffmpeg`). On Linux, use the system package manager for ffmpeg and the installer at
https://docs.astral.sh/uv/ for uv. Supported: macOS and Linux.

```bash
git clone https://github.com/park-yeonhoo/swing-sensai
cd swing-sensai
uv sync
./scripts/fetch_models.sh
```

`fetch_models.sh` downloads about 850 MB of model weights and checks each file's SHA-256. If a check fails, stop
and tell the user; do not edit the expected value. Tell the user that the NLF weights (used to read the camera
angle) are for non-commercial research only.

Ask the user for their swing video: a phone clip filmed from the side, looking down the target line, with the whole
body and club in frame. A second clip filmed from the front is optional. Then run:

```bash
uv run sensai analyze --side <side.mp4> [--front <front.mp4>] --name my_swing
```

The first run takes 5 to 10 minutes. When it ends, open `out/reports/my_swing/index.html` for the user.

Without his clips, Rory is drawn from his measured body points in the comparison pictures. For photos and the side-by-side videos, also run `./scripts/fetch_reference.sh`. It needs yt-dlp
(`brew install yt-dlp`, or https://github.com/yt-dlp/yt-dlp#installation) and downloads two short clips from
YouTube onto the user's machine only.

Stop here if the user chose level 1.

## 3. Add lesson clips (level 2)

1. The user needs a TwelveLabs API key. Ask them to sign in at https://playground.twelvelabs.io and copy a key
   from the API keys page. Have them set it in their own shell (`export TL_API_KEY=...`). Never write the key into
   a file, a commit or a message.
2. Offer two lesson lists, and recommend the starter:
   - `config/videos-starter.tsv`: the 18 lessons the report's cards play, about 2 hours of video. Every card
     gets its clips.
   - `config/videos.tsv`: the full library of 299 lessons from DomCaminitiGolf, AthleticMotionGolf, Bryce
     Mooney Golf and TOPGOLFSWING, about 20 hours. It adds more moments under each card, found by searching
     the whole library.

   Dry run the chosen list, which sends nothing:

   ```bash
   uv run python scripts/build_store.py config/videos-starter.tsv
   ```

3. Before the real run, tell the user: it downloads each video from YouTube with yt-dlp, uploads it to their
   TwelveLabs account and indexes it, and the indexing is billed to their account. Point them to their plan's
   pricing at https://www.twelvelabs.io/pricing. Run it only after a clear yes.
4. Build the store. It can take a while, so run it in the background and check on it:

   ```bash
   uv run python scripts/build_store.py config/videos-starter.tsv --execute
   ```

5. It prints the store id (`ks_...`). Save it where the report finds it:

   ```bash
   echo '{"store_id": "ks_..."}' > config/coach_store.json
   ```

6. Run `uv run sensai analyze` again with the same arguments. The steps already done are reused, and the cards now
   play the lesson clips.

## 4. Connect Jockey to the agent (level 3)

Jockey's MCP server is at `https://mcp.twelvelabs.io/jockey/mcp`. The user signs in with their TwelveLabs account in
the browser; there is no key to paste. They must sign in with the same account that owns the coaching store.

- **Claude Code:** `claude mcp add --transport http jockey https://mcp.twelvelabs.io/jockey/mcp`, then have the
  user run `/mcp` and sign in.
- **Claude desktop or claude.ai:** Settings → Connectors → Add custom connector, with the URL above.
- **Other MCP clients:** add a remote (Streamable HTTP) server with the URL above.

To check that it works, ask Jockey to list the user's knowledge stores; the coaching store should be there. Then
suggest a first question about their own report, for example "In my coaching store, find a drill for the fault my
report says to work on."

## 5. Finish

Tell the user what was set up, where the report is, and which levels were skipped.
