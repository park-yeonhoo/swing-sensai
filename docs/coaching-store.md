# Coaching library

Lesson clips in the report come from a TwelveLabs Jockey knowledge store that you build under your own TwelveLabs account.

Two lesson lists ship with the repo:

- [`config/videos-starter.tsv`](../config/videos-starter.tsv): the 18 lessons the report's cards play, about 2 hours of video. Every card gets its clips. Start here.
- [`config/videos.tsv`](../config/videos.tsv): the full library of 299 lessons, about 20 hours. It adds more moments under each card, found by searching the whole library.

Or build from coaching videos you choose. Indexing is billed to your TwelveLabs account; see [pricing](https://www.twelvelabs.io/pricing).

## Build the store

```bash
export TL_API_KEY=...
uv run python scripts/build_store.py config/videos-starter.tsv            # dry run
uv run python scripts/build_store.py config/videos-starter.tsv --execute  # create the store and add the videos
```

Your own list is tab-separated, with a header row:

```
url	channel	tier
https://www.youtube.com/watch?v=...	DomCaminitiGolf	judgement
```

The store is created with the tagging schema in [`config/enrichment_coaching.json`](../config/enrichment_coaching.json) (content kind, swing topic, swing position). The search uses it to keep lessons and skip raw swing footage.

## Point the report at it

```bash
export COACH_STORE_ID=ks_...
```

Or copy `config/coach_store.example.json` to `config/coach_store.json`.

The cards cite videos by YouTube id. If your store has the same video, its clip is cut from your copy. Otherwise that clip is left out, and the card says so.

To share a report without any coaching footage in it, add `--youtube-clips`: the same moments are found, but each plays in a YouTube player instead of being cut into the report. A moment whose YouTube video is not known is left out.
