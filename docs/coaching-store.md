# Coaching library

Lesson clips in the report come from a TwelveLabs Jockey knowledge store that you build from coaching videos you choose.

## Build the store

```bash
export TL_API_KEY=...
uv run python scripts/build_store.py videos.tsv            # dry run
uv run python scripts/build_store.py videos.tsv --execute  # create the store and add the videos
```

`videos.tsv` is tab-separated, with a header row:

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
