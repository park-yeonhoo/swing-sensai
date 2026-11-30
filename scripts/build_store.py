"""Build your own coaching store on TwelveLabs from a list of YouTube coaching videos.

    uv run python scripts/build_store.py videos.tsv                     # dry run: validate and print the requests
    uv run python scripts/build_store.py videos.tsv --compare ks_...    # also diff the schema against a store you have
    uv run python scripts/build_store.py videos.tsv --execute           # create the store, add the videos, wait

videos.tsv has a header row and three tab-separated columns: url (a YouTube link), channel, tier
(e.g. "judgement" for coaches who explain, "lines" for channels that only draw lines). Channel, tier and
the YouTube id are kept on each item as item_metadata, so the report can name the channel and link the video.

The store is created over REST because only REST sets the enrichment schema (config/enrichment_coaching.json);
it goes under ingestion_config.enrichment_config = {type: "json_schema", json_schema: ...}, and a top-level
enrichment_config is silently dropped. TwelveLabs can't fetch YouTube itself, so each video is downloaded
locally with yt-dlp, uploaded as an asset (multipart), and added to the store. Print the store id at the end,
and put it in COACH_STORE_ID or config/coach_store.json.

Needs TL_API_KEY (never written anywhere by this script).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from swing_sensai import coach_store as S
from swing_sensai.paths import CONFIG

SCHEMA = CONFIG / "enrichment_coaching.json"
GRANULARITY = {"shot", "video", "image"}
MODALITY = {"visual", "audio"}
YT_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})")
POLL_S = 30


def schema_problems(schema: dict) -> list[str]:
    """The rules the API enforces (or silently breaks on), checked before anything is sent."""
    out = []
    if schema.get("type") != "object" or not isinstance(schema.get("properties"), dict) or not schema["properties"]:
        return ["the schema must be an object with properties"]
    for name, p in schema["properties"].items():
        if not p.get("description"):
            out.append(f"{name}: every property needs a description")
        if p.get("granularity", "shot") not in GRANULARITY:
            out.append(f"{name}: granularity must be one of {sorted(GRANULARITY)}")
        if p.get("modality", "visual") not in MODALITY:
            out.append(f"{name}: modality must be one of {sorted(MODALITY)}")
        if p.get("modality") == "audio" and p.get("granularity") == "video":
            capped_array = p.get("type") == "array" and "maxItems" in p
            if p.get("type") not in ("boolean", "array") or capped_array:
                out.append(f"{name}: audio on a video-level field only works for a boolean or an uncapped array")
        if "type" not in p:
            out.append(f"{name}: needs a type")
    return out


def read_rows(tsv: Path) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    with tsv.open(newline="") as fh:
        for n, r in enumerate(csv.DictReader(fh, delimiter="\t"), 2):
            url, channel, tier = (r.get("url") or "").strip(), (r.get("channel") or "").strip(), (r.get("tier") or "").strip()
            m = YT_ID.search(url)
            if not m:
                bad.append(f"line {n}: not a YouTube video link: {url!r}")
            elif not channel or not tier:
                bad.append(f"line {n}: channel and tier are both needed")
            else:
                rows.append({"url": url, "yt": m.group(1), "channel": channel, "tier": tier})
    ids = [r["yt"] for r in rows]
    bad += [f"{y}: listed twice" for y in sorted({y for y in ids if ids.count(y) > 1})]
    return rows, bad


def create_body(name: str, description: str, schema: dict) -> dict:
    return {"name": name, "description": description,
            "ingestion_config": {"enrichment_config": {"type": "json_schema", "json_schema": schema}}}


def item_body(asset_id: str, title: str, row: dict) -> dict:
    return {"asset_id": asset_id, "title": title[:255],
            "item_metadata": {"channel": row["channel"], "tier": row["tier"], "yt": row["yt"]}}


def compare(ks: str, schema: dict) -> list[str]:
    """Differences between our schema and the one an existing store echoes back (it adds modality: visual)."""
    theirs = S.request("GET", f"/knowledge-stores/{ks}")["ingestion_config"]["enrichment_config"]["json_schema"]["properties"]
    ours = schema["properties"]
    out = [f"only in ours: {k}" for k in ours.keys() - theirs.keys()] + [f"only in the store: {k}" for k in theirs.keys() - ours.keys()]
    for k in ours.keys() & theirs.keys():
        a, b = dict(ours[k]), dict(theirs[k])
        a.setdefault("modality", "visual")
        if a != b:
            out.append(f"{k}: ours {json.dumps(a, sort_keys=True)} vs store {json.dumps(b, sort_keys=True)}")
    return out


# ------------------------------------------------------------------ execute

def download(row: dict, tmp: Path) -> tuple[Path, str]:
    out = subprocess.run(["yt-dlp", "--no-simulate", "-O", "%(title)s", "-f", "b[ext=mp4]/bv*+ba/b",
                          "--merge-output-format", "mp4", "-o", str(tmp / "%(id)s.%(ext)s"), row["url"]],
                         check=True, capture_output=True, text=True)
    return next(tmp.glob(f"{row['yt']}.*")), out.stdout.strip().splitlines()[0]


def upload(path: Path) -> str:
    size = path.stat().st_size
    s = S.request("POST", "/assets/multipart-uploads",
                  {"filename": path.name, "type": "video", "total_size": size, "enable_hls": True, "enable_thumbnail": True})
    urls = {u["chunk_index"]: u["url"] for u in s.get("upload_urls", [])}
    for start in range(1, s["total_chunks"] + 1, 50):
        if any(i not in urls for i in range(start, min(start + 50, s["total_chunks"] + 1))):
            more = S.request("POST", f"/assets/multipart-uploads/{s['upload_id']}/presigned-urls",
                             {"start": start, "count": min(50, s["total_chunks"] - start + 1)})
            urls.update({u["chunk_index"]: u["url"] for u in more.get("upload_urls", [])})
    done = []
    with path.open("rb") as fh:
        for i in range(1, s["total_chunks"] + 1):
            data = fh.read(s["chunk_size"])
            req = urllib.request.Request(urls[i], data=data, method="PUT", headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(req, timeout=300) as r:
                done.append({"chunk_index": i, "proof": r.headers.get("ETag", "").strip('"'), "proof_type": "etag",
                             "chunk_size": len(data)})
    for k in range(0, len(done), 50):
        S.request("POST", f"/assets/multipart-uploads/{s['upload_id']}", {"completed_chunks": done[k:k + 50]})
    return s["asset_id"]


def wait(what: str, check, timeout_s: int = 6 * 3600) -> None:
    t0 = time.time()
    while True:
        left = check()
        print(f"{what}: {left} not ready yet" if left else f"{what}: all ready", flush=True)
        if not left:
            return
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"{what}: gave up after {timeout_s // 3600} h")
        time.sleep(POLL_S)


def execute(body: dict, rows: list[dict]) -> str:
    ks = S.request("POST", "/knowledge-stores", body)["_id"]
    print(f"created {ks}", flush=True)
    assets = {}
    with tempfile.TemporaryDirectory() as d:
        for row in rows:
            try:
                path, title = download(row, Path(d))
                assets[upload(path)] = (title, row)
                path.unlink()
                print(f"uploaded {row['yt']}: {title}", flush=True)
            except Exception as e:  # noqa: BLE001 - one bad video doesn't stop the store
                print(f"skipped {row['url']}: {type(e).__name__}: {e}", flush=True)
    wait("assets", lambda: sum(S.request("GET", f"/assets/{a}").get("status") != "ready" for a in assets))
    for a, (title, row) in assets.items():
        S.request("POST", f"/knowledge-stores/{ks}/items", item_body(a, title, row))

    def not_ready() -> int:
        S.items.cache_clear()
        return sum(i.get("status") != "ready" for i in S.items(ks).values())
    wait("items", not_ready)
    return ks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tsv", type=Path)
    ap.add_argument("--name", default="golf-coaching-corpus")
    ap.add_argument("--description", default="Coaching analyses: what good looks like, why, which lines, which drills")
    ap.add_argument("--compare", metavar="KS_ID", help="diff the enrichment schema against an existing store (read only)")
    ap.add_argument("--execute", action="store_true", help="really create the store and add the videos")
    a = ap.parse_args()

    schema = json.loads(SCHEMA.read_text())
    rows, bad = read_rows(a.tsv)
    bad = schema_problems(schema) + bad
    body = create_body(a.name, a.description, schema)
    print(f"POST {S.API}/knowledge-stores\n{json.dumps(body, indent=1)}")
    if rows:
        print(f"\nper video, after the upload: POST {S.API}/knowledge-stores/<new id>/items\n"
              f"{json.dumps(item_body('<asset id>', '<YouTube title>', rows[0]), indent=1)}")
    print(f"\n{len(rows)} videos, {len(schema['properties'])} enrichment fields")
    if a.compare:
        diff = compare(a.compare, schema)
        print(f"schema vs {a.compare}: " + ("identical" if not diff else "\n  " + "\n  ".join(diff)))
    for b in bad:
        print("PROBLEM", b)
    if bad:
        return 1
    if not a.execute:
        print("dry run: nothing was sent (add --execute to build the store)")
        return 0
    print(f"\nstore id: {execute(body, rows)}\nput it in COACH_STORE_ID or config/coach_store.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
