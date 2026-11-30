"""The user's own coaching store on TwelveLabs (Jockey): config, REST calls, and clip cutting.

One store per user. The store id comes from $COACH_STORE_ID, else config/coach_store.json
({"store_id": "ks_..."}, gitignored; see config/coach_store.example.json). The API key is $TL_API_KEY.

Media is never kept in the repo: a moment is cut straight from the item's signed mp4 URL (valid ~1 h,
held in memory only) into a cache outside the repo ($SENSAI_CACHE, default ~/.cache/swing-sensai).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from functools import cache, lru_cache
from pathlib import Path

from . import paths

API = os.environ.get("TWELVELABS_API_BASE", "https://api.twelvelabs.io/v1.3")
CONFIG = paths.CONFIG / "coach_store.json"
CACHE = Path(os.environ.get("SENSAI_CACHE", Path.home() / ".cache" / "swing-sensai")) / "coach_clips"


class Unavailable(Exception):
    """The store can't be used for this build; the message is shown to the reader as is."""


def store_id() -> str | None:
    sid = os.environ.get("COACH_STORE_ID", "").strip()
    if not sid and CONFIG.exists():
        sid = (json.loads(CONFIG.read_text()).get("store_id") or "").strip()
    return sid or None


def api_key() -> str | None:
    return os.environ.get("TL_API_KEY", "").strip() or None


def request(method: str, path: str, body: dict | None = None, timeout: int = 60) -> dict:
    key = api_key()
    if not key:
        raise Unavailable("no TwelveLabs API key is set (TL_API_KEY)")
    req = urllib.request.Request(
        API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={"x-api-key": key, "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise Unavailable(f"the TwelveLabs API answered {e.code} for {method} {path.split('?')[0]}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise Unavailable(f"the TwelveLabs API could not be reached ({e})") from e


def _sid() -> str:
    sid = store_id()
    if not sid:
        raise Unavailable("no coaching store is set (COACH_STORE_ID or config/coach_store.json)")
    return sid


@lru_cache(maxsize=4)
def items(sid: str | None = None) -> dict[str, dict]:
    """Every item in the store (the configured one unless given), by item id."""
    sid = sid or _sid()
    out, page, pages = {}, 1, 1
    while page <= pages:
        d = request("GET", f"/knowledge-stores/{sid}/items?page={page}&page_limit=50")
        pages = (d.get("page_info") or {}).get("total_page") or 1
        out.update({i["_id"]: i for i in d.get("data", [])})
        page += 1
    return out


def item(ksi: str) -> dict:
    return items().get(ksi) or request("GET", f"/knowledge-stores/{_sid()}/items/{ksi}")


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def resolve(ksi: str | None, yt: str | None = None, title: str | None = None) -> str | None:
    """The item in this user's store for a cited video: the cited id if this store has it, else the item
    whose metadata carries the same YouTube id (build_store.py sets it), else the same title."""
    its = items()
    if ksi and ksi in its:
        return ksi
    if yt:
        for k, i in its.items():
            if (i.get("item_metadata") or {}).get("yt") == yt:
                return k
    if title:
        t = _norm(title)
        for k, i in its.items():
            if _norm(i.get("title") or "") == t:
                return k
    return None


@cache
def _signed_url(asset_id: str) -> str:
    return request("GET", f"/assets/{asset_id}?include_url=true")["url"]


def video_url(ksi: str) -> str:
    return _signed_url(item(ksi)["asset_id"])


def cut(ksi: str, start: float, dur: float, out: Path) -> Path:
    """Cut [start, start+dur] of an item into out (mp4) plus a poster (out.jpg), through the cache.

    ffmpeg reads the signed URL with range requests, so only the moment is downloaded."""
    key = f"{_sid()}_{ksi}_{start:.2f}_{dur:.2f}"
    cached = CACHE / f"{key}.mp4"
    if not (cached.exists() and cached.stat().st_size > 0):
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", video_url(ksi), "-t", f"{dur:.2f}",
                        "-vf", "scale='min(960,iw)':-2", "-c:v", "libx264", "-crf", "30", "-r", "30",
                        "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(tmp)],
                       check=True, timeout=300)
        tmp.rename(cached)
    poster = cached.with_suffix(".jpg")
    if not poster.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(min(1.0, dur / 2)), "-i", str(cached),
                        "-frames:v", "1", str(poster)], check=True, timeout=60)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, out)
    shutil.copy(poster, out.with_suffix(".jpg"))
    return out


def search(query: str, enrichment: dict | None = None, limit: int = 10,
           modalities: tuple[str, ...] = ("visual", "audio")) -> list[dict]:
    """Ranked hits, one per item (group_by item), each with its matches [{start_sec, end_sec, transcription?}]."""
    body: dict = {"query": {"text": query}, "search_options": {"video": {"modalities": list(modalities)}},
                  "group_by": "item", "page_size": limit}
    if enrichment:
        body["filter"] = {"enrichment": enrichment}
    return request("POST", f"/knowledge-stores/{_sid()}/search", body).get("data", [])

