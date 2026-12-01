"""Coach moments for a report, fetched from the user's coaching store at build time.

For every card the report shows (work, or fine with coach clips):
  - each clip the card cites (catalogue ksi + seconds) is cut from the store into assets/cards/<slug>/<id>.mp4;
  - Jockey search finds a few more moments on that fault ("More from your coaches").

Search results are moments to watch, never claims: their words are not shown or used. Every claim on a
card comes from the catalogue, which was written from the transcripts, because Jockey answers have been
seen to flip a coach's meaning.

With youtube=True (`sensai analyze --youtube-clips`) the same moments are found but nothing is cut: the
page embeds each one from YouTube, so a report can be shared without any coaching footage in it. A
moment whose YouTube id is not known is left out.

If the store or the API can't be used, the report still builds; the clips are left out and the page
says why in one line.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

from . import coach_store as S
from .paths import CARDS, CATALOGUE

MORE = 3
MOMENT_MAX_S = 30.0
MOMENT_MIN_S = 15.0
LEAD_IN_S = 2.0
# Coaches name a fault out loud; visual-only matches were often a swing with nothing said about it.
MODALITIES = ("audio",)
# Search filter per fault: the store's video-level swing_topic values (config/enrichment_coaching.json)
# that teach it. Raw swings carry no coaching, so they are left out for every fault.
TOPICS = {
    "early_extension": ["early_extension", "hip_rotation", "transition"],
    "head_movement": ["sway_slide", "backswing_turn", "weight_shift_pressure", "transition"],
    "hip_slide_in_downswing": ["sway_slide", "hip_rotation", "weight_shift_pressure", "transition"],
    "lead_arm_collapse_at_top": ["arm_structure", "top_position", "backswing_turn"],
    "poor_setup_posture": ["setup_posture"],
    "steep_downswing": ["over_the_top", "transition", "shallowing"],
    "takeaway_club_inside": ["takeaway"],
    "too_shallow_or_stuck": ["shallowing", "transition"],
    "clubface_at_takeaway": ["clubface_control", "takeaway"],
}
COACHING_KINDS = ["fault_diagnosis", "pro_vs_amateur", "drill", "swing_breakdown", "concept_explainer"]


def mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _strip(s: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", s).strip()


def _entry(slug: str) -> dict | None:
    p = CATALOGUE / f"{slug}.json"
    return json.loads(p.read_text()) if p.exists() else None


def queries_for(slug: str) -> list[str]:
    """The fault's name alone first (sharpest), then with its first aliases (other words coaches use)."""
    e = _entry(slug)
    if not e:
        return []
    name = _strip(e["name"])
    return [name, ", ".join([name] + [_strip(a) for a in e.get("aliases", [])[:3]])]


def name_words(slug: str) -> set[str]:
    """Words of the fault's own name; a search hit whose speech has none of them is about something else
    (e.g. "head lifting" pulled in a coach talking about the hands lifting)."""
    e = _entry(slug)
    words = re.findall(r"[a-z]+", _strip(e["name"]).lower()) if e else []
    return {w for w in words if len(w) >= 3} - {"the", "and", "too", "far", "poor", "top", "club", "taken"}


def yt_ids() -> dict[str, str]:
    """Store item id -> YouTube id, from the catalogue's citations (for a link to the full video)."""
    out: dict[str, str] = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("ksi") and o.get("yt"):
                out[o["ksi"]] = o["yt"]
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for p in CATALOGUE.glob("*.json"):
        walk(json.loads(p.read_text()))
    return out


def card_clips(card: dict) -> list[dict]:
    clips = [c for c in card.get("clips", []) if c.get("ksi")]
    if card.get("loop", {}).get("ksi"):
        lp = card["loop"]
        clips.append({"id": Path(lp["video"]).stem, **lp, "loop": True})
    return clips


def more_moments(slug: str, cited: list[tuple[str, float, float]], assets: Path, yt: dict[str, str],
                 cut: bool = True) -> list[dict]:
    """Top moments over both queries (reciprocal-rank fusion), one per video, none already on the card."""
    words = name_words(slug)
    kinds = {"content_kind": {"in": COACHING_KINDS}}
    score: dict[str, float] = {}
    best: dict[str, dict] = {}

    def rank(hits: list[dict]) -> None:
        r = 0
        for h in hits:
            if h.get("asset_type") not in (None, "video"):
                continue
            ksi = h["item_id"]
            for m in h.get("matches", []):
                a, b = float(m["start_sec"]), float(m["end_sec"])
                if any(k == ksi and a < cb and b > ca for k, ca, cb in cited):
                    continue  # already on the card
                said = re.sub(r"club\s?head", "", (m.get("transcription") or "").lower())
                if said and not any(re.search(rf"\b{w}", said) for w in words):
                    continue
                r += 1
                score[ksi] = score.get(ksi, 0.0) + 1 / (3 + r)
                best.setdefault(ksi, m)
                break

    for q in queries_for(slug):
        if slug in TOPICS:
            rank(S.search(q, {**kinds, "swing_topic": {"in": TOPICS[slug]}}, modalities=MODALITIES))
    if len(score) < MORE:
        for q in queries_for(slug):
            rank(S.search(q, kinds, modalities=MODALITIES))
    out = []
    for n, ksi in enumerate(sorted(score, key=lambda k: -score[k])[:MORE], 1):
        m, it = best[ksi], S.item(ksi)
        a = max(0.0, float(m["start_sec"]) - LEAD_IN_S)
        dur = max(MOMENT_MIN_S, min(float(m["end_sec"]) - a + LEAD_IN_S, MOMENT_MAX_S))
        if cut:
            S.cut(ksi, a, dur, assets / "cards" / slug / f"more_{n}.mp4")
        meta = it.get("item_metadata") or {}
        out.append({"ksi": ksi, "title": it.get("title") or "", "start": round(a, 1), "end": round(a + dur, 1),
                    "t": mmss(a), "channel": meta.get("channel") or "", "yt": yt.get(ksi) or meta.get("yt"),
                    "src": f"assets/cards/{slug}/more_{n}.mp4" if cut else None,
                    "poster": f"assets/cards/{slug}/more_{n}.jpg" if cut else None,
                    "transcript": m.get("transcription")})
    return out


def fetch(checks: list[dict], assets: Path, youtube: bool = False) -> dict:
    """Cut every cited clip (or, with youtube, point at it on YouTube) and find more moments for the
    cards on this report. Never raises."""
    cards = {}
    for c in checks:
        if c.get("card") in ("work", "fine"):
            card = json.loads((CARDS / f"{c['slug']}.json").read_text())[c["card"]]
            if card_clips(card):
                cards[c["slug"]] = card
    doc = {"available": False, "videos": 0, "clips": {}, "missing": {}, "more": {}, "line": "",
           "youtube": youtube, "embeds": {}, "no_youtube_id": {}}
    shutil.rmtree(assets / "cards", ignore_errors=True)
    if not cards:
        return doc
    try:
        doc["videos"] = sum(1 for i in S.items().values() if i.get("asset_type") == "video" and i.get("status") == "ready")
    except Exception as e:  # noqa: BLE001 - the report builds without the store
        why = e if isinstance(e, S.Unavailable) else f"the coaching store could not be read ({type(e).__name__})"
        doc["line"] = f"Coach clips are not shown because {why}. The coach notes on each card still apply."
        return doc
    doc["available"] = True
    yt = yt_ids()
    for slug, card in cards.items():
        got, cited, missing, no_yt = [], [], 0, 0
        for clip in card_clips(card):
            ksi = S.resolve(clip["ksi"], clip.get("yt"), clip.get("video"))
            if not ksi:
                missing += 1
                continue
            if youtube:
                if clip.get("loop"):
                    continue  # an autoplaying loop of cut footage; a player can't stand in for it
                vid = clip.get("yt") or yt.get(ksi) or (S.item(ksi).get("item_metadata") or {}).get("yt")
                if not vid:
                    no_yt += 1
                    continue
                ts = float(clip["ts"])
                doc["embeds"].setdefault(slug, {})[clip["id"]] = {"yt": vid, "start": int(ts),
                                                                  "end": int(math.ceil(ts + float(clip["dur"])))}
                got.append(clip["id"])
                cited.append((ksi, ts, ts + float(clip["dur"])))
                continue
            try:
                S.cut(ksi, float(clip["ts"]), float(clip["dur"]), assets / "cards" / slug / f"{clip['id']}.mp4")
            except Exception as e:  # noqa: BLE001 - one bad cut drops that clip only
                print(f"[coach] {slug}/{clip['id']}: not cut ({type(e).__name__}: {e})")
                missing += 1
                continue
            got.append(clip["id"])
            cited.append((ksi, float(clip["ts"]), float(clip["ts"]) + float(clip["dur"])))
        doc["clips"][slug] = got
        doc["missing"][slug] = missing
        try:
            more = more_moments(slug, cited, assets, yt, cut=not youtube)
        except Exception as e:  # noqa: BLE001 - search is extra; the card stands without it
            print(f"[coach] {slug}: search failed ({type(e).__name__}: {e})")
            more = []
        if youtube:
            no_yt += sum(1 for m in more if not m["yt"])
            more = [m for m in more if m["yt"]]
            doc["no_youtube_id"][slug] = no_yt
        doc["more"][slug] = more
    return doc
