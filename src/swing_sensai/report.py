"""findings.json -> index.html, from templates/report.html.

The page is layout and plain language only; every sentence about the swing comes from the check rows
(detectors.json) or a card (cards/<slug>.json). A card's media is checked on disk before it is linked,
so a missing file drops that block instead of leaving a broken image.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

from .paths import CARDS, DETECTORS, TEMPLATES

VERDICT = {
    "work": ("fl", "Work on this"),
    "fine_rory": ("ok", "Fine (Rory does it too)"),
    "fine": ("ok", "Fine"),
    "cant": ("ct", "Can't tell from this video"),
    "close": ("ct", "Close to neutral, too close to call"),  # read clearly, but nearer the line than the tracking error
}
GROUP_TITLE = {"front": "Front view", "side": "Side view", "club": "Club path", "face": "Club face"}
GROUP_ORDER = ["front", "side", "club", "face"]
VIEW_LABEL = {"fo": "Front view", "dtl": "Side view"}


class _Strict(dict):
    def __missing__(self, k):
        raise KeyError(f"card or row placeholder {{{k}}} has no value")


def fmt(text: str, vals: dict) -> str:
    return text.format_map(_Strict(vals))


def esc(s) -> str:
    return html.escape(str(s), quote=False)


def tidy(s) -> str:
    return str(s).replace("−-", "−")


# ------------------------------------------------------------------ cards

def asset(root: Path, name: str, ext: str = "jpg") -> str | None:
    if name.startswith("freeze_"):
        name = name[len("freeze_"):]
    rel = f"assets/{name}.{ext}"
    return rel if (root / rel).exists() else None


def extras(card: dict, flags: dict, vals: dict) -> dict:
    """Lists of {when, text} become one string each, keyed by the list's own name."""
    out = {}
    for k, v in card.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "when" in v[0]:
            out[k] = "".join(fmt(x["text"], vals) for x in v if flags.get(x["when"]))
    return out


def player(yt: str, start: float, end: float, title: str) -> str:
    """A YouTube player for one moment; the no-cookie host sets no cookies until it is played."""
    return (f'<iframe src="https://www.youtube-nocookie.com/embed/{yt}?start={int(start)}&amp;end={int(math.ceil(end))}" '
            f'title="{html.escape(title)}" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" '
            f'referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>')


def clip_html(slug: str, c: dict, shown: list[str], embed: dict | None = None) -> str:
    if c["id"] not in shown:
        return ""
    if embed:
        media = player(embed["yt"], embed["start"], embed["end"], c["video"])
    else:
        mp4 = f"assets/cards/{slug}/{c['id']}.mp4"
        poster = f"assets/cards/{slug}/{c['id']}.jpg"
        media = f'<video src="{mp4}" poster="{poster}" playsinline controls preload="none"></video>'
    label = f"<b>{c['label']}</b> " if c.get("label") else ""
    return (
        f'<figure class="quote">{media}'
        f'<figcaption>{label}<span class="pq">{c["text"]}</span>'
        f'<span class="who"><b>{c["channel"]}</b><span>{c["video"]} · {c["t"]} · <i>paraphrased</i></span></span>'
        f'<a class="yt" href="https://www.youtube.com/watch?v={c["yt"]}&t={int(c["ts"])}s" target="_blank" rel="noopener">'
        f'full video on YouTube ↗</a></figcaption></figure>')


def more_html(moments: list[dict]) -> str:
    """Search hits from the user's store: moments to watch, with no words attributed to the coach."""
    out = []
    for m in moments:
        yt = (f'<a class="yt" href="https://www.youtube.com/watch?v={m["yt"]}&t={int(m["start"])}s" target="_blank" '
              f'rel="noopener">full video on YouTube ↗</a>') if m.get("yt") else ""
        who = f'<b>{esc(m["channel"])}</b>' if m["channel"] else ""
        media = (player(m["yt"], m["start"], m["end"], m["title"]) if not m.get("src") else
                 f'<video src="{m["src"]}" poster="{m["poster"]}" playsinline controls preload="none"></video>')
        out.append(f'<figure class="quote">{media}'
                   f'<figcaption><span class="who">{who}<span>{esc(m["title"])} · {m["t"]}</span></span>{yt}</figcaption></figure>')
    return "".join(out)


def table_html(t: dict, vals: dict) -> str:
    head = "".join(f"<th>{h}</th>" for h in t["head"])
    rows = "".join("<tr>" + f"<th>{fmt(r[0], vals)}</th>" + "".join(f"<td>{tidy(fmt(c, vals))}</td>" for c in r[1:]) + "</tr>"
                   for r in t["rows"])
    return f'<table class="vt"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


def card_html(root: Path, slug: str, kind: str, card: dict, chk: dict, coach: dict, drawn: dict | None = None) -> str:
    vals = dict(chk["vals"])
    flags = chk.get("flags", {})
    vals.update(extras(card, flags, vals))
    vals.setdefault("lede_extra", "")
    vals.setdefault("view", chk["view"])
    for k, v in extras(card, flags, vals).items():
        vals[k] = v
    # stance_note is used inside another extra's text, so resolve it once more now it exists
    vals.update({k: fmt(v, vals) if "{" in v else v for k, v in vals.items() if isinstance(v, str) and k.endswith("_note")})
    f = lambda s: fmt(s, vals)  # noqa: E731

    img = thumb = ""
    if "image" in card:
        src = asset(root, f(card["image"]["asset"]))
        if src:
            cls = f' class="{card["image"]["cls"]}"' if card["image"].get("cls") else ""
            img = f'<img{cls} src="{src}" alt="{card["image"]["alt"]}">'
    if "thumb" in card:
        src = asset(root, f(card["thumb"]["asset"]))
        if src:
            thumb = f'<div class="thumb"><img src="{src}" alt="{card["thumb"]["alt"]}"></div>'
    solo = card.get("solo") or not (img or thumb)
    badges = "".join(f'<span class="badge {b["cls"]}">{f(b["text"])}</span>' for b in card["badges"])
    lede = f(card["lede"]) + (vals["lede_extra"] if "{lede_extra}" not in card["lede"] else "")
    m = card["measure"]
    main = (f'<div class="card-main{" solo" if solo else ""}">{img}{thumb}<div>'
            f'<div class="rank">{f(card["rank"])}</div><h3>{f(card["title"])}</h3><p class="lede">{lede}</p>'
            f'<div class="measure"><span class="v">{f(m["v"])}</span><span class="u">{f(m["u"])}</span></div>'
            f'<div class="badges">{badges}</div></div>')
    if card.get("sowhat"):
        loop = ""
        if card.get("loop"):
            lp = card["loop"]
            vid = f"assets/cards/{slug}/{lp['video']}"
            if Path(lp["video"]).stem in coach.get("clips", {}).get(slug, []):
                loop = (f'<video class="loopv" src="{vid}" poster="assets/cards/{slug}/{lp["poster"]}" autoplay loop muted '
                        f'playsinline preload="auto" aria-label="{lp["label"]}"></video><p class="loopcap">{lp["caption"]}</p>')
        paras = "".join(f(p) for p in card["sowhat"]) + loop + "".join(f(p) for p in card.get("sowhat_after", []))
        main += f'<div class="sowhat"><b>So what?</b>{paras}</div>'
    main += "</div>"

    cmp_ = ""
    if card.get("compare"):
        c = card["compare"]
        src = asset(root, f(c["image"]))
        if src:
            tag = f'<img src="{src}" alt="{c["alt"]}" loading="lazy">'
            if c.get("cmpimg"):
                tag = f'<div class="cmpimg">{tag}</div>'
            at = (drawn or {}).get(f(c["image"]))
            if at:
                tag += (f'<a class="yt" href="https://www.youtube.com/watch?v={at["yt"]}&amp;t={int(at["s"])}s" '
                        'target="_blank" rel="noopener">Watch Rory\'s swing on EKGolf ↗</a>')
            cmp_ = (f'<div class="vs"><div class="vs-head"><span class="eyebrow">{c["label"]}</span></div>{tag}'
                    f'{f(c["key"]) if c.get("key") else ""}<p class="verdict good">{f(c["verdict"])}</p></div>')

    shown = coach.get("clips", {}).get(slug, [])
    embeds = coach.get("embeds", {}).get(slug, {})
    clips = "".join(clip_html(slug, c, shown, embeds.get(c["id"])) for c in card.get("clips", []))
    more = ""
    blocks = ""
    if card.get("cant"):
        blocks += f'<div class="blk"><h4>{card["cant"]["title"]}</h4><p>{f(card["cant"]["text"])}</p></div>'
    gone = coach.get("missing", {}).get(slug, 0)
    note = coach.get("line") or (f"{gone} of this card's coach clips {'are' if gone > 1 else 'is'} not in your coaching store, "
                                 f"so {'they are' if gone > 1 else 'it is'} not shown." if gone else "")
    no_yt = coach.get("no_youtube_id", {}).get(slug, 0)
    if no_yt and not coach.get("line"):
        note = (note + " " if note else "") + (f"{no_yt} coach moment{'s' if no_yt > 1 else ''} on this {'have' if no_yt > 1 else 'has'} no known "
                                                f"YouTube video, so {'they are' if no_yt > 1 else 'it is'} not shown.")
    if card.get("clips") and note:
        blocks += f'<div class="blk"><p class="why" style="margin:0">{esc(note)}</p></div>'
    if clips:
        blocks += f'<div class="blk"><h4>What coaches say</h4>{clips}</div>'
    if coach.get("more", {}).get(slug):
        blocks += (f'<div class="blk"><h4>More from your coaches</h4><p class="why" style="margin:0 0 8px">'
                   f'Moments to watch on this, found by searching your coaching store. Nothing above is taken from them.</p>'
                   f'{more_html(coach["more"][slug])}</div>')
    if blocks:
        more = f'<details class="more"><summary>{card["clips_title"]}</summary><div class="more-body">{blocks}</div></details>'
    d = card["details"]
    foot = f(d["foot"]) if d.get("foot") else ""
    details = (f'<details class="more"><summary>Details</summary><div class="more-body">'
               f'<p class="why" style="margin:0">{d["note"]}</p>{table_html(d, vals)}'
               f'{f"<p class=why style=margin:0>{foot}</p>" if foot else ""}</div></details>')
    return f'<article class="card">{main}{cmp_}{more}{details}</article>'


def load_card(slug: str, kind: str):
    return json.loads((CARDS / f"{slug}.json").read_text())[kind]


# ------------------------------------------------------------------ sections

def header(doc: dict) -> str:
    views = doc["views"]
    names = doc["files"]
    pills = []
    if "fo" in views:
        pills.append(f'<span class="pill"><b>Front view</b> · {esc(Path(names["front"]).stem)}</span>')
    if "dtl" in views:
        pills.append(f'<span class="pill"><b>Side view</b> · {esc(Path(names["side"]).stem)}</span>')
    fps = sorted({round(v) for v in doc["fps"].values()})
    pills.append(f'<span class="pill">phone, {"/".join(str(x) for x in fps)} frames/sec</span>')
    sub = ('Front view (“face-on”): the camera faces you. Side view (“down-the-line”): the camera is behind you, '
           'looking toward the target.')
    z = doc.get("zoom", {})
    fixes = []
    if z:
        zoom = ", ".join(f'{VIEW_LABEL[v].lower()} {z[v]:.1f}×' for v in views if v in z)
        fixes.append(f'<div class="fix"><div class="ic">⌗</div><p><b>Zoomed in on you.</b> {zoom[0].upper() + zoom[1:]}, so the lines stay sharp.</p></div>')
        fixes.append('<div class="fix"><div class="ic">◷</div><p><b>Key moments slowed to ¼ speed.</b> '
                     f'Your phone films {fps[0]} frames a second, so each frame is held for a moment.</p></div>')
    for v, sl in doc.get("slowed_down", {}).items():
        fixes.append(f'<div class="fix warn"><div class="ic">◷</div><p><b>The {VIEW_LABEL[v].lower()} clip is slowed down by repeating frames.</b> '
                     f'{sl["frames"]} frames were collapsed to {sl["kept"]} distinct ones before measuring, so the videos here play '
                     'faster than the original.</p></div>')
    for v, sm in doc.get("slow_motion", {}).items():
        lo, hi = sm["range"]
        fixes.append(f'<div class="fix"><div class="ic">◷</div><p><b>The {VIEW_LABEL[v].lower()} clip is slow motion</b>, about '
                     f'{sm["slow_factor"]:.0f}× slower than real speed ({lo:.0f}× to {hi:.0f}×: your backswing takes {sm["backswing_s"]:.1f} s '
                     'on the clip, and a real one takes about 0.7 to 1.2 s). Positions are found at the swing\'s own pace.</p></div>')
    for v, e in doc["events"].items():
        if e["missing"]:
            why = f' ({e["why_missing"]})' if e.get("why_missing") else ""
            fixes.append(f'<div class="fix warn"><div class="ic">◔</div><p><b>Not found in the {VIEW_LABEL[v].lower()} clip:</b> '
                         f'{", ".join(e["missing"])}{why}. Checks that need them say "can\'t tell".</p></div>')
    if doc.get("reference_note"):
        fixes.append(f'<div class="fix"><div class="ic">↔</div><p>{esc(doc["reference_note"])}</p></div>')
    if doc.get("steps_not_finished"):
        items = "; ".join(f'{esc(k)}: {esc(m)}' for k, m in doc["steps_not_finished"].items())
        fixes.append(f'<div class="fix warn"><div class="ic">⚠</div><p><b>Some steps could not run on this video:</b> {items}.</p></div>')
    cam = doc["camera"]
    ok_deg = doc["camera_ok_deg"]
    if "dtl" in views:
        if cam.get("deg") is None:
            fixes.append('<div class="fix warn"><div class="ic">∠</div><p><b>We can\'t tell how your side-view camera is placed</b> '
                         f'({esc(cam.get("how", ""))}). Checks that depend on it say "can\'t tell".</p></div>')
        elif cam["deg"] > ok_deg:
            fixes.append(f'<div class="fix"><div class="ic">∠</div><p><b>Your side-view camera is about {cam["deg"]:.0f}° off straight behind you</b> '
                         '(worked out from how wide your body looks against your build). Side-view distances are corrected for it, '
                         'and a check answers only if the answer holds across the angle\'s uncertainty.</p></div>')
    low = doc["low_confidence_positions"]
    if low:
        txt = ", ".join(f'{x["position"]} in the {VIEW_LABEL[x["view"]].lower()}' for x in low)
        fixes.append(f'<div class="fix warn"><div class="ic">◔</div><p><b>Timing is uncertain for some moments:</b> {txt}. '
                     'Checks that depend on them say so.</p></div>')
    up = (doc.get("upload_check") or {}).get("line")
    note = f'<p class="upnote">{esc(up)}</p>' if up else ""
    return (f'<header>{note}<div class="top"><div><div class="eyebrow">Swing report</div><h1>{esc(doc["date"])}</h1></div></div>'
            f'<div class="views">{"".join(pills)}</div><p class="sub" style="margin-top:6px">{sub}</p>'
            f'<div class="fixes">{"".join(fixes)}</div></header>')


def swing(doc: dict) -> str:
    modes = doc["modes"]
    panels = []

    def rory_btn(view):
        return '<button type="button" data-mode="rory">vs Rory</button>' if "rory" in modes[view]["body"] else ""

    if "fo" in modes:
        panels.append(
            '<div class="panel" data-clip="fo"><div class="seg" role="group" aria-label="Front view video">'
            f'<button type="button" class="on" data-mode="you">Breakdown</button>{rory_btn("fo")}</div>'
            f'<video id="v-fo" src="{modes["fo"]["body"]["you"]["src"]}" poster="{modes["fo"]["body"]["you"]["poster"]}" playsinline muted preload="metadata"></video><span class="lab">Front view</span>'
            '<button class="play" type="button" aria-label="Play">▶</button><div class="chips" data-for="v-fo"></div></div>')
    if "dtl" in modes:
        club = "club" in modes["dtl"]
        kind = ('<div class="seg" role="group" aria-label="Side view: body or club path" data-axis="kind">'
                '<button type="button" class="on" data-kind="body">Body</button><button type="button" data-kind="club">Club path</button></div>'
                if club else "")
        ckey = ('<p class="ckey"><i style="background:#2fd35c"></i>Green: backswing. <i style="background:#ff9f1c"></i>Orange: downswing. '
                'Only stretches where the club was clearly visible are drawn. Dashed: lines set at address.'
                '<span class="rory-note"> Rory\'s clubhead leaves the frame near the top, so his loop there is drawn from the frames either side.</span></p>'
                if club else "")
        panels.append(
            f'<div class="panel" data-clip="dtl"><div class="segs">{kind}<div class="seg" role="group" aria-label="Side view video" data-axis="mode">'
            f'<button type="button" class="on" data-mode="you">Breakdown</button>{rory_btn("dtl")}</div></div>'
            f'<video id="v-dtl" src="{modes["dtl"]["body"]["you"]["src"]}" poster="{modes["dtl"]["body"]["you"]["poster"]}" playsinline muted preload="metadata"></video><span class="lab">Side view</span>'
            f'<button class="play" type="button" aria-label="Play">▶</button><div class="chips" data-for="v-dtl"></div>{ckey}</div>')
    if not panels:
        return ('<section id="swing"><div class="sec-head"><h2>Your swing</h2></div>'
                '<p class="sub">The overlay video could not be made for this clip; see the notes at the top. '
                'The checks below still ran.</p></section>')
    dots = ('<div class="dots" id="dots"><i class="on"></i><i></i></div>' if len(panels) > 1 else '')
    club_sub = (' <b>Club path</b> (side view) traces where your clubhead went, at ¼ speed; its positions run from setup to impact.'
                if "club" in modes.get("dtl", {}) else "")
    vs = ("<b>vs Rory</b> plays your swing next to Rory McIlroy's iron swing from the same side, sized to match and timed so "
          "each position (P1–P10) happens together." if any("rory" in m["body"] for m in modes.values()) else "")
    return ('<section id="swing"><div class="sec-head"><h2>Your swing</h2></div>'
            f'<div class="track" id="track">{"".join(panels)}</div>{dots}'
            '<div class="keyline"><span><i class="sw"></i>Body: set at address</span><span><i class="sw g"></i>Body: where you are now</span>'
            '<span>Tap a position to freeze there.</span></div>'
            f'<p class="sub">{vs}{club_sub}</p></section>')


def work_section(root: Path, doc: dict) -> str:
    cards = [c for c in doc["checks"] if c["card"] == "work"]
    rows_only = [c for c in doc["checks"] if c["verdict"] == "work" and c["card"] != "work"]
    if cards:
        body = "".join(card_html(root, c["slug"], "work", load_card(c["slug"], "work"), c, doc.get("coach", {}),
                                 doc.get("rory_drawn")) for c in cards)
        sub = ("Checked against Rory McIlroy hitting an iron, measured the same way. Only what held up is here.")
        return (f'<section id="top3"><div class="sec-head"><h2>What to work on</h2></div><p class="sub" style="margin:-6px 0 16px">{sub}</p>'
                f'<div class="cards{" one" if len(cards) == 1 else ""}">{body}</div></section>')
    msg = ("Nothing we checked stands out as something to work on in this video."
           if not rows_only else "Nothing here is firm enough to explain in full. The smaller items are listed under Everything we checked.")
    return (f'<section id="top3"><div class="sec-head"><h2>What to work on</h2></div>'
            f'<p class="sub" style="margin:-6px 0 16px">{msg}</p></section>')


def fine_section(root: Path, doc: dict) -> str:
    items = [c for c in doc["checks"] if c["card"] == "fine"]
    if not items:
        return ""
    out = []
    for c in items:
        card = load_card(c["slug"], "fine")
        vals = dict(c["vals"])
        vals.update(extras(card, c.get("flags", {}), vals))
        out.append(f'<details class="fine"><summary>{fmt(card["summary"], vals)}</summary>{card_html(root, c["slug"], "fine", card, c, doc.get("coach", {}), doc.get("rory_drawn"))}</details>')
    return ('<section id="fine"><div class="sec-head"><h2>Looked into, and fine</h2></div>'
            '<p class="sub" style="margin:-6px 0 12px">Checked against Rory\'s swing and fine. Tap one to see why.</p>' + "".join(out) + "</section>")


def checks_section(doc: dict) -> str:
    cnt = doc["counts"]
    summ = (f'<span class="st fl">{cnt["work"]} work on this</span><span class="st ok">{cnt["fine_rory"]} fine (Rory does it too)</span>'
            f'<span class="st ok">{cnt["fine"]} fine</span>'
            + (f'<span class="st ct">{cnt["close"]} too close to call</span>' if cnt.get("close") else "")
            + f'<span class="st ct">{cnt["cant"] - cnt.get("close", 0)} can\'t tell from this video</span>')
    cam = doc["camera"]
    sub = {"front": "", "club": "side view", "face": "read from the clubhead's leading edge"}
    if cam.get("deg") is None:
        sub["side"] = "camera angle unknown: these need it"
    elif cam["deg"] > doc["camera_ok_deg"]:
        sub["side"] = f'camera about {cam["deg"]:.0f}° off: corrected for it'
    else:
        sub["side"] = f'camera within {max(cam["deg"], 1):.0f}° of straight behind you'
    rows = []
    for g in GROUP_ORDER:
        items = [c for c in doc["checks"] if c["group"] == g]
        if not items:
            continue
        s = f"<span>{sub[g]}</span>" if sub.get(g) else ""
        rows.append(f'<div class="grp">{GROUP_TITLE[g]} {s}</div>')
        for c in items:
            cls, label = VERDICT["close" if c.get("close_call") else c["verdict"]]
            rows.append(f'<div class="row"><span class="n">{esc(c["name"])}</span><span class="st {cls}">{label}</span>'
                        f'<span class="d">{esc(tidy(c["detail"]))}</span></div>')
    missing = ""
    if "fo" not in doc["views"]:
        missing = "No front-view video was given, so the front-view checks were not run. "
    if "dtl" not in doc["views"]:
        missing = "No side-view video was given, so the side-view, club path and club face checks were not run. "
    tbl = "".join(
        f'<tr><th>{esc(c["name"])}</th><td>{"–" if c["value"] is None else c["value"]}</td><td>{"" if c["rory"] is None else c["rory"]}</td>'
        f'<td>{esc(rule_text(c["rule"]))}</td></tr>' for c in doc["checks"])
    details = ('<details class="more"><summary>Details</summary><div class="more-body">'
               '<p class="why" style="margin:0">Raw figures as measured: distances are fractions of your shoulder-to-hip length '
               '(about 50 cm); angles are degrees. The rows above show distances in cm.</p>'
               f'<table class="vt"><thead><tr><th>Check</th><th>You</th><th>Rory</th><th>Rule</th></tr></thead><tbody>{tbl}</tbody></table>'
               '</div></details>')
    return ('<section id="checks"><div class="sec-head"><h2>Everything we checked</h2></div>'
            '<p class="sub" style="margin:-6px 0 12px">Every check runs on every swing. If the camera can\'t support one, we say so '
            f'instead of guessing. “Rory” is the same check on his swing from the same view. {missing}</p>'
            f'<div class="summary-line">{summ}</div><div class="checks">{"".join(rows)}{details}</div></section>')


def rule_text(r: dict) -> str:
    k = r["kind"]
    if k == "flag_below":
        return f'Work on this below {r["threshold"]}'
    if k == "flag_above":
        return f'Work on this above {r["threshold"]}'
    if k == "unflagged":
        return "never flagged; fine or can't tell"
    if k == "limits":
        parts = [f'{"above" if side == "high" else "below"} {r[side]["threshold"] if not isinstance(r[side]["threshold"], dict) else "/".join(str(x) for x in r[side]["threshold"].values())}'
                 + (" (can't tell: unsteady)" if r[side].get("unsteady") else "")
                 for side in ("high", "low") if r.get(side)]
        return "Work on this " + " or ".join(parts) + ("; corrected for the side camera's angle" if r.get("camera") else "")
    if k == "needs_camera":
        return "never flagged; corrected for the side camera's angle, can't tell if the angle leaves it open"
    return "numbers only"


def footer(root: Path, doc: dict) -> str:
    by: dict[str, list[str]] = {}
    for c in doc["checks"]:
        if c["card"] not in ("work", "fine"):
            continue
        for clip in load_card(c["slug"], c["card"]).get("clips", []):
            by.setdefault(clip["channel"], [])
            if clip["video"] not in by[clip["channel"]]:
                by[clip["channel"]].append(clip["video"])
    li = "".join(f'<li><b>{esc(ch)}</b>: {esc(" · ".join(v))}</li>' for ch, v in by.items())
    li += ("<li><b>Rory McIlroy iron swings</b> (raw slow-motion, no analysis): EKGolf front view (cIzCvY3478U) "
           "and a side-view clip (DYC9k0SICao)</li>")
    coach = doc.get("coach") or {}
    source = ("the clips play from YouTube, at moments found in your coaching store" if coach.get("youtube") else
              "the clips are cut from your coaching store when the report is built")
    if coach.get("available"):
        jockey = (f'<p class="jockey">Coach moments found in your coaching store with TwelveLabs Jockey · '
                  f'{coach["videos"]} videos searched</p>')
    elif coach.get("line"):
        jockey = f'<p class="jockey">{esc(coach["line"])}</p>'
    else:
        jockey = ""
    return ('<footer><div class="eyebrow">Coaches cited</div><ul>' + li + '</ul>'
            '<p><b>How this report works.</b> Numbers come from tracking body points and the club on your own video. Rory\'s clips go through '
            f'the same steps. Each coach line was checked against that moment\'s transcript; {source}.</p>'
            '<p class="note">Your videos stay on this computer. Nothing here is uploaded.</p>' + jockey + '</footer>')


def write(root: Path, doc: dict) -> Path:
    tpl = (TEMPLATES / "report.html").read_text()
    doc = dict(doc)
    doc.setdefault("camera_ok_deg", json.loads(DETECTORS.read_text())["camera_ok_deg"])
    modes = {f"v-{v}": m for v, m in doc["modes"].items()}
    page = (tpl.replace("<!--@HEADER-->", header(doc)).replace("<!--@SWING-->", swing(doc))
            .replace("<!--@WORK-->", work_section(root, doc)).replace("<!--@FINE-->", fine_section(root, doc))
            .replace("<!--@CHECKS-->", checks_section(doc)).replace("<!--@FOOTER-->", footer(root, doc))
            .replace("/*@MODES*/", json.dumps(modes)))
    out = root / "index.html"
    out.write_text(page)
    return out

