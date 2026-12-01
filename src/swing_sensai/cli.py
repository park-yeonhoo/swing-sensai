"""Command line: `sensai analyze --side S [--front F] [--name N] [--youtube-clips]`."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sensai",
                                 description="Swing SensAI: an AI golf swing coach. Phone video in, report out.")
    sub = ap.add_subparsers(dest="command", required=True)
    an = sub.add_parser("analyze", help="analyse one swing and write its report page",
                        description="Analyse one swing filmed from the side and/or the front. "
                                    "Writes out/reports/<name>/index.html.")
    an.add_argument("--side", type=Path, help="down-the-line video (camera behind you)")
    an.add_argument("--front", type=Path, help="face-on video (camera facing you)")
    an.add_argument("--name", help="report folder name (default: from the file names)")
    an.add_argument("--youtube-clips", action="store_true",
                    help="play lesson moments as YouTube embeds instead of cutting them from your coaching store, "
                         "so the report holds no coaching footage")
    a = ap.parse_args(argv)

    if not (a.side or a.front):
        an.error("give --side and/or --front")
    for p in (a.side, a.front):
        if p and not p.expanduser().exists():
            an.error(f"no such file: {p}")
    from .pipeline import run  # heavy imports only once the arguments are good

    run(front=a.front, side=a.side, name=a.name, youtube_clips=a.youtube_clips)
