#!/usr/bin/env bash
# Downloads Rory McIlroy's two reference clips from YouTube into reference/clips/.
# Only the image side-by-sides need them; the rest of the report runs on the data in reference/.
# The footage belongs to its owners, so it is fetched on your machine and never committed.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v yt-dlp >/dev/null || { echo "needs yt-dlp: https://github.com/yt-dlp/yt-dlp#installation" >&2; exit 1; }
mkdir -p reference/clips

fetch() {  # youtube id, reference key
  local out="reference/clips/$1.mp4"
  if [[ ! -s "$out" ]]; then
    echo "fetching $out"
    yt-dlp -q -f "bv*+ba/b" --merge-output-format mp4 -o "$out" "https://www.youtube.com/watch?v=$1"
  fi
  # The stored keypoints index this clip's frames, so a different encode must not slip in.
  local want got
  want=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['n_frames'])" "reference/$2/keypoints.json")
  got=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$out")
  if [[ "$got" != "$want" ]]; then
    echo "$out has $got frames, but reference/$2 was measured on $want; delete it and fetch again" >&2
    exit 1
  fi
  echo "have $out ($got frames)"
}

fetch cIzCvY3478U rory_fo   # face-on, iron, slow motion
fetch DYC9k0SICao rory_dtl  # down-the-line, iron
