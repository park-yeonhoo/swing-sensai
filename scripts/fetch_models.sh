#!/usr/bin/env bash
# Downloads the model weights into models/ from each project's official release.
# RTMPose weights are fetched by rtmlib on first run, so they are not listed here.
# Each file is checked against the SHA-256 it had when this pipeline was validated, so a
# weight file that changed upstream stops the setup instead of silently changing the results.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models/sam2 models/nlf

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

get() {  # url dest sha256
  if [[ ! -s "$2" ]]; then
    echo "fetching $2"
    curl -fL --retry 3 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
  local got
  got=$(sha256 "$2")
  if [[ "$got" != "$3" ]]; then
    echo "$2 has SHA-256 $got, expected $3; delete it and run again" >&2
    exit 1
  fi
  echo "have $2"
}

# MediaPipe Pose Landmarker (Apache 2.0)
get https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task \
    models/pose_landmarker_heavy.task \
    64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b

# SAM 2.1 base+ (Apache 2.0)
get https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
    models/sam2/sam2.1_hiera_base_plus.pt \
    a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5

# NLF-L, used only to read the camera angle from a side-view clip.
# Its weights are for non-commercial research use (NLF and SMPL licences).
get https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.patch1.torchscript \
    models/nlf/nlf_l_multi_0.3.2.patch1.torchscript \
    9959e18885382b96c7ca12351deefce8c6f4892dbdc09f4a65c5482e279e8b93

echo "done"
