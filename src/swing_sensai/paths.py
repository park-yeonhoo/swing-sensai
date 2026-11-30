"""Every file location the analyzer reads or writes.

The analyzer runs from a clone of the repo: the fault catalogue, the detector settings and the
reference swing are versioned files at the repo root, and scripts/fetch_models.sh puts the model
weights in models/.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DETECTORS = ROOT / "detectors.json"
CARDS = ROOT / "cards"
CATALOGUE = ROOT / "catalogue" / "faults"
TEMPLATES = ROOT / "templates"
CONFIG = ROOT / "config"

MODELS = ROOT / "models"
SAM2_CKPT = MODELS / "sam2" / "sam2.1_hiera_base_plus.pt"
NLF_PATH = MODELS / "nlf" / "nlf_l_multi_0.3.2.patch1.torchscript"
MP_POSE_MODEL = MODELS / "pose_landmarker_heavy.task"

# Rory McIlroy's swing, measured once with this pipeline (see tools/build_reference.py).
REFERENCE = ROOT / "reference"
# His source clips, which are not ours to ship: scripts/fetch_reference.sh downloads them here.
REFERENCE_CLIPS = REFERENCE / "clips"

OUT = ROOT / "out"
REPORTS = OUT / "reports"
