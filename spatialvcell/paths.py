"""Environment-driven path resolution for SpatialVCell (zero hardcoded personal/server paths)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SPATIALVCELL_DATA_ROOT", str(REPO_ROOT / "data"))).resolve()
CHECKPOINT_ROOT = Path(os.environ.get("SPATIALVCELL_CHECKPOINT_ROOT", str(REPO_ROOT / "checkpoints"))).resolve()

ZOO_DIR = CHECKPOINT_ROOT / "specialist_zoo"
ASSETS_DIR = ZOO_DIR / "assets"
CONFIGS_DIR = REPO_ROOT / "configs"
ADAPTERS_DIR = ZOO_DIR / "adapters"
CALIBRATORS_DIR = ZOO_DIR / "calibrators"
AUDITS_DIR = ZOO_DIR / "audits"
RESULTS_DIR = REPO_ROOT / "outputs"
LOGS_DIR = REPO_ROOT / "outputs" / "logs"

SPEC_DATA_DIR = DATA_ROOT / "specialist_v1"
BACKBONES_DIR = CHECKPOINT_ROOT / "pretrained_backbones"
REGISTRY_PATH = CONFIGS_DIR / "registry_v2_4.yaml"

SUBTYPES = ["venous_ec", "arterial_ec", "cd4_t", "cd14_mono"]
FM_NAMES = ["arc_state", "scgpt", "geneformer_v2", "scfoundation"]
SEEDS = [42, 43, 44, 45, 46]
