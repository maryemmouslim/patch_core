"""LightShift-PatchCore : code réutilisé par toutes les étapes (etape2/, etape3/, ...)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["data_root"] = str(ROOT / cfg["data_root"])
    cfg["split_file"] = str(ROOT / cfg["split_file"])
    return cfg
