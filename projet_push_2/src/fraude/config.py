"""Chemins et réglages."""

import os
from pathlib import Path

import yaml

ROOT = Path(os.getenv("FRAUDE_ROOT", Path(__file__).parents[2]))
RAW = ROOT / "data" / "brut"
PREPARED = ROOT / "data" / "prepare"
MODEL = ROOT / "models" / "model.joblib"
METRICS = ROOT / "reports" / "metrics.json"


def params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def database_url() -> str:
    return os.getenv("DATABASE_URL") or f"sqlite:///{(ROOT / 'var' / 'fraude.db').as_posix()}"
