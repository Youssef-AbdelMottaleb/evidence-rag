"""Load config.yaml and resolve paths relative to the repository root."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml, or the file named by the EVIDENCE_RAG_CONFIG environment variable."""
    env = os.environ.get("EVIDENCE_RAG_CONFIG")
    cfg_path = Path(path) if path else Path(env) if env else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["paths"] = {k: str((ROOT / v).resolve()) if not Path(v).is_absolute() else v
                    for k, v in cfg["paths"].items()}
    return cfg
