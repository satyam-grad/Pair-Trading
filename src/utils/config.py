"""Config-driven development helper: every threshold lives in config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and lightly validate the YAML configuration.

    Args:
        path: Path to the YAML file. Defaults to ``config.yaml`` in the CWD.

    Returns:
        Nested dictionary of configuration sections.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a required top-level section is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh) or {}

    required = ("data", "universe", "screening", "backtest", "walkforward", "output")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"config.yaml missing required sections: {missing}")

    if not cfg["universe"]:
        raise ValueError("config.yaml: `universe` must contain at least one ticker")

    return cfg
