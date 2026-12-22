"""Tests for src/utils/config.py (config-driven development guardrails)."""

from __future__ import annotations

import pytest

from src.utils.config import load_config


def test_real_config_loads() -> None:
    """The repository's config.yaml must parse and contain every section."""
    cfg = load_config("config.yaml")

    for section in ("data", "universe", "screening", "backtest", "output"):
        assert section in cfg
    assert len(cfg["universe"]) >= 2
    assert cfg["backtest"]["entry_z"] > cfg["backtest"]["exit_z"]


def test_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_missing_section_raises(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("data: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required sections"):
        load_config(path)


def test_empty_universe_raises(tmp_path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text(
        """
data: {start: "2020-01-01", end: "2025-01-01", fill_method: ffill}
universe: []
screening: {}
backtest: {}
walkforward: {}
output: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="universe"):
        load_config(path)
