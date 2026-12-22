"""End-to-end Phase 1 pipeline: load -> screen -> backtest -> report.

Run from the repository root::

    python -m src.pipeline            # full run using config.yaml
    python -m src.pipeline --no-plots # skip PNG generation

Outputs (under ``output.dir``):
    screening.csv          all screened pairs with p-values / half-lives
    top_pairs.csv          the surviving pairs that were backtested
    trades/<PAIR>.csv      trade log per pair
    summary.csv            per-pair performance metrics
    summary.json           aggregate metrics
    plots/*.png            screening scatter, diagnostics, equity curves
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

# Headless backend for CLI runs (must be set before pyplot is imported).
import matplotlib

matplotlib.use("Agg")

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.plots import (
    plot_equity,
    plot_pair_diagnostics,
    plot_screening,
    plot_walkforward_equity,
    plot_walkforward_folds,
    save_summary_chart,
)
from src.backtest.spread import build_signals
from src.backtest.walkforward import WalkforwardResult, run_walkforward
from src.data.loader import load_prices
from src.screening.cointegration import screen_pairs
from src.utils.config import load_config

logger = logging.getLogger(__name__)

SUMMARY_COLUMNS = [
    "pair",
    "n_trades",
    "win_rate",
    "total_pnl",
    "total_return_pct",
    "avg_pnl",
    "profit_factor",
    "avg_mae",
    "worst_mae",
    "avg_bars_held",
    "max_drawdown_pct",
    "sharpe",
    "total_costs",
    "final_equity",
    "blown_up",
]


def _safe_name(pair: tuple[str, str]) -> str:
    """``('KO', 'PEP')`` -> ``KO_PEP`` (filesystem-safe)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{pair[0]}_{pair[1]}")


def run_pipeline(
    cfg: dict[str, Any],
    make_plots: bool = True,
    walk_forward: bool = False,
) -> dict[str, Any]:
    """Execute the full research pipeline described in AGENT.md.

    Args:
        cfg: Parsed config dict (see ``config.yaml``).
        make_plots: Whether to write PNGs under ``output.dir/plots``.
        walk_forward: Also run walk-forward (out-of-sample) validation on
            the screened universe.

    Returns:
        Dict with ``screening``, ``summaries`` (DataFrames), ``results``
        (list of :class:`BacktestResult`), ``output_dir`` and — when
        requested — ``walkforward`` (:class:`WalkforwardResult`).
    """
    data_cfg, out_cfg = cfg["data"], cfg["output"]
    out_dir = Path(out_cfg["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    trades_dir = out_dir / "trades"

    # 1) Data ----------------------------------------------------------------
    universe: list[str] = list(cfg["universe"])
    logger.info("Loading %d tickers (%s -> %s)", len(universe), data_cfg["start"], data_cfg["end"])
    prices = load_prices(
        tickers=universe,
        start=data_cfg["start"],
        end=data_cfg["end"],
        fill_method=data_cfg["fill_method"],
    )
    logger.info("Price matrix: %d rows x %d columns", *prices.shape)

    # 2) Screening -----------------------------------------------------------
    screening = screen_pairs(prices, cfg)
    screening_path = out_dir / "screening.csv"
    screening.to_csv(screening_path, index=False)
    logger.info(
        "Screened %d pairs, %d tradeable (p < %s, HL in [%s, %s])",
        len(screening),
        int(screening["tradeable"].sum()) if not screening.empty else 0,
        cfg["screening"]["pvalue_threshold"],
        cfg["screening"]["min_half_life_days"],
        cfg["screening"]["max_half_life_days"],
    )

    if make_plots and not screening.empty:
        plot_screening(screening, cfg, plots_dir / "screening_scatter.png")

    top_n = int(cfg["screening"]["top_n_pairs"])
    candidates = screening[screening["tradeable"]].head(top_n)

    # 3) Backtest ------------------------------------------------------------
    results: list[BacktestResult] = []
    summaries: list[dict[str, Any]] = []
    trades_dir.mkdir(parents=True, exist_ok=True)

    for row in candidates.itertuples(index=False):
        pair = (row.stockA, row.stockB)
        logger.info("Backtesting %s/%s (p=%.4g, HL=%.1f)", pair[0], pair[1], row.pvalue, row.half_life)
        signals = build_signals(prices, pair[0], pair[1], cfg)
        result = run_backtest(signals, cfg)
        results.append(result)
        summaries.append(result.summary)

        name = _safe_name(pair)
        if not result.trades.empty:
            result.trades.to_csv(trades_dir / f"{name}.csv", index=False)

        if make_plots:
            plot_pair_diagnostics(signals, result, cfg, plots_dir / f"{name}_diagnostics.png")
            plot_equity(result, cfg, plots_dir / f"{name}_equity.png")

    summaries_df = pd.DataFrame(summaries)
    if not summaries_df.empty:
        summaries_df = summaries_df[SUMMARY_COLUMNS]
        summaries_df = summaries_df.sort_values("total_pnl", ascending=False)
        summaries_df.to_csv(out_dir / "summary.csv", index=False)

        agg = {
            "pairs_backtested": int(len(summaries_df)),
            "total_pnl": float(summaries_df["total_pnl"].sum()),
            "mean_sharpe": float(summaries_df["sharpe"].mean()),
            "mean_win_rate": float(summaries_df["win_rate"].mean()),
            "total_trades": int(summaries_df["n_trades"].sum()),
            "worst_drawdown_pct": float(summaries_df["max_drawdown_pct"].min()),
        }
        (out_dir / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
        if make_plots:
            save_summary_chart(summaries_df, plots_dir / "pnl_by_pair.png")
    else:
        agg = {"pairs_backtested": 0, "note": "No tradeable pairs passed the screen"}

    # Candidates that screened in but were cut by top_n still get reported.
    screened_path = out_dir / "top_pairs.csv"
    screening[screening["tradeable"]].to_csv(screened_path, index=False)

    # 4) Walk-forward (out-of-sample) validation -----------------------------
    wf: WalkforwardResult | None = None
    if walk_forward:
        wf = run_walkforward(prices, cfg)
        wf.fold_summary.to_csv(out_dir / "walkforward_folds.csv", index=False)
        wf.selection_counts.rename("folds_selected").to_csv(
            out_dir / "walkforward_selection.csv"
        )
        if not wf.oos_trades.empty:
            wf.oos_trades.to_csv(out_dir / "walkforward_trades.csv", index=False)
        (out_dir / "walkforward_summary.json").write_text(
            json.dumps(wf.summary, indent=2), encoding="utf-8"
        )
        if make_plots:
            plot_walkforward_equity(
                wf.equity, wf.fold_summary, cfg, plots_dir / "walkforward_equity.png"
            )
            plot_walkforward_folds(wf.fold_summary, plots_dir / "walkforward_folds.png")

    logger.info("Done. Results written to %s/", out_dir)
    return {
        "screening": screening,
        "summaries": summaries_df,
        "results": results,
        "aggregate": agg,
        "walkforward": wf,
        "output_dir": out_dir,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point.

    Args:
        argv: Optional argument list (uses ``sys.argv[1:]`` when None).

    Returns:
        The pipeline result dict from :func:`run_pipeline`.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Phase 1 pairs-trading research pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG generation")
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Also run walk-forward (screen on train, trade on test) validation",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    return run_pipeline(cfg, make_plots=not args.no_plots, walk_forward=args.walk_forward)


if __name__ == "__main__":
    run = main()
    if not run["summaries"].empty:
        print(run["summaries"].to_string(index=False))
    if run.get("walkforward") is not None:
        wf: WalkforwardResult = run["walkforward"]
        print("\nWalk-forward (out-of-sample) folds:")
        print(wf.fold_summary.to_string(index=False))
        print("\nOOS summary:", json.dumps(wf.summary, indent=2))
