"""Builds the result tables and figures of one or more experiment grids.

Usage:
    .venv/bin/python scripts/build_report.py main bear2022

Outputs go to ``data/results/<name>/report/`` (``tables/*.csv`` and ``figures/*.pdf|png``).
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from tfm import config, figures, report

LOGGER = logging.getLogger(__name__)

# Number of training-progress points of the resampled learning curves.
LEARNING_CURVE_POINTS = 50
# Reward whose allocations are drawn in the weights figure (the primary reward), when the
# grid includes it; otherwise the grid's first reward is used.
WEIGHTS_REWARD = "dsr"


def build(name: str) -> None:
    """Builds every table and figure of one experiment.

    Args:
        name: Experiment name (folder under ``data/results``).
    """
    result_dir = config.RESULTS_DIR / name
    tables_dir = result_dir / "report" / "tables"
    figures_dir = result_dir / "report" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    results = report.load_results(result_dir)
    LOGGER.info(
        "%s: %d runs, %d test days (%s to %s)",
        name,
        len(results.runs),
        len(results.returns),
        results.returns.index[0].date(),
        results.returns.index[-1].date(),
    )

    overall = report.overall_table(results)
    overall.to_csv(tables_dir / "overall.csv")
    fold_sharpe = report.fold_table(results, "sharpe")
    fold_sharpe.to_csv(tables_dir / "fold_sharpe.csv")
    report.fold_table(results, "turnover").to_csv(tables_dir / "fold_turnover.csv")
    report.fold_seed_sharpe(results).to_csv(tables_dir / "run_sharpe.csv", index=False)
    signal_tests = report.signal_tests(results)
    if not signal_tests.empty:
        signal_tests.to_csv(tables_dir / "signal_tests.csv", index=False)
    baseline_tests = report.baseline_tests(results)
    baseline_tests.to_csv(tables_dir / "baseline_tests.csv", index=False)
    compute = report.compute_table(results, result_dir)
    compute.to_csv(tables_dir / "compute.csv")

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        columns = ["sharpe_mean", "sharpe_sd", "ensemble_sharpe", "ann_return_mean"]
        columns += ["max_drawdown_mean", "turnover_mean"]
        LOGGER.info("Overall:\n%s", overall[columns].round(3))
        LOGGER.info("Sharpe per fold:\n%s", fold_sharpe.round(2))
        if not signal_tests.empty:
            LOGGER.info("Signal tests:\n%s", signal_tests.round(3))
        LOGGER.info("Baseline tests:\n%s", baseline_tests.round(3))
        LOGGER.info("Compute:\n%s", compute.round(3))

    figures.apply_style()
    algos = sorted(results.runs["algo"].unique())
    rewards = list(dict.fromkeys(results.runs["reward"]))
    variants = [v for v in ("pm", "px") if v in set(results.returns.columns.get_level_values(2))]
    ensemble = report.ensemble_returns(results)
    figures.save(
        figures.equity_grid(
            ensemble,
            results.folds,
            algos,
            rewards,
            variants,
            ("buy_and_hold", "equal_weight", "min_variance"),
        ),
        figures_dir,
        "equity",
    )
    agents = [s for s in fold_sharpe.index if s not in report.BASELINE_NAMES]
    groups = {v: [s for s in agents if s.endswith(f"-{v}")] for v in variants}
    groups |= {b: [b] for b in report.REFERENCE_BASELINES}
    figures.save(figures.fold_sharpe(fold_sharpe, groups), figures_dir, "fold_sharpe")
    weights_reward = WEIGHTS_REWARD if WEIGHTS_REWARD in rewards else rewards[0]
    panels = {
        f"{algo.upper()}, reward {weights_reward}, {figures.SERIES_LABELS[variant]}": (
            report.mean_weights(result_dir, algo, weights_reward, variant)
        )
        for algo in algos
        for variant in variants
    }
    figures.save(figures.weights_area(panels, results.folds), figures_dir, "weights")
    curves = report.learning_curves(results, LEARNING_CURVE_POINTS)
    curves.to_csv(tables_dir / "learning_curves.csv", index=False)
    if curves.empty:
        LOGGER.info("No run has %d episodes; learning figure skipped", LEARNING_CURVE_POINTS)
    else:
        figures.save(figures.learning_grid(curves, algos, rewards), figures_dir, "learning")
    LOGGER.info("Wrote %s and %s", tables_dir, figures_dir)


def main() -> None:
    """Builds the report of every experiment named on the command line."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="Experiment names, e.g. main bear2022.")
    for name in parser.parse_args().names:
        build(name)


if __name__ == "__main__":
    main()
