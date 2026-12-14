"""Builds the result tables and figures of one or more experiment grids.

Usage:
    .venv/bin/python scripts/build_report.py main bear2022
    .venv/bin/python scripts/build_report.py main bear2022 --lang en es

Outputs go to ``data/results/<name>/report/`` (``tables/*.csv`` and ``figures/*.pdf|png``).
English figures keep the plain names (``equity.pdf``); other languages add a suffix
(``equity_es.pdf``).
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


def figure_name(stem: str, lang: str) -> str:
    """Returns the file name of a figure in a language.

    Args:
        stem: Figure name, e.g. ``equity``.
        lang: Language code.

    Returns:
        ``stem`` for the default language, ``stem_<lang>`` otherwise.
    """
    return stem if lang == figures.DEFAULT_LANGUAGE else f"{stem}_{lang}"


def build(name: str, langs: tuple[str, ...] = (figures.DEFAULT_LANGUAGE,)) -> None:
    """Builds every table and figure of one experiment.

    Args:
        name: Experiment name (folder under ``data/results``).
        langs: Languages in which the figures are drawn.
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
    agents = [s for s in fold_sharpe.index if s not in report.BASELINE_NAMES]
    groups = {v: [s for s in agents if s.endswith(f"-{v}")] for v in variants}
    groups |= {b: [b] for b in report.REFERENCE_BASELINES}
    weights_reward = WEIGHTS_REWARD if WEIGHTS_REWARD in rewards else rewards[0]
    weights = {
        (algo, variant): report.mean_weights(result_dir, algo, weights_reward, variant)
        for algo in algos
        for variant in variants
    }
    curves = report.learning_curves(results, LEARNING_CURVE_POINTS)
    curves.to_csv(tables_dir / "learning_curves.csv", index=False)
    if curves.empty:
        LOGGER.info("No run has %d episodes; learning figure skipped", LEARNING_CURVE_POINTS)
    for lang in langs:
        figures.save(
            figures.equity_grid(
                ensemble,
                results.folds,
                algos,
                rewards,
                variants,
                ("buy_and_hold", "equal_weight", "min_variance"),
                lang,
            ),
            figures_dir,
            figure_name("equity", lang),
        )
        figures.save(
            figures.fold_sharpe(fold_sharpe, groups, lang),
            figures_dir,
            figure_name("fold_sharpe", lang),
        )
        panels = {
            figures.text("panel", lang, algo=algo.upper(), reward=weights_reward)
            + f", {figures.text(variant, lang)}": frame
            for (algo, variant), frame in weights.items()
        }
        figures.save(
            figures.weights_area(panels, results.folds, lang),
            figures_dir,
            figure_name("weights", lang),
        )
        if not curves.empty:
            figures.save(
                figures.learning_grid(curves, algos, rewards, lang),
                figures_dir,
                figure_name("learning", lang),
            )
    LOGGER.info("Wrote %s and %s", tables_dir, figures_dir)


def main() -> None:
    """Builds the report of every experiment named on the command line."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="Experiment names, e.g. main bear2022.")
    parser.add_argument(
        "--lang",
        nargs="+",
        choices=figures.LANGUAGES,
        default=[figures.DEFAULT_LANGUAGE],
        help="Languages of the figures (default: en).",
    )
    args = parser.parse_args()
    for name in args.names:
        build(name, tuple(args.lang))


if __name__ == "__main__":
    main()
