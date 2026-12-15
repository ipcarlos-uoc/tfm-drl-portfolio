"""Tests of the aggregation of experiment results into tables and figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm import config, figures, metrics, report

FOLD_DAYS = {
    "2025Q1": pd.bdate_range("2025-01-02", periods=30),
    "2025Q2": pd.bdate_range("2025-04-01", periods=30),
}
SEEDS = (0, 1, 2)
EPISODES = 40
PM_EDGE = 0.002


def _daily(dates: pd.DatetimeIndex, returns: np.ndarray, cash: float) -> pd.DataFrame:
    """Builds a daily outcome frame with constant weights.

    Args:
        dates: Test days.
        returns: Daily net returns.
        cash: Cash weight; the rest is split equally across risky assets.

    Returns:
        A frame in the runner's file format.
    """
    risky = (1.0 - cash) / len(config.RISKY_ASSETS)
    frame = pd.DataFrame({"date": dates, "net_return": returns, "turnover": 0.01})
    for asset in config.RISKY_ASSETS:
        frame[f"w_{asset}"] = risky
    frame[f"w_{config.CASH}"] = cash
    return frame


@pytest.fixture
def result_dir(tmp_path: Path) -> Path:
    """Writes a small grid: PPO with one reward, both variants, three seeds, two folds."""
    rng = np.random.default_rng(0)
    runs_dir, base_dir = tmp_path / "runs", tmp_path / "baselines"
    runs_dir.mkdir()
    base_dir.mkdir()
    for fold, dates in FOLD_DAYS.items():
        market = rng.normal(0.0, 0.01, len(dates))
        for name in ("buy_and_hold", "equal_weight", "min_variance", "random_s0", "random_s1"):
            _daily(dates, market * 0.8, 0.0).to_csv(base_dir / f"{fold}_{name}.csv", index=False)
        for signals in (True, False):
            for seed in SEEDS:
                noise = rng.normal(0.0, 0.002, len(dates))
                returns = market * 0.5 + noise + (PM_EDGE if signals else 0.0)
                variant = "pm" if signals else "px"
                run_id = f"{fold}_ppo_dsr_{variant}_s{seed}"
                frame = _daily(dates, returns, cash=0.1 * (seed + 1))
                frame.to_csv(runs_dir / f"{run_id}.csv", index=False)
                summary = {
                    "fold": fold,
                    "algo": "ppo",
                    "reward": "dsr",
                    "signals": signals,
                    "seed": seed,
                    "run_id": run_id,
                    "train_seconds": 10.0,
                    "episode_rewards": list(np.arange(EPISODES, dtype=float)),
                    "metrics": metrics.summary(returns, np.full(len(dates), 0.01)),
                }
                (runs_dir / f"{run_id}.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame({"duration": [100.0], "energy_consumed": [0.5], "emissions": [0.1]}).to_csv(
        tmp_path / "emissions.csv", index=False
    )
    return tmp_path


def test_load_results_stitches_folds_in_date_order(result_dir: Path) -> None:
    results = report.load_results(result_dir)
    expected_days = sum(len(d) for d in FOLD_DAYS.values())
    assert len(results.returns) == expected_days
    assert results.returns.index.is_monotonic_increasing
    assert len(results.runs) == 2 * len(SEEDS) * len(FOLD_DAYS)
    agent_columns = [c for c in results.returns.columns if c[0] == "ppo"]
    assert len(agent_columns) == 2 * len(SEEDS)
    random_seeds = [c[3] for c in results.returns.columns if c[1] == "random"]
    assert random_seeds == [0, 1]
    assert set(results.folds) == set(FOLD_DAYS)


def test_load_results_rejects_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    with pytest.raises(FileNotFoundError):
        report.load_results(tmp_path)


def test_ensemble_is_mean_across_seeds(result_dir: Path) -> None:
    results = report.load_results(result_dir)
    ensemble = report.ensemble_returns(results)
    manual = results.returns.xs(("ppo", "dsr", "pm"), axis=1, level=[0, 1, 2]).mean(axis=1)
    np.testing.assert_allclose(ensemble["PPO-dsr-pm"].to_numpy(), manual.to_numpy())
    assert "equal_weight" in ensemble.columns


def test_overall_table_counts_seeds(result_dir: Path) -> None:
    table = report.overall_table(report.load_results(result_dir))
    assert table.loc["PPO-dsr-pm", "seeds"] == len(SEEDS)
    assert table.loc["random", "seeds"] == 2
    assert table.loc["PPO-dsr-pm", "sharpe_mean"] > table.loc["PPO-dsr-px", "sharpe_mean"]


def test_fold_table_has_one_column_per_fold(result_dir: Path) -> None:
    table = report.fold_table(report.load_results(result_dir))
    assert list(table.columns) == list(FOLD_DAYS)
    assert table.notna().all().all()


def test_signal_tests_pair_runs_and_detect_edge(result_dir: Path) -> None:
    tests = report.signal_tests(report.load_results(result_dir))
    row = tests[(tests["algo"] == "ppo") & (tests["reward"] == "dsr")].iloc[0]
    assert row["pairs"] == len(SEEDS) * len(FOLD_DAYS)
    assert row["mean_diff"] > 0
    assert row["pm_wins"] == 1.0
    assert row["boot_diff"] > 0
    assert tests.iloc[-1]["algo"] == "all"


def test_signal_tests_empty_without_pm_runs(result_dir: Path) -> None:
    for path in (result_dir / "runs").glob("*_pm_*"):
        path.unlink()
    assert report.signal_tests(report.load_results(result_dir)).empty


def test_baseline_tests_cover_every_agent_and_reference(result_dir: Path) -> None:
    tests = report.baseline_tests(report.load_results(result_dir))
    assert len(tests) == 2 * len(report.REFERENCE_BASELINES)
    assert (tests["ci_low"] <= tests["ci_high"]).all()


def test_mean_weights_average_seeds_and_sum_to_one(result_dir: Path) -> None:
    weights = report.mean_weights(result_dir, "ppo", "dsr", "pm")
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    expected_cash = np.mean([0.1 * (s + 1) for s in SEEDS])
    np.testing.assert_allclose(weights[config.CASH], expected_cash)


def test_learning_curves_average_episode_bins(result_dir: Path) -> None:
    points = 4
    curves = report.learning_curves(report.load_results(result_dir), points)
    subset = curves[curves["variant"] == "pm"]
    bin_size = EPISODES // points
    expected = [np.arange(i * bin_size, (i + 1) * bin_size).mean() for i in range(points)]
    np.testing.assert_allclose(subset["mean"], expected)
    np.testing.assert_allclose(subset["progress"], (np.arange(points) + 0.5) / points)


def test_learning_curves_empty_when_runs_are_too_short(result_dir: Path) -> None:
    curves = report.learning_curves(report.load_results(result_dir), EPISODES + 1)
    assert curves.empty
    assert {"algo", "reward", "variant", "progress", "mean", "std"} <= set(curves.columns)


def test_compute_table_adds_tracker_totals(result_dir: Path) -> None:
    table = report.compute_table(report.load_results(result_dir), result_dir)
    assert table.loc["ppo", "runs"] == 2 * len(SEEDS) * len(FOLD_DAYS)
    assert table.loc["total", "energy_kwh"] == pytest.approx(0.5)
    assert table.loc["total", "emissions_kg"] == pytest.approx(0.1)


def test_figures_render_and_save(result_dir: Path, tmp_path: Path) -> None:
    results = report.load_results(result_dir)
    figures.apply_style()
    ensemble = report.ensemble_returns(results)
    figure = figures.equity_grid(
        ensemble, results.folds, ["ppo"], ["dsr"], ["pm", "px"], report.REFERENCE_BASELINES
    )
    out_dir = tmp_path / "figures"
    figures.save(figure, out_dir, "equity")
    assert (out_dir / "equity.pdf").exists()
    assert (out_dir / "equity.png").exists()


def test_figure_texts_cover_every_language() -> None:
    assert set(figures.TEXTS) == set(figures.LANGUAGES)
    for lang in figures.LANGUAGES:
        assert set(figures.TEXTS[lang]) == set(figures.TEXTS[figures.DEFAULT_LANGUAGE])
    assert figures.text("panel", "es", algo="PPO", reward="dsr") == "PPO, recompensa dsr"
    with pytest.raises(ValueError, match="Unsupported figure language"):
        figures.text("pm", "fr")


def test_spanish_figure_uses_spanish_texts_and_decimal_comma(result_dir: Path) -> None:
    results = report.load_results(result_dir)
    figures.apply_style()
    figure = figures.equity_grid(
        report.ensemble_returns(results),
        results.folds,
        ["ppo"],
        ["dsr"],
        ["pm", "px"],
        report.REFERENCE_BASELINES,
        lang="es",
    )
    axis = figure.axes[0]
    figure.canvas.draw()
    assert axis.get_title() == "PPO, recompensa dsr"
    assert axis.get_ylabel() == "Valor de 1 invertido"
    legend = {t.get_text() for t in figure.legends[0].get_texts()}
    assert "Agente, solo precios" in legend
    ticks = [t.get_text() for t in axis.get_yticklabels() if t.get_text()]
    assert all("." not in t for t in ticks)
    assert any("," in t for t in ticks)


def test_weights_area_fills_a_grid_and_greys_cash(result_dir: Path) -> None:
    weights = report.mean_weights(result_dir, "ppo", "dsr", "px")
    results = report.load_results(result_dir)
    panels = {f"panel {i}": weights for i in range(3)}
    figure = figures.weights_area(panels, results.folds, ncols=2)
    axes = figure.get_axes()
    assert len(axes) == 4
    assert [axis.get_visible() for axis in axes] == [True, True, True, False]
    assert figures.ASSET_COLOURS[config.CASH] == figures.CASH_COLOUR
    assert figures.CASH_COLOUR not in [figures.ASSET_COLOURS[a] for a in config.RISKY_ASSETS]
