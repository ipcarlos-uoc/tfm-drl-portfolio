"""Aggregates the results of an experiment grid into tables and statistical tests.

Each agent configuration (algorithm, reward and signal variant) is trained once per fold and
seed. The test periods of consecutive folds do not overlap, so the daily test returns of one
configuration and seed are concatenated into a single out-of-sample series covering every
fold. Reported metrics come from these stitched series. Each seed gives one value, so the
tables report the mean and the standard deviation across seeds. The *ensemble* of a
configuration is the portfolio that splits capital equally across its seeds, whose daily
return is the mean of the seeds' daily returns; it is the series used in the paired
bootstrap tests.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tfm import config, metrics

VARIANT_LABELS = {True: "pm", False: "px"}
REFERENCE_BASELINES = ("equal_weight", "min_variance")
# Reference baselines under the agents' partial-adjustment rule (present when it is below 1).
SLOW_BASELINES = ("equal_weight_slow", "min_variance_slow")
BASELINE_NAMES = ("buy_and_hold", *REFERENCE_BASELINES, "random", *SLOW_BASELINES)
RANDOM_PATTERN = re.compile(r"random_s(\d+)$")
METRIC_COLUMNS = (
    "cum_return",
    "ann_return",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "turnover",
)
WEIGHT_COLUMNS = tuple(f"w_{asset}" for asset in config.PORTFOLIO_ASSETS)
BOOTSTRAP_SEED = 0


@dataclass
class Results:
    """Holds the loaded results of one experiment grid.

    Attributes:
        name: Experiment name (folder under ``data/results``).
        runs: One row per agent run with its specification, training time and fold metrics.
        returns: Stitched daily net returns, one column per strategy and seed. Agent columns
            are ``(algo, reward, variant, seed)``; baseline columns are
            ``("baseline", name, "-", seed)``.
        turnover: Stitched daily turnover with the same columns as ``returns``.
        folds: Fold label of every date in ``returns``.
        episode_rewards: Training episode rewards of every run, keyed by run id.
    """

    name: str
    runs: pd.DataFrame
    returns: pd.DataFrame
    turnover: pd.DataFrame
    folds: pd.Series
    episode_rewards: dict[str, list[float]]


def _read_daily(path: Path) -> pd.DataFrame:
    """Reads one daily outcome file.

    Args:
        path: CSV written by the experiment runner.

    Returns:
        The file's rows indexed by date.
    """
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")


def load_results(result_dir: Path) -> Results:
    """Loads every agent run and baseline of one experiment.

    Args:
        result_dir: Folder written by ``scripts/run_experiments.py``.

    Returns:
        The loaded results.

    Raises:
        FileNotFoundError: If the folder holds no finished runs.
    """
    run_files = sorted((result_dir / "runs").glob("*.json"))
    if not run_files:
        raise FileNotFoundError(f"No finished runs in {result_dir}")
    rows, rewards, returns, turnover, folds = [], {}, {}, {}, {}
    for path in run_files:
        summary = json.loads(path.read_text(encoding="utf-8"))
        rewards[summary["run_id"]] = summary.pop("episode_rewards")
        rows.append({**{k: v for k, v in summary.items() if k != "metrics"}, **summary["metrics"]})
        daily = _read_daily(path.with_suffix(".csv"))
        key = (
            summary["algo"],
            summary["reward"],
            VARIANT_LABELS[summary["signals"]],
            summary["seed"],
        )
        returns.setdefault(key, []).append(daily["net_return"])
        turnover.setdefault(key, []).append(daily["turnover"])
        folds.update(dict.fromkeys(daily.index, summary["fold"]))
    for path in sorted((result_dir / "baselines").glob("*.csv")):
        fold, name = path.stem.split("_", 1)
        match = RANDOM_PATTERN.match(name)
        key = (
            ("baseline", "random", "-", int(match.group(1)))
            if match
            else ("baseline", name, "-", 0)
        )
        daily = _read_daily(path)
        returns.setdefault(key, []).append(daily["net_return"])
        turnover.setdefault(key, []).append(daily["turnover"])
    columns = pd.MultiIndex.from_tuples(
        sorted(returns), names=["algo", "reward", "variant", "seed"]
    )
    stitched = pd.DataFrame({key: pd.concat(returns[key]).sort_index() for key in columns})
    stitched_turnover = pd.DataFrame(
        {key: pd.concat(turnover[key]).sort_index() for key in columns}
    )
    stitched.columns = stitched_turnover.columns = columns
    if stitched.isna().any().any():
        raise ValueError(f"Strategies in {result_dir} do not cover the same test days")
    return Results(
        name=result_dir.name,
        runs=pd.DataFrame(rows),
        returns=stitched,
        turnover=stitched_turnover,
        folds=pd.Series(folds).sort_index(),
        episode_rewards=rewards,
    )


def strategy_label(algo: str, reward: str, variant: str) -> str:
    """Builds the display name of a strategy.

    Args:
        algo: Algorithm, or ``baseline``.
        reward: Reward kind, or the baseline name.
        variant: ``pm``, ``px`` or ``-`` for baselines.

    Returns:
        A short label such as ``PPO-dsr-pm`` or ``equal_weight``.
    """
    return reward if algo == "baseline" else f"{algo.upper()}-{reward}-{variant}"


def ensemble_returns(results: Results) -> pd.DataFrame:
    """Averages the daily returns of every strategy across its seeds.

    Args:
        results: Loaded results.

    Returns:
        One column per strategy, named by :func:`strategy_label`.
    """
    grouped = results.returns.T.groupby(level=["algo", "reward", "variant"], sort=False).mean().T
    grouped.columns = [strategy_label(*key) for key in grouped.columns]
    return grouped


def overall_table(results: Results) -> pd.DataFrame:
    """Summarises every strategy over the whole stitched test period.

    Args:
        results: Loaded results.

    Returns:
        Mean and standard deviation across seeds of every metric, plus the metrics of the
        seed ensemble, one row per strategy.
    """
    per_seed = []
    for key in results.returns.columns:
        row = metrics.summary(results.returns[key].to_numpy(), results.turnover[key].to_numpy())
        per_seed.append({"strategy": strategy_label(*key[:3]), "seed": key[3], **row})
    frame = pd.DataFrame(per_seed)
    grouped = frame.groupby("strategy", sort=False)[list(METRIC_COLUMNS)]
    table = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_sd"))
    table.insert(0, "seeds", grouped.size())
    ensemble = ensemble_returns(results)
    table["ensemble_sharpe"] = [metrics.sharpe(ensemble[name].to_numpy()) for name in table.index]
    return table


def fold_table(results: Results, metric: str = "sharpe") -> pd.DataFrame:
    """Tabulates a metric per fold, averaged across seeds.

    Args:
        results: Loaded results.
        metric: Name of a metric returned by :func:`tfm.metrics.summary`.

    Returns:
        One row per strategy and one column per fold.
    """
    records = []
    for key in results.returns.columns:
        for fold, days in results.folds.groupby(results.folds).groups.items():
            values = metrics.summary(
                results.returns.loc[days, key].to_numpy(),
                results.turnover.loc[days, key].to_numpy(),
            )
            records.append(
                {"strategy": strategy_label(*key[:3]), "fold": fold, "value": values[metric]}
            )
    frame = pd.DataFrame(records)
    table = frame.pivot_table(index="strategy", columns="fold", values="value", aggfunc="mean")
    order = list(dict.fromkeys(frame["strategy"]))
    return table.loc[order]


def fold_seed_sharpe(results: Results) -> pd.DataFrame:
    """Lists the test Sharpe ratio of every agent run.

    Args:
        results: Loaded results.

    Returns:
        One row per run with fold, algorithm, reward, variant, seed and Sharpe ratio.
    """
    frame = results.runs[["fold", "algo", "reward", "signals", "seed", "sharpe"]].copy()
    frame["variant"] = frame.pop("signals").map(VARIANT_LABELS)
    return frame


def signal_tests(results: Results) -> pd.DataFrame:
    """Tests whether adding prediction-market signals changes risk-adjusted performance.

    Two complementary tests compare each ``pm`` configuration with its ``px`` twin. The
    Wilcoxon signed-rank test uses the paired per-fold, per-seed Sharpe differences, so each
    pair shares the fold, the seed and the test days. The block bootstrap compares the Sharpe
    ratios of the two seed ensembles over the stitched test period. Pooled rows repeat the
    Wilcoxon test over all rewards of an algorithm and over everything.

    Args:
        results: Loaded results.

    Returns:
        One row per comparison, or an empty frame if the grid has no ``pm`` runs.
    """
    runs = fold_seed_sharpe(results)
    if set(runs["variant"]) != {"pm", "px"}:
        return pd.DataFrame()
    paired = runs.pivot_table(
        index=["algo", "reward", "fold", "seed"], columns="variant", values="sharpe"
    )
    paired["diff"] = paired["pm"] - paired["px"]
    ensemble = ensemble_returns(results)
    rows = []
    for (algo, reward), group in paired.groupby(level=["algo", "reward"]):
        pm = ensemble[strategy_label(algo, reward, "pm")].to_numpy()
        px = ensemble[strategy_label(algo, reward, "px")].to_numpy()
        boot = metrics.sharpe_difference_test(pm, px, seed=BOOTSTRAP_SEED)
        rows.append(
            _wilcoxon_row(algo, reward, group["diff"]) | {f"boot_{k}": v for k, v in boot.items()}
        )
    for algo, group in paired.groupby(level="algo"):
        rows.append(_wilcoxon_row(algo, "all", group["diff"]))
    rows.append(_wilcoxon_row("all", "all", paired["diff"]))
    return pd.DataFrame(rows)


def _wilcoxon_row(algo: str, reward: str, differences: pd.Series) -> dict:
    """Builds one row of the signal test table.

    Args:
        algo: Algorithm label.
        reward: Reward label.
        differences: Paired Sharpe differences (``pm`` minus ``px``).

    Returns:
        The Wilcoxon results and the share of pairs in which ``pm`` wins.
    """
    test = metrics.paired_wilcoxon(differences.to_numpy())
    return {
        "algo": algo,
        "reward": reward,
        "pairs": test["n"],
        "mean_diff": float(differences.mean()),
        "median_diff": test["median_diff"],
        "pm_wins": float((differences > 0).mean()),
        "wilcoxon_p": test["p_value"],
    }


def baseline_tests(results: Results) -> pd.DataFrame:
    """Compares every agent ensemble with the reference baselines and their slow versions.

    Args:
        results: Loaded results.

    Returns:
        One row per agent configuration and baseline with the block-bootstrap Sharpe
        difference (agent minus baseline), its confidence interval and its p-value.
    """
    ensemble = ensemble_returns(results)
    agents = [name for name in ensemble.columns if name not in BASELINE_NAMES]
    rows = []
    for agent in agents:
        for baseline in [b for b in REFERENCE_BASELINES + SLOW_BASELINES if b in ensemble]:
            test = metrics.sharpe_difference_test(
                ensemble[agent].to_numpy(), ensemble[baseline].to_numpy(), seed=BOOTSTRAP_SEED
            )
            rows.append({"agent": agent, "baseline": baseline, **test})
    return pd.DataFrame(rows)


def mean_weights(result_dir: Path, algo: str, reward: str, variant: str) -> pd.DataFrame:
    """Averages the executed daily weights of a configuration across its seeds.

    Args:
        result_dir: Folder of the experiment.
        algo: Algorithm.
        reward: Reward kind.
        variant: ``pm`` or ``px``.

    Returns:
        Stitched daily weights, one column per portfolio asset.

    Raises:
        FileNotFoundError: If the configuration has no runs.
    """
    files = sorted((result_dir / "runs").glob(f"*_{algo}_{reward}_{variant}_s*.csv"))
    if not files:
        raise FileNotFoundError(f"No runs of {algo}-{reward}-{variant} in {result_dir}")
    frames: dict[str, list[pd.DataFrame]] = {}
    for path in files:
        seed = path.stem.rsplit("_", 1)[1]
        frames.setdefault(seed, []).append(_read_daily(path)[list(WEIGHT_COLUMNS)])
    stitched = [pd.concat(parts).sort_index() for parts in frames.values()]
    weights = sum(stitched) / len(stitched)
    weights.columns = list(config.PORTFOLIO_ASSETS)
    return weights


def learning_curves(results: Results, points: int) -> pd.DataFrame:
    """Resamples the training episode rewards of every run onto a common progress grid.

    Runs differ in their number of episodes only through the algorithm's step budget, so
    each run's episodes are split into ``points`` consecutive bins of (almost) equal size and
    averaged within each bin. The progress of a bin is the midpoint of its share of training.

    Args:
        results: Loaded results.
        points: Number of bins per run.

    Returns:
        Long frame with ``algo``, ``reward``, ``variant``, ``progress`` and the mean and
        standard deviation, across runs, of the binned episode reward. The frame is empty
        (with these columns) when no run has at least ``points`` episodes.
    """
    grid = (np.arange(points) + 0.5) / points
    records = []
    for _, run in results.runs.iterrows():
        episodes = np.asarray(results.episode_rewards[run["run_id"]])
        if len(episodes) < points:
            continue
        curve = [chunk.mean() for chunk in np.array_split(episodes, points)]
        variant = VARIANT_LABELS[run["signals"]]
        records.extend(
            {
                "algo": run["algo"],
                "reward": run["reward"],
                "variant": variant,
                "progress": p,
                "y": y,
            }
            for p, y in zip(grid, curve, strict=True)
        )
    keys = ["algo", "reward", "variant", "progress"]
    frame = pd.DataFrame(records, columns=[*keys, "y"])
    return frame.groupby(keys)["y"].agg(["mean", "std"]).reset_index()


def compute_table(results: Results, result_dir: Path) -> pd.DataFrame:
    """Summarises training time and energy use of an experiment.

    Args:
        results: Loaded results.
        result_dir: Folder of the experiment, holding CodeCarbon's ``emissions.csv``.

    Returns:
        One row per algorithm with run counts and training time, and one ``total`` row with
        the wall-clock duration, energy and emissions recorded by CodeCarbon.
    """
    seconds = results.runs.groupby("algo")["train_seconds"].agg(["count", "mean", "sum"])
    seconds.columns = ["runs", "train_s_mean", "train_s_sum"]
    emissions_file = result_dir / "emissions.csv"
    if emissions_file.exists():
        tracker = pd.read_csv(emissions_file)
        total = {
            "runs": int(seconds["runs"].sum()),
            "train_s_sum": float(seconds["train_s_sum"].sum()),
            "wall_s": float(tracker["duration"].sum()),
            "energy_kwh": float(tracker["energy_consumed"].sum()),
            "emissions_kg": float(tracker["emissions"].sum()),
        }
        seconds = pd.concat([seconds, pd.DataFrame([total], index=["total"])])
    return seconds
