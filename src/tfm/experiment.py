"""Trains and evaluates one agent configuration on one walk-forward fold.

A run is identified by its fold, algorithm, reward, whether prediction-market signals are in
the state, and seed. Each run writes a JSON summary and a CSV of daily test outcomes, so the
grid can be interrupted and resumed without repeating finished runs.
"""

from __future__ import annotations

import json
import logging
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor

from tfm import baselines, config, metrics
from tfm.dataset import Dataset
from tfm.env import PortfolioEnv
from tfm.features import Normaliser
from tfm.walkforward import Fold, make_folds

LOGGER = logging.getLogger(__name__)

ALGORITHMS = {"ppo": PPO, "sac": SAC}


@dataclass(frozen=True)
class RunSpec:
    """Identifies one training run.

    Attributes:
        fold: Fold label.
        algo: ``ppo`` or ``sac``.
        reward: Reward kind (see :mod:`tfm.env`).
        signals: Whether the prediction-market signals are part of the state.
        seed: Random seed of the agent and the environment.
    """

    fold: str
    algo: str
    reward: str
    signals: bool
    seed: int

    @property
    def run_id(self) -> str:
        """Returns a file-name friendly identifier."""
        variant = "pm" if self.signals else "px"
        return f"{self.fold}_{self.algo}_{self.reward}_{variant}_s{self.seed}"


def load_config(path: Path) -> dict:
    """Reads an experiment configuration file.

    Args:
        path: TOML file.

    Returns:
        The parsed configuration.
    """
    with path.open("rb") as handle:
        return tomllib.load(handle)


def build_folds(data: Dataset, cfg: dict) -> list[Fold]:
    """Builds the walk-forward folds described in the configuration.

    Args:
        data: Modelling dataset.
        cfg: Experiment configuration.

    Returns:
        The folds.
    """
    folds_cfg = cfg["folds"]
    return make_folds(
        data.dates, folds_cfg["test_starts"], folds_cfg["gap_days"], folds_cfg.get("test_end")
    )


def signal_columns(data: Dataset, prefixes: list[str] | None) -> list[str]:
    """Selects the prediction-market indicators of the chosen families.

    Args:
        data: Modelling dataset.
        prefixes: Signal families to keep (``fomc``, ``btc``, ``eth``, ``sol``), or ``None``
            for all of them.

    Returns:
        The selected column names.

    Raises:
        ValueError: If a prefix matches no column.
    """
    columns = list(data.signals.columns)
    if prefixes is None:
        return columns
    unknown = [p for p in prefixes if not any(c.startswith(f"{p}_") for c in columns)]
    if unknown:
        raise ValueError(f"Unknown signal families: {unknown}")
    return [c for c in columns if c.split("_", 1)[0] in prefixes]


def fold_arrays(
    data: Dataset, fold: Fold, use_signals: bool, signal_prefixes: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Builds the normalised observation matrix and the return matrix of one fold.

    Normalisation statistics come only from the fold's training rows.

    Args:
        data: Modelling dataset.
        fold: Walk-forward fold.
        use_signals: Whether to append the prediction-market indicators.
        signal_prefixes: Signal families to append, or ``None`` for all of them.

    Returns:
        Observations (all rows, normalised with training statistics) and simple returns.
    """
    frame = data.market
    if use_signals:
        frame = pd.concat([frame, data.signals[signal_columns(data, signal_prefixes)]], axis=1)
    normaliser = Normaliser.fit(frame.iloc[fold.train])
    observations = normaliser.transform(frame).to_numpy(dtype=np.float32)
    returns = data.returns[list(config.RISKY_ASSETS)].to_numpy(dtype=np.float64)
    return observations, returns


def make_agent(algo: str, env: Monitor, seed: int, cfg: dict):
    """Creates a Stable-Baselines3 agent with the configured hyperparameters.

    Args:
        algo: ``ppo`` or ``sac``.
        env: Training environment.
        seed: Random seed.
        cfg: Experiment configuration (section ``[<algo>]`` holds the hyperparameters).

    Returns:
        The untrained agent.
    """
    params = {k: v for k, v in cfg[algo].items() if k not in ("timesteps", "net_arch")}
    policy_kwargs = {"net_arch": list(cfg[algo]["net_arch"])}
    return ALGORITHMS[algo](
        "MlpPolicy", env, seed=seed, policy_kwargs=policy_kwargs, device="cpu", verbose=0, **params
    )


def evaluate(
    model,
    observations: np.ndarray,
    returns: np.ndarray,
    fold: Fold,
    reward: str,
    trade_rate: float = 1.0,
) -> dict:
    """Runs the deterministic policy through the test period.

    Args:
        model: Trained agent.
        observations: Normalised observations.
        returns: Simple asset returns.
        fold: Walk-forward fold.
        reward: Reward kind (only affects the logged rewards).
        trade_rate: Partial-adjustment rate, as in training.

    Returns:
        ``net_returns``, ``turnover`` and ``weights`` arrays, one entry per test decision.
    """
    env = PortfolioEnv(
        observations, returns, fold.test, reward, random_start=False, trade_rate=trade_rate
    )
    observation, _ = env.reset(seed=0)
    net_returns, turnover, weights = [], [], []
    truncated = False
    while not truncated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, _, truncated, info = env.step(action)
        net_returns.append(info["net_return"])
        turnover.append(info["turnover"])
        weights.append(info["weights"])
    return {
        "net_returns": np.asarray(net_returns),
        "turnover": np.asarray(turnover),
        "weights": np.asarray(weights),
    }


def daily_frame(dates: pd.DatetimeIndex, fold: Fold, outcome: dict) -> pd.DataFrame:
    """Tabulates daily test outcomes, dated by the day on which each return is earned.

    Args:
        dates: Decision days of the dataset.
        fold: Walk-forward fold.
        outcome: Output of :func:`evaluate` or :func:`tfm.baselines.simulate`.

    Returns:
        One row per test day with the net return, turnover and executed weights.
    """
    frame = pd.DataFrame(outcome["weights"], columns=[f"w_{a}" for a in config.PORTFOLIO_ASSETS])
    frame.insert(0, "turnover", outcome["turnover"])
    frame.insert(0, "net_return", outcome["net_returns"])
    frame.insert(0, "date", dates[fold.test + 1])
    return frame


def run_one(spec: RunSpec, data: Dataset, cfg: dict, out_dir: Path) -> dict:
    """Trains one agent on a fold and evaluates it on the fold's test period.

    Args:
        spec: Run identification.
        data: Modelling dataset.
        cfg: Experiment configuration.
        out_dir: Directory of the experiment's results.

    Returns:
        The run summary that is also written to disk.
    """
    torch.set_num_threads(1)
    fold = next(f for f in build_folds(data, cfg) if f.name == spec.fold)
    prefixes = cfg.get("signals", {}).get("families")
    observations, returns = fold_arrays(data, fold, spec.signals, prefixes)
    train_env = Monitor(
        PortfolioEnv(
            observations,
            returns,
            fold.train,
            spec.reward,
            episode_length=cfg["env"]["episode_length"],
            random_start=True,
            trade_rate=cfg["env"].get("trade_rate", 1.0),
        )
    )
    model = make_agent(spec.algo, train_env, spec.seed, cfg)
    started = time.perf_counter()
    model.learn(total_timesteps=cfg[spec.algo]["timesteps"])
    train_seconds = time.perf_counter() - started
    outcome = evaluate(
        model, observations, returns, fold, spec.reward, cfg["env"].get("trade_rate", 1.0)
    )
    summary = {
        **asdict(spec),
        "run_id": spec.run_id,
        "train_seconds": train_seconds,
        "timesteps": cfg[spec.algo]["timesteps"],
        "train_days": len(fold.train),
        "test_days": len(fold.test),
        "episode_rewards": [float(r) for r in train_env.get_episode_rewards()],
        "metrics": metrics.summary(outcome["net_returns"], outcome["turnover"]),
    }
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    daily_frame(data.dates, fold, outcome).to_csv(runs_dir / f"{spec.run_id}.csv", index=False)
    (runs_dir / f"{spec.run_id}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def run_fold_baselines(data: Dataset, cfg: dict, out_dir: Path) -> None:
    """Simulates the reference strategies on every fold's test period.

    Args:
        data: Modelling dataset.
        cfg: Experiment configuration.
        out_dir: Directory of the experiment's results.
    """
    returns = data.returns[list(config.RISKY_ASSETS)].to_numpy(dtype=np.float64)
    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(cfg["grid"]["seeds"])
    trade_rate = cfg["env"].get("trade_rate", 1.0)
    for fold in build_folds(data, cfg):
        outcomes = baselines.run_baselines(returns, fold.test, seeds, trade_rate)
        for name, outcome in outcomes.items():
            frame = daily_frame(data.dates, fold, outcome)
            frame.to_csv(base_dir / f"{fold.name}_{name}.csv", index=False)


def grid_specs(data: Dataset, cfg: dict) -> list[RunSpec]:
    """Expands the configuration grid into run specifications.

    Args:
        data: Modelling dataset.
        cfg: Experiment configuration.

    Returns:
        One specification per fold, algorithm, reward, signal variant and seed.
    """
    grid = cfg["grid"]
    return [
        RunSpec(fold.name, algo, reward, signals, seed)
        for fold in build_folds(data, cfg)
        for algo in grid["algos"]
        for reward in grid["rewards"]
        for signals in grid["signals"]
        for seed in grid["seeds"]
    ]
