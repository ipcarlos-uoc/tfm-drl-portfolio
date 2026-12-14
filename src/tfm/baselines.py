"""Reference strategies simulated under exactly the same rules as the agents.

Every strategy starts from cash, trades at the decision-day price, pays the same proportional
costs on traded value and earns the next day's asset returns. Between rebalancing dates the
weights drift with prices and no trade (and no cost) occurs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize

from tfm import config

REBALANCE_EVERY_D = 21
COVARIANCE_WINDOW_D = 252
# Shrinkage of the sample covariance towards its diagonal, for a stable minimum-variance solve.
COVARIANCE_SHRINKAGE = 0.1
RANDOM_DIRICHLET_ALPHA = 1.0

WeightRule = Callable[[int], np.ndarray]


def simulate(
    rule: WeightRule,
    returns: np.ndarray,
    indices: np.ndarray,
    rebalance_every: int | None,
    cost_rate: float = config.COMMISSION_RATE + config.SLIPPAGE_RATE,
    trade_rate: float = 1.0,
) -> dict[str, np.ndarray]:
    """Simulates a rule-based strategy over consecutive decision days.

    With ``trade_rate`` equal to 1 the portfolio jumps to the rule's weights on rebalancing
    days and drifts in between. With a smaller rate it follows the agents' partial-adjustment
    rule instead: the rule's weights become the desired portfolio on rebalancing days, and
    every day the portfolio moves that fraction of the way towards it.

    Args:
        rule: Returns the target weights (risky assets then cash) for a decision row.
        returns: Simple risky-asset returns; row ``t`` is the return from ``t - 1`` to ``t``.
        indices: Decision rows in increasing order.
        rebalance_every: Rebalancing period in decision days, or ``None`` to trade only once.
        cost_rate: Proportional cost per unit of traded value.
        trade_rate: Fraction of the gap to the desired weights closed each day.

    Returns:
        ``net_returns``, ``turnover`` and ``weights`` (executed weights per decision day).
    """
    n_assets = returns.shape[1] + 1
    weights = np.zeros(n_assets)
    weights[-1] = 1.0
    net_returns, turnovers, executed = [], [], []
    for step, day in enumerate(indices):
        trade = step == 0 or (rebalance_every is not None and step % rebalance_every == 0)
        if trade:
            desired = rule(day)
        if trade_rate < 1.0:
            target = weights + trade_rate * (desired - weights)
        else:
            target = desired if trade else weights
        turnover = float(np.abs(target[:-1] - weights[:-1]).sum())
        asset_returns = np.append(returns[day + 1], 0.0)
        gross = float(target @ asset_returns)
        net = (1.0 - cost_rate * turnover) * (1.0 + gross) - 1.0
        weights = target * (1.0 + asset_returns) / (1.0 + gross)
        net_returns.append(net)
        turnovers.append(turnover)
        executed.append(target)
    return {
        "net_returns": np.asarray(net_returns),
        "turnover": np.asarray(turnovers),
        "weights": np.asarray(executed),
    }


def equal_risky_weights(n_risky: int) -> np.ndarray:
    """Returns 1/N weights over the risky assets and nothing in cash.

    Args:
        n_risky: Number of risky assets.

    Returns:
        Weights with cash last.
    """
    return np.append(np.full(n_risky, 1.0 / n_risky), 0.0)


def min_variance_weights(history: np.ndarray) -> np.ndarray:
    """Solves the long-only, fully invested minimum-variance portfolio.

    Args:
        history: Past daily returns of the risky assets (rows are days).

    Returns:
        Weights with cash last (always zero).
    """
    sample = np.cov(history, rowvar=False)
    covariance = (1 - COVARIANCE_SHRINKAGE) * sample + COVARIANCE_SHRINKAGE * np.diag(
        np.diag(sample)
    )
    n = covariance.shape[0]
    result = minimize(
        lambda w: w @ covariance @ w,
        np.full(n, 1.0 / n),
        jac=lambda w: 2 * covariance @ w,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
    )
    weights = np.clip(result.x, 0.0, None)
    return np.append(weights / weights.sum(), 0.0)


def run_baselines(
    returns: np.ndarray,
    indices: np.ndarray,
    random_seeds: tuple[int, ...],
    trade_rate: float = 1.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Runs every reference strategy over the same decision days.

    Args:
        returns: Simple risky-asset returns aligned with the decision rows.
        indices: Decision rows of the evaluation period.
        random_seeds: Seeds of the random-allocation control, one run per seed.
        trade_rate: The agents' partial-adjustment rate. If below 1, equal weight and
            minimum variance are also simulated under the same rule, named
            ``<strategy>_slow``.

    Returns:
        Simulation outputs keyed by strategy name (``random_s<seed>`` for each random run).
    """
    n_risky = returns.shape[1]
    equal = equal_risky_weights(n_risky)

    def min_variance_rule(day: int) -> np.ndarray:
        return min_variance_weights(returns[day - COVARIANCE_WINDOW_D + 1 : day + 1])

    results = {
        "buy_and_hold": simulate(lambda _day: equal, returns, indices, rebalance_every=None),
        "equal_weight": simulate(lambda _day: equal, returns, indices, REBALANCE_EVERY_D),
        "min_variance": simulate(min_variance_rule, returns, indices, REBALANCE_EVERY_D),
    }
    if trade_rate < 1.0:
        results["equal_weight_slow"] = simulate(
            lambda _day: equal, returns, indices, REBALANCE_EVERY_D, trade_rate=trade_rate
        )
        results["min_variance_slow"] = simulate(
            min_variance_rule, returns, indices, REBALANCE_EVERY_D, trade_rate=trade_rate
        )
    for seed in random_seeds:
        rng = np.random.default_rng(seed)
        results[f"random_s{seed}"] = simulate(
            lambda _day, rng=rng: rng.dirichlet(np.full(n_risky + 1, RANDOM_DIRICHLET_ALPHA)),
            returns,
            indices,
            REBALANCE_EVERY_D,
        )
    return results
