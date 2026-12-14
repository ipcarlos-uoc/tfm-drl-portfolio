"""Performance metrics and statistical comparisons of daily return series.

Sharpe and Sortino ratios use a zero risk-free rate and a zero minimum acceptable return, and
every annualised figure uses the same K (252 trading days) for all strategies.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from tfm import config

K = config.TRADING_DAYS_PER_YEAR
BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_BLOCK_D = 10
CONFIDENCE = 0.95


def sharpe(returns: np.ndarray) -> float:
    """Computes the annualised Sharpe ratio with a zero risk-free rate.

    Args:
        returns: Daily net returns.

    Returns:
        The annualised Sharpe ratio, or ``NaN`` if volatility is zero.
    """
    std = returns.std(ddof=1)
    return float(np.sqrt(K) * returns.mean() / std) if std > 0 else float("nan")


def sortino(returns: np.ndarray) -> float:
    """Computes the annualised Sortino ratio with a zero minimum acceptable return.

    Args:
        returns: Daily net returns.

    Returns:
        The annualised Sortino ratio, or ``NaN`` if there are no losses.
    """
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    return float(np.sqrt(K) * returns.mean() / downside) if downside > 0 else float("nan")


def max_drawdown(returns: np.ndarray) -> float:
    """Computes the maximum drawdown of the cumulative value path.

    Args:
        returns: Daily net returns.

    Returns:
        The largest relative fall from a previous peak, between 0 and 1.
    """
    value = np.concatenate([[1.0], np.cumprod(1.0 + returns)])
    return float(np.max(1.0 - value / np.maximum.accumulate(value)))


def summary(returns: np.ndarray, turnover: np.ndarray | None = None) -> dict[str, float]:
    """Computes the reported metrics of one return series.

    Args:
        returns: Daily net returns.
        turnover: Daily turnover (sum of absolute weight changes), if available.

    Returns:
        Cumulative and annualised return, annualised volatility, Sharpe, Sortino, maximum
        drawdown, Calmar ratio and mean daily turnover.
    """
    cumulative = float(np.prod(1.0 + returns) - 1.0)
    years = len(returns) / K
    annual = float((1.0 + cumulative) ** (1.0 / years) - 1.0) if years > 0 else float("nan")
    mdd = max_drawdown(returns)
    return {
        "cum_return": cumulative,
        "ann_return": annual,
        "ann_vol": float(returns.std(ddof=1) * np.sqrt(K)),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": mdd,
        "calmar": annual / mdd if mdd > 0 else float("nan"),
        "turnover": float(np.mean(turnover)) if turnover is not None else float("nan"),
    }


def block_bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draws one moving-block bootstrap resample of positions ``0..n-1``.

    Args:
        n: Series length.
        rng: Random generator.

    Returns:
        Resampled positions of length ``n``.
    """
    n_blocks = int(np.ceil(n / BOOTSTRAP_BLOCK_D))
    starts = rng.integers(0, n - BOOTSTRAP_BLOCK_D + 1, n_blocks)
    return (starts[:, None] + np.arange(BOOTSTRAP_BLOCK_D)).ravel()[:n]


def sharpe_difference_test(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Tests whether two strategies on the same days differ in Sharpe ratio.

    A moving-block bootstrap of the paired daily returns preserves their cross-correlation and
    short-range autocorrelation. The p-value is two-sided, from the bootstrap distribution
    of the difference centred on zero.

    Args:
        a: Daily net returns of the first strategy.
        b: Daily net returns of the second strategy, same days.
        seed: Seed of the bootstrap generator.

    Returns:
        The observed difference, its confidence interval and the p-value.
    """
    rng = np.random.default_rng(seed)
    observed = sharpe(a) - sharpe(b)
    draws = np.empty(BOOTSTRAP_SAMPLES)
    for i in range(BOOTSTRAP_SAMPLES):
        idx = block_bootstrap_indices(len(a), rng)
        draws[i] = sharpe(a[idx]) - sharpe(b[idx])
    alpha = 1.0 - CONFIDENCE
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    centred = draws - draws.mean()
    p_value = float(np.mean(np.abs(centred) >= abs(observed)))
    return {"diff": observed, "ci_low": float(low), "ci_high": float(high), "p_value": p_value}


def paired_wilcoxon(differences: np.ndarray) -> dict[str, float]:
    """Runs a two-sided Wilcoxon signed-rank test on paired differences.

    Args:
        differences: Per-pair differences (for example per fold and seed).

    Returns:
        The median difference, the statistic, the p-value and the number of pairs.
    """
    clean = differences[np.isfinite(differences)]
    result = stats.wilcoxon(clean)
    return {
        "median_diff": float(np.median(clean)),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(len(clean)),
    }
