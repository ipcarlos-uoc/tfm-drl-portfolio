"""Builds the daily point-in-time prediction-market indicators described in thesis section 3.1.

Two families are used. For the Federal Reserve decision (FOMC) the outcome buckets form an
implied distribution, from which the probability of a cut and the expected change in basis
points are computed. For the monthly BTC, ETH and SOL price-level contracts, the probabilities
of touching a level 10% above and 10% below the current price are interpolated linearly in log
price between the two nearest quoted strikes, with the current price as an extra point of
touch probability one. Each indicator is accompanied by the days to the
contract's scheduled end and an availability flag.

Contract metadata and price histories are read through the coverage script's cached downloads,
so the same point-in-time rules apply: only prices at least one hour and at most 24 hours old at
the 20:00 UTC decision instant are used, and settlement points are always discarded.
"""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from datetime import UTC, datetime
from types import ModuleType

import numpy as np
import pandas as pd

from tfm import config

COVERAGE_SCRIPT = config.PROJECT_ROOT / "scripts" / "polymarket_coverage.py"
SIGNALS_PATH = config.POLYMARKET_DIR / "signals.csv"

FOMC_FAMILY = "fomc"
CRYPTO_FAMILIES: dict[str, str] = {
    "BTC": "btc_hit_monthly",
    "ETH": "eth_hit_monthly",
    "SOL": "sol_hit_monthly",
}
# Relative distance of the price levels at which the crypto indicators are read.
CRYPTO_LEVEL_MOVE = 0.10
# The price-level series also lists yearly contracts; only monthly ones (listed a few days
# before the month starts) are used, so longer horizons count as unavailable.
MAX_CRYPTO_HORIZON_D = 35
# Residual FOMC outcome with no defined rate change; it is left out of the distribution.
FOMC_RESIDUAL_LABEL = "other"
SECONDS_PER_DAY = 86400

_BPS_PATTERN = re.compile(r"(\d+)\s*\+?\s*(?:bps|bp|bips)\s*(decrease|increase)", re.IGNORECASE)
# Early 2023 meetings label the hold outcome as ``No increase`` instead of ``No change``.
_NO_CHANGE_PATTERN = re.compile(r"no\s+(?:change|increase|decrease)", re.IGNORECASE)
_STRIKE_PATTERN = re.compile(r"([\d][\d,]*(?:\.\d+)?)\s*([kKmM]?)")
_SUFFIX_MULTIPLIER = {"": 1.0, "k": 1e3, "m": 1e6}


def load_coverage_module() -> ModuleType:
    """Imports the Polymarket coverage script as a module to reuse its cached data access.

    Returns:
        The loaded module.
    """
    name = "polymarket_coverage"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, COVERAGE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_bps_change(label: str) -> float | None:
    """Parses an FOMC outcome label into a rate change in basis points.

    Open-ended buckets such as ``50+ bps decrease`` are represented by their bound.

    Args:
        label: Outcome label.

    Returns:
        Signed change (cuts negative), or ``None`` if the label is not a rate bucket.
    """
    if _NO_CHANGE_PATTERN.search(label):
        return 0.0
    match = _BPS_PATTERN.search(label)
    if match is None:
        return None
    size = float(match.group(1))
    return -size if match.group(2).lower() == "decrease" else size


def parse_strike(label: str) -> float | None:
    """Parses a price-level label such as ``$105,000``, ``$100k`` or ``↑ 120,000``.

    Args:
        label: Outcome label.

    Returns:
        The price level, or ``None`` if no number is found.
    """
    match = _STRIKE_PATTERN.search(label.replace("$", " "))
    if match is None:
        return None
    value = float(match.group(1).replace(",", ""))
    return value * _SUFFIX_MULTIPLIER[match.group(2).lower()]


def decision_timestamp(day: pd.Timestamp) -> int:
    """Returns the decision instant of a trading day in epoch seconds.

    Args:
        day: Trading date.

    Returns:
        Epoch seconds of 20:00 UTC on that date.
    """
    moment = datetime(day.year, day.month, day.day, config.DECISION_HOUR_UTC, tzinfo=UTC)
    return int(moment.timestamp())


def nearest_event(pc: ModuleType, events: list, decision_ts: int) -> tuple[object, dict] | None:
    """Selects the nearest unresolved event with prices observable at decision time.

    Args:
        pc: Coverage module (provides ``price_at``).
        events: Events of a family sorted by scheduled end.
        decision_ts: Decision instant in epoch seconds.

    Returns:
        The event and its observed price per market label, or ``None`` if there is none.
    """
    for event in events:
        if event.end_ts <= decision_ts:
            continue
        prices = {
            m.label: p for m in event.markets if (p := pc.price_at(m, decision_ts)) is not None
        }
        if prices:
            return event, prices
    return None


def fomc_indicators(event: object, prices: dict[str, float], tolerance: float) -> dict | None:
    """Computes the implied cut probability and expected change of one FOMC meeting.

    Args:
        event: Meeting event.
        prices: Observed price per outcome label.
        tolerance: Maximum allowed deviation of the price sum from one.

    Returns:
        ``p_cut`` and ``exp_bp``, or ``None`` if the distribution is incomplete or incoherent.
    """
    buckets = [m for m in event.markets if m.label.strip().lower() != FOMC_RESIDUAL_LABEL]
    changes = {m.label: parse_bps_change(m.label) for m in buckets}
    if len(buckets) < 2 or any(c is None for c in changes.values()):
        return None
    bucket_prices = {label: p for label, p in prices.items() if label in changes}
    if len(bucket_prices) != len(buckets):
        return None
    total = sum(bucket_prices.values())
    if abs(total - 1.0) > tolerance:
        return None
    probs = {label: price / total for label, price in bucket_prices.items()}
    return {
        "p_cut": sum(p for label, p in probs.items() if changes[label] < 0),
        "exp_bp": sum(p * changes[label] for label, p in probs.items()),
    }


def interpolate_touch_probability(strikes: list[tuple[float, float]], level: float) -> float | None:
    """Interpolates a touch probability at a level, linearly in log price.

    Args:
        strikes: ``(strike, probability)`` pairs of one direction.
        level: Price level at which the probability is read.

    Returns:
        The interpolated probability, or ``None`` if the level is outside the quoted strikes.
    """
    points = sorted(strikes)
    if len(points) < 2 or not points[0][0] <= level <= points[-1][0]:
        return None
    for (k_low, p_low), (k_high, p_high) in zip(points[:-1], points[1:], strict=True):
        if k_low <= level <= k_high:
            if k_high == k_low:
                return p_low
            weight = (math.log(level) - math.log(k_low)) / (math.log(k_high) - math.log(k_low))
            return p_low + weight * (p_high - p_low)
    return None


def crypto_indicators(event: object, prices: dict[str, float], spot: float) -> dict | None:
    """Computes the probabilities of a +10% and a -10% move before the contract ends.

    Args:
        event: Monthly price-level event.
        prices: Observed price per outcome label.
        spot: Asset price at decision time.

    Returns:
        ``p_up``, ``p_down`` and ``asym``, or ``None`` if either level is not bracketed.
    """
    if not np.isfinite(spot) or spot <= 0:
        return None
    up, down = [], []
    for market in event.markets:
        price = prices.get(market.label)
        strike = parse_strike(market.label)
        if price is None or strike is None:
            continue
        if market.direction == "up":
            up.append((strike, price))
        elif market.direction == "down":
            down.append((strike, price))
    # A barrier at the current price is touched with certainty, so the spot anchors both
    # curves; this brackets the target when it lies between the spot and the nearest strike.
    up.append((spot, 1.0))
    down.append((spot, 1.0))
    p_up = interpolate_touch_probability(up, spot * (1 + CRYPTO_LEVEL_MOVE))
    p_down = interpolate_touch_probability(down, spot * (1 - CRYPTO_LEVEL_MOVE))
    if p_up is None or p_down is None:
        return None
    return {"p_up": p_up, "p_down": p_down, "asym": p_up - p_down}


def build_signals(days: pd.DatetimeIndex, crypto_spot: pd.DataFrame) -> pd.DataFrame:
    """Builds the daily indicators for every trading day.

    Args:
        days: Trading dates.
        crypto_spot: Decision-time crypto prices with one column per crypto-asset.

    Returns:
        One row per day. Indicator values are ``NaN`` when unavailable, and each family has an
        ``*_avail`` flag (1.0 or 0.0) and an ``*_horizon`` column in days.
    """
    pc = load_coverage_module()
    families = {f.name: f for f in pc.FAMILIES}
    rows: dict[str, dict] = {day: {} for day in days}

    fomc_events = pc.build_events(families[FOMC_FAMILY], refresh=False)
    for day in days:
        row = rows[day]
        row.update(fomc_p_cut=np.nan, fomc_exp_bp=np.nan, fomc_horizon=np.nan, fomc_avail=0.0)
        decision_ts = decision_timestamp(day)
        found = nearest_event(pc, fomc_events, decision_ts)
        if found is None:
            continue
        event, prices = found
        values = fomc_indicators(event, prices, pc.SUM_TOLERANCE)
        if values is None:
            continue
        row.update(
            fomc_p_cut=values["p_cut"],
            fomc_exp_bp=values["exp_bp"],
            fomc_horizon=(event.end_ts - decision_ts) / SECONDS_PER_DAY,
            fomc_avail=1.0,
        )

    for asset, family_name in CRYPTO_FAMILIES.items():
        events = pc.build_events(families[family_name], refresh=False)
        key = asset.lower()
        for day in days:
            row = rows[day]
            row.update(
                {
                    f"{key}_p_up": np.nan,
                    f"{key}_p_down": np.nan,
                    f"{key}_asym": np.nan,
                    f"{key}_horizon": np.nan,
                    f"{key}_avail": 0.0,
                }
            )
            decision_ts = decision_timestamp(day)
            found = nearest_event(pc, events, decision_ts)
            if found is None:
                continue
            event, prices = found
            if (event.end_ts - decision_ts) / SECONDS_PER_DAY > MAX_CRYPTO_HORIZON_D:
                continue
            values = crypto_indicators(event, prices, float(crypto_spot.at[day, asset]))
            if values is None:
                continue
            row.update(
                {
                    f"{key}_p_up": values["p_up"],
                    f"{key}_p_down": values["p_down"],
                    f"{key}_asym": values["asym"],
                    f"{key}_horizon": (event.end_ts - decision_ts) / SECONDS_PER_DAY,
                    f"{key}_avail": 1.0,
                }
            )

    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "date"
    return frame


def load_signals() -> pd.DataFrame:
    """Loads the stored daily indicators.

    Returns:
        Indicators indexed by date.
    """
    return pd.read_csv(SIGNALS_PATH, index_col="date", parse_dates=["date"])
