"""Computes the per-asset technical features and normalises them without look-ahead.

Every feature on day ``t`` uses only prices up to and including ``t`` (the decision-time
prices). Normalisation statistics are fitted on the training rows of each walk-forward fold and
then applied unchanged to its test rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RETURN_HORIZONS_D: tuple[int, ...] = (1, 5, 20)
VOL_WINDOW_D = 20
RSI_WINDOW_D = 14
MACD_FAST_D = 12
MACD_SLOW_D = 26
TREND_WINDOW_D = 50
RSI_CENTRE = 50.0
# Normalised values are clipped to this many standard deviations.
CLIP_Z = 5.0
MIN_STD = 1e-8

FEATURE_NAMES: tuple[str, ...] = (
    *(f"ret_{h}" for h in RETURN_HORIZONS_D),
    "vol_20",
    "rsi_14",
    "macd",
    "trend_50",
)
# Longest look-back of any feature; rows before it are dropped.
WARMUP_D = max(TREND_WINDOW_D, MACD_SLOW_D, VOL_WINDOW_D + 1)


def rsi(prices: pd.Series, window: int) -> pd.Series:
    """Computes Wilder's relative strength index.

    Args:
        prices: Price series.
        window: Smoothing window in days.

    Returns:
        RSI values between 0 and 100.
    """
    delta = prices.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / window, adjust=False).mean()
    strength = gain / loss.replace(0.0, np.nan)
    return (100 - 100 / (1 + strength)).fillna(100.0)


def asset_features(prices: pd.Series) -> pd.DataFrame:
    """Computes the technical features of one asset.

    Args:
        prices: Decision-time prices of the asset.

    Returns:
        One column per feature in :data:`FEATURE_NAMES`.
    """
    log_price = np.log(prices)
    daily = log_price.diff()
    columns = {f"ret_{h}": log_price.diff(h) for h in RETURN_HORIZONS_D}
    columns["vol_20"] = daily.rolling(VOL_WINDOW_D).std()
    columns["rsi_14"] = (rsi(prices, RSI_WINDOW_D) - RSI_CENTRE) / RSI_CENTRE
    fast = prices.ewm(span=MACD_FAST_D, adjust=False).mean()
    slow = prices.ewm(span=MACD_SLOW_D, adjust=False).mean()
    columns["macd"] = (fast - slow) / prices
    columns["trend_50"] = prices / prices.rolling(TREND_WINDOW_D).mean() - 1
    return pd.DataFrame(columns)[list(FEATURE_NAMES)]


def market_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Computes the features of every asset in the price panel.

    Args:
        panel: Prices with one column per risky asset.

    Returns:
        Features with columns named ``<asset>_<feature>``, warm-up rows removed.
    """
    frames = []
    for asset in panel.columns:
        frame = asset_features(panel[asset])
        frame.columns = [f"{asset}_{name}" for name in frame.columns]
        frames.append(frame)
    return pd.concat(frames, axis=1).iloc[WARMUP_D:]


@dataclass
class Normaliser:
    """Standardises columns with statistics fitted on training rows only.

    Columns whose name ends in ``_avail`` are flags and pass through unchanged. Missing values
    (unavailable signals) become 0 after standardisation, the neutral value.

    Attributes:
        mean: Column means from the training rows.
        std: Column standard deviations from the training rows.
    """

    mean: pd.Series
    std: pd.Series

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> Normaliser:
        """Fits the statistics on a training frame.

        Args:
            frame: Training rows. ``NaN`` values (unavailable signals) are ignored.

        Returns:
            The fitted normaliser.
        """
        mean = frame.mean(skipna=True).fillna(0.0)
        std = frame.std(skipna=True).fillna(1.0).clip(lower=MIN_STD)
        flags = [c for c in frame.columns if c.endswith("_avail")]
        mean[flags] = 0.0
        std[flags] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Applies the fitted statistics.

        Args:
            frame: Rows to transform, with the same columns as the training frame.

        Returns:
            Standardised, clipped values with missing entries set to 0.
        """
        scaled = (frame - self.mean) / self.std
        return scaled.clip(-CLIP_Z, CLIP_Z).fillna(0.0)
