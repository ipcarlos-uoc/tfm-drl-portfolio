"""Assembles the modelling dataset: features, prediction-market signals and asset returns.

Row ``t`` holds the information observable at the decision instant of day ``t``; the return
earned by a portfolio chosen on day ``t`` is the asset return from ``t`` to ``t + 1``, stored in
the row of day ``t + 1`` of :data:`RETURNS_PATH`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tfm import config, features, prices, signals

FEATURES_PATH = config.DATASET_DIR / "features.csv"
RETURNS_PATH = config.DATASET_DIR / "returns.csv"


@dataclass
class Dataset:
    """Holds the aligned modelling data.

    Attributes:
        market: Technical features, one row per decision day.
        signals: Prediction-market indicators aligned to the same days.
        returns: Simple asset returns from the previous decision day, same index.
    """

    market: pd.DataFrame
    signals: pd.DataFrame
    returns: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Returns the decision days."""
        return pd.DatetimeIndex(self.market.index)


def build() -> Dataset:
    """Builds the dataset from the stored price panel and the cached Polymarket data.

    Returns:
        The assembled dataset.
    """
    panel = prices.load_panel()
    market = features.market_features(panel)
    crypto_spot = panel[list(config.CRYPTO_SYMBOLS)]
    signal_frame = signals.build_signals(pd.DatetimeIndex(market.index), crypto_spot)
    returns = panel.pct_change().loc[market.index]
    return Dataset(market=market, signals=signal_frame, returns=returns)


def save(dataset: Dataset) -> None:
    """Stores the dataset as CSV files.

    Args:
        dataset: Dataset to store.
    """
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    dataset.market.to_csv(FEATURES_PATH)
    dataset.returns.to_csv(RETURNS_PATH)
    signals.SIGNALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.signals.to_csv(signals.SIGNALS_PATH)


def load() -> Dataset:
    """Loads the stored dataset.

    Returns:
        The dataset.
    """
    read = {"index_col": "date", "parse_dates": ["date"]}
    return Dataset(
        market=pd.read_csv(FEATURES_PATH, **read),
        signals=signals.load_signals(),
        returns=pd.read_csv(RETURNS_PATH, **read),
    )
