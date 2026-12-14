"""Expanding-window walk-forward folds with an embargo gap between training and test.

A decision on day ``t`` earns the return from ``t`` to ``t + 1``. Training decisions are those
whose earned return ends at least ``gap`` trading days before the first test decision, so no
training reward overlaps the test period or the days just before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Holds the decision rows of one walk-forward fold.

    Attributes:
        name: Fold label, for example ``2025Q3``.
        train: Training decision rows (positions in the dataset).
        test: Test decision rows.
    """

    name: str
    train: np.ndarray
    test: np.ndarray


def quarter_label(start: pd.Timestamp) -> str:
    """Labels a fold by the calendar quarter of its first test day.

    Args:
        start: First test day.

    Returns:
        A label such as ``2025Q3``.
    """
    return f"{start.year}Q{start.quarter}"


def make_folds(
    dates: pd.DatetimeIndex, test_starts: list[str], gap_days: int, test_end: str | None = None
) -> list[Fold]:
    """Builds expanding-window folds whose test periods tile the evaluation span.

    Each test period runs from its start date up to the next start; the last one runs to
    ``test_end`` (exclusive) or, if not given, to the end of the data. The last row is never a
    decision day because its next return is unknown.

    Args:
        dates: Decision days of the dataset.
        test_starts: ISO start date of each test period, in increasing order.
        gap_days: Embargo in trading days between the last training return and the test.
        test_end: ISO date on which the evaluation span ends (exclusive), or ``None``.

    Returns:
        The folds in chronological order.

    Raises:
        ValueError: If a fold would have no training or no test rows.
    """
    positions = [int(dates.searchsorted(pd.Timestamp(s))) for s in test_starts]
    last_decision = len(dates) - 2
    if test_end is not None:
        last_decision = min(last_decision, int(dates.searchsorted(pd.Timestamp(test_end))) - 1)
    folds = []
    for i, start in enumerate(positions):
        stop = positions[i + 1] - 1 if i + 1 < len(positions) else last_decision
        test = np.arange(start, stop + 1)
        train = np.arange(0, max(start - gap_days - 1, 0))
        if len(train) == 0 or len(test) == 0:
            raise ValueError(f"Fold starting {test_starts[i]} is empty")
        folds.append(Fold(quarter_label(dates[start]), train, test))
    return folds
