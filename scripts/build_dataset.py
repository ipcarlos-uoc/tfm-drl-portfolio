"""Builds the modelling dataset (features, Polymarket signals, returns) from cached downloads.

Run ``scripts/build_prices.py`` and ``scripts/polymarket_coverage.py`` first.

Usage:
    .venv/bin/python scripts/build_dataset.py
"""

from __future__ import annotations

import logging

from tfm import dataset


def main() -> None:
    """Builds and stores the dataset, then logs signal availability by year."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = dataset.build()
    dataset.save(data)
    flags = [c for c in data.signals.columns if c.endswith("_avail")]
    availability = data.signals[flags].groupby(data.signals.index.year).mean().round(3)
    logging.info(
        "Days: %d (%s to %s)", len(data.dates), data.dates[0].date(), data.dates[-1].date()
    )
    logging.info("Signal availability by year:\n%s", availability.to_string())


if __name__ == "__main__":
    main()
