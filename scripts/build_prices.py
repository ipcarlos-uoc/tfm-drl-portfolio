"""Downloads the equity and crypto prices and writes the aligned daily panel.

Usage:
    .venv/bin/python scripts/build_prices.py [--end 2026-12-11] [--refresh]
"""

from __future__ import annotations

import argparse
import logging
from datetime import date

from tfm import config, prices

DEFAULT_END = date(2026, 12, 11)


def main() -> None:
    """Builds the price panel and stores it as CSV."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    parser.add_argument("--refresh", action="store_true", help="Ignore cached downloads.")
    args = parser.parse_args()
    panel = prices.build_panel(config.DOWNLOAD_START, args.end, args.refresh)
    prices.PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(prices.PANEL_PATH)
    logging.info(
        "Panel: %d days from %s to %s", len(panel), panel.index[0].date(), panel.index[-1].date()
    )


if __name__ == "__main__":
    main()
