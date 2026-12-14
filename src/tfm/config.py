"""Project-wide paths, asset universe and market constants.

Experiment-specific settings (algorithms, rewards, seeds, folds) live in the TOML files under
``configs/``; this module only holds the values that define the data and the market model.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PRICES_DIR = DATA_DIR / "prices"
POLYMARKET_DIR = DATA_DIR / "polymarket"
DATASET_DIR = DATA_DIR / "dataset"
RESULTS_DIR = DATA_DIR / "results"
CONFIGS_DIR = PROJECT_ROOT / "configs"
ENV_FILE = PROJECT_ROOT / ".env"

# Equity index ETFs downloaded from Tiingo (dividend-adjusted daily closes).
EQUITY_TICKERS: tuple[str, ...] = ("SPY", "QQQ", "IWM", "EFA")
# Crypto-assets downloaded from Binance spot markets quoted in USDT.
CRYPTO_SYMBOLS: dict[str, str] = {"BTC": "BTC/USDT", "ETH": "ETH/USDT", "SOL": "SOL/USDT"}
RISKY_ASSETS: tuple[str, ...] = EQUITY_TICKERS + tuple(CRYPTO_SYMBOLS)
CASH = "CASH"
PORTFOLIO_ASSETS: tuple[str, ...] = RISKY_ASSETS + (CASH,)

# First day requested from the data sources; SOL starts trading on Binance in August 2020,
# so the common history effectively starts then.
DOWNLOAD_START = date(2020, 1, 1)

# The daily decision is taken at 20:00 UTC (US equity close in summer, one hour earlier in
# winter); crypto prices are sampled at that instant so that every input is observable.
DECISION_HOUR_UTC = 20

# Trading days per year: the environment steps on the US equity calendar, so weekend crypto
# moves are folded into the next trading day's return and K = 252 applies to every strategy.
TRADING_DAYS_PER_YEAR = 252

# Proportional transaction costs charged on traded value (fraction of the traded notional).
COMMISSION_RATE = 0.0010
SLIPPAGE_RATE = 0.0005
