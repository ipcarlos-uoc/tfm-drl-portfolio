"""Downloads and aligns the daily price panel of the portfolio assets.

Equity ETFs come from Tiingo as dividend-adjusted closes. Crypto-assets come from Binance
hourly candles and are sampled at the daily decision instant (20:00 UTC) of every US equity
trading day, so that each row only holds prices observable when the agent decides.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import UTC, date, datetime

import ccxt
import pandas as pd
import requests
from dotenv import load_dotenv

from tfm import config

LOGGER = logging.getLogger(__name__)

TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
TIINGO_TOKEN_VAR = "TIINGO_API_TOKEN"
REQUEST_TIMEOUT_S = 60
BINANCE_TIMEFRAME = "1h"
BINANCE_PAGE_LIMIT = 1000
MS_PER_HOUR = 3_600_000
# A crypto price older than this at decision time is treated as missing.
MAX_CRYPTO_STALENESS = pd.Timedelta(hours=24)

RAW_DIR = config.PRICES_DIR / "raw"
PANEL_PATH = config.PRICES_DIR / "prices.csv"


def tiingo_token() -> str:
    """Reads the Tiingo API token from the environment or the project ``.env`` file.

    Returns:
        The API token.

    Raises:
        RuntimeError: If the token is not defined.
    """
    load_dotenv(config.ENV_FILE)
    token = os.environ.get(TIINGO_TOKEN_VAR)
    if not token:
        raise RuntimeError(f"{TIINGO_TOKEN_VAR} is not set in the environment or .env file")
    return token


def download_equity(ticker: str, start: date, end: date, refresh: bool = False) -> pd.Series:
    """Downloads the dividend-adjusted daily closes of one ticker from Tiingo.

    Args:
        ticker: Ticker symbol.
        start: First date requested.
        end: Last date requested (inclusive).
        refresh: Whether to ignore a cached download.

    Returns:
        Adjusted closes indexed by trading date.

    Raises:
        requests.HTTPError: If Tiingo rejects the request.
    """
    cache = RAW_DIR / f"tiingo_{ticker}.json"
    if cache.exists() and not refresh:
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        response = requests.get(
            TIINGO_URL.format(ticker=ticker),
            params={"startDate": start.isoformat(), "endDate": end.isoformat(), "format": "json"},
            headers={"Authorization": f"Token {tiingo_token()}"},
            timeout=REQUEST_TIMEOUT_S,
        )
        response.raise_for_status()
        rows = response.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows), encoding="utf-8")
    frame = pd.DataFrame(rows)
    index = pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.normalize()
    return pd.Series(frame["adjClose"].to_numpy(dtype=float), index=index, name=ticker)


def download_crypto_hourly(symbol: str, start: date, end: date, refresh: bool = False) -> pd.Series:
    """Downloads hourly Binance closes, indexed by the instant at which each close is known.

    Args:
        symbol: ccxt market symbol, for example ``BTC/USDT``.
        start: First date requested.
        end: Last date requested (inclusive).
        refresh: Whether to ignore a cached download.

    Returns:
        Hourly closes indexed by candle close time (UTC, timezone-naive).
    """
    cache = RAW_DIR / f"binance_{symbol.replace('/', '')}_1h.json"
    if cache.exists() and not refresh:
        candles = json.loads(cache.read_text(encoding="utf-8"))
    else:
        exchange = ccxt.binance({"enableRateLimit": True})
        since = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp() * 1000)
        until = int(datetime(end.year, end.month, end.day, 23, tzinfo=UTC).timestamp() * 1000)
        candles = []
        while since <= until:
            page = exchange.fetch_ohlcv(symbol, BINANCE_TIMEFRAME, since, BINANCE_PAGE_LIMIT)
            if not page:
                break
            candles.extend(page)
            since = page[-1][0] + MS_PER_HOUR
            time.sleep(exchange.rateLimit / 1000)
        candles = [c for c in candles if c[0] <= until]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(candles), encoding="utf-8")
        LOGGER.info("%s: %d hourly candles", symbol, len(candles))
    frame = pd.DataFrame(candles, columns=["open_ms", "open", "high", "low", "close", "volume"])
    close_time = pd.to_datetime(frame["open_ms"] + MS_PER_HOUR, unit="ms")
    return pd.Series(frame["close"].to_numpy(dtype=float), index=close_time).sort_index()


def sample_at_decision(hourly: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Samples an hourly series at the decision instant of each trading day.

    Args:
        hourly: Closes indexed by the instant at which they are known.
        days: Trading dates (midnight timestamps).

    Returns:
        The last close known at each decision instant, ``NaN`` if older than the staleness limit.
    """
    decision = days + pd.Timedelta(hours=config.DECISION_HOUR_UTC)
    known = pd.DataFrame({"known_at": hourly.index, "price": hourly.to_numpy()})
    targets = pd.DataFrame({"decision": decision})
    merged = pd.merge_asof(
        targets, known, left_on="decision", right_on="known_at", direction="backward"
    )
    stale = (merged["decision"] - merged["known_at"]) > MAX_CRYPTO_STALENESS
    merged.loc[stale, "price"] = float("nan")
    return pd.Series(merged["price"].to_numpy(), index=days)


def build_panel(start: date, end: date, refresh: bool = False) -> pd.DataFrame:
    """Builds the aligned daily price panel on the US equity calendar.

    Args:
        start: First date requested from the sources.
        end: Last date requested (inclusive).
        refresh: Whether to ignore cached downloads.

    Returns:
        Prices with one column per risky asset, starting on the first day all assets trade.
    """
    equities = pd.concat(
        [download_equity(t, start, end, refresh) for t in config.EQUITY_TICKERS], axis=1
    ).sort_index()
    days = pd.DatetimeIndex(equities.index)
    crypto = {
        name: sample_at_decision(download_crypto_hourly(symbol, start, end, refresh), days)
        for name, symbol in config.CRYPTO_SYMBOLS.items()
    }
    panel = pd.concat([equities, pd.DataFrame(crypto, index=days)], axis=1)
    panel = panel[list(config.RISKY_ASSETS)]
    first_complete = panel.dropna().index[0]
    panel = panel.loc[first_complete:]
    missing = int(panel.isna().sum().sum())
    if missing:
        LOGGER.warning("Forward-filling %d isolated missing prices", missing)
        panel = panel.ffill()
    panel.index.name = "date"
    return panel


def load_panel() -> pd.DataFrame:
    """Loads the stored price panel.

    Returns:
        Prices indexed by date with one column per risky asset.
    """
    return pd.read_csv(PANEL_PATH, index_col="date", parse_dates=["date"])
