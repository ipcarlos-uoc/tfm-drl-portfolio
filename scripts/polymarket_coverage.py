"""Measures how much usable daily Polymarket signal each candidate market family provides.

For every candidate series the script downloads the event metadata (Gamma API) and
the price history of every outcome market (Data API v2), caches both under
``data/polymarket/raw``, and checks, day by day, whether a point-in-time signal could
have been built at the daily decision time. Only price points observed before the
decision time are used; settlement points and resolution fields are never read.

Usage:
    .venv/bin/python scripts/polymarket_coverage.py [--start 2022-01-01] [--end 2026-12-11]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

LOGGER = logging.getLogger("polymarket_coverage")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "polymarket"
RAW_DIR = DATA_DIR / "raw"

GAMMA_URL = "https://gamma-api.polymarket.com"
DATA_API_URL = "https://data-api.polymarket.com/v2"
USER_AGENT = "tfm-polymarket-coverage/0.1"

GAMMA_PAGE_SIZE = 50
REQUEST_PAUSE_S = 0.08
REQUEST_TIMEOUT_S = 60
MAX_RETRIES = 4
RETRY_BACKOFF_S = 5.0

# The daily decision is taken at the US equity close (20:00 UTC in summer, 21:00 UTC in winter);
# the earlier hour is used so that the rule is safe all year round.
DECISION_HOUR_UTC = 20
# A price point is usable only if it is at least this old at decision time...
SAFETY_LAG_S = 3600
# ...and no older than this, so that stale quotes do not count as coverage.
MAX_STALENESS_S = 24 * 3600
# Price points with this resolution are settlement values, that is, the event outcome.
SETTLEMENT_RESOLUTION_S = 0
# A bucketed distribution is coherent if its outcome prices add up to one within this tolerance.
SUM_TOLERANCE = 0.15
SECONDS_PER_DAY = 86400
USD_PER_MILLION = 1e6

DEFAULT_START = date(2022, 1, 1)

# Strike direction is read from the outcome label arrow or, when absent, from the question verb.
UP_MARKERS = ("↑", "reach ", "hit ")
DOWN_MARKERS = ("↓", "dip ", "fall ", "drop ")
# Outcome traded as the signal: ``Yes`` for event markets, the first outcome (``Up``) otherwise.
SIGNAL_OUTCOME = "Yes"


@dataclass(frozen=True)
class Family:
    """Describes one candidate family of recurring markets.

    Attributes:
        name: Short identifier used in the outputs.
        series_id: Gamma series identifier.
        kind: How the indicator is built: ``buckets``, ``strikes`` or ``binary``.
        description: Human-readable description of the indicator.
    """

    name: str
    series_id: int
    kind: str
    description: str


FAMILIES: tuple[Family, ...] = (
    Family("fomc", 35, "buckets", "Fed decision at the next FOMC meeting"),
    Family("btc_hit_monthly", 10016, "strikes", "Bitcoin price levels hit within the month"),
    Family("eth_hit_monthly", 10017, "strikes", "Ethereum price levels hit within the month"),
    Family("sol_hit_monthly", 10032, "strikes", "Solana price levels hit within the month"),
    Family("btc_updown_daily", 41, "binary", "Bitcoin up or down on the day"),
    Family("eth_updown_daily", 40, "binary", "Ethereum up or down on the day"),
    Family("us_cpi_monthly", 10008, "buckets", "US monthly CPI inflation print"),
    Family("us_jobs_added", 10028, "buckets", "US nonfarm payrolls print"),
    Family("us_unemployment", 10044, "buckets", "US unemployment rate print"),
    Family("us_gdp_quarterly", 10076, "buckets", "US quarterly GDP growth print"),
    Family("spx_hit_monthly", 10854, "strikes", "S&P 500 levels hit within the month"),
)


@dataclass
class Market:
    """Holds the point-in-time price history of one outcome market.

    Attributes:
        label: Outcome label (for example ``25 bps decrease`` or ``↑ 100,000``).
        token_id: CLOB token id of the signal outcome.
        direction: ``up`` or ``down`` for price-level strikes, empty otherwise.
        prices: Sorted ``(timestamp_s, price)`` pairs, settlement points excluded.
    """

    label: str
    token_id: str
    direction: str
    prices: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class Event:
    """Holds one event (contract) of a family and its outcome markets.

    Attributes:
        slug: Event slug.
        end_ts: Scheduled end of trading, in epoch seconds.
        volume_usd: Lifetime traded volume reported by Gamma (descriptive only).
        markets: Outcome markets of the event.
    """

    slug: str
    end_ts: int
    volume_usd: float
    markets: list[Market]


def fetch_json(url: str, cache_path: Path | None, refresh: bool) -> object:
    """Downloads a JSON document, reusing a cached copy when available.

    Args:
        url: Full request URL.
        cache_path: File where the response is stored, or ``None`` to skip caching.
        refresh: Whether to ignore an existing cached copy.

    Returns:
        The decoded JSON document.

    Raises:
        urllib.error.HTTPError: If the server keeps failing after all retries, or
            returns a non-retryable error.
        urllib.error.URLError: If the connection keeps failing after all retries.
    """
    if cache_path is not None and cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                payload = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as error:
            retryable = error.code == 429 or error.code >= 500
            if not retryable or attempt == MAX_RETRIES:
                raise
            LOGGER.warning(
                "HTTP %s for %s, retrying (%d/%d)", error.code, url, attempt, MAX_RETRIES
            )
            time.sleep(RETRY_BACKOFF_S * attempt)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            if attempt == MAX_RETRIES:
                raise
            LOGGER.warning("%s for %s, retrying (%d/%d)", error, url, attempt, MAX_RETRIES)
            time.sleep(RETRY_BACKOFF_S * attempt)
    time.sleep(REQUEST_PAUSE_S)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(payload, encoding="utf-8")
    return json.loads(payload)


def parse_ts(value: str | None) -> int | None:
    """Converts an ISO 8601 timestamp from Gamma to epoch seconds.

    Args:
        value: Timestamp string, or ``None``.

    Returns:
        Epoch seconds, or ``None`` if the value is missing.
    """
    if not value:
        return None
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def fetch_family_events(family: Family, refresh: bool) -> list[dict]:
    """Downloads the metadata of every event in a Gamma series, open or closed.

    Args:
        family: Family whose series is downloaded.
        refresh: Whether to ignore cached pages.

    Returns:
        The raw Gamma event dictionaries.
    """
    events: list[dict] = []
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            {"series_id": family.series_id, "limit": GAMMA_PAGE_SIZE, "offset": offset}
        )
        cache = RAW_DIR / "events" / f"{family.series_id}_{offset:06d}.json"
        page = fetch_json(f"{GAMMA_URL}/events?{query}", cache, refresh)
        if not page:
            break
        events.extend(page)
        offset += GAMMA_PAGE_SIZE
    return events


def fetch_price_history(token_id: str, refresh: bool) -> list[tuple[int, float]]:
    """Downloads the full 12-hour price history of an outcome token.

    Settlement points, which encode the resolved outcome, are dropped.

    Args:
        token_id: CLOB token id of the outcome.
        refresh: Whether to ignore a cached copy.

    Returns:
        Sorted ``(timestamp_s, price)`` pairs.
    """
    query = urllib.parse.urlencode({"token_id": token_id, "interval": "max"})
    cache = RAW_DIR / "prices" / f"{token_id}.json"
    page = fetch_json(f"{DATA_API_URL}/prices-history?{query}", cache, refresh)
    points = [
        (int(point["timestamp"]), float(point["price"]))
        for point in page.get("data", [])
        if point.get("resolution_seconds") != SETTLEMENT_RESOLUTION_S
    ]
    return sorted(points)


def build_events(family: Family, refresh: bool) -> list[Event]:
    """Builds the events of a family with the price history of their markets.

    Args:
        family: Family to build.
        refresh: Whether to ignore cached downloads.

    Returns:
        Events that have a scheduled end date, sorted by that date.
    """
    events: list[Event] = []
    for raw in fetch_family_events(family, refresh):
        end_ts = parse_ts(raw.get("endDate"))
        if end_ts is None:
            continue
        markets: list[Market] = []
        for raw_market in raw.get("markets") or []:
            token_ids = json.loads(raw_market.get("clobTokenIds") or "[]")
            outcomes = json.loads(raw_market.get("outcomes") or "[]")
            if not token_ids or len(token_ids) != len(outcomes):
                continue
            index = outcomes.index(SIGNAL_OUTCOME) if SIGNAL_OUTCOME in outcomes else 0
            token_id = token_ids[index]
            label = raw_market.get("groupItemTitle") or raw_market.get("question") or ""
            direction = strike_direction(label, raw_market.get("question") or "")
            markets.append(
                Market(label, token_id, direction, fetch_price_history(token_id, refresh))
            )
        events.append(Event(raw["slug"], end_ts, float(raw.get("volume") or 0.0), markets))
        LOGGER.info("%s: %s (%d markets)", family.name, raw["slug"], len(markets))
    return sorted(events, key=lambda event: event.end_ts)


def price_at(market: Market, decision_ts: int) -> float | None:
    """Returns the last price observable at decision time, if it is recent enough.

    Args:
        market: Market whose history is queried.
        decision_ts: Decision time in epoch seconds.

    Returns:
        The price, or ``None`` if no point lies within the staleness window.
    """
    latest_allowed = decision_ts - SAFETY_LAG_S
    earliest_allowed = decision_ts - MAX_STALENESS_S
    usable = [price for ts, price in market.prices if earliest_allowed <= ts <= latest_allowed]
    return usable[-1] if usable else None


def strike_direction(label: str, question: str) -> str:
    """Infers whether a price-level market asks about a rise or a fall.

    Args:
        label: Outcome label, which may start with an arrow.
        question: Full market question.

    Returns:
        ``up``, ``down`` or an empty string if the direction cannot be inferred.
    """
    text = f"{label} {question}".lower()
    if any(marker in text for marker in DOWN_MARKERS):
        return "down"
    if any(marker in text for marker in UP_MARKERS):
        return "up"
    return ""


def indicator_buildable(kind: str, event: Event, prices: dict[str, float]) -> bool:
    """Checks whether the family's indicator can be built from the observed prices.

    Args:
        kind: Indicator kind of the family.
        event: Event whose markets were observed.
        prices: Observed price per outcome label.

    Returns:
        ``True`` if the indicator can be built on that day.
    """
    if kind == "buckets":
        all_priced = len(prices) == len(event.markets) and len(prices) >= 2
        return all_priced and abs(sum(prices.values()) - 1.0) <= SUM_TOLERANCE
    if kind == "strikes":
        directions = {m.direction for m in event.markets if m.label in prices}
        has_up, has_down = "up" in directions, "down" in directions
        return has_up and has_down
    return bool(prices)


def daily_observations(family: Family, events: list[Event], start: date, end: date) -> list[dict]:
    """Evaluates, for each day, the nearest unresolved contract at decision time.

    Args:
        family: Family being evaluated.
        events: Events of the family, sorted by end date.
        start: First day of the evaluation window.
        end: Last day of the evaluation window (inclusive).

    Returns:
        One record per day with the coverage flags and the contract horizon.
    """
    records: list[dict] = []
    day = start
    while day <= end:
        decision = datetime(day.year, day.month, day.day, DECISION_HOUR_UTC, tzinfo=UTC)
        decision_ts = int(decision.timestamp())
        record = {
            "date": day.isoformat(),
            "covered": False,
            "buildable": False,
            "horizon_days": None,
            "event": None,
        }
        for event in events:
            if event.end_ts <= decision_ts:
                continue
            prices = {
                m.label: p for m in event.markets if (p := price_at(m, decision_ts)) is not None
            }
            if not prices:
                continue
            record.update(
                covered=True,
                buildable=indicator_buildable(family.kind, event, prices),
                horizon_days=(event.end_ts - decision_ts) / SECONDS_PER_DAY,
                event=event.slug,
            )
            break
        records.append(record)
        day += timedelta(days=1)
    return records


def summarise(family: Family, events: list[Event], records: list[dict]) -> list[dict]:
    """Aggregates the daily records of a family by calendar year.

    Args:
        family: Family being summarised.
        events: Events of the family.
        records: Daily records from :func:`daily_observations`.

    Returns:
        One row per year with coverage percentages and descriptive statistics.
    """
    by_year: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_year[record["date"][:4]].append(record)
    rows = []
    for year, year_records in sorted(by_year.items()):
        horizons = [r["horizon_days"] for r in year_records if r["covered"]]
        used = {r["event"] for r in year_records if r["covered"]}
        volumes = [e.volume_usd for e in events if e.slug in used]
        median_volume = statistics.median(volumes) / USD_PER_MILLION if volumes else None
        rows.append(
            {
                "family": family.name,
                "year": year,
                "days": len(year_records),
                "covered_pct": share_pct(year_records, "covered"),
                "buildable_pct": share_pct(year_records, "buildable"),
                "median_horizon_days": round(statistics.median(horizons), 1) if horizons else None,
                "contracts_used": len(used),
                "median_contract_volume_musd": round(median_volume, 2) if volumes else None,
            }
        )
    return rows


def share_pct(records: list[dict], flag: str) -> float:
    """Computes the percentage of daily records in which a flag is set.

    Args:
        records: Daily records from :func:`daily_observations`.
        flag: Name of the boolean field to count.

    Returns:
        The percentage, rounded to one decimal, or ``0.0`` if there are no records.
    """
    if not records:
        return 0.0
    return round(100 * sum(bool(r[flag]) for r in records) / len(records), 1)


def first_buildable_date(records: list[dict]) -> str | None:
    """Returns the first day on which the indicator could be built.

    Args:
        records: Daily records of a family.

    Returns:
        ISO date string, or ``None`` if the indicator is never buildable.
    """
    return next((r["date"] for r in records if r["buildable"]), None)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Writes a list of dictionaries to a CSV file.

    Args:
        path: Output file.
        rows: Rows with identical keys.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parses the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument(
        "--end", type=date.fromisoformat, default=datetime.now(UTC).date() - timedelta(days=1)
    )
    parser.add_argument("--families", nargs="*", default=[f.name for f in FAMILIES])
    parser.add_argument("--refresh", action="store_true", help="Ignore cached downloads.")
    return parser.parse_args()


def main() -> None:
    """Runs the coverage check and writes the yearly and overall summaries."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    yearly_rows: list[dict] = []
    overall_rows: list[dict] = []
    for family in (f for f in FAMILIES if f.name in args.families):
        events = build_events(family, args.refresh)
        records = daily_observations(family, events, args.start, args.end)
        yearly_rows.extend(summarise(family, events, records))
        write_csv(DATA_DIR / "daily" / f"{family.name}.csv", records)
        overall_rows.append(
            {
                "family": family.name,
                "series_id": family.series_id,
                "kind": family.kind,
                "description": family.description,
                "events": len(events),
                "markets": sum(len(e.markets) for e in events),
                "first_buildable": first_buildable_date(records),
                "covered_pct": share_pct(records, "covered"),
                "buildable_pct": share_pct(records, "buildable"),
            }
        )
    write_csv(DATA_DIR / "coverage_by_year.csv", yearly_rows)
    write_csv(DATA_DIR / "coverage_overall.csv", overall_rows)
    LOGGER.info("Wrote summaries to %s", DATA_DIR)


if __name__ == "__main__":
    main()
