"""Offline tests for ``scripts/polymarket_coverage.py``; every network call is mocked."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from datetime import UTC, date, datetime
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "polymarket_coverage.py"
_SPEC = importlib.util.spec_from_file_location("polymarket_coverage", SCRIPT_PATH)
pc = importlib.util.module_from_spec(_SPEC)
sys.modules["polymarket_coverage"] = pc
_SPEC.loader.exec_module(pc)

DAY = date(2025, 6, 2)
DECISION_TS = int(datetime(2025, 6, 2, pc.DECISION_HOUR_UTC, tzinfo=UTC).timestamp())
HOUR_S = 3600


def market(label: str, prices: list[tuple[int, float]], direction: str = "") -> pc.Market:
    """Builds a market with the given price points."""
    return pc.Market(label=label, token_id=label, direction=direction, prices=sorted(prices))


def event(slug: str, end_ts: int, markets: list[pc.Market], volume_usd: float = 0.0) -> pc.Event:
    """Builds an event with the given markets."""
    return pc.Event(slug=slug, end_ts=end_ts, volume_usd=volume_usd, markets=markets)


class PriceAtTest(unittest.TestCase):
    """Tests the point-in-time price lookup, which guards against lookahead."""

    def test_returns_last_point_before_safety_lag(self) -> None:
        m = market("a", [(DECISION_TS - 10 * HOUR_S, 0.40), (DECISION_TS - 2 * HOUR_S, 0.55)])
        self.assertEqual(pc.price_at(m, DECISION_TS), 0.55)

    def test_ignores_points_after_decision_time(self) -> None:
        m = market("a", [(DECISION_TS - 8 * HOUR_S, 0.40), (DECISION_TS + HOUR_S, 0.99)])
        self.assertEqual(pc.price_at(m, DECISION_TS), 0.40)

    def test_ignores_points_inside_safety_lag(self) -> None:
        m = market(
            "a", [(DECISION_TS - 8 * HOUR_S, 0.40), (DECISION_TS - pc.SAFETY_LAG_S + 1, 0.9)]
        )
        self.assertEqual(pc.price_at(m, DECISION_TS), 0.40)

    def test_returns_none_when_only_stale_points(self) -> None:
        m = market("a", [(DECISION_TS - pc.MAX_STALENESS_S - 1, 0.40)])
        self.assertIsNone(pc.price_at(m, DECISION_TS))

    def test_returns_none_without_points(self) -> None:
        self.assertIsNone(pc.price_at(market("a", []), DECISION_TS))


class FetchPriceHistoryTest(unittest.TestCase):
    """Tests that settlement points, which encode the outcome, are dropped."""

    def test_drops_settlement_points_and_sorts(self) -> None:
        payload = {
            "data": [
                {"timestamp": 200, "price": 0.6, "resolution_seconds": 43200},
                {"timestamp": 100, "price": 0.5, "resolution_seconds": 43200},
                {"timestamp": 300, "price": 1.0, "resolution_seconds": pc.SETTLEMENT_RESOLUTION_S},
            ]
        }
        with mock.patch.object(pc, "fetch_json", return_value=payload):
            self.assertEqual(pc.fetch_price_history("tok", refresh=False), [(100, 0.5), (200, 0.6)])


class StrikeDirectionTest(unittest.TestCase):
    """Tests the inference of the direction of price-level strikes."""

    def test_arrows(self) -> None:
        self.assertEqual(pc.strike_direction("↑ 100,000", ""), "up")
        self.assertEqual(pc.strike_direction("↓ 60,000", ""), "down")

    def test_question_verbs(self) -> None:
        self.assertEqual(pc.strike_direction("150k", "Will Bitcoin reach $150k in June?"), "up")
        self.assertEqual(pc.strike_direction("$3,000", "Will Ethereum hit $3,000 in May?"), "up")
        self.assertEqual(
            pc.strike_direction("$2,000", "Will Ethereum dip to $2,000 by May?"), "down"
        )

    def test_unknown(self) -> None:
        self.assertEqual(pc.strike_direction("No change", "Will the Fed hold rates?"), "")


class IndicatorBuildableTest(unittest.TestCase):
    """Tests the per-kind checks that decide whether an indicator can be built."""

    def setUp(self) -> None:
        self.buckets = event("fed", DECISION_TS + 86400, [market(x, []) for x in ("cut", "hold")])

    def test_buckets_coherent(self) -> None:
        self.assertTrue(pc.indicator_buildable("buckets", self.buckets, {"cut": 0.3, "hold": 0.7}))

    def test_buckets_missing_outcome(self) -> None:
        self.assertFalse(pc.indicator_buildable("buckets", self.buckets, {"cut": 0.3}))

    def test_buckets_incoherent_sum(self) -> None:
        prices = {"cut": 0.3, "hold": 0.3}
        self.assertFalse(pc.indicator_buildable("buckets", self.buckets, prices))

    def test_strikes_need_both_directions(self) -> None:
        strikes = event(
            "btc",
            DECISION_TS + 86400,
            [market("up1", [], "up"), market("up2", [], "up"), market("down1", [], "down")],
        )
        self.assertTrue(pc.indicator_buildable("strikes", strikes, {"up1": 0.2, "down1": 0.1}))
        self.assertFalse(pc.indicator_buildable("strikes", strikes, {"up1": 0.2, "up2": 0.1}))

    def test_binary(self) -> None:
        binary = event("updown", DECISION_TS + HOUR_S, [market("updown", [])])
        self.assertTrue(pc.indicator_buildable("binary", binary, {"updown": 0.5}))
        self.assertFalse(pc.indicator_buildable("binary", binary, {}))


class DailyObservationsTest(unittest.TestCase):
    """Tests the daily choice of the nearest unresolved contract."""

    family = pc.Family("test", 0, "binary", "test family")

    def test_uses_nearest_unresolved_event_with_prices(self) -> None:
        recent = DECISION_TS - 2 * HOUR_S
        resolved = event("resolved", DECISION_TS - HOUR_S, [market("r", [(recent, 0.9)])])
        unpriced = event("unpriced", DECISION_TS + 86400, [market("u", [])])
        later = event("later", DECISION_TS + 10 * 86400, [market("l", [(recent, 0.3)])])
        records = pc.daily_observations(self.family, [resolved, unpriced, later], DAY, DAY)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["covered"])
        self.assertEqual(records[0]["event"], "later")
        self.assertAlmostEqual(records[0]["horizon_days"], 10.0)

    def test_future_prices_do_not_create_coverage(self) -> None:
        future = event("future", DECISION_TS + 86400, [market("f", [(DECISION_TS + HOUR_S, 0.5)])])
        records = pc.daily_observations(self.family, [future], DAY, DAY)
        self.assertFalse(records[0]["covered"])
        self.assertFalse(records[0]["buildable"])

    def test_one_record_per_day(self) -> None:
        records = pc.daily_observations(self.family, [], date(2025, 1, 1), date(2025, 1, 31))
        self.assertEqual(len(records), 31)


class SummaryTest(unittest.TestCase):
    """Tests the yearly aggregation and helper statistics."""

    def test_share_pct(self) -> None:
        records = [{"covered": True}, {"covered": False}, {"covered": True}, {"covered": True}]
        self.assertEqual(pc.share_pct(records, "covered"), 75.0)
        self.assertEqual(pc.share_pct([], "covered"), 0.0)

    def test_summarise_by_year(self) -> None:
        family = pc.Family("test", 0, "binary", "test family")
        events = [event("e1", 0, [], volume_usd=2e6), event("e2", 0, [], volume_usd=4e6)]
        records = [
            {
                "date": "2024-12-31",
                "covered": True,
                "buildable": True,
                "horizon_days": 2.0,
                "event": "e1",
            },
            {
                "date": "2025-01-01",
                "covered": True,
                "buildable": False,
                "horizon_days": 4.0,
                "event": "e2",
            },
            {
                "date": "2025-01-02",
                "covered": False,
                "buildable": False,
                "horizon_days": None,
                "event": None,
            },
        ]
        rows = {row["year"]: row for row in pc.summarise(family, events, records)}
        self.assertEqual(rows["2024"]["covered_pct"], 100.0)
        self.assertEqual(rows["2025"]["covered_pct"], 50.0)
        self.assertEqual(rows["2025"]["buildable_pct"], 0.0)
        self.assertEqual(rows["2025"]["median_horizon_days"], 4.0)
        self.assertEqual(rows["2025"]["median_contract_volume_musd"], 4.0)

    def test_first_buildable_date(self) -> None:
        records = [
            {"date": "2025-01-01", "buildable": False},
            {"date": "2025-01-02", "buildable": True},
        ]
        self.assertEqual(pc.first_buildable_date(records), "2025-01-02")
        self.assertIsNone(pc.first_buildable_date(records[:1]))


class ParseTsTest(unittest.TestCase):
    """Tests the conversion of Gamma timestamps."""

    def test_parses_z_suffix(self) -> None:
        expected = int(datetime(2025, 12, 10, tzinfo=UTC).timestamp())
        self.assertEqual(pc.parse_ts("2025-12-10T00:00:00Z"), expected)

    def test_missing(self) -> None:
        self.assertIsNone(pc.parse_ts(None))
        self.assertIsNone(pc.parse_ts(""))


class FetchJsonTest(unittest.TestCase):
    """Tests caching and retries without touching the network."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / "page.json"
        pause = mock.patch.object(pc.time, "sleep")
        pause.start()
        self.addCleanup(pause.stop)
        self.addCleanup(self.tmp.cleanup)

    @staticmethod
    def response(payload: object) -> mock.MagicMock:
        """Builds a context-manager response like ``urlopen`` returns."""
        handle = mock.MagicMock()
        handle.__enter__.return_value = io.BytesIO(json.dumps(payload).encode("utf-8"))
        return handle

    def test_reads_cache_without_network(self) -> None:
        self.cache.write_text(json.dumps({"cached": True}), encoding="utf-8")
        with mock.patch.object(pc.urllib.request, "urlopen") as urlopen:
            self.assertEqual(
                pc.fetch_json("https://x", self.cache, refresh=False), {"cached": True}
            )
            urlopen.assert_not_called()

    def test_downloads_and_writes_cache(self) -> None:
        with mock.patch.object(pc.urllib.request, "urlopen", return_value=self.response([1, 2])):
            self.assertEqual(pc.fetch_json("https://x", self.cache, refresh=False), [1, 2])
        self.assertEqual(json.loads(self.cache.read_text(encoding="utf-8")), [1, 2])

    def test_retries_connection_errors(self) -> None:
        side_effects = [ConnectionResetError(54, "reset"), self.response({"ok": True})]
        with mock.patch.object(pc.urllib.request, "urlopen", side_effect=side_effects) as urlopen:
            self.assertEqual(pc.fetch_json("https://x", None, refresh=False), {"ok": True})
            self.assertEqual(urlopen.call_count, 2)

    def test_does_not_retry_client_errors(self) -> None:
        error = urllib.error.HTTPError("https://x", 404, "Not Found", {}, None)
        with (
            mock.patch.object(pc.urllib.request, "urlopen", side_effect=error) as urlopen,
            self.assertRaises(urllib.error.HTTPError),
        ):
            pc.fetch_json("https://x", None, refresh=False)
        self.assertEqual(urlopen.call_count, 1)

    def test_gives_up_after_max_retries(self) -> None:
        with (
            mock.patch.object(pc.urllib.request, "urlopen", side_effect=TimeoutError()) as urlopen,
            self.assertRaises(TimeoutError),
        ):
            pc.fetch_json("https://x", None, refresh=False)
        self.assertEqual(urlopen.call_count, pc.MAX_RETRIES)


if __name__ == "__main__":
    unittest.main()
