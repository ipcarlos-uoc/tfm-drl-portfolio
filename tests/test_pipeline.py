"""Tests of the environment accounting, rewards, folds, signals, baselines and metrics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tfm import baselines, experiment, metrics, signals
from tfm.env import ACTION_BOUND, PortfolioEnv, RewardState, compute_reward, softmax
from tfm.features import Normaliser, asset_features
from tfm.walkforward import make_folds

N_DAYS = 60
N_RISKY = 3
COST = 0.0015


@pytest.fixture
def market() -> tuple[np.ndarray, np.ndarray]:
    """Builds random observations and returns for a small market."""
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(N_DAYS, 4)).astype(np.float32)
    returns = rng.normal(0.0, 0.01, size=(N_DAYS, N_RISKY))
    return observations, returns


def test_softmax_is_on_simplex() -> None:
    """Weights are non-negative and add up to one, even for extreme scores."""
    weights = softmax(np.array([ACTION_BOUND, -ACTION_BOUND, 0.0, 50.0]))
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)


def test_env_step_accounting(market: tuple[np.ndarray, np.ndarray]) -> None:
    """The first step from cash pays costs on the full allocation and earns next-day returns."""
    observations, returns = market
    env = PortfolioEnv(
        observations, returns, np.arange(10, 20), "log", random_start=False, cost_rate=COST
    )
    env.reset(seed=0)
    action = np.zeros(N_RISKY + 1, dtype=np.float32)
    _, _, _, _, info = env.step(action)
    target = np.full(N_RISKY + 1, 1 / (N_RISKY + 1))
    expected_turnover = target[:-1].sum()
    gross = target[:-1] @ returns[11]
    expected = (1 - COST * expected_turnover) * (1 + gross) - 1
    assert info["turnover"] == pytest.approx(expected_turnover)
    assert info["net_return"] == pytest.approx(expected)
    assert env.weights.sum() == pytest.approx(1.0)


def test_env_partial_adjustment_trades_a_fraction(market: tuple[np.ndarray, np.ndarray]) -> None:
    """With a trade rate, executed weights move only part of the way to the target."""
    observations, returns = market
    rate = 0.25
    env = PortfolioEnv(
        observations, returns, np.arange(10, 20), "log", random_start=False, trade_rate=rate
    )
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(N_RISKY + 1, dtype=np.float32))
    desired = np.full(N_RISKY + 1, 1 / (N_RISKY + 1))
    cash = np.zeros(N_RISKY + 1)
    cash[-1] = 1.0
    np.testing.assert_allclose(info["weights"], cash + rate * (desired - cash))
    assert info["weights"].sum() == pytest.approx(1.0)


def test_env_never_uses_return_of_decision_day(market: tuple[np.ndarray, np.ndarray]) -> None:
    """Changing the return of the decision day itself must not change the step's outcome."""
    observations, returns = market
    altered = returns.copy()
    altered[10] += 0.5
    outcomes = []
    for data in (returns, altered):
        env = PortfolioEnv(observations, data, np.arange(10, 12), "log", random_start=False)
        env.reset(seed=0)
        outcomes.append(env.step(np.ones(N_RISKY + 1, dtype=np.float32))[4]["net_return"])
    assert outcomes[0] == pytest.approx(outcomes[1])


def test_env_all_cash_never_trades(market: tuple[np.ndarray, np.ndarray]) -> None:
    """Holding all cash never trades and never earns anything."""
    observations, returns = market
    env = PortfolioEnv(observations, returns, np.arange(5, 15), "log", random_start=False)
    env.reset(seed=0)
    cash_action = np.full(N_RISKY + 1, -ACTION_BOUND, dtype=np.float32)
    cash_action[-1] = 50.0
    _, _, _, _, info = env.step(cash_action)
    assert info["turnover"] == pytest.approx(0.0, abs=1e-6)
    assert info["net_return"] == pytest.approx(0.0, abs=1e-6)


def test_env_truncates_after_episode(market: tuple[np.ndarray, np.ndarray]) -> None:
    """An evaluation episode covers every index exactly once."""
    observations, returns = market
    indices = np.arange(20, 30)
    env = PortfolioEnv(observations, returns, indices, "dsr", random_start=False)
    env.reset(seed=0)
    days, truncated = [], False
    while not truncated:
        _, _, _, truncated, info = env.step(np.zeros(N_RISKY + 1, dtype=np.float32))
        days.append(info["day"])
    assert days == list(indices)


def test_env_rejects_index_without_next_return(market: tuple[np.ndarray, np.ndarray]) -> None:
    """The last row cannot be a decision day."""
    observations, returns = market
    with pytest.raises(ValueError):
        PortfolioEnv(observations, returns, np.arange(N_DAYS - 5, N_DAYS), "log")


@pytest.mark.parametrize("kind", ["log", "dsr", "ddr", "logdd"])
def test_rewards_are_finite_and_signed(kind: str) -> None:
    """Gains are rewarded more than losses, and rewards stay finite."""
    gain = compute_reward(kind, 0.02, RewardState())
    loss = compute_reward(kind, -0.02, RewardState())
    assert np.isfinite(gain) and np.isfinite(loss)
    assert gain > loss


def test_drawdown_penalty_only_on_new_drawdown() -> None:
    """The drawdown-penalised reward equals the log reward when no drawdown is deepened."""
    assert compute_reward("logdd", 0.01, RewardState()) == pytest.approx(
        compute_reward("log", 0.01, RewardState())
    )
    assert compute_reward("logdd", -0.01, RewardState()) < compute_reward(
        "log", -0.01, RewardState()
    )


def test_folds_have_gap_and_no_overlap() -> None:
    """Training returns end before the embargo, and test periods tile without overlap."""
    dates = pd.bdate_range("2024-01-01", periods=300)
    gap = 5
    folds = make_folds(dates, ["2024-06-03", "2024-09-02"], gap)
    for fold in folds:
        assert fold.train.max() + 1 < fold.test.min() - gap + 1
    assert folds[0].test.max() + 1 == folds[1].test.min()
    assert folds[-1].test.max() == len(dates) - 2


def test_folds_respect_test_end() -> None:
    """With an end date, the last fold stops on the trading day before it."""
    dates = pd.bdate_range("2024-01-01", periods=300)
    folds = make_folds(dates, ["2024-06-03", "2024-09-02"], 5, test_end="2024-10-01")
    assert dates[folds[-1].test.max()] == pd.Timestamp("2024-09-30")


def test_normaliser_uses_training_rows_only() -> None:
    """Test rows do not influence the statistics, missing values become 0 and flags pass."""
    frame = pd.DataFrame({"x": [1.0, 3.0, 1000.0], "s_avail": [0.0, 1.0, 1.0]})
    normaliser = Normaliser.fit(frame.iloc[:2])
    assert normaliser.mean["x"] == pytest.approx(2.0)
    scaled = normaliser.transform(pd.DataFrame({"x": [np.nan], "s_avail": [1.0]}))
    assert scaled.loc[0, "x"] == 0.0
    assert scaled.loc[0, "s_avail"] == 1.0


def test_features_do_not_look_ahead() -> None:
    """Changing a future price leaves all earlier feature rows unchanged."""
    prices = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 120))))
    altered = prices.copy()
    altered.iloc[100:] *= 1.5
    pd.testing.assert_frame_equal(
        asset_features(prices).iloc[:100], asset_features(altered).iloc[:100]
    )


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("25 bps decrease", -25.0),
        ("50+ bps decrease", -50.0),
        ("No Change", 0.0),
        ("No increase after Feb meeting?", 0.0),
        ("25+ bps increase", 25.0),
        ("Other", None),
    ],
)
def test_parse_bps_change(label: str, expected: float | None) -> None:
    """FOMC bucket labels map to signed rate changes."""
    assert signals.parse_bps_change(label) == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [("$105,000", 105000.0), ("$100k", 100000.0), ("↑ 120,000", 120000.0), ("$250", 250.0)],
)
def test_parse_strike(label: str, expected: float) -> None:
    """Price-level labels map to numeric strikes."""
    assert signals.parse_strike(label) == expected


def test_touch_probability_interpolates_in_log_price() -> None:
    """Interpolation is linear in log price and refuses levels outside the quoted range."""
    strikes = [(100.0, 1.0), (200.0, 0.0)]
    assert signals.interpolate_touch_probability(strikes, 100 * np.sqrt(2)) == pytest.approx(0.5)
    assert signals.interpolate_touch_probability(strikes, 250.0) is None


def test_fomc_indicators_ignore_residual_outcome() -> None:
    """The residual outcome is dropped and the rest is renormalised."""
    labels = ["25 bps decrease", "No change", "Other"]
    event = SimpleNamespace(markets=[SimpleNamespace(label=label) for label in labels])
    values = signals.fomc_indicators(
        event, {"25 bps decrease": 0.3, "No change": 0.6, "Other": 0.01}, 0.15
    )
    assert values["p_cut"] == pytest.approx(1 / 3)
    assert values["exp_bp"] == pytest.approx(-25 / 3)


def test_crypto_indicators_anchor_on_spot() -> None:
    """A target between the spot and the nearest strike is read using the spot anchor."""
    markets = [
        SimpleNamespace(label="$130", direction="up"),
        SimpleNamespace(label="$80", direction="down"),
    ]
    event = SimpleNamespace(markets=markets)
    values = signals.crypto_indicators(event, {"$130": 0.2, "$80": 0.3}, 100.0)
    assert 0.2 < values["p_up"] < 1.0
    assert 0.3 < values["p_down"] < 1.0


def test_baseline_simulator_matches_environment(market: tuple[np.ndarray, np.ndarray]) -> None:
    """A constant-weight rule rebalanced daily matches the environment with constant scores."""
    observations, returns = market
    indices = np.arange(10, 30)
    equal = np.full(N_RISKY + 1, 1 / (N_RISKY + 1))
    simulated = baselines.simulate(lambda _d: equal, returns, indices, 1, cost_rate=COST)
    env = PortfolioEnv(observations, returns, indices, "log", random_start=False, cost_rate=COST)
    env.reset(seed=0)
    env_returns = [
        env.step(np.zeros(N_RISKY + 1, dtype=np.float32))[4]["net_return"] for _ in indices
    ]
    np.testing.assert_allclose(simulated["net_returns"], env_returns)


def test_slow_baseline_matches_partial_adjustment_env(
    market: tuple[np.ndarray, np.ndarray],
) -> None:
    """A constant rule under partial adjustment matches the environment at the same rate."""
    observations, returns = market
    indices = np.arange(10, 30)
    rate = 0.1
    equal = np.full(N_RISKY + 1, 1 / (N_RISKY + 1))
    simulated = baselines.simulate(
        lambda _d: equal, returns, indices, 5, cost_rate=COST, trade_rate=rate
    )
    env = PortfolioEnv(
        observations, returns, indices, "log", random_start=False, cost_rate=COST, trade_rate=rate
    )
    env.reset(seed=0)
    env_returns = [
        env.step(np.zeros(N_RISKY + 1, dtype=np.float32))[4]["net_return"] for _ in indices
    ]
    np.testing.assert_allclose(simulated["net_returns"], env_returns)
    assert simulated["weights"][0, -1] == pytest.approx(1 - rate * (1 - equal[-1]))


def test_run_baselines_adds_slow_variants_only_below_full_rate() -> None:
    """Slow baselines appear only when the partial-adjustment rate is below 1."""
    window = baselines.COVARIANCE_WINDOW_D
    returns = np.random.default_rng(3).normal(0.0, 0.01, size=(window + 30, N_RISKY))
    indices = np.arange(window, window + 20)
    full = baselines.run_baselines(returns, indices, (0,))
    slow = baselines.run_baselines(returns, indices, (0,), trade_rate=0.1)
    assert "equal_weight_slow" not in full
    assert {"equal_weight_slow", "min_variance_slow"} <= set(slow)
    np.testing.assert_allclose(
        full["equal_weight"]["net_returns"], slow["equal_weight"]["net_returns"]
    )


def test_signal_columns_select_families() -> None:
    """Signal families are selected by prefix, and unknown families are rejected."""
    columns = ["fomc_p_cut", "fomc_avail", "btc_p_up", "btc_avail", "eth_asym"]
    data = SimpleNamespace(signals=pd.DataFrame(columns=columns))
    assert experiment.signal_columns(data, None) == columns
    assert experiment.signal_columns(data, ["fomc"]) == ["fomc_p_cut", "fomc_avail"]
    assert experiment.signal_columns(data, ["btc", "eth"]) == ["btc_p_up", "btc_avail", "eth_asym"]
    with pytest.raises(ValueError):
        experiment.signal_columns(data, ["spx"])


def test_min_variance_weights_are_valid(market: tuple[np.ndarray, np.ndarray]) -> None:
    """Minimum-variance weights are long-only, fully invested and hold no cash."""
    _, returns = market
    weights = baselines.min_variance_weights(returns)
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[-1] == 0.0


def test_metrics_on_known_series() -> None:
    """Drawdown and cumulative return match hand-computed values."""
    returns = np.array([0.1, -0.5, 0.2])
    summary = metrics.summary(returns)
    assert summary["cum_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert summary["max_drawdown"] == pytest.approx(0.5)


def test_sharpe_difference_of_identical_series_is_zero() -> None:
    """Identical strategies have zero Sharpe difference and are not significantly different."""
    returns = np.random.default_rng(3).normal(0.001, 0.01, 200)
    result = metrics.sharpe_difference_test(returns, returns)
    assert result["diff"] == 0.0
    assert result["p_value"] == 1.0
