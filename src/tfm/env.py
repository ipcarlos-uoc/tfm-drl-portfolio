"""Gymnasium environment for daily long-only rebalancing of the hybrid portfolio.

At the decision instant of day ``t`` the agent observes the normalised features of that day and
its current (drifted) portfolio weights, and outputs one score per asset, cash included. The
scores are mapped to the simplex with a softmax, so weights are non-negative and add up to one.
The trade is executed at the day-``t`` price; proportional commission and slippage are charged
on the traded value, and the portfolio then earns the asset returns from ``t`` to ``t + 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from tfm import config

# Bounds of the per-asset scores; a spread of 2 * ACTION_BOUND allows near-concentrated
# allocations (weight ratios up to e^6) while keeping exploration well scaled.
ACTION_BOUND = 3.0
# Exponential-moving-average rate of the differential Sharpe and downside-deviation rewards.
DIFFERENTIAL_ETA = 0.01
# Initial second moment of daily returns for the differential rewards (a 1% daily volatility).
INITIAL_SECOND_MOMENT = 1e-4
# Weight of the drawdown increase in the drawdown-penalised reward.
DRAWDOWN_PENALTY = 1.0
# Log-return rewards are expressed in percent so that their scale is close to one.
LOG_REWARD_SCALE = 100.0
# Differential rewards are clipped to this range to bound rare spikes.
REWARD_CLIP = 10.0
EPSILON = 1e-12

REWARDS: tuple[str, ...] = ("log", "dsr", "ddr", "logdd")


@dataclass
class RewardState:
    """Holds the running statistics used by the reward functions.

    Attributes:
        mean: EMA of returns (differential rewards).
        second: EMA of squared returns (differential Sharpe).
        downside: EMA of squared negative returns (differential downside deviation).
        value: Portfolio value relative to the episode start.
        peak: Highest value reached in the episode.
        drawdown: Current drawdown from the peak.
    """

    mean: float = 0.0
    second: float = INITIAL_SECOND_MOMENT
    downside: float = INITIAL_SECOND_MOMENT
    value: float = 1.0
    peak: float = 1.0
    drawdown: float = 0.0


def compute_reward(kind: str, net_return: float, state: RewardState) -> float:
    """Computes the reward of one step and updates the running statistics.

    Args:
        kind: ``log`` (log return), ``dsr`` (differential Sharpe ratio), ``ddr`` (differential
            downside deviation ratio, the Sortino analogue) or ``logdd`` (log return minus a
            penalty on drawdown increases).
        net_return: Portfolio return of the step, net of costs.
        state: Running statistics, updated in place.

    Returns:
        The reward.

    Raises:
        ValueError: If the reward kind is unknown.
    """
    log_return = float(np.log1p(net_return))
    prev_mean, prev_second, prev_downside = state.mean, state.second, state.downside
    prev_drawdown = state.drawdown
    state.value *= 1.0 + net_return
    state.peak = max(state.peak, state.value)
    state.drawdown = 1.0 - state.value / state.peak
    state.mean = prev_mean + DIFFERENTIAL_ETA * (net_return - prev_mean)
    state.second = prev_second + DIFFERENTIAL_ETA * (net_return**2 - prev_second)
    state.downside = prev_downside + DIFFERENTIAL_ETA * (min(net_return, 0.0) ** 2 - prev_downside)

    if kind == "log":
        return LOG_REWARD_SCALE * log_return
    if kind == "logdd":
        increase = max(0.0, state.drawdown - prev_drawdown)
        return LOG_REWARD_SCALE * (log_return - DRAWDOWN_PENALTY * increase)
    if kind == "dsr":
        variance = max(prev_second - prev_mean**2, EPSILON)
        delta_mean = net_return - prev_mean
        delta_second = net_return**2 - prev_second
        value = (prev_second * delta_mean - 0.5 * prev_mean * delta_second) / variance**1.5
        return float(np.clip(value, -REWARD_CLIP, REWARD_CLIP))
    if kind == "ddr":
        deviation = max(np.sqrt(prev_downside), EPSILON)
        if net_return > 0:
            value = (net_return - 0.5 * prev_mean) / deviation
        else:
            value = (
                prev_downside * (net_return - 0.5 * prev_mean) - 0.5 * prev_mean * net_return**2
            ) / deviation**3
        return float(np.clip(value, -REWARD_CLIP, REWARD_CLIP))
    raise ValueError(f"Unknown reward kind: {kind}")


def softmax(scores: np.ndarray) -> np.ndarray:
    """Maps scores to the probability simplex.

    Args:
        scores: Unbounded scores.

    Returns:
        Non-negative weights adding up to one.
    """
    shifted = np.exp(scores - scores.max())
    return shifted / shifted.sum()


class PortfolioEnv(gym.Env):
    """Replays the market history step by step for one portfolio.

    Args:
        observations: Normalised features, one row per decision day.
        returns: Simple asset returns (risky assets only), aligned with ``observations``;
            row ``t`` holds the return from day ``t - 1`` to day ``t``.
        indices: Decision days (row positions) the environment may use, in increasing order.
            Every index must have a following row so that its return is known.
        reward: Reward kind, see :func:`compute_reward`.
        episode_length: Steps per episode, or ``None`` to run to the last index.
        random_start: Whether episodes start at a random index (training) or at the first one.
        cost_rate: Proportional cost per unit of traded value.
        trade_rate: Fraction of the distance to the target weights traded each day (partial
            adjustment); 1.0 rebalances fully to the target.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        observations: np.ndarray,
        returns: np.ndarray,
        indices: np.ndarray,
        reward: str,
        episode_length: int | None = None,
        random_start: bool = True,
        cost_rate: float = config.COMMISSION_RATE + config.SLIPPAGE_RATE,
        trade_rate: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0.0 < trade_rate <= 1.0:
            raise ValueError("trade_rate must be in (0, 1]")
        if reward not in REWARDS:
            raise ValueError(f"Unknown reward kind: {reward}")
        if indices.max() + 1 >= len(returns):
            raise ValueError("Every decision index needs a following return row")
        self.observations = observations.astype(np.float32)
        self.returns = returns.astype(np.float64)
        self.indices = np.asarray(indices)
        self.reward_kind = reward
        self.episode_length = episode_length or len(self.indices)
        self.random_start = random_start
        self.cost_rate = cost_rate
        self.trade_rate = trade_rate
        self.n_assets = self.returns.shape[1] + 1
        obs_dim = self.observations.shape[1] + self.n_assets
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(
            -ACTION_BOUND, ACTION_BOUND, (self.n_assets,), np.float32
        )
        self._position = 0
        self._end = 0
        self.weights = self._cash_weights()
        self.state = RewardState()

    def _cash_weights(self) -> np.ndarray:
        """Returns the all-cash portfolio."""
        weights = np.zeros(self.n_assets)
        weights[-1] = 1.0
        return weights

    def _observation(self, row_index: int | None = None) -> np.ndarray:
        """Builds the observation of a decision day.

        Args:
            row_index: Row of the features to use; defaults to the current decision day.

        Returns:
            Features of the day followed by the current portfolio weights.
        """
        if row_index is None:
            row_index = self.indices[self._position]
        row = self.observations[row_index]
        return np.concatenate([row, self.weights.astype(np.float32)])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Starts a new episode from an all-cash portfolio.

        Args:
            seed: Seed of the environment's random generator.
            options: Unused.

        Returns:
            The first observation and an empty info dictionary.
        """
        super().reset(seed=seed)
        last_start = max(len(self.indices) - self.episode_length, 0)
        start = int(self.np_random.integers(0, last_start + 1)) if self.random_start else 0
        self._position = start
        self._end = min(start + self.episode_length, len(self.indices))
        self.weights = self._cash_weights()
        self.state = RewardState()
        return self._observation(), {}

    def step(self, action: np.ndarray):
        """Rebalances towards the chosen weights and advances one trading day.

        Args:
            action: One score per asset, cash last.

        Returns:
            Observation, reward, terminated flag, truncated flag and info with the net return,
            the turnover and the executed weights.
        """
        desired = softmax(np.asarray(action, dtype=np.float64))
        # A convex combination of two simplex points stays on the simplex.
        target = self.weights + self.trade_rate * (desired - self.weights)
        turnover = float(np.abs(target[:-1] - self.weights[:-1]).sum())
        cost = self.cost_rate * turnover
        day = self.indices[self._position]
        asset_returns = np.append(self.returns[day + 1], 0.0)
        gross = float(target @ asset_returns)
        net_return = (1.0 - cost) * (1.0 + gross) - 1.0
        self.weights = target * (1.0 + asset_returns) / (1.0 + gross)
        reward = compute_reward(self.reward_kind, net_return, self.state)
        info = {"net_return": net_return, "turnover": turnover, "weights": target, "day": day}
        self._position += 1
        truncated = self._position >= self._end
        # At truncation the next day's features still exist and serve for value bootstrapping.
        observation = self._observation(None if not truncated else day + 1)
        return observation, reward, False, truncated, info
