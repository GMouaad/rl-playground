"""
Metrics and statistics utilities for training analysis.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrainingStats:
    """Statistics collected during training."""

    episode_rewards: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    success_count: int = 0
    collision_count: int = 0
    total_episodes: int = 0

    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        if self.total_episodes == 0:
            return 0.0
        return self.success_count / self.total_episodes

    @property
    def collision_rate(self) -> float:
        """Calculate collision rate."""
        if self.total_episodes == 0:
            return 0.0
        return self.collision_count / self.total_episodes

    @property
    def mean_reward(self) -> float:
        """Calculate mean episode reward."""
        if not self.episode_rewards:
            return 0.0
        return float(np.mean(self.episode_rewards))

    @property
    def std_reward(self) -> float:
        """Calculate standard deviation of episode rewards."""
        if len(self.episode_rewards) < 2:
            return 0.0
        return float(np.std(self.episode_rewards))


class RunningMean:
    """
    Compute running mean with exponential moving average.

    Useful for tracking training progress without storing all values.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize running mean tracker.

        Args:
            alpha: Smoothing factor (0 < alpha < 1)
                   Higher values give more weight to recent observations
        """
        self.alpha = alpha
        self.mean: float | None = None
        self.count: int = 0

    def update(self, value: float) -> float:
        """
        Update the running mean with a new value.

        Args:
            value: New observation

        Returns:
            Updated running mean
        """
        self.count += 1
        if self.mean is None:
            self.mean = value
        else:
            self.mean = self.alpha * value + (1 - self.alpha) * self.mean
        return self.mean

    def reset(self) -> None:
        """Reset the running mean."""
        self.mean = None
        self.count = 0


def compute_statistics(rewards: list[float]) -> dict[str, float]:
    """
    Compute comprehensive statistics from episode rewards.

    Args:
        rewards: List of episode rewards

    Returns:
        Dictionary with various statistics
    """
    if not rewards:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
        }

    arr = np.array(rewards)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def compute_windowed_statistics(
    rewards: list[float], window_size: int = 100
) -> list[dict[str, float]]:
    """
    Compute statistics over sliding windows.

    Args:
        rewards: List of episode rewards
        window_size: Size of the sliding window

    Returns:
        List of statistics dictionaries for each window
    """
    if len(rewards) < window_size:
        return [compute_statistics(rewards)]

    results = []
    for i in range(len(rewards) - window_size + 1):
        window = rewards[i : i + window_size]
        results.append(compute_statistics(window))

    return results
