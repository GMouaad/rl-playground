"""
Visualization utilities for training curves and episode analysis.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curve(
    rewards: list[float],
    window_size: int = 100,
    title: str = "Training Progress",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot training rewards with a moving average.

    Args:
        rewards: List of episode rewards
        window_size: Window size for moving average
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        The matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    episodes = np.arange(1, len(rewards) + 1)

    # Raw rewards
    ax.plot(episodes, rewards, alpha=0.3, color="blue", label="Episode Reward")

    # Moving average
    if len(rewards) >= window_size:
        moving_avg = np.convolve(
            rewards, np.ones(window_size) / window_size, mode="valid"
        )
        ax.plot(
            episodes[window_size - 1 :],
            moving_avg,
            color="red",
            linewidth=2,
            label=f"Moving Average ({window_size} episodes)",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_episode_rewards(
    rewards: list[float],
    success_threshold: float = 50.0,
    title: str = "Episode Reward Distribution",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot histogram of episode rewards.

    Args:
        rewards: List of episode rewards
        success_threshold: Reward threshold for success
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        The matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Histogram
    n, bins, patches = ax.hist(rewards, bins=50, edgecolor="black", alpha=0.7)

    # Color successful episodes differently
    for patch, left_edge in zip(patches, bins[:-1]):
        if left_edge >= success_threshold:
            patch.set_facecolor("green")
        else:
            patch.set_facecolor("blue")

    ax.axvline(
        x=success_threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Success Threshold ({success_threshold})",
    )

    ax.set_xlabel("Episode Reward")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_rollout(
    positions: list[int],
    rewards: list[float],
    num_lanes: int,
    title: str = "Episode Rollout",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot a single episode rollout showing agent positions and rewards.

    Args:
        positions: List of agent positions at each step
        rewards: List of rewards at each step
        num_lanes: Number of lanes in the environment
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        The matplotlib Figure object
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    steps = np.arange(len(positions))

    # Position plot
    ax1.plot(steps, positions, marker="o", markersize=4, linewidth=2)
    ax1.axhline(y=0, color="green", linestyle="--", alpha=0.5, label="Start")
    ax1.axhline(
        y=num_lanes + 1, color="red", linestyle="--", alpha=0.5, label="Goal"
    )
    ax1.set_ylabel("Position (Lane)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yticks(range(num_lanes + 2))

    # Reward plot
    ax2.bar(steps, rewards, color=["green" if r > 0 else "red" for r in rewards])
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Reward")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
