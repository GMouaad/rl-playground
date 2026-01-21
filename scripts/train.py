#!/usr/bin/env python3
"""
Training script for the Street Crossing environment.

This script trains a REINFORCE agent on the StreetCrossing-v0 environment.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

# Import to register environments
import rl_playground.envs
from rl_playground.algorithms import REINFORCE, PolicyNetwork
from rl_playground.envs.street_crossing import StreetCrossingConfig, flatten_observation
from rl_playground.utils import plot_training_curve
from rl_playground.utils.metrics import TrainingStats


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train REINFORCE on Street Crossing")

    # Training parameters
    parser.add_argument(
        "--episodes", type=int, default=1000, help="Number of training episodes"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--hidden-dim", type=int, default=64, help="Hidden layer dimension"
    )

    # Environment parameters
    parser.add_argument(
        "--num-lanes", type=int, default=4, help="Number of lanes to cross"
    )
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=0.5,
        help="Traffic arrival rate (cars/sec)",
    )

    # Output
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./outputs",
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--log-interval", type=int, default=50, help="Episodes between log outputs"
    )

    return parser.parse_args()


def train(args: argparse.Namespace) -> TrainingStats:
    """
    Train the REINFORCE agent.

    Args:
        args: Command line arguments

    Returns:
        Training statistics
    """
    # Set seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create output directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Create environment with custom config
    config = StreetCrossingConfig(
        num_lanes=args.num_lanes,
        arrival_rate=args.arrival_rate,
    )

    env = gym.make(
        "rl_playground/StreetCrossing-v0",
        config=config,
    )

    # Calculate observation dimension (flattened)
    # 1 (position) + num_lanes (distances) + num_lanes (velocities)
    obs_dim = 1 + 2 * args.num_lanes
    action_dim = env.action_space.n

    # Create policy and algorithm
    policy = PolicyNetwork(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
    )

    agent = REINFORCE(
        policy=policy,
        lr=args.lr,
        gamma=args.gamma,
        use_baseline=True,
    )

    # Training statistics
    stats = TrainingStats()

    print(f"Starting training for {args.episodes} episodes...")
    print(f"Environment: {args.num_lanes} lanes, arrival rate: {args.arrival_rate}")
    print("-" * 60)

    for episode in range(1, args.episodes + 1):
        obs, info = env.reset(seed=args.seed + episode)
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            # Flatten observation for neural network
            flat_obs = flatten_observation(obs, args.num_lanes)

            # Select action
            action, log_prob = agent.select_action(flat_obs)

            # Take step
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(log_prob, reward)

            episode_reward += reward
            episode_length += 1
            obs = next_obs

        # Update policy at end of episode
        loss = agent.update()

        # Record statistics
        stats.episode_rewards.append(episode_reward)
        stats.episode_lengths.append(episode_length)
        stats.total_episodes += 1

        if info.get("reached_goal", False):
            stats.success_count += 1
        if info.get("collision", False):
            stats.collision_count += 1

        # Logging
        if episode % args.log_interval == 0:
            recent_rewards = stats.episode_rewards[-args.log_interval :]
            avg_reward = np.mean(recent_rewards)
            recent_lengths = stats.episode_lengths[-args.log_interval :]
            avg_length = np.mean(recent_lengths)

            print(
                f"Episode {episode:5d} | "
                f"Avg Reward: {avg_reward:7.2f} | "
                f"Avg Length: {avg_length:5.1f} | "
                f"Success Rate: {stats.success_rate:.2%} | "
                f"Loss: {loss:.4f}"
            )

    print("-" * 60)
    print("Training completed!")
    print(f"Final Success Rate: {stats.success_rate:.2%}")
    print(f"Final Collision Rate: {stats.collision_rate:.2%}")
    print(f"Mean Reward: {stats.mean_reward:.2f} ± {stats.std_reward:.2f}")

    # Save model
    model_path = save_dir / "policy.pt"
    agent.save(str(model_path))
    print(f"Model saved to {model_path}")

    # Save training curve
    fig = plot_training_curve(
        stats.episode_rewards,
        window_size=50,
        title="REINFORCE Training on Street Crossing",
        save_path=save_dir / "training_curve.png",
    )
    print(f"Training curve saved to {save_dir / 'training_curve.png'}")

    env.close()
    return stats


def main():
    """Main entry point."""
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
