#!/usr/bin/env python3
"""
Evaluate a trained policy on the Street Crossing environment.

Runs multiple episodes and reports statistics.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import rl_playground.envs
from rl_playground.algorithms import REINFORCE, PolicyNetwork
from rl_playground.envs.street_crossing import StreetCrossingConfig, flatten_observation
from rl_playground.utils.metrics import compute_statistics


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained policy")

    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to saved policy weights",
    )
    parser.add_argument(
        "--episodes", type=int, default=100, help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--num-lanes", type=int, default=4, help="Number of lanes to cross"
    )
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=0.5,
        help="Traffic arrival rate",
    )
    parser.add_argument(
        "--render", action="store_true", help="Render episodes to console"
    )
    parser.add_argument("--seed", type=int, default=123, help="Random seed")

    return parser.parse_args()


def evaluate(args: argparse.Namespace) -> dict:
    """
    Evaluate the trained policy.

    Args:
        args: Command line arguments

    Returns:
        Dictionary with evaluation results
    """
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create environment
    config = StreetCrossingConfig(
        num_lanes=args.num_lanes,
        arrival_rate=args.arrival_rate,
    )

    render_mode = "human" if args.render else None
    env = gym.make(
        "rl_playground/StreetCrossing-v0",
        config=config,
        render_mode=render_mode,
    )

    # Load policy
    obs_dim = 1 + 2 * args.num_lanes
    action_dim = env.action_space.n

    policy = PolicyNetwork(obs_dim=obs_dim, action_dim=action_dim)
    agent = REINFORCE(policy=policy)
    agent.load(args.model_path)

    # Evaluation loop
    rewards = []
    lengths = []
    successes = 0
    collisions = 0

    print(f"Evaluating policy from {args.model_path}")
    print(f"Running {args.episodes} episodes...")
    print("-" * 40)

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            flat_obs = flatten_observation(obs, args.num_lanes)

            # Greedy action (no exploration during evaluation)
            with torch.no_grad():
                probs = agent.get_action_probs(flat_obs)
                action = int(np.argmax(probs))

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1

        rewards.append(episode_reward)
        lengths.append(episode_length)

        if info.get("reached_goal", False):
            successes += 1
        if info.get("collision", False):
            collisions += 1

    env.close()

    # Compute statistics
    stats = compute_statistics(rewards)
    length_stats = compute_statistics(lengths)

    results = {
        "reward_stats": stats,
        "length_stats": length_stats,
        "success_rate": successes / args.episodes,
        "collision_rate": collisions / args.episodes,
        "num_episodes": args.episodes,
    }

    # Print results
    print("-" * 40)
    print("Evaluation Results:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Success Rate: {results['success_rate']:.2%}")
    print(f"  Collision Rate: {results['collision_rate']:.2%}")
    print(f"  Mean Reward: {stats['mean']:.2f} ± {stats['std']:.2f}")
    print(f"  Mean Length: {length_stats['mean']:.1f}")
    print(f"  Min/Max Reward: {stats['min']:.2f} / {stats['max']:.2f}")

    return results


def main():
    """Main entry point."""
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
