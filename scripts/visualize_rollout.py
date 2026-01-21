#!/usr/bin/env python3
"""
Visualize rollouts from the Street Crossing environment.

This script runs episodes and displays the environment state step by step.
Useful for debugging and demonstrating the environment behavior.
"""

import argparse
import time

import gymnasium as gym
import numpy as np

import rl_playground.envs
from rl_playground.envs.street_crossing import StreetCrossingConfig


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Visualize environment rollouts")

    parser.add_argument(
        "--episodes", type=int, default=3, help="Number of episodes to show"
    )
    parser.add_argument(
        "--num-lanes", type=int, default=4, help="Number of lanes"
    )
    parser.add_argument(
        "--arrival-rate", type=float, default=0.5, help="Traffic arrival rate"
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["random", "always_wait", "always_walk", "simple"],
        default="random",
        help="Policy to use for demonstration",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5, help="Delay between steps (seconds)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser.parse_args()


def simple_policy(obs: dict) -> int:
    """
    A simple heuristic policy for demonstration.

    Walks if the nearest car in the next lane is far enough away.

    Args:
        obs: Observation dictionary

    Returns:
        Action (0=wait, 1=walk)
    """
    agent_pos = obs["agent_position"]
    car_distances = obs["car_distances"]
    car_velocities = obs["car_velocities"]

    # If already at or past all lanes, just walk
    if agent_pos >= len(car_distances):
        return 1

    # Get distance and velocity of nearest car in current lane to cross
    lane_to_cross = agent_pos  # 0-indexed lane we're about to enter
    if lane_to_cross >= len(car_distances):
        return 1  # Go to goal

    distance = car_distances[lane_to_cross]
    velocity = car_velocities[lane_to_cross]

    # Calculate time to collision if we start walking
    # Assume it takes ~3 seconds to cross a lane
    crossing_time = 3.0

    if velocity > 0:
        time_to_arrival = distance / velocity
    else:
        time_to_arrival = float("inf")

    # Add safety margin
    safety_margin = 2.0

    if time_to_arrival > crossing_time + safety_margin:
        return 1  # Walk
    else:
        return 0  # Wait


def run_visualization(args: argparse.Namespace) -> None:
    """
    Run the visualization.

    Args:
        args: Command line arguments
    """
    np.random.seed(args.seed)

    # Create environment
    config = StreetCrossingConfig(
        num_lanes=args.num_lanes,
        arrival_rate=args.arrival_rate,
    )

    env = gym.make(
        "rl_playground/StreetCrossing-v0",
        config=config,
        render_mode="human",
    )

    print("=" * 60)
    print(f"Street Crossing Visualization")
    print(f"Policy: {args.policy}")
    print(f"Lanes: {args.num_lanes}, Arrival Rate: {args.arrival_rate}")
    print("=" * 60)
    print()

    for episode in range(1, args.episodes + 1):
        print(f"\n{'='*60}")
        print(f"EPISODE {episode}")
        print(f"{'='*60}")

        obs, info = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        step = 0
        done = False

        while not done:
            # Select action based on policy
            if args.policy == "random":
                action = env.action_space.sample()
            elif args.policy == "always_wait":
                action = 0
            elif args.policy == "always_walk":
                action = 1
            elif args.policy == "simple":
                action = simple_policy(obs)
            else:
                action = 0

            action_name = "WAIT" if action == 0 else "WALK"
            print(f"\nStep {step + 1}: Action = {action_name}")

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            step += 1

            print(f"Reward: {reward:+.1f}, Total: {total_reward:+.1f}")

            if args.delay > 0:
                time.sleep(args.delay)

        # Episode end
        print(f"\n--- Episode {episode} Summary ---")
        print(f"Total Steps: {step}")
        print(f"Total Reward: {total_reward:+.1f}")

        if info.get("reached_goal"):
            print("Result: SUCCESS! 🎉")
        elif info.get("collision"):
            print("Result: COLLISION! 💥")
        else:
            print("Result: Truncated (time limit)")

    env.close()
    print("\nVisualization complete!")


def main():
    """Main entry point."""
    args = parse_args()
    run_visualization(args)


if __name__ == "__main__":
    main()
