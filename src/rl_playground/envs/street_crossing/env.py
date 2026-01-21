"""
Street Crossing Environment - Gymnasium compatible.

A pedestrian street crossing environment where an agent must learn
to safely cross a multi-lane road with stochastic traffic during rush hour.
"""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_playground.envs.street_crossing.config import StreetCrossingConfig
from rl_playground.envs.street_crossing.traffic import Car, TrafficGenerator


class StreetCrossingEnv(gym.Env):
    """
    Pedestrian street crossing environment.

    The agent (pedestrian) starts on one side of a multi-lane road and must
    reach the other side. Traffic flows through each lane following a
    Poisson arrival process. The agent must balance safety (avoiding collisions)
    with efficiency (not waiting forever).

    Observation Space:
        Dict containing:
        - agent_position: Discrete position (0 = start, num_lanes+1 = goal)
        - car_distances: Distance to nearest car in each lane (float array)
        - car_velocities: Velocity of nearest car in each lane (float array)

    Action Space:
        Discrete(2):
        - 0: Wait (stay in current position)
        - 1: Walk (move forward one lane)

    Rewards:
        - Collision with car: -100 (episode terminates)
        - Reach goal: +100 (episode terminates)
        - Each time step: -1 (encourages efficiency)
    """

    metadata = {
        "render_modes": ["human", "ansi"],
        "render_fps": 4,
    }

    def __init__(
        self,
        render_mode: str | None = None,
        config: StreetCrossingConfig | None = None,
    ):
        """
        Initialize the Street Crossing environment.

        Args:
            render_mode: How to render the environment ("human", "ansi", or None)
            config: Environment configuration (uses defaults if None)
        """
        super().__init__()

        self.config = config or StreetCrossingConfig()
        self.config.validate()

        self.render_mode = render_mode

        # Action space: Wait (0) or Walk (1)
        self.action_space = spaces.Discrete(2)

        # Observation space
        # Agent position: 0 = before road, 1 to num_lanes = in lanes, num_lanes+1 = goal
        num_positions = self.config.num_lanes + 2

        self.observation_space = spaces.Dict(
            {
                "agent_position": spaces.Discrete(num_positions),
                "car_distances": spaces.Box(
                    low=0.0,
                    high=self.config.road_visible_distance,
                    shape=(self.config.num_lanes,),
                    dtype=np.float32,
                ),
                "car_velocities": spaces.Box(
                    low=0.0,
                    high=self.config.car_speed_max * 1.5,  # Some buffer
                    shape=(self.config.num_lanes,),
                    dtype=np.float32,
                ),
            }
        )

        # Initialize traffic generator
        self.traffic_generator = TrafficGenerator(
            arrival_rate=self.config.arrival_rate,
            speed_min=self.config.car_speed_min,
            speed_max=self.config.car_speed_max,
            visible_distance=self.config.road_visible_distance,
        )

        # State variables (initialized in reset)
        self.agent_position: int = 0
        self.cars: list[Car] = []
        self.current_step: int = 0

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Reset the environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional options (unused currently)

        Returns:
            Tuple of (observation, info)
        """
        # Initialize the random number generator
        super().reset(seed=seed)

        # Reset agent to starting position (before the road)
        self.agent_position = 0

        # Generate initial traffic
        self.cars = self.traffic_generator.generate_initial_traffic(
            num_lanes=self.config.num_lanes,
            rng=self.np_random,
        )

        # Reset step counter
        self.current_step = 0

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return observation, info

    def step(
        self, action: int
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """
        Execute one time step in the environment.

        Args:
            action: 0 = Wait, 1 = Walk

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        self.current_step += 1

        # Store old position for reward calculation
        old_position = self.agent_position

        # Execute action
        if action == 1:  # Walk
            # Move forward if not already at goal
            if self.agent_position <= self.config.num_lanes:
                self.agent_position += 1

        # Track if we made progress (crossed into a new lane)
        made_progress = self.agent_position > old_position and old_position > 0

        # Update traffic
        self.cars = self.traffic_generator.update_traffic(
            cars=self.cars,
            num_lanes=self.config.num_lanes,
            dt=self.config.dt,
            rng=self.np_random,
        )

        # Check for collision
        collision = self._check_collision()

        # Check if reached goal
        reached_goal = self.agent_position > self.config.num_lanes

        # Calculate reward
        reward = self._calculate_reward(collision, reached_goal, made_progress)

        # Determine if episode is done
        terminated = collision or reached_goal
        truncated = False  # Truncation handled by max_episode_steps in registration

        observation = self._get_obs()
        info = self._get_info()
        info["collision"] = collision
        info["reached_goal"] = reached_goal

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def _get_obs(self) -> dict[str, Any]:
        """
        Get the current observation.

        Returns:
            Dictionary with agent_position, car_distances, and car_velocities
        """
        # Find nearest car in each lane
        car_distances = np.full(self.config.num_lanes, self.config.road_visible_distance, dtype=np.float32)
        car_velocities = np.zeros(self.config.num_lanes, dtype=np.float32)

        for car in self.cars:
            if car.position < 0:  # Car is approaching
                distance = abs(car.position)
                if distance < car_distances[car.lane]:
                    car_distances[car.lane] = distance
                    car_velocities[car.lane] = car.velocity

        return {
            "agent_position": self.agent_position,
            "car_distances": car_distances,
            "car_velocities": car_velocities,
        }

    def _get_info(self) -> dict[str, Any]:
        """
        Get auxiliary information for debugging.

        Returns:
            Dictionary with additional environment info
        """
        return {
            "step": self.current_step,
            "num_cars": len(self.cars),
            "position_fraction": self.agent_position / (self.config.num_lanes + 1),
        }

    def _check_collision(self) -> bool:
        """
        Check if the pedestrian collided with a car.

        Returns:
            True if collision occurred, False otherwise
        """
        if self.agent_position == 0 or self.agent_position > self.config.num_lanes:
            return False  # Not on the road

        for car in self.cars:
            if car.is_at_crossing(
                lane_width=self.config.lane_width,
                pedestrian_position=self.agent_position,
            ):
                return True

        return False

    def _calculate_reward(self, collision: bool, reached_goal: bool, made_progress: bool = False) -> float:
        """
        Calculate the reward for the current step.

        Args:
            collision: Whether a collision occurred
            reached_goal: Whether the agent reached the goal
            made_progress: Whether the agent successfully crossed a lane

        Returns:
            The reward value
        """
        if collision:
            return self.config.reward_collision
        if reached_goal:
            return self.config.reward_goal
        
        # Base step penalty
        reward = self.config.reward_step
        
        # Progress bonus for crossing a lane safely
        if made_progress:
            reward += self.config.reward_progress
        
        return reward

    def render(self) -> str | None:
        """
        Render the environment.

        Returns:
            ASCII string if render_mode is "ansi", None otherwise
        """
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "human":
            print(self._render_ansi())
            return None
        return None

    def _render_ansi(self) -> str:
        """
        Render the environment as ASCII art.

        Returns:
            ASCII string representation
        """
        # Build the visualization
        lines = []
        width = 60

        # Header
        lines.append("=" * width)
        lines.append(f" Street Crossing - Step {self.current_step}")
        lines.append("=" * width)

        # Goal side
        goal_marker = "🎯 GOAL" if self.agent_position > self.config.num_lanes else "   GOAL"
        lines.append(f" {goal_marker}")
        lines.append("-" * width)

        # Lanes (from top to bottom = lane num_lanes to lane 1)
        for lane in range(self.config.num_lanes, 0, -1):
            lane_idx = lane - 1  # 0-indexed

            # Build lane visualization
            lane_str = [" "] * (width - 4)

            # Add cars in this lane
            for car in self.cars:
                if car.lane == lane_idx:
                    # Map car position to string position
                    # Position ranges from -visible_distance to +visible_distance
                    normalized = (car.position + self.config.road_visible_distance) / (
                        2 * self.config.road_visible_distance
                    )
                    str_pos = int(normalized * (len(lane_str) - 1))
                    if 0 <= str_pos < len(lane_str):
                        lane_str[str_pos] = "🚗"

            # Add pedestrian marker on the side
            if self.agent_position == lane:
                ped_marker = "🚶"
            else:
                ped_marker = "  "

            lane_display = "".join(lane_str)
            lines.append(f"{ped_marker}|{lane_display}|")

        # Starting side
        lines.append("-" * width)
        start_marker = "🚶 START" if self.agent_position == 0 else "   START"
        lines.append(f" {start_marker}")

        # Status
        lines.append("-" * width)
        obs = self._get_obs()
        lines.append(f" Cars visible: {len(self.cars)}")
        lines.append(f" Nearest car distances: {obs['car_distances']}")
        lines.append("=" * width)

        return "\n".join(lines)

    def close(self) -> None:
        """Clean up resources."""
        pass


def flatten_observation(obs: dict[str, Any], num_lanes: int) -> np.ndarray:
    """
    Flatten a Dict observation to a 1D numpy array for neural network input.

    Args:
        obs: Dictionary observation from the environment
        num_lanes: Number of lanes in the environment

    Returns:
        Flattened numpy array of shape (1 + 2 * num_lanes,)
    """
    # Normalize agent position to [0, 1]
    normalized_position = obs["agent_position"] / (num_lanes + 1)

    # Concatenate all features
    return np.concatenate(
        [
            [normalized_position],
            obs["car_distances"],
            obs["car_velocities"],
        ]
    ).astype(np.float32)
