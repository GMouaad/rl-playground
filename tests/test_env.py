"""
Tests for the Street Crossing environment.
"""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import rl_playground.envs  # Register environments
from rl_playground.envs.street_crossing import (
    StreetCrossingConfig,
    StreetCrossingEnv,
)
from rl_playground.envs.street_crossing.env import flatten_observation


class TestStreetCrossingEnv:
    """Test suite for StreetCrossingEnv."""

    def test_env_creation(self):
        """Test that the environment can be created."""
        env = StreetCrossingEnv()
        assert env is not None
        assert env.config is not None

    def test_env_creation_via_make(self):
        """Test that the environment can be created via gym.make."""
        env = gym.make("rl_playground/StreetCrossing-v0")
        assert env is not None

    def test_reset(self):
        """Test that reset returns valid observation and info."""
        env = StreetCrossingEnv()
        obs, info = env.reset(seed=42)

        assert "agent_position" in obs
        assert "car_distances" in obs
        assert "car_velocities" in obs

        assert obs["agent_position"] == 0  # Starts before road
        assert len(obs["car_distances"]) == env.config.num_lanes
        assert len(obs["car_velocities"]) == env.config.num_lanes

    def test_step_wait(self):
        """Test that wait action keeps agent in place."""
        env = StreetCrossingEnv()
        env.reset(seed=42)

        initial_pos = env.agent_position
        obs, reward, terminated, truncated, info = env.step(0)  # Wait

        assert env.agent_position == initial_pos
        assert reward == env.config.reward_step  # Time penalty

    def test_step_walk(self):
        """Test that walk action moves agent forward."""
        env = StreetCrossingEnv()
        env.reset(seed=42)

        initial_pos = env.agent_position
        obs, reward, terminated, truncated, info = env.step(1)  # Walk

        assert env.agent_position == initial_pos + 1

    def test_reach_goal(self):
        """Test that reaching the goal gives positive reward."""
        config = StreetCrossingConfig(
            num_lanes=1,
            arrival_rate=0.0,  # No traffic
        )
        env = StreetCrossingEnv(config=config)
        env.reset(seed=42)

        # Walk to goal (2 steps: pos 0 -> 1 -> 2)
        obs, reward, terminated, truncated, info = env.step(1)
        assert not terminated  # In lane 1

        obs, reward, terminated, truncated, info = env.step(1)
        assert terminated  # Reached goal
        assert reward == config.reward_goal
        assert info.get("reached_goal", False)

    def test_observation_space_valid(self):
        """Test that observations match the observation space."""
        env = StreetCrossingEnv()
        obs, _ = env.reset(seed=42)

        assert env.observation_space.contains(obs)

        for _ in range(10):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            if not (terminated or truncated):
                assert env.observation_space.contains(obs)
            else:
                break

    def test_action_space_valid(self):
        """Test that action space is correctly defined."""
        env = StreetCrossingEnv()
        assert env.action_space.n == 2  # Wait and Walk

    def test_gymnasium_check_env(self):
        """Run Gymnasium's environment checker."""
        env = StreetCrossingEnv()
        # This will raise an exception if the environment doesn't follow the API
        check_env(env, skip_render_check=True)

    def test_render_ansi(self):
        """Test ANSI rendering."""
        env = StreetCrossingEnv(render_mode="ansi")
        env.reset(seed=42)

        output = env.render()
        assert output is not None
        assert isinstance(output, str)
        assert "Street Crossing" in output

    def test_flatten_observation(self):
        """Test observation flattening utility."""
        env = StreetCrossingEnv()
        obs, _ = env.reset(seed=42)

        flat = flatten_observation(obs, env.config.num_lanes)

        expected_dim = 1 + 2 * env.config.num_lanes
        assert flat.shape == (expected_dim,)
        assert flat.dtype == np.float32

    def test_deterministic_reset(self):
        """Test that reset with same seed gives same result."""
        env = StreetCrossingEnv()

        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=42)

        assert obs1["agent_position"] == obs2["agent_position"]
        np.testing.assert_array_equal(
            obs1["car_distances"], obs2["car_distances"]
        )

    def test_custom_config(self):
        """Test environment with custom configuration."""
        config = StreetCrossingConfig(
            num_lanes=2,
            arrival_rate=1.0,
            reward_collision=-50,
            reward_goal=50,
        )
        env = StreetCrossingEnv(config=config)

        assert env.config.num_lanes == 2
        assert env.config.arrival_rate == 1.0
        assert env.config.reward_collision == -50


class TestStreetCrossingConfig:
    """Test suite for StreetCrossingConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = StreetCrossingConfig()

        assert config.num_lanes == 4
        assert config.lane_width == 3.5
        assert config.pedestrian_speed == 1.2

    def test_derived_properties(self):
        """Test derived configuration properties."""
        config = StreetCrossingConfig(num_lanes=4, lane_width=3.5)

        assert config.road_width == 14.0  # 4 * 3.5

    def test_validation_invalid_lanes(self):
        """Test that invalid configuration raises error."""
        config = StreetCrossingConfig(num_lanes=0)

        with pytest.raises(ValueError):
            config.validate()

    def test_validation_invalid_speed(self):
        """Test that invalid speed range raises error."""
        config = StreetCrossingConfig(car_speed_min=50, car_speed_max=30)

        with pytest.raises(ValueError):
            config.validate()
