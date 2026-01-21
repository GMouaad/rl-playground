"""
Street Crossing Environment.

A pedestrian must cross a multi-lane road with stochastic traffic,
balancing safety (avoiding collisions) with efficiency (not waiting forever).
"""

from rl_playground.envs.street_crossing.config import StreetCrossingConfig
from rl_playground.envs.street_crossing.env import StreetCrossingEnv, flatten_observation
from rl_playground.envs.street_crossing.traffic import Car, TrafficGenerator

__all__ = ["StreetCrossingEnv", "StreetCrossingConfig", "TrafficGenerator", "Car", "flatten_observation"]
