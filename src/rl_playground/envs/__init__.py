"""
Gymnasium-compatible environments for the RL Playground.

Import this module to register all environments with Gymnasium:

    import rl_playground.envs
    import gymnasium as gym
    
    env = gym.make("rl_playground/StreetCrossing-v0")
"""

from gymnasium.envs.registration import register

# Register the Street Crossing environment
register(
    id="rl_playground/StreetCrossing-v0",
    entry_point="rl_playground.envs.street_crossing:StreetCrossingEnv",
    max_episode_steps=200,
)

__all__ = ["street_crossing"]
