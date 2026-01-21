# RL Playground

A modular reinforcement learning playground for learning, testing algorithms, and simulating scenarios. Built with [Gymnasium](https://gymnasium.farama.org/) for environment standardization.

## Features

- **Custom Gymnasium Environments**: Fully compatible with the Gymnasium API
- **REINFORCE Algorithm**: Implementation of the Monte Carlo Policy Gradient method
- **Modular Design**: Easy to add new environments and algorithms
- **Comprehensive Testing**: Unit tests with pytest

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install dependencies
uv sync

# Install with dev dependencies
uv sync --all-extras
```

## Environments

### Street Crossing (`rl_playground/StreetCrossing-v0`)

A pedestrian street crossing simulation during rush hour. The agent must learn to safely cross a multi-lane road with stochastic traffic.

**Observation Space:**
- `agent_position`: Current position (0=before road, 1-n=in lanes, n+1=goal)
- `car_distances`: Distance to nearest car in each lane
- `car_velocities`: Velocity of nearest car in each lane

**Action Space:**
- `0`: Wait (stay in current position)
- `1`: Walk (move forward one lane)

**Rewards:**
- Collision: -100 (episode terminates)
- Reach goal: +100 (episode terminates)
- Each time step: -1 (encourages efficiency)

## Quick Start

### Create an Environment

```python
import gymnasium as gym
import rl_playground.envs  # Register environments

# Create the environment
env = gym.make("rl_playground/StreetCrossing-v0")

# Reset and run
obs, info = env.reset(seed=42)
for _ in range(100):
    action = env.action_space.sample()  # Random action
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

### Train with REINFORCE

```bash
# Train the agent
uv run python scripts/train.py --episodes 1000 --lr 0.001

# Evaluate a trained policy
uv run python scripts/evaluate.py --model-path outputs/policy.pt

# Visualize rollouts
uv run python scripts/visualize_rollout.py --policy simple
```

### Custom Configuration

```python
from rl_playground.envs.street_crossing import StreetCrossingConfig

config = StreetCrossingConfig(
    num_lanes=2,           # Fewer lanes for easier learning
    arrival_rate=0.3,      # Lower traffic density
    reward_collision=-50,  # Custom reward values
)

env = gym.make("rl_playground/StreetCrossing-v0", config=config)
```

## Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ -v --cov=rl_playground
```

## Project Structure

```
rl-playground/
├── src/rl_playground/
│   ├── envs/                    # Gymnasium environments
│   │   └── street_crossing/     # Street crossing environment
│   ├── algorithms/              # RL algorithms (REINFORCE)
│   └── utils/                   # Utilities (visualization, metrics)
├── scripts/                     # Training and evaluation scripts
├── tests/                       # Unit tests
└── pyproject.toml              # Project configuration
```

## License

MIT License