"""
REINFORCE Algorithm (Monte Carlo Policy Gradient).

A simple policy gradient method that learns directly from episode returns.
This is the algorithm specified in the assignment.
"""

from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """
    Simple MLP policy network for discrete actions.

    Takes state as input and outputs action probabilities.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
    ):
        """
        Initialize the policy network.

        Args:
            obs_dim: Dimension of the observation space
            action_dim: Number of discrete actions
            hidden_dim: Size of hidden layers
        """
        super().__init__()

        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input state tensor of shape (batch_size, obs_dim)

        Returns:
            Action probabilities of shape (batch_size, action_dim)
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.softmax(x, dim=-1)


class Transition(NamedTuple):
    """A single transition from the environment."""

    log_prob: torch.Tensor
    reward: float


class REINFORCE:
    """
    REINFORCE algorithm (Monte Carlo Policy Gradient).

    Updates policy using the gradient:
        ∇J(θ) ≈ Σ_t ∇log π_θ(a_t | s_t) * G_t

    where G_t is the return from timestep t.

    Attributes:
        policy: The policy network
        optimizer: The optimizer for the policy
        gamma: Discount factor
        use_baseline: Whether to subtract a baseline from returns
    """

    def __init__(
        self,
        policy: PolicyNetwork,
        lr: float = 1e-3,
        gamma: float = 0.99,
        use_baseline: bool = True,
    ):
        """
        Initialize the REINFORCE algorithm.

        Args:
            policy: The policy network to train
            lr: Learning rate
            gamma: Discount factor for future rewards
            use_baseline: If True, subtract mean return to reduce variance
        """
        self.policy = policy
        self.optimizer = optim.Adam(policy.parameters(), lr=lr)
        self.gamma = gamma
        self.use_baseline = use_baseline

        # Episode memory
        self.transitions: list[Transition] = []

        # Training statistics
        self.episode_returns: list[float] = []

    def select_action(self, state: np.ndarray) -> tuple[int, torch.Tensor]:
        """
        Select an action using the current policy.

        Args:
            state: The current state (flattened observation)

        Returns:
            Tuple of (action, log_probability of action)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        probs = self.policy(state_tensor)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob

    def store_transition(self, log_prob: torch.Tensor, reward: float) -> None:
        """
        Store a transition for later update.

        Args:
            log_prob: Log probability of the action taken
            reward: Reward received
        """
        self.transitions.append(Transition(log_prob=log_prob, reward=reward))

    def compute_returns(self) -> list[float]:
        """
        Compute discounted returns G_t for each timestep.

        Returns:
            List of returns for each timestep
        """
        returns = []
        g = 0.0

        # Compute returns backwards
        for transition in reversed(self.transitions):
            g = transition.reward + self.gamma * g
            returns.insert(0, g)

        return returns

    def update(self) -> float:
        """
        Update the policy using collected transitions.

        Should be called at the end of each episode.

        Returns:
            The policy loss value
        """
        if not self.transitions:
            return 0.0

        # Compute returns
        returns = self.compute_returns()
        returns_tensor = torch.FloatTensor(returns)

        # Optionally subtract baseline (mean return)
        if self.use_baseline and len(returns) > 1:
            returns_tensor = returns_tensor - returns_tensor.mean()
            # Normalize for stability (optional)
            if returns_tensor.std() > 0:
                returns_tensor = returns_tensor / (returns_tensor.std() + 1e-8)

        # Compute policy loss
        policy_loss = []
        for transition, g in zip(self.transitions, returns_tensor):
            # REINFORCE gradient: -log π(a|s) * G (negative for gradient ascent)
            policy_loss.append(-transition.log_prob * g)

        # Sum up the losses
        loss = torch.stack(policy_loss).sum()

        # Update policy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Store episode return
        episode_return = sum(t.reward for t in self.transitions)
        self.episode_returns.append(episode_return)

        # Clear episode memory
        self.transitions = []

        return loss.item()

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        """
        Get action probabilities for a state (for visualization/debugging).

        Args:
            state: The current state

        Returns:
            Array of action probabilities
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            probs = self.policy(state_tensor)
            return probs.numpy()[0]

    def save(self, path: str) -> None:
        """
        Save the policy network weights.

        Args:
            path: Path to save the weights
        """
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "episode_returns": self.episode_returns,
            },
            path,
        )

    def load(self, path: str) -> None:
        """
        Load policy network weights.

        Args:
            path: Path to load the weights from
        """
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.episode_returns = checkpoint.get("episode_returns", [])
