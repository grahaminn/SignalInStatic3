"""Poisson regression for FrozenLake returns bounded below by -1."""

from math import log
import torch
from torch import nn

from AdaptiveDQN import AdaptiveNetwork
from EpisodeWeightedDQN import EpisodeWeightedAgent
from ReplayBuffer import TransitionBatch


class ShiftedPoissonNetwork(AdaptiveNetwork):
    loss_fn = nn.PoissonNLLLoss(log_input=True)

    def log_shifted(self, x: torch.Tensor) -> torch.Tensor:
        # Keep Q = 1 at raw output zero, as in the original Poisson model.
        return super().forward(x) + log(2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Policy, bootstrapping and the adaptive MSE check all see signed Q.
        return self.log_shifted(x).exp() - 1.0

    def train_batch(
        self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module
    ) -> None:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        log_shifted = self.log_shifted(states).gather(2, indices).squeeze(2)
        with torch.no_grad():
            future = self.next_values(next_states, tdqn)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            target = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        # Shift the complete Bellman target once. Holes, timeouts and goals
        # then have targets 0, 1 and 2 respectively when holes cost one.
        loss = self.loss_fn(log_shifted, target + 1.0)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class ShiftedPoissonAgent(EpisodeWeightedAgent):
    name = "Episode-weighted adaptive Poisson with shifted targets"
    network_type = ShiftedPoissonNetwork
