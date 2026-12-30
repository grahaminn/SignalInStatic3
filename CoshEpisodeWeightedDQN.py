"""Episode-weighted adaptive DQN with signed machine-epsilon cosh predictions."""

import torch
from torch import nn

from ScaledCoshLoss import ScaledCoshLoss
from AdaptiveDQN import AdaptiveNetwork
from EpisodeWeightedDQN import EpisodeWeightedAgent
from ReplayBuffer import TransitionBatch


class CoshEpisodeWeightedNetwork(AdaptiveNetwork):
    loss_fn = ScaledCoshLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Voting, averaging, bootstrapping and the adaptive MSE check use Q.
        return self.loss_fn.decode(super().forward(x))

    def train_batch(
        self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module
    ) -> None:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        # Fit raw outputs to signed Bellman targets without any offset.
        raw = super().forward(states).gather(2, indices).squeeze(2)
        with torch.no_grad():
            future = self.next_values(next_states, tdqn)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            targets = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        loss = self.loss_fn(raw, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class CoshEpisodeWeightedAgent(EpisodeWeightedAgent):
    name = "Episode-weighted scaled cosh adaptive"
    network_type = CoshEpisodeWeightedNetwork
