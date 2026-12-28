"""Episode-weighted DQN with log-space outputs for Poisson training."""

import torch
from torch import nn

from AdaptiveDQN import AdaptiveNetwork
from EpisodeWeightedDQN import EpisodeWeightedAgent
from ReplayBuffer import TransitionBatch


class PoissonEpisodeWeightedNetwork(AdaptiveNetwork):
    loss_fn = nn.PoissonNLLLoss(log_input=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Voting, averaging, bootstrapping and the adaptive MSE check use Q.
        return super().forward(x).exp()

    def train_batch(
        self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module
    ) -> None:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        # Pass the raw log-Q directly to the loss, including for zero targets.
        log_q = super().forward(states).gather(2, indices).squeeze(2)
        with torch.no_grad():
            future = self.next_values(next_states, tdqn)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            targets = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        loss = self.loss_fn(log_q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class PoissonEpisodeWeightedAgent(EpisodeWeightedAgent):
    name = "Episode-weighted Poisson adaptive"
    network_type = PoissonEpisodeWeightedNetwork
