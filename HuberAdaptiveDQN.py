"""Adaptive DQN with Huber training and a separate MSE check."""

import torch
from torch import nn
from torch.nn import functional as F

from ReplayBuffer import TransitionBatch
from AdaptiveDQN import AdaptiveAgent, AdaptiveNetwork


class HuberAdaptiveNetwork(AdaptiveNetwork):
    """Use Huber loss on batch A and retain the MSE check on batch B."""

    def train_batch(
        self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module
    ) -> None:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        predictions = self(states).gather(2, indices).squeeze(2)
        with torch.no_grad():
            # Each head learns from its own matching target head, using the chosen target rule.
            future = self.next_values(next_states, tdqn)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            targets = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        loss = F.huber_loss(predictions, targets, delta=1.0)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class HuberAdaptiveAgent(AdaptiveAgent):
    """One head per episode with Huber training and an adaptive learning rate."""

    network_type = HuberAdaptiveNetwork
