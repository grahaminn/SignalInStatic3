"""Adaptive Huber DQN with Double DQN targets."""

import torch
from torch import nn

from HuberAdaptiveDQN import HuberAdaptiveAgent, HuberAdaptiveNetwork


class DoubleHuberAdaptiveNetwork(HuberAdaptiveNetwork):
    """Select with each online head and evaluate with its matching target head."""

    def next_values(self, states: torch.Tensor, tdqn: nn.Module) -> torch.Tensor:
        actions = self(states).argmax(dim=2, keepdim=True)
        return tdqn(states).gather(2, actions).squeeze(2)


class DoubleHuberAdaptiveAgent(HuberAdaptiveAgent):
    """Double DQN targets for both Huber training and the fixed MSE check."""

    network_type = DoubleHuberAdaptiveNetwork
