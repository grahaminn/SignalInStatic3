"""Huber control with the same exponential output as the Poisson agent."""

import torch

from EpisodeWeightedDQN import EpisodeWeightedAgent
from HuberAdaptiveDQN import HuberAdaptiveNetwork


class ExpHuberNetwork(HuberAdaptiveNetwork):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The inherited Huber update, target and action selection all use Q.
        return super().forward(x).exp()


class ExpHuberEpisodeWeightedAgent(EpisodeWeightedAgent):
    name = "Episode-weighted Huber with exponential output"
    network_type = ExpHuberNetwork
