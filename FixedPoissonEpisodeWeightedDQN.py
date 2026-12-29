"""Fixed-rate Poisson control with identical replay and validation diagnostics."""

from torch import nn

from PoissonEpisodeWeightedDQN import PoissonEpisodeWeightedAgent, PoissonEpisodeWeightedNetwork
from ReplayBuffer import TransitionBatch


class FixedPoissonNetwork(PoissonEpisodeWeightedNetwork):
    def train_step(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> None:
        # Keep the second-batch measurements, but discard the proposed rate
        # before it can affect the next optimiser step.
        super().train_step(transitions, gamma, tdqn)
        for group in self.optimizer.param_groups:
            group["lr"] = self.ceiling


class FixedPoissonEpisodeWeightedAgent(PoissonEpisodeWeightedAgent):
    name = "Episode-weighted Poisson with fixed learning rate"
    network_type = FixedPoissonNetwork
