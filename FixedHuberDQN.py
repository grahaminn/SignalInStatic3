"""Fixed-rate Huber DQN, without the second replay batch."""

from torch import nn

from EpisodeHead import EpisodeHeadAgent
from HuberAdaptiveDQN import HuberAdaptiveNetwork
from ReplayBuffer import TransitionBatch


class FixedHuberNetwork(HuberAdaptiveNetwork):
    """Train on batch A only, leaving Adam's learning rate unchanged."""

    def train_step(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> None:
        self.train_batch(transitions, gamma, tdqn)


class FixedHuberAgent(EpisodeHeadAgent):
    network_type = FixedHuberNetwork

    def build_network(self) -> FixedHuberNetwork:
        return self.network_type(
            self.env, self.learning_rate, self.kernel_size, self.conv_out_channels,
            self.fc_out_features, self.seed, self.n_heads, self.device,
        )
