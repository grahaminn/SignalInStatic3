"""One head per episode with Gaussian likelihood for one-step TD targets."""

import torch
from torch import nn
from torch.nn import functional as F

from AbstractAgent import ImageEnvironment
from EnsembleDQN import MSEEnsembleNetwork
from EpisodeHead import EpisodeHeadAgent
from ReplayBuffer import TransitionBatch


class GaussianQNetwork(MSEEnsembleNetwork):
    """Each head predicts one mean and one positive variance per action."""

    def __init__(
        self, env: ImageEnvironment, learning_rate: float, kernel_size: int,
        conv_out_channels: int, fc_out_features: int, seed: int, n_heads: int,
        device: torch.device,
    ) -> None:
        # Initialise the Q branch exactly as in the MSE comparison.
        super().__init__(env, learning_rate, kernel_size, conv_out_channels,
                         fc_out_features, seed, n_heads, device)
        self.var_weight = nn.Parameter(torch.zeros_like(self.head_w2))
        self.var_bias = nn.Parameter(torch.zeros_like(self.head_b2))
        self.optimizer.add_param_group({"params": [self.var_weight, self.var_bias]})

    def predict(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return means and variances shaped (batch, heads, actions)."""
        features = torch.relu(self.conv_layer(states)).flatten(1)
        inputs = features.unsqueeze(0).expand(self.n_heads, -1, -1)
        hidden = torch.relu(torch.baddbmm(self.head_b1, inputs, self.head_w1))
        means = torch.baddbmm(self.head_b2, hidden, self.head_w2)
        raw = torch.baddbmm(self.var_bias, hidden, self.var_weight)
        # A numerical floor keeps the log and inverse variance finite at zero.
        variance = F.softplus(raw) + 1e-6
        return means.transpose(0, 1), variance.transpose(0, 1)

    def loss(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> torch.Tensor:
        states, actions, rewards, next_states, terminated, truncated = transitions
        indices = torch.from_numpy(actions).to(states.device)[:, None, None]
        indices = indices.expand(-1, self.n_heads, 1)
        means, variances = self.predict(states)
        chosen = means.gather(2, indices).squeeze(2)
        variance = variances.gather(2, indices).squeeze(2)
        with torch.no_grad():
            # Inherited forward returns Q-values only, also used for action selection.
            future = tdqn(next_states).amax(dim=2)
            mask = torch.from_numpy((1 - terminated) * (1 - truncated)).to(states.device)
            targets = torch.from_numpy(rewards).to(states.device)[:, None] + gamma * mask[:, None] * future
        return 0.5 * (variance.log() + (targets - chosen).square() / variance).mean()

    def train_step(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> None:
        loss = self.loss(transitions, gamma, tdqn)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class GaussianDQNAgent(EpisodeHeadAgent):
    """Choose actions using the mean Q-values of one head for the whole episode."""

    name = "Gaussian DQN"

    def build_network(self) -> GaussianQNetwork:
        return GaussianQNetwork(
            self.env, self.learning_rate, self.kernel_size, self.conv_out_channels,
            self.fc_out_features, self.seed, self.n_heads, self.device,
        )
