"""Adjust Adam's rate from the effect of each update on a second replay batch."""

from math import exp, isfinite
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from EnsembleDQN import MSEEnsembleNetwork
from EpisodeHead import EpisodeHeadAgent
from ReplayBuffer import ReplayBuffer, ReplayBatch, TransitionBatch


def next_rate(rate: float, ceiling: float, before: float, after: float) -> float:
    """Apply a bounded change to log(rate), with no change for equal losses."""
    if not isfinite(before + after):
        raise FloatingPointError("Non-finite replay loss")
    if before == after:
        return rate
    return min(ceiling, rate * exp((before - after) / (before + after)))


class PairedReplay(ReplayBuffer):
    """Keep the original sampling stream for A. Exclude its slots when drawing B."""

    def __init__(self, capacity: int, seed: int) -> None:
        super().__init__(capacity, seed)
        self.check_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        self.check_slots = np.empty(0, dtype=np.int64)

    def draw(self, batch_size: int) -> ReplayBatch:
        if not self.size:
            raise ValueError("Cannot sample an empty buffer")
        n = min(batch_size, self.size)
        slots = self.rng.integers(self.size, size=n)
        if self.size == self.buffer_size:
            slots = (slots + self.pos) % self.buffer_size
        excluded = np.unique(slots)
        available = self.size - len(excluded)
        # Sample ranks in the complement without scanning the whole buffer.
        ranks = self.check_rng.integers(available, size=n) if available else np.empty(0, dtype=np.int64)
        self.check_slots = ranks + np.searchsorted(excluded - np.arange(len(excluded)), ranks, side="right")
        return (self.states[slots], self.actions[slots], self.rewards[slots],
                self.next_states[slots], self.terminateds[slots], self.truncateds[slots])


class AdaptiveNetwork(MSEEnsembleNetwork):
    replay: PairedReplay
    images: torch.Tensor
    ceiling: float
    totals: np.ndarray

    def train_batch(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> None:
        super().train_step(transitions, gamma, tdqn)

    def next_values(self, states: torch.Tensor, tdqn: nn.Module) -> torch.Tensor:
        return tdqn(states).amax(dim=2)

    def train_step(self, transitions: TransitionBatch, gamma: float, tdqn: nn.Module) -> None:
        replay = self.replay
        slots = replay.check_slots
        if not len(slots):
            self.train_batch(transitions, gamma, tdqn)
            return
        with torch.no_grad():
            device = self.images.device
            states = self.images.index_select(0, torch.as_tensor(replay.states[slots], device=device))
            following = self.images.index_select(0, torch.as_tensor(replay.next_states[slots], device=device))
            actions = torch.as_tensor(replay.actions[slots], device=device)[:, None, None]
            actions = actions.expand(-1, self.n_heads, 1)
            live = (1 - replay.terminateds[slots]) * (1 - replay.truncateds[slots])
            future = self.next_values(following, tdqn)
            targets = (torch.as_tensor(replay.rewards[slots], device=device)[:, None]
                       + gamma * torch.as_tensor(live, device=device)[:, None] * future)

            def error() -> float:
                predicted = self(states).gather(2, actions).squeeze(2)
                return F.mse_loss(predicted, targets).item()

            before = error()
        self.train_batch(transitions, gamma, tdqn)
        with torch.no_grad():
            after = error()
        rate = self.optimizer.param_groups[0]["lr"]
        updated = next_rate(rate, self.ceiling, before, after)
        for group in self.optimizer.param_groups:
            group["lr"] = updated
        self.totals += (1, rate, after > before, after < before, before, after)


class AdaptiveAgent(EpisodeHeadAgent):
    """Preserve one head per episode and the ordinary MSE training update."""

    network_type = AdaptiveNetwork

    def build_network(self) -> AdaptiveNetwork:
        return self.network_type(
            self.env, self.learning_rate, self.kernel_size, self.conv_out_channels,
            self.fc_out_features, self.seed, self.n_heads, self.device,
        )

    def begin_training(self, max_episodes: int) -> None:
        super().begin_training(max_episodes)
        if not isinstance(self.replay_buffer, PairedReplay):
            self.replay_buffer = PairedReplay(self.replay_buffer.buffer_size, self.seed)
        self.network.replay = self.replay_buffer
        self.network.images = self.state_images
        self.network.ceiling = self.learning_rate
        self.network.totals = np.zeros(6)
        self.update_stats = np.zeros((max_episodes, 6))

    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        self.network.totals = self.update_stats[episode]
        return super().select_action(encoded_state, episode)
