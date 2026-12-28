import numpy as np
import torch

from HuberAdaptiveDQN import HuberAdaptiveAgent


class EntropyWeightedAgent(HuberAdaptiveAgent):
    """Blend the episode head with the mean using each state's voting entropy."""

    name = "Entropy-weighted Huber adaptive"

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        self.network.totals = self.update_stats[episode]
        q = self.network(encoded_state[None])
        votes = self.record_votes(q, episode)
        counts = np.bincount(votes, minlength=self.n_actions)
        weight = float(self.entropy_terms[counts].sum())
        head = q[0, self.heads_by_episode[episode]]
        mixed = torch.lerp(q[0].mean(dim=0), head, weight)
        return int(mixed.argmax())
