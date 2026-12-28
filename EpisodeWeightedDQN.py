import numpy as np
import torch

from HuberAdaptiveDQN import HuberAdaptiveAgent


class EpisodeWeightedAgent(HuberAdaptiveAgent):
    """Blend the episode head with the mean using the starting state's voting entropy."""

    name = "Episode-weighted Huber adaptive"

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        self.network.totals = self.update_stats[episode]
        q = self.network(encoded_state[None])
        votes = self.record_votes(q, episode)
        if self.move_count[episode] == 1:
            counts = np.bincount(votes, minlength=self.n_actions)
            self.episode_weight = float(self.entropy_terms[counts].sum())
        head = q[0, self.heads_by_episode[episode]]
        mixed = torch.lerp(q[0].mean(dim=0), head, self.episode_weight)
        return int(mixed.argmax())
