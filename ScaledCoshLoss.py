"""Scaled cosh loss for signed Q-values."""

import torch
from torch import nn


class ScaledCoshLoss(nn.Module):
    """Fit signed targets using the machine epsilon of the raw output dtype.

    Pass raw network outputs to the loss. Use decode() for action selection,
    target values and any prediction errors measured in Q-value units.
    The elementwise gradient is decode(z) - target before mean reduction.
    Changing the output dtype changes the scale of the model.
    """

    @staticmethod
    def decode(z: torch.Tensor) -> torch.Tensor:
        """Convert raw network outputs to signed Q-values."""
        return torch.finfo(z.dtype).eps * torch.sinh(z)

    def forward(self, z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Average the loss over the batch and ensemble heads."""
        if z.shape != target.shape:
            raise ValueError("Raw outputs and Q-value targets must have the same shape")
        eps = torch.finfo(z.dtype).eps
        return (eps * torch.cosh(z) - target * z).mean()
