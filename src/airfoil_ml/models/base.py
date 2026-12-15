"""Abstract base class for aerodynamic surrogate models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseSurrogate(nn.Module, ABC):
    """Base interface predicting surface Cp and integral CL, CD, CM."""

    @abstractmethod
    def forward(
        self, coords: torch.Tensor, flow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cp_pred [B, N], coeffs_pred [B, 3])."""
