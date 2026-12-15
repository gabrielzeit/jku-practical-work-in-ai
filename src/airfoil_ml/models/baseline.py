"""1D-CNN baseline surrogate for surface Cp and integral force coefficients."""

from __future__ import annotations

import torch
import torch.nn as nn

from airfoil_ml.models.base import BaseSurrogate


class CNN1DSurrogate(BaseSurrogate):
    """Lightweight 1D convolutional baseline over ordered airfoil surface points."""

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        kernel_size: int = 5,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        in_dim = 5  # (x, y) + (alpha, logRe, Mach)
        pad = kernel_size // 2

        layers: list[nn.Module] = [
            nn.Conv1d(in_dim, hidden_dim, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
        ]
        for _ in range(max(0, n_layers - 1)):
            layers.extend(
                [
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=pad),
                    nn.GELU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)

        self.cp_head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 1, kernel_size=1),
        )
        self.coeff_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self, coords: torch.Tensor, flow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = coords.shape
        flow_exp = flow.unsqueeze(1).expand(b, n, -1)
        x = torch.cat([coords, flow_exp], dim=-1).transpose(1, 2)  # (B, 5, N)
        feat = self.encoder(x)  # (B, C, N)

        cp_pred = self.cp_head(feat).squeeze(1)  # (B, N)
        pooled = torch.cat([feat.mean(dim=-1), feat.amax(dim=-1)], dim=-1)  # (B, 2C)
        coeffs_pred = self.coeff_head(pooled)  # (B, 3)
        return cp_pred, coeffs_pred
