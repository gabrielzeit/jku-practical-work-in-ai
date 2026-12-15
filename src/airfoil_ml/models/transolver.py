"""Transolver (Physics-Attention) surrogate for surface Cp and integral coefficients."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from airfoil_ml.models.base import BaseSurrogate


class PhysicsAttention(nn.Module):
    """Slice-token physics attention over unordered or structured surface points."""

    def __init__(self, dim: int, n_heads: int = 4, n_slices: int = 16) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_slices = n_slices

        self.in_proj = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(dim, n_slices)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        feat = self.in_proj(x)
        weights = torch.softmax(self.slice_proj(feat), dim=-1)  # (B, N, M)

        # Aggregate point features into M physics slice tokens
        denom = weights.sum(dim=1, keepdim=True).transpose(1, 2) + 1e-6  # (B, M, 1)
        slices = torch.bmm(weights.transpose(1, 2), feat) / denom  # (B, M, C)

        # Multi-head self-attention across physics slices
        qkv = self.qkv(slices).reshape(b, self.n_slices, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, M, D)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        slices_out = torch.matmul(attn, v).transpose(1, 2).reshape(b, self.n_slices, c)

        # Deslice back to surface points
        x_out = torch.bmm(weights, slices_out)  # (B, N, C)
        return self.out_proj(x_out)


class TransolverBlock(nn.Module):
    """Pre-norm Transformer block with PhysicsAttention and MLP."""

    def __init__(self, dim: int, n_heads: int, n_slices: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention(dim=dim, n_heads=n_heads, n_slices=n_slices)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransolverSurrogate(BaseSurrogate):
    """Transolver surrogate predicting surface Cp and integral CL, CD, CM."""

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        n_slices: int = 16,
        n_freqs: int = 4,
        use_normals: bool = True,
        **_kwargs: object,
    ) -> None:
        super().__init__()
        self.use_normals = use_normals
        self.n_freqs = n_freqs
        if n_freqs > 0:
            self.register_buffer(
                "freqs",
                (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi,
            )
        else:
            self.register_buffer("freqs", torch.empty(0, dtype=torch.float32))
        in_dim = 2 + (2 if use_normals else 0) + (4 * n_freqs) + 3
        self.embed = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                TransolverBlock(dim=hidden_dim, n_heads=n_heads, n_slices=n_slices)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.cp_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.coeff_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    @staticmethod
    def _surface_normals(coords: torch.Tensor) -> torch.Tensor:
        """Compute unit surface normals from ordered contour coordinates."""
        dx = torch.zeros_like(coords)
        dx[:, 1:-1] = 0.5 * (coords[:, 2:] - coords[:, :-2])
        dx[:, 0] = coords[:, 1] - coords[:, 0]
        dx[:, -1] = coords[:, -1] - coords[:, -2]
        normals = torch.stack([dx[:, :, 1], -dx[:, :, 0]], dim=-1)
        return normals / (torch.linalg.norm(normals, dim=-1, keepdim=True) + 1e-8)

    def forward(
        self, coords: torch.Tensor, flow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = coords.shape
        parts = [coords]
        if self.use_normals:
            parts.append(self._surface_normals(coords))
        if self.n_freqs > 0:
            ang = coords.unsqueeze(-1) * self.freqs  # (B, N, 2, F)
            parts.append(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(b, n, -1))
        parts.append(flow.unsqueeze(1).expand(b, n, -1))
        feats = torch.cat(parts, dim=-1)

        x = self.embed(feats)  # (B, N, C)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        cp_pred = self.cp_head(x).squeeze(-1)  # (B, N)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)  # (B, 2C)
        coeffs_pred = self.coeff_head(pooled)  # (B, 3)
        return cp_pred, coeffs_pred
