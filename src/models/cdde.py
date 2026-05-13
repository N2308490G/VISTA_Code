"""Cross-Dimensional Dependency Encoder (CDDE).

Implements Sec. III-D of the manuscript:
  - Stage 1 (variable-aware): graph-aware spatial aggregation + MLP residual.
      S^k[:,n,:] = A_tilde @ Z^k[:,n,:]
      U^k = Z^k + GELU(LN(S^k) W_s1) W_s2
  - Stage 2 (segment-axis): mixes information across the N dynamic segments.
      V^k[m,:,d] = U^k[m,:,d] + GELU(LN(.) W_t1) W_t2
  - Stage 3 (feature integration): mixes intra-segment feature channels.
      Y^k[m,n,:] = V^k[m,n,:] + GELU(LN(.) W_c1) W_c2

K such blocks are stacked. The same module is reused on both the clean and
artificially corrupted inputs to support the self-supervised denoising path.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class _MixerMLP(nn.Module):
    """LayerNorm -> Linear -> GELU -> Linear, applied to the last axis."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class CDDEBlock(nn.Module):
    """Single CDDE block (variable -> segment -> feature stages)."""

    def __init__(self, num_segments: int, feat_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.N = int(num_segments)
        self.D = int(feat_dim)
        self.d_h = int(hidden_dim)

        # Stage 1: operates on feature axis (D), uses graph-aggregated context.
        self.var_mlp = _MixerMLP(self.D, self.d_h)
        # Stage 2: operates on segment axis (N).
        self.seg_mlp = _MixerMLP(self.N, self.d_h)
        # Stage 3: operates on feature axis (D).
        self.feat_mlp = _MixerMLP(self.D, self.d_h)

    def forward(self, z: torch.Tensor, adj: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            z:   (B, M, N, D)
            adj: (M, M) normalized adjacency; if None, identity is used.
        """
        B, M, N, D = z.shape
        if adj is None:
            spatial = z
        else:
            # Aggregate over sensors for each (segment, feature) -> (B, M, N, D).
            # einsum(mm, bmnd -> bmnd)
            spatial = torch.einsum("ij,bjnd->bind", adj, z)

        # Stage 1: variable-aware (along D axis).
        u = z + self.var_mlp(spatial)

        # Stage 2: segment-axis mixing (along N axis).
        # Permute D and N so MLP applies to N: (B, M, D, N) -> mlp(N) -> back.
        u_perm = u.transpose(-1, -2).contiguous()  # (B, M, D, N)
        v_perm = u_perm + self.seg_mlp(u_perm)
        v = v_perm.transpose(-1, -2).contiguous()  # (B, M, N, D)

        # Stage 3: feature integration (along D axis).
        y = v + self.feat_mlp(v)
        return y


class CDDE(nn.Module):
    """Stack of K CDDE blocks producing the encoded representation Z_enc."""

    def __init__(
        self,
        num_segments: int,
        feat_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.blocks = nn.ModuleList(
            [CDDEBlock(num_segments, feat_dim, hidden_dim) for _ in range(self.num_blocks)]
        )

    def forward(self, z: torch.Tensor, adj: Optional[torch.Tensor]) -> torch.Tensor:
        for block in self.blocks:
            z = block(z, adj)
        return z
