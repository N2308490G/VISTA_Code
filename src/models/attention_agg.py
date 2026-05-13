"""Attention-based Aggregation Module.

Implements Sec. III-E of the manuscript:
  q in R^{1 x D} is a learnable query shared across sensors.
  alpha_{m,n} = softmax_n( q . Z_enc[m,n]^T / sqrt(D) )
  F_att[m]    = sum_n alpha_{m,n} Z_enc[m,n]
  F_agg[m]    = LayerNorm(F_att[m]) W_proj + b_proj   in R^{T}
  y_hat[m]    = F_agg[m]
"""
from __future__ import annotations

import math

import torch
from torch import nn


class AttentionAggregation(nn.Module):
    def __init__(self, feat_dim: int, horizon: int) -> None:
        super().__init__()
        self.D = int(feat_dim)
        self.T = int(horizon)
        self.scale = 1.0 / math.sqrt(self.D)

        self.query = nn.Parameter(torch.empty(1, self.D))
        nn.init.xavier_uniform_(self.query)

        self.norm = nn.LayerNorm(self.D)
        self.proj = nn.Linear(self.D, self.T)

    def forward(self, z_enc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_enc: (B, M, N, D) encoded representation.

        Returns:
            y_hat: (B, M, T) prediction.
        """
        # Scores: (B, M, N) = sum over D of q*Z / sqrt(D)
        scores = torch.einsum("bmnd,kd->bmn", z_enc, self.query) * self.scale
        attn = torch.softmax(scores, dim=-1)  # (B, M, N)
        f_att = torch.einsum("bmn,bmnd->bmd", attn, z_enc)  # (B, M, D)
        f_agg = self.proj(self.norm(f_att))  # (B, M, T)
        return f_agg, attn
