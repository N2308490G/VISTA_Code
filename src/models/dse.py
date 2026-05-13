"""Dynamic Segment Extractor (DSE) and Fixed Segment Extractor.

Implements Sec. III-C of the VISTA manuscript:
  - Eq. (5)-(7) base center/half-width.
  - Eq. (8)-(9) learnable boundary parameter generation with rho_C / rho_E.
  - Eq. (10)-(13) differentiable linear-interpolation resampling.

The fixed-segment branch reuses the same base centers/half-widths but with
zero offsets, providing the reference representation used by L_SDR.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn


def _base_centers_and_halfwidth(L: int, N: int, device, dtype) -> Tuple[torch.Tensor, float]:
    """Eq. (5)-(7): chronological base centers c_i and base half-width ell.

    Indices follow a 1..L convention internally (matching the manuscript);
    we keep them as floats for downstream arithmetic.
    """
    if N > 1:
        idx = torch.arange(1, N + 1, device=device, dtype=dtype)
        centers = 1.0 + (idx - 1.0) * (L - 1.0) / (N - 1.0)
        ell = (L - 1.0) / (2.0 * (N - 1.0))
    else:
        centers = torch.tensor([(L + 1.0) / 2.0], device=device, dtype=dtype)
        ell = (L - 1.0) / 2.0
    return centers, float(ell)


def linear_interpolate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Differentiable local linear interpolation (Eq. 12-13).

    Args:
        x:         Input tensor of shape (B, M, L). Values along the L axis
                   are indexed by integer positions 1..L (1-indexed).
        positions: Sample positions of shape (B, M, N, D), in the same
                   1..L coordinate system. Will be clipped to [1, L].

    Returns:
        Resampled tensor of shape (B, M, N, D).
    """
    B, M, L = x.shape
    p = positions.clamp(min=1.0, max=float(L))

    # Switch to 0-indexed for gather().
    p0 = p - 1.0
    floor_idx = torch.floor(p0)
    ceil_idx = torch.clamp(floor_idx + 1.0, max=float(L - 1))
    floor_long = floor_idx.long()
    ceil_long = ceil_idx.long()
    alpha = (p0 - floor_idx).to(x.dtype)

    # Expand x for gather along the last (time) axis.
    # Target gather shape: (B, M, N*D); we then reshape back.
    N, D = positions.shape[-2], positions.shape[-1]
    floor_flat = floor_long.reshape(B, M, N * D)
    ceil_flat = ceil_long.reshape(B, M, N * D)

    left_vals = x.gather(2, floor_flat).reshape(B, M, N, D)
    right_vals = x.gather(2, ceil_flat).reshape(B, M, N, D)

    return (1.0 - alpha) * left_vals + alpha * right_vals


class DynamicSegmentExtractor(nn.Module):
    """Dynamic Segment Extractor (DSE).

    Maps an input traffic sequence X in R^{B x M x L} to dynamic-segment
    representations X_seg in R^{B x M x N x D}, together with the per-segment
    [left, right] boundaries used by the segment ordering loss.
    """

    def __init__(
        self,
        input_len: int,
        num_segments: int = 8,
        resample_dim: int = 16,
        feature_dim: int = 64,
        rho_c: float = 6.0,
        rho_e: float = 6.0,
    ) -> None:
        super().__init__()
        self.L = int(input_len)
        self.N = int(num_segments)
        self.D = int(resample_dim)
        self.d_f = int(feature_dim)
        self.rho_c = float(rho_c)
        self.rho_e = float(rho_e)

        self.feature_extractor = nn.Linear(self.L, self.d_f)
        self.offset_head = nn.Linear(self.d_f, self.N)        # delta_C
        self.extend_head = nn.Linear(self.d_f, 2 * self.N)    # [delta_L, delta_R]

        centers, ell = _base_centers_and_halfwidth(self.L, self.N, device="cpu", dtype=torch.float32)
        self.register_buffer("base_centers", centers, persistent=False)  # (N,)
        self.ell = ell

    def _compute_offsets(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (delta_C, delta_L, delta_R), each (B, M, N)."""
        # Eq. phi(X) = X W_phi + b_phi
        feat = self.feature_extractor(x)  # (B, M, d_f)

        # Eq. (8): center offset, tanh-bounded
        delta_c = (self.ell / self.rho_c) * torch.tanh(self.offset_head(feat))  # (B, M, N)

        # Eq. (9): boundary expansion, sigmoid(tanh(.)) -> bounded non-negative
        extend = self.extend_head(feat)
        extend = (self.ell / self.rho_e) * torch.sigmoid(torch.tanh(extend))
        delta_l, delta_r = extend[..., : self.N], extend[..., self.N :]
        return delta_c, delta_l, delta_r

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, M, L) input traffic sequence.

        Returns:
            x_seg:      (B, M, N, D) resampled dynamic segments.
            boundaries: (B, M, N, 2) [left, right] for each segment (used by L_order).
        """
        if x.dim() != 3 or x.shape[-1] != self.L:
            raise ValueError(f"DSE expected (B, M, L={self.L}); got {tuple(x.shape)}")

        B, M, _ = x.shape
        delta_c, delta_l, delta_r = self._compute_offsets(x)  # each (B, M, N)

        centers = self.base_centers.view(1, 1, self.N).to(x.dtype)  # (1, 1, N)
        dyn_center = centers + delta_c                              # (B, M, N)

        # Eq. (10)-(11)
        left = dyn_center - (self.ell + delta_l)
        right = dyn_center + (self.ell + delta_r)

        # Eq. (10)-(12): build sample positions p_{i,d}.
        if self.D > 1:
            gamma = torch.linspace(0.0, 1.0, self.D, device=x.device, dtype=x.dtype)
        else:
            gamma = torch.tensor([0.5], device=x.device, dtype=x.dtype)
        gamma = gamma.view(1, 1, 1, self.D)  # (1, 1, 1, D)

        left_e = left.unsqueeze(-1)   # (B, M, N, 1)
        right_e = right.unsqueeze(-1)
        positions = left_e + gamma * (right_e - left_e)  # (B, M, N, D)

        x_seg = linear_interpolate(x, positions)  # (B, M, N, D)
        boundaries = torch.stack([left, right], dim=-1)  # (B, M, N, 2)
        return x_seg, boundaries


class FixedSegmentExtractor(nn.Module):
    """Fixed (non-learnable) counterpart of DSE used to define L_SDR's inter term.

    Uses identical base centers c_i and base half-width ell, with no offsets,
    and the same differentiable resampling. Output shape mirrors DSE.
    """

    def __init__(self, input_len: int, num_segments: int = 8, resample_dim: int = 16) -> None:
        super().__init__()
        self.L = int(input_len)
        self.N = int(num_segments)
        self.D = int(resample_dim)
        centers, ell = _base_centers_and_halfwidth(self.L, self.N, device="cpu", dtype=torch.float32)
        self.register_buffer("base_centers", centers, persistent=False)
        self.ell = ell

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, M, L = x.shape
        centers = self.base_centers.view(1, 1, self.N).to(x.dtype)
        left = centers - self.ell
        right = centers + self.ell
        if self.D > 1:
            gamma = torch.linspace(0.0, 1.0, self.D, device=x.device, dtype=x.dtype)
        else:
            gamma = torch.tensor([0.5], device=x.device, dtype=x.dtype)
        gamma = gamma.view(1, 1, 1, self.D)
        positions = left.unsqueeze(-1) + gamma * (right - left).unsqueeze(-1)
        positions = positions.expand(B, M, self.N, self.D)
        return linear_interpolate(x, positions)
