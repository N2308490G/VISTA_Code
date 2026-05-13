"""Composite training objective for VISTA (Sec. III-F).

L_total = L_MSE + alpha * L_denoise + lambda * L_SDR + mu * L_order

with:
  - L_MSE     (Eq. 24): mean squared error on the forecast horizon.
  - L_denoise (Eq. 16): mean squared reconstruction of clean dynamic segments
                       from the corrupted CDDE branch.
  - L_SDR     (Eq. 19-21): segment diversity regularization combining intra-
                       diversity among dynamic segments and inter-diversity
                       against fixed-segment encodings.
  - L_order   (Eq. 25): hinge-style segment-ordering constraint on the
                       dynamic [left, right] boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    alpha: float = 0.15      # denoise weight
    lam: float = 0.10        # SDR weight
    mu: float = 0.02         # order weight
    lam_inter: float = 1.00  # within-SDR weight on inter term
    tau: float = 0.50        # cosine margin in SDR
    eps: float = 0.10        # margin in L_order


def _mse_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(y_hat, y, reduction="mean")


def _denoise_loss(x_seg: torch.Tensor, x_seg_rec: torch.Tensor) -> torch.Tensor:
    # Equivalent to (1/MND) ||X_seg - X_seg_rec||_F^2 per sample, averaged over batch.
    return F.mse_loss(x_seg_rec, x_seg, reduction="mean")


def _cosine_sim_matrix(z: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity across the N axis.

    Args:
        z: (B, M, N, D)

    Returns:
        (B, M, N, N) cosine similarities.
    """
    z_norm = F.normalize(z, dim=-1, eps=1e-8)
    return torch.matmul(z_norm, z_norm.transpose(-1, -2))


def _cosine_sim_cross(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """Cross cosine similarity between two (B, M, N, D) tensors."""
    a = F.normalize(z_a, dim=-1, eps=1e-8)
    b = F.normalize(z_b, dim=-1, eps=1e-8)
    return torch.matmul(a, b.transpose(-1, -2))  # (B, M, N, N)


def _sdr_loss(
    z_dyn: torch.Tensor,
    z_fix: torch.Tensor,
    tau: float,
    lam_inter: float,
) -> torch.Tensor:
    B, M, N, _ = z_dyn.shape

    intra = _cosine_sim_matrix(z_dyn)  # (B, M, N, N)
    # Hinge on (sim - tau), exclude diagonal i == j.
    eye = torch.eye(N, device=z_dyn.device, dtype=z_dyn.dtype)
    off_diag_mask = 1.0 - eye  # (N, N)
    intra_hinge = torch.clamp(intra - tau, min=0.0) * off_diag_mask
    # Normalize over M * N * (N-1) pairs per sample, then average over batch.
    if N > 1:
        l_intra = intra_hinge.sum(dim=(1, 2, 3)) / (M * N * (N - 1))
    else:
        l_intra = intra_hinge.sum(dim=(1, 2, 3)) * 0.0
    l_intra = l_intra.mean()

    inter = _cosine_sim_cross(z_dyn, z_fix)  # (B, M, N, N)
    inter_hinge = torch.clamp(inter - tau, min=0.0)
    l_inter = inter_hinge.sum(dim=(1, 2, 3)) / (M * N * N)
    l_inter = l_inter.mean()

    return l_intra + lam_inter * l_inter


def _order_loss(boundaries: torch.Tensor, eps: float) -> torch.Tensor:
    """Eq. (25): max(0, right_i - left_{i+1} + eps) averaged over (m, i)."""
    # boundaries: (B, M, N, 2) -> left, right
    left = boundaries[..., 0]  # (B, M, N)
    right = boundaries[..., 1]
    N = left.shape[-1]
    if N < 2:
        return boundaries.sum() * 0.0  # zero with autograd graph preserved
    overlap = torch.clamp(right[..., :-1] - left[..., 1:] + eps, min=0.0)
    return overlap.mean()


class VISTALoss(nn.Module):
    """Aggregate VISTA training loss with optional per-term reporting."""

    def __init__(self, weights: LossWeights = LossWeights()) -> None:
        super().__init__()
        self.w = weights

    def forward(self, batch: Dict[str, torch.Tensor], y_true: torch.Tensor) -> Dict[str, torch.Tensor]:
        y_hat = batch["y_hat"]
        x_seg = batch["x_seg"]
        boundaries = batch["boundaries"]

        l_mse = _mse_loss(y_hat, y_true)
        l_order = _order_loss(boundaries, eps=self.w.eps)

        # Auxiliary terms exist only when the training branches are populated.
        if "x_seg_rec" in batch and "z_fix" in batch:
            l_denoise = _denoise_loss(x_seg, batch["x_seg_rec"])
            l_sdr = _sdr_loss(
                batch["z_enc"], batch["z_fix"], tau=self.w.tau, lam_inter=self.w.lam_inter
            )
        else:
            zero = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
            l_denoise = zero
            l_sdr = zero

        total = l_mse + self.w.alpha * l_denoise + self.w.lam * l_sdr + self.w.mu * l_order
        return {
            "total": total,
            "mse": l_mse.detach(),
            "denoise": l_denoise.detach(),
            "sdr": l_sdr.detach(),
            "order": l_order.detach(),
        }


def vista_total_loss(batch, y_true, weights: LossWeights = LossWeights()) -> Dict[str, torch.Tensor]:
    return VISTALoss(weights)(batch, y_true)
