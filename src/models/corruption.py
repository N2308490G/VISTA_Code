"""IoT-realistic corruption applied to dynamic segments during training.

Per Sec. III-D-1 of the manuscript:
  1) Sensor failure simulation: with probability p_sensor, zero an entire
     sensor reading (i.e., a whole (N, D) slice for that sensor).
  2) Transmission error simulation: additive Gaussian noise with std
     sigma = 0.1 * std(X_seg).
  3) Missing-value simulation: with probability p_missing, mask individual
     time-sensor pairs (i.e., per-element along the (N, D) axis).
"""
from __future__ import annotations

import torch


def corrupt_segments(
    x_seg: torch.Tensor,
    p_sensor: float = 0.15,
    p_missing: float = 0.10,
    sigma_ratio: float = 0.10,
) -> torch.Tensor:
    """Returns a corrupted copy of x_seg with shape (B, M, N, D)."""
    if x_seg.dim() != 4:
        raise ValueError(f"corrupt_segments expects (B, M, N, D); got {tuple(x_seg.shape)}")

    B, M, N, D = x_seg.shape
    out = x_seg

    # (1) Sensor failure: zero entire (N, D) slice for a sensor.
    if p_sensor > 0.0:
        keep_sensor = (torch.rand(B, M, 1, 1, device=x_seg.device) >= p_sensor).to(x_seg.dtype)
        out = out * keep_sensor

    # (2) Transmission error: Gaussian noise with sigma = sigma_ratio * std(x_seg).
    if sigma_ratio > 0.0:
        std = x_seg.detach().std()
        if torch.isfinite(std) and float(std) > 0.0:
            noise = torch.randn_like(out) * (sigma_ratio * std)
            out = out + noise

    # (3) Missing values: per-element masking on each individual entry.
    if p_missing > 0.0:
        keep_elem = (torch.rand_like(out) >= p_missing).to(x_seg.dtype)
        out = out * keep_elem

    return out
