"""VISTA full architecture (Sec. III).

End-to-end data flow (Eq. 1-4):
    X_seg          = DSE(X)
    Z_enc          = CDDE(X_seg, A_tilde)         # clean forecasting path
    F_agg          = AttentionAggregation(Z_enc)
    Y_hat          = F_agg

Training-only branches (used to build the auxiliary losses):
    Z_corrupt      = CDDE(Corrupt(X_seg), A_tilde)
    X_seg_rec      = Z_corrupt W_rec + b_rec      # Eq. (15) reconstruction
    Z_fix          = CDDE(FixedSegmentExtractor(X), A_tilde)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import torch
from torch import nn

from src.models.dse import DynamicSegmentExtractor, FixedSegmentExtractor
from src.models.cdde import CDDE
from src.models.attention_agg import AttentionAggregation
from src.models.corruption import corrupt_segments


@dataclass
class VISTAConfig:
    input_len: int = 12
    horizon: int = 12
    num_segments: int = 8        # N
    resample_dim: int = 16       # D
    feature_dim: int = 64        # d_f in DSE feature extractor
    hidden_dim: int = 64         # d_h inside CDDE MLPs
    num_blocks: int = 4          # K
    rho_c: float = 6.0
    rho_e: float = 6.0
    p_sensor: float = 0.15
    p_missing: float = 0.10
    sigma_ratio: float = 0.10


class VISTA(nn.Module):
    """Full VISTA model: DSE + CDDE + Attention Aggregation, with training-time
    self-supervised denoising and fixed-segment branches.
    """

    def __init__(self, cfg: VISTAConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.dse = DynamicSegmentExtractor(
            input_len=cfg.input_len,
            num_segments=cfg.num_segments,
            resample_dim=cfg.resample_dim,
            feature_dim=cfg.feature_dim,
            rho_c=cfg.rho_c,
            rho_e=cfg.rho_e,
        )
        self.fixed_seg = FixedSegmentExtractor(
            input_len=cfg.input_len,
            num_segments=cfg.num_segments,
            resample_dim=cfg.resample_dim,
        )
        self.cdde = CDDE(
            num_segments=cfg.num_segments,
            feat_dim=cfg.resample_dim,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
        )
        # Lightweight linear reconstruction head (Eq. 15): W_rec in R^{D x D}.
        self.recon_head = nn.Linear(cfg.resample_dim, cfg.resample_dim)
        self.aggregator = AttentionAggregation(
            feat_dim=cfg.resample_dim, horizon=cfg.horizon
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
        training_branches: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x:                (B, M, L)
            adj:              (M, M) normalized adjacency (optional)
            training_branches: when True, also runs the corrupted-input and
                fixed-segment branches required for the auxiliary losses.
                Set False at evaluation time for efficiency.

        Returns:
            Dict with:
                y_hat:        (B, M, T) prediction
                attention:    (B, M, N) attention weights
                x_seg:        (B, M, N, D) dynamic segments
                boundaries:   (B, M, N, 2) [left, right]
                z_enc:        (B, M, N, D) clean encoded representation
                # training-only:
                x_seg_rec:    (B, M, N, D) reconstruction of x_seg
                z_fix:        (B, M, N, D) encoded fixed segments
        """
        x_seg, boundaries = self.dse(x)            # (B, M, N, D), (B, M, N, 2)
        z_enc = self.cdde(x_seg, adj)              # (B, M, N, D)
        y_hat, attn = self.aggregator(z_enc)       # (B, M, T), (B, M, N)

        out: Dict[str, torch.Tensor] = {
            "y_hat": y_hat,
            "attention": attn,
            "x_seg": x_seg,
            "boundaries": boundaries,
            "z_enc": z_enc,
        }

        if training_branches and self.training:
            cfg = self.cfg
            x_seg_corrupt = corrupt_segments(
                x_seg,
                p_sensor=cfg.p_sensor,
                p_missing=cfg.p_missing,
                sigma_ratio=cfg.sigma_ratio,
            )
            z_corrupt = self.cdde(x_seg_corrupt, adj)
            x_seg_rec = self.recon_head(z_corrupt)  # (B, M, N, D)

            with torch.no_grad():
                x_fix = self.fixed_seg(x)           # (B, M, N, D)
            # Note: gradients still flow through CDDE weights for the fix branch.
            z_fix = self.cdde(x_fix, adj)

            out["x_seg_rec"] = x_seg_rec
            out["z_fix"] = z_fix

        return out
