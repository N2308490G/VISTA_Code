"""Smoke tests for the VISTA model: shapes, loss-term values, and one
optimizer step. Run with:  python tests/test_model.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.models import VISTA
from src.models.vista import VISTAConfig
from src.models.dse import DynamicSegmentExtractor, FixedSegmentExtractor
from src.losses import VISTALoss
from src.losses.vista_loss import LossWeights
from src.data.adjacency import normalize_adjacency


def _make_inputs(B=2, M=5, L=12):
    torch.manual_seed(0)
    x = torch.randn(B, M, L)
    y = torch.randn(B, M, 12)
    adj_np = np.eye(M, dtype=np.float32)
    adj_np[0, 1] = adj_np[1, 0] = 0.5
    adj_np[2, 3] = adj_np[3, 2] = 0.7
    adj = torch.from_numpy(normalize_adjacency(adj_np))
    return x, y, adj


def test_dse_shapes():
    x, _, _ = _make_inputs()
    dse = DynamicSegmentExtractor(input_len=12, num_segments=8, resample_dim=16)
    x_seg, b = dse(x)
    assert x_seg.shape == (2, 5, 8, 16), x_seg.shape
    assert b.shape == (2, 5, 8, 2), b.shape
    # boundaries must respect left < right within tolerance.
    assert (b[..., 1] - b[..., 0]).min().item() > 0, "left should be < right"
    print("test_dse_shapes: OK")


def test_fixed_extractor():
    x, _, _ = _make_inputs()
    fse = FixedSegmentExtractor(input_len=12, num_segments=8, resample_dim=16)
    out = fse(x)
    assert out.shape == (2, 5, 8, 16), out.shape
    print("test_fixed_extractor: OK")


def test_vista_forward_train():
    x, y, adj = _make_inputs()
    cfg = VISTAConfig(input_len=12, horizon=12, num_segments=8, resample_dim=16,
                      feature_dim=64, hidden_dim=64, num_blocks=4)
    model = VISTA(cfg)
    model.train()
    out = model(x, adj=adj, training_branches=True)
    assert out["y_hat"].shape == (2, 5, 12), out["y_hat"].shape
    assert out["attention"].shape == (2, 5, 8), out["attention"].shape
    assert out["x_seg_rec"].shape == out["x_seg"].shape
    assert out["z_fix"].shape == out["z_enc"].shape

    losses = VISTALoss(LossWeights())(out, y)
    for key in ("total", "mse", "denoise", "sdr", "order"):
        assert torch.isfinite(losses[key]), f"{key} not finite: {losses[key]}"
    print(
        "test_vista_forward_train: OK | "
        f"mse={float(losses['mse']):.4f} den={float(losses['denoise']):.4f} "
        f"sdr={float(losses['sdr']):.4f} ord={float(losses['order']):.4f}"
    )


def test_vista_one_optim_step():
    x, y, adj = _make_inputs()
    cfg = VISTAConfig(input_len=12, horizon=12, num_segments=8, resample_dim=16,
                      feature_dim=64, hidden_dim=64, num_blocks=2)
    model = VISTA(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = VISTALoss(LossWeights())

    before = None
    for _ in range(3):
        out = model(x, adj=adj, training_branches=True)
        losses = crit(out, y)
        opt.zero_grad()
        losses["total"].backward()
        opt.step()
        before = before if before is not None else float(losses["mse"])
        after = float(losses["mse"])
    assert np.isfinite(after)
    print(f"test_vista_one_optim_step: OK | mse start={before:.4f} end={after:.4f}")


def test_vista_eval_no_aux():
    x, _, adj = _make_inputs()
    cfg = VISTAConfig(input_len=12, horizon=12, num_segments=8, resample_dim=16)
    model = VISTA(cfg).eval()
    with torch.no_grad():
        out = model(x, adj=adj, training_branches=False)
    assert "x_seg_rec" not in out and "z_fix" not in out
    assert out["y_hat"].shape == (2, 5, 12)
    print("test_vista_eval_no_aux: OK")


if __name__ == "__main__":
    test_dse_shapes()
    test_fixed_extractor()
    test_vista_forward_train()
    test_vista_one_optim_step()
    test_vista_eval_no_aux()
    print("All VISTA smoke tests passed.")
