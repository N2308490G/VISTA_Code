"""Evaluate a trained VISTA checkpoint on the test split.

Usage:
    python scripts/evaluate.py --config configs/pems04.yaml --ckpt runs/vista/best.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

import numpy as np
import torch
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.models import VISTA
from src.models.vista import VISTAConfig
from src.data import build_dataloaders, load_adjacency
from src.utils import all_metrics


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_model(cfg: Dict) -> VISTA:
    m_cfg = cfg["model"]
    return VISTA(VISTAConfig(
        input_len=cfg["data"]["input_len"],
        horizon=cfg["data"]["horizon"],
        num_segments=m_cfg["num_segments"],
        resample_dim=m_cfg["resample_dim"],
        feature_dim=m_cfg["feature_dim"],
        hidden_dim=m_cfg["hidden_dim"],
        num_blocks=m_cfg["num_blocks"],
        rho_c=m_cfg["rho_c"],
        rho_e=m_cfg["rho_e"],
        p_sensor=m_cfg.get("p_sensor", 0.15),
        p_missing=m_cfg.get("p_missing", 0.10),
        sigma_ratio=m_cfg.get("sigma_ratio", 0.10),
    ))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--per_horizon", action="store_true",
                   help="Also report metrics per forecasting horizon (Fig. 2).")
    args = p.parse_args()

    cfg = _load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    loaders = build_dataloaders(
        npz_path=cfg["data"]["npz_path"],
        input_len=cfg["data"]["input_len"],
        horizon=cfg["data"]["horizon"],
        batch_size=cfg["train"].get("batch_size", 32),
        num_workers=cfg["train"].get("num_workers", 0),
        channel=cfg["data"].get("channel", 0),
        train_ratio=cfg["data"].get("train_ratio", 0.7),
        val_ratio=cfg["data"].get("val_ratio", 0.1),
    )
    num_nodes = loaders["num_nodes"]
    scaler = loaders["scaler"]
    adj = load_adjacency(cfg["data"].get("adj_path"), num_nodes).to(device)

    model = _build_model(cfg).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for x, y in loaders["test_loader"]:
            x = x.to(device); y = y.to(device)
            out = model(x, adj=adj, training_branches=False)
            preds.append(out["y_hat"].cpu().numpy())
            trues.append(y.cpu().numpy())
    preds = scaler.inverse_transform(np.concatenate(preds, 0))
    trues = scaler.inverse_transform(np.concatenate(trues, 0))

    mape_eps = cfg["loss"].get("mape_eps", 1.0)
    overall = all_metrics(preds, trues, mape_eps=mape_eps)
    print(
        f"[overall] MAE={overall['MAE']:.3f} RMSE={overall['RMSE']:.3f} "
        f"MAPE={overall['MAPE']:.2f}%"
    )

    if args.per_horizon:
        T = preds.shape[-1]
        for h in range(T):
            m = all_metrics(preds[..., h], trues[..., h], mape_eps=mape_eps)
            print(
                f"[h={h+1:2d}/{T}] MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} "
                f"MAPE={m['MAPE']:.2f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
