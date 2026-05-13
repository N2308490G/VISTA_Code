"""Train VISTA on a single dataset (manuscript Sec. IV-A-4).

Usage:
    python scripts/train.py --config configs/pems04.yaml

The configuration files mirror the manuscript hyperparameters:
    - L = 12 historical steps, T = 12 prediction steps
    - N = 8 segments, D = 16 resample dim, K = 4 CDDE blocks
    - rho_C = rho_E = 6, hidden 64, d_f = 64
    - alpha = 0.15, lambda = 0.10, mu = 0.02
    - Adam, lr = 1e-3, weight_decay = 1e-4, batch = 32
    - exponential LR decay 0.95 every 10 epochs
    - max 200 epochs, early-stopping patience 20.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

# Ensure src/ is importable when running this script directly.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.models import VISTA
from src.models.vista import VISTAConfig
from src.losses import VISTALoss
from src.losses.vista_loss import LossWeights
from src.data import build_dataloaders, load_adjacency
from src.utils import set_seed, all_metrics


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--seed", type=int, default=None,
                   help="Override the seed in the YAML config.")
    p.add_argument("--device", type=str, default=None,
                   help="cuda / cpu; falls back to CUDA if available.")
    return p.parse_args()


def _load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_model(cfg: Dict, num_nodes: int) -> VISTA:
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


@torch.no_grad()
def _evaluate(model: VISTA, loader, adj, scaler, device, mape_eps: float = 1.0):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x, adj=adj, training_branches=False)
        preds.append(out["y_hat"].cpu().numpy())
        trues.append(y.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    # Denormalize before computing metrics, as in the manuscript.
    preds_d = scaler.inverse_transform(preds)
    trues_d = scaler.inverse_transform(trues)
    return all_metrics(preds_d, trues_d, mape_eps=mape_eps), preds_d, trues_d


def main() -> int:
    args = _parse_args()
    cfg = _load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    loaders = build_dataloaders(
        npz_path=data_cfg["npz_path"],
        input_len=data_cfg["input_len"],
        horizon=data_cfg["horizon"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"].get("num_workers", 0),
        channel=data_cfg.get("channel", 0),
        train_ratio=data_cfg.get("train_ratio", 0.7),
        val_ratio=data_cfg.get("val_ratio", 0.1),
    )
    num_nodes = loaders["num_nodes"]
    scaler = loaders["scaler"]

    adj = load_adjacency(data_cfg.get("adj_path"), num_nodes).to(device)
    model = _build_model(cfg, num_nodes).to(device)

    loss_w = LossWeights(
        alpha=cfg["loss"].get("alpha", 0.15),
        lam=cfg["loss"].get("lambda", 0.10),
        mu=cfg["loss"].get("mu", 0.02),
        lam_inter=cfg["loss"].get("lambda_inter", 1.0),
        tau=cfg["loss"].get("tau", 0.5),
        eps=cfg["loss"].get("eps", 0.1),
    )
    criterion = VISTALoss(loss_w)

    opt = Adam(
        model.parameters(),
        lr=cfg["train"].get("lr", 1e-3),
        weight_decay=cfg["train"].get("weight_decay", 1e-4),
    )
    # The manuscript decays by 0.95 every 10 epochs; we apply this on an
    # epoch boundary by stepping the scheduler conditionally.
    scheduler = ExponentialLR(opt, gamma=cfg["train"].get("lr_gamma", 0.95))
    lr_step_epochs = int(cfg["train"].get("lr_step_epochs", 10))
    max_epochs = int(cfg["train"].get("max_epochs", 200))
    patience = int(cfg["train"].get("patience", 20))
    grad_clip = float(cfg["train"].get("grad_clip", 5.0))

    best_val = math.inf
    best_state = None
    stale = 0

    out_dir = cfg["train"].get("out_dir", "runs/vista")
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        model.train()
        tic = time.time()
        running = {"total": 0.0, "mse": 0.0, "denoise": 0.0, "sdr": 0.0, "order": 0.0}
        n_batches = 0
        for x, y in loaders["train_loader"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x, adj=adj, training_branches=True)
            losses = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            for k in running:
                running[k] += float(losses[k].detach())
            n_batches += 1

        for k in running:
            running[k] /= max(n_batches, 1)

        val_metrics, _, _ = _evaluate(
            model, loaders["val_loader"], adj, scaler, device,
            mape_eps=cfg["loss"].get("mape_eps", 1.0),
        )
        if epoch % lr_step_epochs == 0:
            scheduler.step()

        improved = val_metrics["MAE"] < best_val - 1e-6
        if improved:
            best_val = val_metrics["MAE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
            torch.save({
                "state_dict": best_state,
                "config": cfg,
                "epoch": epoch,
                "val_mae": best_val,
            }, os.path.join(out_dir, "best.pt"))
        else:
            stale += 1

        dt = time.time() - tic
        print(
            f"[epoch {epoch:3d}] "
            f"train total={running['total']:.4f} mse={running['mse']:.4f} "
            f"den={running['denoise']:.4f} sdr={running['sdr']:.4f} ord={running['order']:.4f} | "
            f"val MAE={val_metrics['MAE']:.3f} RMSE={val_metrics['RMSE']:.3f} "
            f"MAPE={val_metrics['MAPE']:.2f}% | "
            f"lr={opt.param_groups[0]['lr']:.2e} time={dt:.1f}s "
            f"{'*best*' if improved else ''}"
        )

        if stale >= patience:
            print(f"[early-stopping] no validation improvement for {patience} epochs.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics, _, _ = _evaluate(
        model, loaders["test_loader"], adj, scaler, device,
        mape_eps=cfg["loss"].get("mape_eps", 1.0),
    )
    print(
        f"[test] MAE={test_metrics['MAE']:.3f} RMSE={test_metrics['RMSE']:.3f} "
        f"MAPE={test_metrics['MAPE']:.2f}%"
    )
    with open(os.path.join(out_dir, "test_metrics.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(test_metrics, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
