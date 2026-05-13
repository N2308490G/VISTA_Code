"""Forecasting metrics in the original data scale (after denormalization).

Following the manuscript (Sec. IV-A-3):
  MAE  = mean |y_hat - y|
  RMSE = sqrt( mean (y_hat - y)^2 )
  MAPE = mean |y_hat - y| / |y|   (over entries with |y| > eps)
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def _to_np(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    import torch
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def mae(y_hat, y) -> float:
    y_hat, y = _to_np(y_hat), _to_np(y)
    return float(np.mean(np.abs(y_hat - y)))


def rmse(y_hat, y) -> float:
    y_hat, y = _to_np(y_hat), _to_np(y)
    return float(np.sqrt(np.mean((y_hat - y) ** 2)))


def mape(y_hat, y, eps: float = 1.0) -> float:
    """MAPE in percent, computed only where |y| > eps to avoid division by zero.

    For traffic-flow datasets entries with zero ground-truth are typically
    excluded; baseline implementations use a small mask threshold (default 1.0).
    """
    y_hat, y = _to_np(y_hat), _to_np(y)
    mask = np.abs(y) > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_hat[mask] - y[mask]) / y[mask])) * 100.0)


def all_metrics(y_hat, y, mape_eps: float = 1.0) -> Dict[str, float]:
    return {
        "MAE": mae(y_hat, y),
        "RMSE": rmse(y_hat, y),
        "MAPE": mape(y_hat, y, eps=mape_eps),
    }
