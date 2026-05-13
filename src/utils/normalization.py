"""Z-score normalization used by all VISTA experiments (Sec. IV-A-1)."""
from __future__ import annotations

import numpy as np


class StandardScaler:
    """Z-score scaler fit on the training split, applied to all splits.

    For the PEMS-style datasets we fit a single global mean/std on the training
    portion of the raw sequence (channel 0 -> traffic flow) before windowing,
    matching common practice in the baseline literature.
    """

    def __init__(self, mean: float = 0.0, std: float = 1.0) -> None:
        self.mean = float(mean)
        self.std = float(std) if float(std) != 0.0 else 1.0

    @classmethod
    def fit(cls, data: np.ndarray) -> "StandardScaler":
        m = float(np.mean(data))
        s = float(np.std(data))
        return cls(mean=m, std=s)

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return data * self.std + self.mean
