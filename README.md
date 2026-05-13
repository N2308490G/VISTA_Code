# VISTA — PyTorch Reference Implementation

PyTorch implementation of **VISTA: Vehicular-Interpretable Segment-wise
Temporal Adaptation for Robust Traffic Flow Forecasting**. This repository is
intended for anonymous code review and presents the core model implementation
corresponding to the manuscript equations and hyperparameters.

## Architecture

The architecture follows Fig. 1 of the manuscript. A repository-local copy is
included below so the code release remains self-contained.

![VISTA architecture](docs/figures/TVT_Fig1.png)

The code implements the same end-to-end path: Dynamic Segment Extractor (DSE)
produces `X_seg` and segment boundaries, Cross-Dimensional Dependency Encoder
(CDDE) produces `Z_enc`, and Attention-based Aggregation projects the encoded
segment representation to `Y_hat`.

The manuscript objective includes two auxiliary branches, denoising and
fixed-segment SDR, in the composite loss:

```
L_total = L_MSE + alpha * L_denoise + lambda * L_SDR + mu * L_order
```

## Repository Layout

```
VISTA_Code/
├── README.md
├── requirements.txt
├── docs/figures/            # repository-local copy of the paper architecture
├── scripts/
│   ├── train.py             # reference optimization logic
│   └── evaluate.py          # reference metric logic
├── src/
│   ├── models/
│   │   ├── dse.py           # DSE (Eq. 5–13) + FixedSegmentExtractor
│   │   ├── cdde.py          # CDDE blocks (Eq. 17–22)
│   │   ├── attention_agg.py # Attention aggregation (Eq. 18–22)
│   │   ├── corruption.py    # IoT noise model (sensor / Gaussian / missing)
│   │   └── vista.py         # Full VISTA model
│   ├── losses/vista_loss.py # MSE, denoise, SDR, order losses
│   ├── data/                # loaders, adjacency, normalization
│   └── utils/               # metrics, seed, scaler
└── tests/test_model.py      # shape/loss/optim checks
```

## Manuscript Hyperparameters

| Symbol        | Value | Role |
| ------------- | ----- | ---- |
| `L`           | 12    | historical steps |
| `T`           | 12    | prediction steps |
| `N`           | 8     | number of dynamic segments |
| `D`           | 16    | resample dimension per segment |
| `K`           | 4     | number of CDDE blocks |
| `d_f`         | 64    | DSE feature-extractor width |
| `d_h`         | 64    | CDDE MLP hidden width |
| `rho_C, rho_E`| 6.0   | DSE offset / expansion scale |
| `alpha`       | 0.15  | denoising loss weight |
| `lambda`      | 0.10  | SDR weight |
| `mu`          | 0.02  | order constraint weight |
| `lambda_inter`| 1.0   | within-SDR balance |
| `tau`         | 0.5   | cosine margin in SDR |
| `epsilon`     | 0.1   | margin in order loss |
| `p_sensor`    | 0.15  | sensor-failure probability |
| `p_missing`   | 0.10  | per-element missing probability |
| `sigma_ratio` | 0.10  | Gaussian noise std as fraction of `std(X_seg)` |

## Faithfulness Notes

- DSE base centers, half-widths, offsets, and bounded-expansion branches
  follow Eq. (5)–(9) exactly, including the `rho_C` / `rho_E` scaling.
- Differentiable resampling uses Eq. (10)–(13) local linear interpolation with
  positions clipped to `[1, L]`.
- The CDDE block applies the variable-aware → segment-axis → feature-axis
  pipeline of Eq. (17)–(22) with shared parameters across sensors, matching
  the manuscript's claim that the module is independent of `M`.
- The aggregator uses a single learnable query shared across sensors and a
  final `LayerNorm → Linear(D, T)` projection, exactly as in Eq. (18)–(22).
- Auxiliary branches (denoising and fixed-segment) match Algorithm 1 and are
  disabled in the inference path for efficiency.
- `L_order` is computed from the per-sample `[left, right]` returned by DSE,
  using the hinge form of Eq. (25) with margin `epsilon = 0.1`.
