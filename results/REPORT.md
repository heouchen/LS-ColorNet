# LS-ColorNet Real Sony IMX135 Native RAW Benchmark Report

## Overview

**LS-ColorNet** is a compact, standalone zero-shot RAW illuminant estimator (**32,042 parameters**, **12.73M FLOPs**, **0.80 MiB** frozen TorchScript) trained from scratch with **zero real Sony IMX135 training images**. It applies $K=3$ factory-calibrated RGB Lens Shading Correction (LSC) tables (`SL_A`, `SL_CW`, `IE_D65`) directly to the linear Bayer frame and converts all corrected outputs into unified `32×32` log-chroma histograms (full-frame and peripheral-weighted).

- **8MP (`2448×3264`, 16 MiB) Native Bayer RAW Latency**: **1.56 ms** (`641 FPS` tensor-in) / **3.34 ms** (disk→RGB) on RTX 4070 SUPER GPU; **19.5 ms** on 2-core CPU.

## Benchmark on Real Sony IMX135 Native RAWs

Evaluated on **All Scenes (204 RAWs)** and **Dominant-Color Scenes (29 RAWs)**:

| Model | Params | All Scenes (204) Mean / Med / P95 ↓ | Dominant-Color (29) Mean / Med / P95 ↓ | All-204 Δ vs. `LS-ColorNet` [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Gray-World | — | 3.805° / 2.914° / 10.495° | 3.356° / 2.137° / 10.809° | −2.123° [−2.531°, −1.724°] (156/204) |
| Shades-of-Gray | — | 3.517° / 2.328° / 11.410° | 2.743° / 2.023° / 6.887° | −1.835° [−2.312°, −1.404°] (151/204) |
| C5 (Pretrained) | 0.41M | 3.196° / 2.049° / 9.873° | 2.151° / 1.146° / 5.974° | −1.514° [−1.918°, −1.130°] (138/204) |
| HybridCC (4-Dataset) | 0.99M | 3.047° / 2.638° / 6.985° | 2.574° / 2.041° / 7.528° | −1.365° [−1.658°, −1.074°] (159/204) |
| CCMNet (4-Dataset) | 0.98M | 2.532° / 1.757° / 8.253° | 1.904° / 0.956° / 7.971° | −0.850° [−1.171°, −0.539°] (130/204) |
| HybridCC-Mixed | 0.99M | 2.184° / 1.531° / 5.842° | 1.871° / 1.254° / 4.036° | −0.502° [−0.752°, −0.262°] (123/204) |
| CCMNet-Mixed | 0.98M | 2.164° / 1.425° / 6.570° | 1.688° / 1.061° / 5.342° | −0.482° [−0.716°, −0.253°] (120/204) |
| `LS-ColorNet` (w/o LSC) | 32.0K | 1.728° / 1.351° / 4.759° | 1.540° / 1.404° / 3.532° | −0.046° [−0.096°, +0.004°] (114/204) |
| **`LS-ColorNet` (Ours)** | **32.0K** | **1.682° / 1.279° / 4.725°** | **1.413° / 1.217° / 2.994°** | **Reference** |

- On **Dominant-Color (29)**, multi-table LSC histograms reduce error by a statistically significant **−0.127°** `[-0.231°, -0.019°]` (19/29 wins), cutting P95 from `3.532°` to **`2.994°`**.
