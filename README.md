# LS-ColorNet: Compact Zero-Shot Color Constancy via Multi-Table Lens Shading

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+">
  <img src="https://img.shields.io/badge/Params-32.0K%20(125%20KiB%20FP32)-brightgreen" alt="32.0K Params">
  <img src="https://img.shields.io/badge/FLOPs-12.73M%20(6.36M%20MACs)-blueviolet" alt="12.73M FLOPs">
  <img src="https://img.shields.io/badge/8MP%20RAW%20Speed-1.56%20ms%20GPU%20(641%20FPS)%20%7C%2019.5%20ms%20CPU-orange" alt="1.56ms GPU">
  <img src="https://img.shields.io/badge/All%20Scenes%20(204)-1.682%C2%B0%20%7C%20Dominant%20(29)-1.413%C2%B0-teal" alt="1.682 deg All 204">
</p>

**LS-ColorNet** is a compact, physics-grounded **zero-shot RAW illuminant estimation** framework evaluated on uncorrected 8MP **Sony IMX135** Bayer frames with **zero real IMX135 training images**. Instead of discarding illuminant-dependent lens shading or adding a separate optical branch, **LS-ColorNet** applies **$K=3$ factory-calibrated RGB Lens Shading Correction (LSC) tables (`SL_A`, `SL_CW`, `IE_D65`)** directly to the linear Bayer frame and converts all corrected images into unified **`32×32` log-chroma histograms** (full-frame and peripheral-weighted). Deployed as a single frozen TorchScript file (**32,042 parameters**, `125.2 KiB` FP32, `0.80 MiB` including calibration tables, **12.73M FLOPs**), **LS-ColorNet** processes an 8MP Bayer RAW in **1.56 ms** (**641 FPS**) on RTX 4070 SUPER (`3.34 ms` disk→RGB) and **19.5 ms** on 2-core CPU while achieving **1.682°** across **All Scenes (204 RAWs)** and **1.413°** (P95 `2.994°`) on **Dominant-Color Scenes (29 RAWs)**.

<p align="center">
  <img src="assets/figures/fig2_benchmark_comparison.png" alt="Real Sony IMX135 Native RAW Benchmark Comparison" width="100%">
</p>

---

## Highlights

- **Multi-Table Lens Shading Histograms**: Across Sony IMX135's 10 factory flat fields, inter-lamp RGB color shading spans **`0.1139` log-chroma (~4.6°)** from center to corners, with two principal components capturing **99.73%** of all inter-lamp variation. Applying 3 calibrated LSC tables (`SL_A`, `SL_CW`, `IE_D65`) and projecting all results into unified `32×32` log-chroma histograms cuts **Dominant-Color** error by a statistically significant **−0.127°** `[-0.231°, -0.019°]` (`1.540° → 1.413°`, P95 `3.532° → 2.994°`, 19/29 wins) and lowers **All Scenes** error by **−0.046°** (`1.728° → 1.682°`, 114/204 wins).
- **Zero-Real-IMX135 Virtual Sensor Training**: Projects 13 public source cameras (`Gehler-Shi`, `NUS-8`, `Cube+`, `Intel-TAU Canon/Nikon`; 7,544 train / 1,081 val, with all 288 `field3cam` counterparts strictly excluded) into Sony IMX135 space via DNG dual-matrix interpolation, applies Mired-balanced spectral relighting and center-normalized illuminant-dependent virtual lens shading, and trains **LS-ColorNet** directly from scratch with synchronized image–mask–LSC flip equivariance.
- **Significant Gains Over Open-Source & Same-Data Baselines (20k Paired Bootstrap 95% CI on All 204 RAWs)**:
  - Beats **C5** (*ICCV 2021*, Pretrained) by **−1.514°** `[-1.918°, -1.130°]` (138/204 wins).
  - Beats **HybridCC** (*ECCV 2026*) by **−1.365°** `[-1.658°, -1.074°]` (159/204 wins) and **HybridCC-Mixed** by **−0.502°** `[-0.752°, -0.262°]` at **18.1× fewer FLOPs**.
  - Beats **CCMNet** (*ICCV 2025*) by **−0.850°** `[-1.171°, -0.539°]` (130/204 wins) and **CCMNet-Mixed** by **−0.482°** `[-0.716°, -0.253°]` at **43.3× fewer FLOPs**.

---

## Quantitative Benchmark on Real Sony IMX135 Native RAWs

All methods are evaluated on the exact same held-out native 8MP Sony IMX135 RAWs under **zero real IMX135 training images**, reported across **All Scenes (204 RAWs)** and **Dominant-Color Scenes (29 RAWs)**:

| Method | Params | FLOPs | All Scenes (204) Mean / Med / P95 ↓ | Dominant-Color (29) Mean / Med / P95 ↓ | All-204 Δ vs. `LS-ColorNet` [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Gray-World | — | — | 3.805° / 2.914° / 10.495° | 3.356° / 2.137° / 10.809° | −2.123° [−2.531°, −1.724°] |
| Shades-of-Gray (*p*=6) | — | — | 3.517° / 2.328° / 11.410° | 2.743° / 2.023° / 6.887° | −1.835° [−2.312°, −1.404°] |
| C5 (*ICCV 2021*, Pretrained) | 0.41M | — | 3.196° / 2.049° / 9.873° | 2.151° / 1.146° / 5.974° | −1.514° [−1.918°, −1.130°] |
| HybridCC (*ECCV 2026*) | 0.99M | 230M | 3.047° / 2.638° / 6.985° | 2.574° / 2.041° / 7.528° | −1.365° [−1.658°, −1.074°] |
| CCMNet (*ICCV 2025*) | 0.98M | 551M | 2.532° / 1.757° / 8.253° | 1.904° / 0.956° / 7.971° | −0.850° [−1.171°, −0.539°] |
| HybridCC-Mixed (Same Data) | 0.99M | 230M | 2.184° / 1.531° / 5.842° | 1.871° / 1.254° / 4.036° | −0.502° [−0.752°, −0.262°] |
| CCMNet-Mixed (Same Data) | 0.98M | 551M | 2.164° / 1.425° / 6.570° | 1.688° / 1.061° / 5.342° | −0.482° [−0.716°, −0.253°] |
| `LS-ColorNet` (w/o LSC) | 32.0K | 12.73M | 1.728° / 1.351° / 4.759° | 1.540° / 1.404° / 3.532° | −0.046° [−0.096°, +0.004°] |
| **`LS-ColorNet` (Ours)** | **32.0K** | **12.73M** | **1.682° / 1.279° / 4.725°** | **1.413° / 1.217° / 2.994°** | **Reference** |

- **End-to-end 8MP Bayer RAW speed**: **1.56 ms** (`641 FPS`, tensor-in) / **3.34 ms** (disk→RGB) on RTX 4070 SUPER GPU and **19.5 ms** on 2 physical CPU cores (`OMP_NUM_THREADS=2`), deployed in a single **0.80 MiB** frozen TorchScript file. Full statistics are archived in [`results/REPORT.md`](results/REPORT.md).

---

## Qualitative Visual Comparisons

Side-by-side white-balanced renderings on hard single-dominant-color real Sony IMX135 native RAWs (identical exposure, linear Bayer demosaicing, and per-scene reference CCM; bottom-right pill = angular error in degrees):

<p align="center">
  <img src="assets/figures/fig3_qualitative_real_raw.png" alt="Qualitative White-Balance Comparisons on Hard Dominant-Color Real IMX135 RAWs" width="100%">
</p>

---

## Quick Start

### Installation
```bash
python -m pip install -e .
```

### Single-Frame Native RAW Inference
```bash
# CLI inference using default frozen TorchScript (32.0K params, 1.56 ms GPU / 19.5 ms CPU)
PYTHONPATH=. python -m ls_colornet predict \
  /home/chen/data/ill/tau/Sony_IMX135/field_3_cameras/S_IMX135_field3cam_001.plain16
```

```python
from ls_colornet import load_pico_model

runner = load_pico_model("models/pico_ls", device="auto")
result = runner.predict_raw(
    "/home/chen/data/ill/tau/Sony_IMX135/field_3_cameras/S_IMX135_field3cam_001.plain16"
)
print("Illuminant [R/G, 1, B/G]:", result["rgb"])
```

### Reproducing Training, Evaluation & Tests
```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python scripts/train_pico.py --epochs 55 --clone-epochs 10
python scripts/evaluate.py
python scripts/plot_figures.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```
