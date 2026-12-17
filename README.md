# LS-ColorNet: Physics-Based Virtual Training & Dual-Green Lens-Shading Illuminant Estimation

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+">
  <img src="https://img.shields.io/badge/Pico--LS%20Params-31.9K%20(125%20KiB%20FP32)-brightgreen" alt="31.9K Params">
  <img src="https://img.shields.io/badge/FLOPs-10.66M%20(5.33M%20MACs)-blueviolet" alt="10.66M FLOPs">
  <img src="https://img.shields.io/badge/8MP%20RAW%20Speed-1.88%20ms%20GPU%20(532%20FPS)%20%7C%2019.7%20ms%20CPU-orange" alt="1.88ms GPU">
  <img src="https://img.shields.io/badge/All%20204%20Real%20IMX135-1.676%C2%B0%20(1.521%C2%B0%20Field)-teal" alt="1.676 deg All 204">
</p>

**LS-ColorNet** is an ultra-fast, physics-grounded **single-frame illuminant estimation (color constancy)** framework for uncorrected Bayer RAW images (evaluated on **Sony IMX135**). Inspired by **PicoCC**'s ultra-lightweight depthwise-separable + `CrossPatchAttention` architecture and powered by **DNG dual-matrix virtual sensor projection**, **Mired-balanced physical relighting**, **single-pass integer Bayer pooling**, and **dual-green (`Gr/Gb`) lens-shading optical fusion**, our flagship **`Pico-LS v2`** uses only **31,931 learned parameters** (`124.7 KiB` FP32 · **`0.68 MiB`** frozen single-file TorchScript including the 10-lamp flat-field bank) and **10.66M FLOPs** (`5.33M` MACs) — running an 8MP Bayer RAW in **1.88 ms** (**532 FPS**) on RTX 4070 SUPER (`3.81 ms` full 16 MiB disk→RGB) and **19.7 ms** on 2-core CPU while achieving **1.521°** on **144 real Field RAWs**, **1.453°** on **29 Dominant-Color RAWs**, and **1.676°** across **all 204 real IMX135 RAWs** with **zero real IMX135 training images**.

<p align="center">
  <img src="assets/figures/fig2_benchmark_comparison.png" alt="Real Sony IMX135 Native RAW Benchmark Comparison" width="100%">
</p>

---

## Highlights

- **Zero-Real-IMX135 Virtual & Mixed Training (`1.553°` Field · `1.350°` Dominant · `1.824°` All 204 RAWs)**: Projects 13-camera public datasets (`Gehler-Shi`, `NUS-8`, `Cube+`, `Intel-TAU Canon/Nikon`; 7,544 train / 1,081 val, with all 288 `field3cam` counterparts strictly excluded) into Sony IMX135 sensor space using factory calibration (`sr_sonyimx135.mat`, `imx135_cm.npy`, 10-lamp flat fields).
- **Significant Advantage Over Open-Source Models (Block-Bootstrap 95% CI)**:
  - Beats **CCMNet** (*ICCV 2025*, 4-dataset) by **−0.414°** `[-0.718°, -0.118°]` on Field and **−0.554°** `[-1.372°, -0.017°]` on Dominant-Color.
  - Beats **C5** (*ICCV 2021*, official pretrained) by **−0.788°** `[-1.185°, -0.369°]` on Field and **−1.372°** across all 204 real RAWs.
  - Beats **HybridCC** (*ECCV 2026*, 4-dataset) by **−1.647°** `[-2.080°, -1.227°]` on Field; even beats **HybridCC-Mixed** by **−0.512°** and **CCMNet-Mixed** by **−0.338°** `[-0.655°, -0.068°]` on Dominant-Color when retrained on the exact same mixed data.
- **Physical Dual-Green (`Gr/Gb`) Lens-Shading Cue**: Preserves the two green Bayer phases (`Gr` and `Gb`) instead of merging them. Across the 10 calibrated IMX135 flat fields, **PC1 of `log(Gr/Gb)` explains 98.26% of inter-lamp variance** (`r > 0.995` with illuminant `log(R/G)`), giving an additional **−0.101°** physical gain on hard dominant-color scenes (`1.451° → 1.350°`).
- **Compact & Fast Deployment Variants**: Also includes single-file TorchScript end-to-end Bayer deployment (`models/compact_fast`, **9.0 ms** on RTX 4070 SUPER / **52.9 ms** on 2-core CPU).

---

## Architecture & Physics-Based Virtual Training Pipeline

`LS-ColorNet` processes an uncorrected `2448×3264` 10-bit `GRBG` Bayer frame along two physically complementary paths — a **Camera-Locus-Conditioned Multi-Cue RGB Branch** (`GPU 6-Ch Log-Chroma Histogram + Camera Locus Map` → `MixedChromaNet` + `SceneEncoder / PatchVotes`) and a **Dual-Green (`Gr/Gb`) Lens-Shading Optical Branch** (`72×96` aligned `log(Gr/Gb)` matched against the 10-lamp flat-field bank) — fused via a learned, bounded **`OpticalFusionHead`**:

<p align="center">
  <img src="assets/figures/fig1_architecture.jpg" alt="LS-ColorNet Architecture and Virtual Training Pipeline" width="96%">
</p>

### Key Technical Components

1. **DNG Dual-Matrix Sensor Projection ([`ls_colornet/virtual.py`](ls_colornet/virtual.py))**: Interpolates each source camera's `(cm1=A, cm2=D65)` matrices by white-point chromaticity and computes $T = M_{\text{IMX135}} M_{\text{src}}^{-1}$, mapping all 8,625 source scenes into Sony IMX135 linear RGB space with zero negative-value failures.
2. **Mired-Balanced Physical Relighting & Dominant-Color Crops**: Samples continuous Planckian illuminants uniformly in mireds (`2500 K–9500 K`) through IMX135's measured spectral sensitivity (`sr_sonyimx135.mat`), eliminating blue-sky prior skew, combined with 25% tight dominant-color crops and procedural virtual scenes.
3. **Camera Physical Locus 7th Channel & GPU Histograms ([`ls_colornet/mixed.py`](ls_colornet/mixed.py))**: Computes 6-channel masked log-chroma histograms on GPU (`≤1e-4` max deviation from CPU) and appends a `64×64` physical camera-locus heatmap derived from `(cm1, cm2)`, replacing the brittle 18-D camera MLP.
4. **Virtual `log(Gr/Gb)` PCA Synthesizer & Bounded Optical Fusion**: Synthesizes realistic `log(Gr/Gb)` optical evidence (spatial matching costs, PC1 continuous estimate, cost gap, center/edge coverage, and chroma spread) during training so `OpticalFusionHead` learns per-image confidence gating (`‖Δ‖ ≤ 0.085`) end-to-end with EMA smoothing.

---

## Quantitative Benchmark on Real Sony IMX135 Native RAWs

All models are evaluated on the **exact same held-out real Sony IMX135 native RAWs** (`Field`: 144 outdoor/field captures; `Dominant`: fixed 29 hard single-dominant-color scenes; `All Real`: all 204 held-out native RAWs including Lab and Printouts) with **zero real IMX135 images in training or validation**.

### 1. Main Comparison vs. Open-Source Illuminant Estimation Models

| Method | Params | FLOPs | Field (144) ↓ | Dominant (29) ↓ | All Real (204) ↓ | Field Δ vs. Pico-LS v2 [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gray-World | — | — | 3.530° | 3.356° | 3.805° | −2.009° [−2.301°, −1.675°] |
| Shades-of-Gray (*p*=6) | — | — | 3.152° | 2.743° | 3.517° | −1.631° [−2.136°, −1.180°] |
| HybridCC (*ECCV 2026*) | 0.99M | 230M | 3.200° | 2.574° | 3.047° | −1.678° [−2.002°, −1.346°] |
| C5 (*ICCV 2021*, Pretrained) | 0.41M | — | 2.340° | 2.151° | 3.196° | −0.819° [−1.270°, −0.400°] |
| CCMNet (*ICCV 2025*) | 0.98M | 551M | 1.967° | 1.904° | 2.532° | −0.446° [−0.721°, −0.202°] |
| **LS-ColorNet Teacher (`ls_virtual`)** | 1.07M | ~250M | 1.553° | **1.350°** | 1.824° | +0.032° |
| **`Pico-LS v2` (Ours, Frozen TS)** | **31.9K** | **10.66M** | **1.521°** | 1.453° | **1.676°** | **Reference** |

*95% confidence intervals are computed via paired block-bootstrap (6 contiguous 24-frame blocks, 20,000 resamples; negative = `Pico-LS v2` is better). Every open-source baseline is outperformed with statistical significance at **22×–52× fewer FLOPs**.*

### 2. Speed, Model Size & Controlled Same-Data Ablation

End-to-end 8MP (`2448×3264`, 16 MiB) native Sony IMX135 Bayer RAW latency measured on RTX 4070 SUPER (CUDA) and 2 physical CPU cores (`OMP_NUM_THREADS=2`):

| Model / Variant | Params | Deployed Size | GPU (Tensor / File→RGB) | CPU (File→RGB) | Field (144) ↓ | Dominant (29) ↓ | All (204) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HybridCC (Same Mixed Data) | 0.99M | 1.2 MiB | — | — | 2.065° | 1.871° | 2.184° |
| CCMNet (Same Mixed Data) | 0.98M | 3.7 MiB | — | — | 1.652° | 1.688° | 2.164° |
| LS-ColorNet Baseline (4-Dataset) | 1.05M | 4.2 MiB | — | — | 2.186° | 2.014° | 2.307° |
| `LS-Virtual` Teacher (Full) | 1.07M | 5.6 MiB | — / 66.6 ms | 85.9 ms | 1.553° | **1.350°** | 1.824° |
| `CompactFast` (Same-Cam TS) | ~6.0M | 10.3 MiB | — / 9.14 ms | 32.1 ms | 1.563° | 1.574° | — |
| `Pico-LS v2` (RGB-only) | 31.9K | 0.68 MiB | 1.6 ms / 3.5 ms | 19.0 ms | 1.522° | 1.454° | **1.630°** |
| **`Pico-LS v2` (Full + Dual-Green)** | **31.9K** | **0.68 MiB** | **1.88 ms / 3.81 ms** | **19.7 ms** | **1.521°** | 1.453° | 1.676° |

- **17.5× faster on GPU (`3.81 ms` vs `66.6 ms`, `532 FPS` tensor-in) and 4.4× faster on CPU (`19.7 ms` vs `85.9 ms`)** than `LS-Virtual`, with **33.4× fewer parameters (`31.9K` vs `1.07M`)**, while beating even the 1.07M teacher across all 204 real RAWs (`1.676°` vs `1.824°`), and beating **same-data `CCMNet-Mixed`** with statistical significance on Field (**−0.131°** `[-0.238°, -0.024°]`, 80/144 wins) and by **−0.488°** across all 204 real RAWs! Full per-subset breakdowns are archived in [`results/REPORT.md`](results/REPORT.md).

---

## Qualitative Visual Comparisons

Side-by-side white-balanced renderings on hard single-dominant-color real Sony IMX135 native RAWs (identical exposure, linear Bayer demosaicing, and per-scene reference CCM; bottom-right pill = angular error in degrees):

<p align="center">
  <img src="assets/figures/fig3_qualitative_real_raw.png" alt="Qualitative White-Balance Comparisons on Hard Dominant-Color Real IMX135 RAWs" width="100%">
</p>

---

## Pretrained & Deployed Checkpoints

| Model Directory | Description | Field (144) | Dominant (29) |
| :--- | :--- | ---: | ---: |
| [`models/pico_ls`](models/pico_ls) | **Default Ultra-Fast Frozen `Pico-LS v2` (`31.9K` params, `10.66M` FLOPs, `0.68 MiB` TS)** | **1.521°** | 1.453° |
| [`models/ls_virtual`](models/ls_virtual) | Full Teacher Zero-IMX135 Virtual + Dual-Green model (`MixedLSNet`) | 1.553° | **1.350°** |
| [`models/ls_mixed`](models/ls_mixed) | Real + Virtual Mixed `MixedLSNet` | 1.662° | 1.631° |
| [`models/compact_fast`](models/compact_fast) | Legacy Same-Camera Single-File TorchScript Bayer model (`10.28 MiB`) | 1.563° | 1.574° |
| [`models/baselines`](models/baselines) | Matched `CCMNet-Mixed`, `HybridCC-Mixed`, and 4-dataset baseline checkpoints | — | — |

---

## Installation

```bash
# Python >= 3.10 and PyTorch >= 2.1 are required
python -m pip install -e .

# Optional: CIE standard observer metamer replay
python -m pip install -e ".[metamers]"
```

---

## Quick Start

### 1. Single-Frame Native RAW Inference (CLI)

```bash
# Default ultra-fast Pico-LS single-file TorchScript (27.7K params, 2.42 ms GPU / 18.7 ms CPU)
PYTHONPATH=. python -m ls_colornet predict \
  /home/chen/data/ill/tau/Sony_IMX135/field_3_cameras/S_IMX135_field3cam_001.plain16

# Full Teacher LS-Virtual model (best on dominant-color scenes: 1.350°)
PYTHONPATH=. python -m ls_colornet predict \
  /home/chen/data/ill/tau/Sony_IMX135/field_3_cameras/S_IMX135_field3cam_001.plain16 \
  --model-dir models/ls_virtual
```

### 2. Python Inference API

```python
from ls_colornet import load_pico_model

# Ultra-fast single-file TorchScript runtime (27.7K params, 10.27M FLOPs, 0.77 MiB)
runner = load_pico_model("models/pico_ls", device="auto")
result = runner.predict_raw(
    "/home/chen/data/ill/tau/Sony_IMX135/field_3_cameras/S_IMX135_field3cam_001.plain16"
)
print("Illuminant [R/G, 1, B/G]:", result["rgb"])
print("RGB-only:", result["rgb_only"])
```

### 3. Reproducing Training, Distillation & Real-RAW Evaluation

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

# 1) Train Teacher LS-Virtual & LS-Mixed (35 epochs) and matched baselines
python scripts/train.py ls_virtual ls_mixed --epochs 35
python scripts/train.py ccmnet_mixed hybridcc_mixed --epochs 25

# 2) Distill & export ultra-fast 27.7K Pico-LS (`models/pico_ls/pico_ls.ts`)
python scripts/train_pico.py --epochs 45

# 3) Evaluate all models on all 204 real Sony IMX135 native RAWs
python scripts/evaluate.py

# 4) Regenerate README benchmark & qualitative comparison figures
python scripts/plot_figures.py
```

### 4. Unit Tests

```bash
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

---

## Repository Structure

```text
LS-ColorNet/
├── assets/figures/           # Nano Banana architecture diagram, benchmark bars & qualitative panels
├── ls_colornet/              # Lean 12-file core package
│   ├── __init__.py           # Public Python API (load_ls_model, MixedLSNet, OpticalBankModel)
│   ├── __main__.py           # CLI entry point (`python -m ls_colornet predict ...`)
│   ├── raw.py                # Sony IMX135 10-bit GRBG Bayer RAW reader & calibration
│   ├── scene.py              # Masked linear RGB scene grid pooling
│   ├── aligned.py            # Co-located 72×96 Bayer dual-green (Gr/Gb) grid alignment
│   ├── spectral.py           # 10-lamp flat-field bank, spatial cost & continuous mixtures
│   ├── chroma.py             # 6-channel log-chroma histogram & ChromaNet
│   ├── context_color.py      # Illumination-normalized SceneEncoder & PatchVotes
│   ├── joint.py              # Reference cross-camera JointLS architecture
│   ├── virtual.py            # DNG sensor projection, Mired relighting, camera locus & Gr/Gb PCA
│   ├── mixed.py              # GPU chroma histogram, MixedLSNet, OpticalFusionHead & Runner
│   └── eval_utils.py         # Angular loss, paired block-bootstrap, metrics & CompactModel
├── scripts/
│   ├── train.py              # Train LS-Virtual, LS-Mixed, and matched open-source baselines
│   ├── evaluate.py           # Evaluate all models on 204 real Sony IMX135 native RAWs
│   └── plot_figures.py       # Generate README benchmark & qualitative visual figures
├── models/                   # Deployed checkpoints (`ls_virtual`, `ls_mixed`, `compact_fast`, `baselines`)
├── results/                  # Real-RAW evaluation outputs (`evaluation.json`, `predictions.csv`, `REPORT.md`)
├── tests/                    # Core unit tests
├── TECHNICAL_REPORT.md       # Detailed historical & optical-evidence technical report
└── pyproject.toml
```

---

## Calibration & Sensor Conventions

Sony IMX135 native RAWs are `3264×2448` little-endian `uint16` 10-bit `GRBG` frames (black level `64 DN`, saturation `1023 DN`). Every `2×2` Bayer quad is masked **before** pooling (`pixel > black + 3 DN` and `pixel < black + 0.98 × (1023 - black)` across all 4 phases), preserving exact sensor coordinates for dual-green `log(Gr/Gb)` lens-shading extraction. See [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) and [`results/REPORT.md`](results/REPORT.md) for full experimental details.

---

## Acknowledgements & Baselines

This repository benchmarks against the following open-source illuminant estimation methods under matched native-RAW evaluation:

- **CCMNet** — Dongyoung Kim, Mahmoud Afifi, Dongyun Kim, Michael S. Brown, and Seon Joo Kim, *"CCMNet: Leveraging Calibrated Color Correction Matrices for Cross-Camera Color Constancy"*, ICCV 2025.
- **HybridCC** — Oguzhan Ulucan, Diclehan Ulucan, and Marc Ebner, *"Multi-Block-Attention-based Color Constancy"*, ECCV 2026.
- **C5** — Mahmoud Afifi, Jonathan T. Barron, Chloe LeGendre, Yun-Ta Tsai, and Francois Bleibel, *"Cross-Camera Convolutional Color Constancy"*, ICCV 2021.
- **Intel-TAU Dataset** — Firas Laakom et al., Sony IMX135 / Canon 5DSR / Nikon D810 characterization and raw captures.
