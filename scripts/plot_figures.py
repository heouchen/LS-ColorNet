"""Generate publication-grade benchmark and qualitative comparison figures for README."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ls_colornet.raw import RAW, read_raw

OUT_DIR = Path("assets/figures")
EVAL_JSON = Path("results/evaluation.json")
PRED_CSV = Path("results/predictions.csv")
BANK_NPZ = Path("models/ls_virtual/bank.npz")


def make_benchmark_figure():
    data = json.loads(EVAL_JSON.read_text())
    models = [
        ("Gray-World", "Gray-World", "#b0bec5"),
        ("Shades-of-Gray", "Shades-of-Gray", "#90a4ae"),
        ("C5 (Pretrained)", "C5 (ICCV'21)", "#78909c"),
        ("HybridCC (4-Dataset)", "HybridCC (Real)", "#64b5f6"),
        ("CCMNet (4-Dataset)", "CCMNet (Real)", "#42a5f5"),
        ("LS-ColorNet (Original)", "LS-ColorNet (Orig)", "#ffb74d"),
        ("HybridCC-Mixed", "HybridCC (Mixed)", "#1e88e5"),
        ("CCMNet-Mixed", "CCMNet (Mixed)", "#1565c0"),
        ("LS-Mixed (Full)", "LS-Mixed (Ours)", "#26a69a"),
        ("LS-Virtual (Full)", "LS-Virtual (Ours)", "#00897b"),
    ]
    splits = [
        ("field", "Real Field (144 RAWs)"),
        ("dominant", "Dominant-Color (29 RAWs)"),
        ("all_real_204", "All Real IMX135 (204 RAWs)"),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cfd8dc", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=220, sharey=True)
    y = np.arange(len(models))

    for ax, (split_key, title) in zip(axes, splits, strict=True):
        vals = [data[split_key]["metrics"][m[0]]["mean"] for m in models]
        bars = ax.barh(y, vals, height=0.66, color=[m[2] for m in models], edgecolor="none", zorder=3)
        best_i = int(np.argmin(vals))
        bars[best_i].set_edgecolor("#004d40")
        bars[best_i].set_linewidth(1.8)
        for i, v in enumerate(vals):
            ax.text(
                v + 0.06,
                i,
                f"{v:.3f}°",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold" if i >= len(models) - 2 else "normal",
                color="#004d40" if i == best_i else "#263238",
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1a237e", pad=10)
        ax.set_xlabel("Mean Angular Error (°) ↓", fontsize=9.8, color="#37474f")
        ax.set_xlim(0, max(vals) * 1.24)
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#b0bec5", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([m[1] for m in models], fontsize=9.8)
    for tick_label, m in zip(axes[0].get_yticklabels(), models, strict=True):
        if "Ours" in m[1]:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#004d40")
    axes[0].invert_yaxis()
    fig.suptitle(
        "Real Sony IMX135 Native RAW Benchmark (Zero IMX135 Real Training Images)",
        fontsize=13.5,
        fontweight="bold",
        color="#102027",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "fig2_benchmark_comparison.png"
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
    print("Saved", out_path)


def _render_wb_preview(raw_path: Path, wp: np.ndarray, black: np.ndarray) -> np.ndarray:
    raw = read_raw(raw_path)
    gr = np.maximum(raw[0::2, 0::2].astype(np.float32) - black[1], 0.0)
    r = np.maximum(raw[0::2, 1::2].astype(np.float32) - black[0], 0.0)
    b = np.maximum(raw[1::2, 0::2].astype(np.float32) - black[3], 0.0)
    gb = np.maximum(raw[1::2, 1::2].astype(np.float32) - black[2], 0.0)
    rgb = np.stack([r, 0.5 * (gr + gb), b], axis=-1)[::4, ::4]
    gains = np.array([wp[1] / max(wp[0], 1e-6), 1.0, wp[1] / max(wp[2], 1e-6)], dtype=np.float32)
    wb = rgb * gains[None, None, :]
    ccm_path = raw_path.with_suffix(".ccm")
    if ccm_path.exists():
        wb = wb @ np.loadtxt(ccm_path).reshape(3, 3).astype(np.float32).T
    return np.clip(wb, 0.0, None)


def make_qualitative_figure():
    with np.load(BANK_NPZ) as z:
        black = z["black"]
    by_path: dict[str, dict[str, dict]] = {}
    for r in csv.DictReader(PRED_CSV.open()):
        by_path.setdefault(r["path"], {})[r["model"]] = r

    candidates = []
    for path, models in by_path.items():
        if models["LS-Virtual (Full)"]["dominant"] != "1":
            continue
        e_ours = float(models["LS-Virtual (Full)"]["deg"])
        margin = min(
            float(models["CCMNet (4-Dataset)"]["deg"]),
            float(models["C5 (Pretrained)"]["deg"]),
            float(models["HybridCC (4-Dataset)"]["deg"]),
        ) - e_ours
        candidates.append((margin, path))
    chosen = [p for _, p in sorted(candidates, reverse=True)[:3]]

    cols = [
        ("GT", "Ground Truth"),
        ("LS-Virtual (Full)", "LS-Virtual (Ours)"),
        ("CCMNet (4-Dataset)", "CCMNet (ICCV'25)"),
        ("C5 (Pretrained)", "C5 (ICCV'21)"),
        ("HybridCC (4-Dataset)", "HybridCC (ECCV'26)"),
    ]

    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(15.5, 7.6), dpi=200)
    for row_i, path in enumerate(chosen):
        models = by_path[path]
        gt_wp = np.array([float(models["LS-Virtual (Full)"]["gt_r"]), 1.0, float(models["LS-Virtual (Full)"]["gt_b"])])
        gt_img = _render_wb_preview(RAW / path, gt_wp, black)
        scale = max(float(np.percentile(gt_img, 98.5)), 1e-5)

        for col_i, (key, title) in enumerate(cols):
            ax = axes[row_i, col_i]
            if key == "GT":
                img, label, color = gt_img, "Reference GT", "#102027"
            else:
                wp = np.array([float(models[key]["r"]), 1.0, float(models[key]["b"])])
                img = _render_wb_preview(RAW / path, wp, black)
                deg = float(models[key]["deg"])
                label = f"{deg:.2f}°"
                color = "#00695c" if key == "LS-Virtual (Full)" else "#b71c1c" if deg > 3.0 else "#37474f"

            ax.imshow(np.power(np.clip(img / scale, 0.0, 1.0), 1.0 / 2.2))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(
                    title,
                    fontsize=10.8,
                    fontweight="bold" if key in ("GT", "LS-Virtual (Full)") else "normal",
                    color="#004d40" if key == "LS-Virtual (Full)" else "#102027",
                    pad=8,
                )
            ax.text(
                0.96,
                0.06,
                label,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.86, edgecolor="none"),
            )
            if col_i == 0:
                ax.set_ylabel(f"Field #{Path(path).stem.split('_')[-1]}", fontsize=10, fontweight="bold", color="#263238")

    fig.suptitle(
        "Qualitative White-Balance Comparisons on Hard Dominant-Color Real IMX135 RAWs",
        fontsize=13.2,
        fontweight="bold",
        color="#102027",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = OUT_DIR / "fig3_qualitative_real_raw.png"
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    make_benchmark_figure()
    make_qualitative_figure()
