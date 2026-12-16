"""Evaluation metrics, paired block-bootstrap, losses, and compact TorchScript runtime."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .raw import read_raw
from .spectral import continuous_rgb, features, physical_rgb, spatial_cost


def angular_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Well-conditioned half-angle unit-sphere angular loss (in radians)."""
    p = F.normalize(pred.float(), dim=1)
    y = F.normalize(target.float(), dim=1)
    return (2.0 * torch.atan2((p - y).norm(dim=1), (p + y).norm(dim=1))).mean()


def output_rgb(uv: torch.Tensor) -> torch.Tensor:
    """Convert log(R/G), log(B/G) tensor (B, 2) to linear RGB (B, 3) with G=1."""
    r, b = uv.float().exp().unbind(1)
    return torch.stack([r, torch.ones_like(r), b], dim=1)


def optical_logrb(image: np.ndarray, mask: np.ndarray, bank: dict, *, white_prior=None) -> np.ndarray:
    """Analytical optical white point combining discrete 10-lamp and continuous 2-lamp mixtures."""
    if white_prior is None:
        cost, colors = features(image, mask, bank)
    else:
        cost = spatial_cost(image, mask, bank)
        colors = np.asarray(white_prior).reshape(1, 2)
    return 0.5 * (
        physical_rgb(cost, colors, bank)
        + continuous_rgb(image, mask, cost, colors, bank)
    )


def serial(path: str | Path) -> int:
    """Extract numeric frame index from a TAU capture filename."""
    return int(Path(path).stem.split("_")[-1])


def capture_roles(paths) -> np.ndarray:
    """Assign dataset split role for each native Sony IMX135 capture path."""
    roles = []
    for name in paths:
        name = str(name)
        folder = name.split("/")[0]
        number = int(name.split("_")[-1].split(".")[0])
        if folder == "lab_printouts":
            role = "train" if number <= 250 else "print_holdout"
        elif folder == "lab_realscene":
            role = "dev" if number <= 10 else "lab_holdout"
        elif folder == "field_3_cameras":
            role = "field"
        else:
            raise ValueError(f"Unexpected path: {name}")
        roles.append(role)
    return np.array(roles)


def summarize(values: np.ndarray) -> dict[str, float]:
    """Standard color-constancy summary statistics (mean, median, trimean, best/worst 25%, max)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    q = max(1, n // 4)
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return dict(
        mean=float(v.mean()),
        median=float(med),
        trimean=float((q1 + 2.0 * med + q3) / 4.0),
        best25=float(v[:q].mean()),
        worst25=float(v[-q:].mean()),
        max=float(v[-1]),
    )


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write a list of uniform dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def paired(
    a: np.ndarray,
    b: np.ndarray,
    groups: list | np.ndarray,
    draws: int = 20000,
    seed: int = 0,
) -> dict:
    """Paired block-bootstrap 95% confidence interval for mean(a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in uniq])
    counts = np.array([(groups == g).sum() for g in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(draws, len(uniq)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=int(len(diff)),
        blocks=int(len(uniq)),
        mean_delta=float(diff.mean()),
        wins=int((diff < 0).sum()),
        block_bootstrap_95=[float(lo), float(hi)],
        by_block=[float(s / c) for s, c in zip(sums, counts, strict=True)],
    )


class CompactModel:
    """Lightweight inference wrapper for exported single-file TorchScript (`compact.ts`)."""

    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        model_dir = Path(model_dir)
        extra = {"lamps.json": ""}
        self.device = device
        self.graph = torch.jit.load(
            str(model_dir / "compact.ts"), map_location=device, _extra_files=extra
        ).eval()
        self.names = np.array(json.loads(extra["lamps.json"]))

    @torch.inference_mode()
    def predict(self, path: str | Path) -> dict:
        raw = torch.from_numpy(read_raw(Path(path)).copy()).to(self.device)
        white, coverage, costs, five, pair = self.graph(raw)
        cost = costs.cpu().numpy()
        order = cost.argsort()
        return dict(
            rgb=white.tolist(),
            valid_fraction=coverage.item(),
            spatial_lamp_ranking=self.names[order].tolist(),
            relative_spatial_cost={
                str(self.names[j]): float(cost[j] - cost.min()) for j in order
            },
            spectralight_five_ranking=self.names[five.cpu().numpy()].tolist(),
            cw_tl84_ranking=self.names[pair.cpu().numpy()].tolist(),
        )
