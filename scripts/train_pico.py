"""Train Standalone LS-ColorNet / Pico-LS (LSC-Hist, 32.0K params) from scratch with
ZERO external teacher and ZERO real IMX135 training images.

Applies K=3 calibrated RGB Lens Shading Correction (LSC) tables (SL_A, SL_CW, IE_D65) directly
to physically shading-degraded virtual IMX135 scenes, converting all corrected images into
unified 32x32 log-chroma histograms (single-branch, zero late optical fusion).
Exports a single frozen & inference-optimized TorchScript file (`models/pico_ls/pico_ls.ts`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ls_colornet.eval_utils import angular_loss, output_rgb
from ls_colornet.pico import (
    DEFAULT_LSC_LAMPS,
    PICO_BINS,
    PICO_LOW,
    PICO_STEP,
    PicoEndToEnd,
    PicoLSNet,
    build_lsc_bank,
)
from ls_colornet.raw import TAU
from ls_colornet.spectral import angle
from ls_colornet.virtual import camera_locus_maps, imx135_locus_wps
from scripts.train import BATCH, load_source_pool, make_batch

OUT_DIR = Path("models/pico_ls")
EPOCHS = 55
CLONE_EPOCHS = 10
SEED = 73


def _gt_heatmap_loss(
    chroma_logits: torch.Tensor, wp: torch.Tensor, grid: torch.Tensor, sigma_bins: float = 0.75
) -> torch.Tensor:
    gt_uv = wp[:, [0, 2]].clamp_min(1e-5).log() - wp[:, 1:2].clamp_min(1e-5).log()
    sigma = sigma_bins * PICO_STEP
    du = grid[0][None] - gt_uv[:, 0, None, None]
    dv = grid[1][None] - gt_uv[:, 1, None, None]
    target = (-(du * du + dv * dv) / (2.0 * sigma * sigma)).flatten(1).softmax(dim=1)
    return -(target * F.log_softmax(chroma_logits, dim=1)).sum(dim=1).mean()


@torch.no_grad()
def apply_virtual_lsc_degradation(
    img72: torch.Tensor,
    wp: torch.Tensor,
    s_rel_all: torch.Tensor,
    lamp_log_wp: torch.Tensor,
) -> torch.Tensor:
    """Degrade clean virtual IMX135 scene by exact illuminant-dependent relative lens shading S_rel(wp)."""
    gt_uv = wp[:, [0, 2]].clamp_min(1e-5).log() - wp[:, 1:2].clamp_min(1e-5).log()
    d2 = ((gt_uv[:, None, :] - lamp_log_wp[None, :, :]) ** 2).sum(dim=2)
    w = (-d2 / (2.0 * 0.18 * 0.18)).softmax(dim=1)
    s_rel = torch.einsum("bk,kchw->bchw", w, s_rel_all)
    out = img72 * s_rel
    return out / out.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)


@torch.inference_mode()
def evaluate_val(net: PicoLSNet, val_cache: list, locus32_one: torch.Tensor) -> float:
    net.eval()
    preds, gts = [], []
    for img72, msk72, wp in val_cache:
        loc32 = locus32_one.expand(len(wp), -1, -1, -1)
        out_uv, _, _, _ = net(img72.float(), msk72.float(), loc32, False)
        preds.append(output_rgb(out_uv).cpu().numpy())
        gts.append(wp.cpu().numpy())
    return float(angle(np.concatenate(preds), np.concatenate(gts)).mean())


def _train_stage(
    tag: str,
    seed: int,
    epochs: int,
    lr_max: float,
    lr_min: float,
    pool: dict,
    locus_wps: np.ndarray,
    lsc: dict,
    s_rel_all: torch.Tensor,
    lamp_log_wp: torch.Tensor,
    locus32_one: torch.Tensor,
    val_cache: list,
    init_state: dict[str, torch.Tensor] | None = None,
    freeze_bn: bool = False,
    l2_sp_weight: float = 0.0,
) -> tuple[dict[str, torch.Tensor], float, list]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = PicoLSNet(lsc["G_rel_tables"], lsc["periph_w"]).cuda()
    if init_state is not None:
        model.load_state_dict(init_state)
    anchor_params = (
        {n: p.detach().clone() for n, p in model.named_parameters()}
        if (init_state is not None and l2_sp_weight > 0.0)
        else None
    )

    ema = PicoLSNet(lsc["G_rel_tables"], lsc["periph_w"]).cuda().eval()
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    g_rel_flip = model.g_rel_tables.flip(-1)
    pw_flip = model.periph_w.flip(-1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    train_ids = pool["train_ids"]

    best_val, best_epoch = float("inf"), 0
    best_state: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []
    start = time.monotonic()

    for epoch in range(1, epochs + 1):
        lr = lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1)))
        for g in optimizer.param_groups:
            g["lr"] = lr

        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(train_ids)
        model.train()
        if freeze_bn:
            for mod in model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()

        for i in range(0, len(order), BATCH):
            b = make_batch(pool, order[i : i + BATCH], locus_wps, rng, "virtual")
            msk72 = F.interpolate(b["mask"], size=(72, 96), mode="area")
            img72 = F.interpolate(b["image"] * b["mask"], size=(72, 96), mode="area") / msk72.clamp_min(1e-8)
            img72_deg = apply_virtual_lsc_degradation(img72, b["wp"], s_rel_all, lamp_log_wp)
            loc32 = locus32_one.expand(len(b["wp"]), -1, -1, -1)

            out_uv, c_uv, s_uv, c_logits = model(img72_deg, msk72, loc32, False)
            pred = output_rgb(out_uv)
            loss_total = (
                angular_loss(pred, b["wp"])
                + 0.25 * angular_loss(output_rgb(c_uv), b["wp"])
                + 0.25 * angular_loss(output_rgb(s_uv), b["wp"])
                + 0.02 * _gt_heatmap_loss(c_logits, b["wp"], model.chroma.grid)
            )
            # Synchronized horizontal flip equivariance (image + mask + LSC tables flipped together)
            out_f, _, _, _ = model.forward_with_tables(
                img72_deg.flip(-1), msk72.flip(-1), loc32, g_rel_flip, pw_flip
            )
            loss_total = loss_total + 0.25 * angular_loss(pred, output_rgb(out_f.detach()))

            if anchor_params is not None:
                l2_sp = sum(((p - anchor_params[n]) ** 2).sum() for n, p in model.named_parameters())
                loss_total = loss_total + l2_sp_weight * l2_sp

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

            decay = 0.990 if init_state is not None else 0.994
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
                    p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
                for b_ema, b_src in zip(ema.buffers(), model.buffers(), strict=True):
                    b_ema.copy_(b_src)

        eval_net = ema if (init_state is not None or epoch >= 5) else model
        val_deg = evaluate_val(eval_net, val_cache, locus32_one)
        history.append(dict(epoch=epoch, lr=lr, val_deg=round(val_deg, 4)))
        if (init_state is not None or epoch >= 5) and val_deg < best_val:
            best_val, best_epoch = val_deg, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"[{tag}] ep {epoch:2d}/{epochs} | val={val_deg:.3f}° "
                f"(best={best_val:.3f}° @ep{best_epoch}) [{time.monotonic()-start:.0f}s]",
                flush=True,
            )

    return best_state, best_val, history


def train_pico_lsc_hist(epochs: int = EPOCHS, clone_epochs: int = CLONE_EPOCHS, seed: int = SEED):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    pool = load_source_pool()
    with np.load(OUT_DIR / "bank.npz") as f:
        bank = dict(f)
    lsc = build_lsc_bank(bank, DEFAULT_LSC_LAMPS)
    s_rel_all = torch.from_numpy(lsc["S_rel_all"]).cuda()
    lamp_log_wp = torch.from_numpy(lsc["log_wp"]).cuda()
    locus_wps = imx135_locus_wps(TAU / "info/Info", bank)

    cm_imx = torch.from_numpy(pool["imx_cm"]).float().cuda()[None]
    locus32_one = camera_locus_maps(cm_imx, bins=PICO_BINS, low=PICO_LOW, step=PICO_STEP)

    val_rng = np.random.default_rng(1041)
    val_cache = []
    with torch.inference_mode():
        for i in range(0, len(pool["val_ids"]), BATCH):
            b = make_batch(pool, pool["val_ids"][i : i + BATCH], locus_wps, val_rng, "val_virtual")
            msk72 = F.interpolate(b["mask"], size=(72, 96), mode="area")
            img72 = F.interpolate(b["image"] * b["mask"], size=(72, 96), mode="area") / msk72.clamp_min(1e-8)
            img72_deg = apply_virtual_lsc_degradation(img72, b["wp"], s_rel_all, lamp_log_wp)
            val_cache.append((img72_deg.half(), msk72.half(), b["wp"]))

    base_state, base_val, base_hist = _train_stage(
        "lsc_base", seed, epochs, 1.8e-3, 2e-5,
        pool, locus_wps, lsc, s_rel_all, lamp_log_wp, locus32_one, val_cache,
    )
    clone_a, a_val, _ = _train_stage(
        "clone_live_bn", seed + 101, clone_epochs, 2.5e-4, 2e-5,
        pool, locus_wps, lsc, s_rel_all, lamp_log_wp, locus32_one, val_cache,
        init_state=base_state, freeze_bn=False, l2_sp_weight=1e-4,
    )
    clone_b, b_val, _ = _train_stage(
        "clone_frozen_bn", seed + 202, clone_epochs, 2.0e-4, 2e-5,
        pool, locus_wps, lsc, s_rel_all, lamp_log_wp, locus32_one, val_cache,
        init_state=base_state, freeze_bn=True, l2_sp_weight=2e-4,
    )

    soup_state = {
        k: (0.5 * (clone_a[k].float() + clone_b[k].float()) if clone_a[k].is_floating_point() else clone_a[k].clone())
        for k in clone_a
    }
    cand = PicoLSNet(lsc["G_rel_tables"], lsc["periph_w"]).cuda()
    cand.load_state_dict(soup_state)
    soup_val = evaluate_val(cand, val_cache, locus32_one)
    print(f"[pico_ls summary] base={base_val:.3f}° | cloneA={a_val:.3f}° | cloneB={b_val:.3f}° | SOUP={soup_val:.3f}°", flush=True)

    winner_name, winner_state, win_val = min(
        [("soup", soup_state, soup_val), ("clone_a", clone_a, a_val), ("clone_b", clone_b, b_val), ("base", base_state, base_val)],
        key=lambda x: x[2],
    )
    print(f"Selected winner: {winner_name} (val={win_val:.3f}°)", flush=True)

    final_model = PicoLSNet(lsc["G_rel_tables"], lsc["periph_w"]).cpu().eval()
    final_model.load_state_dict(winner_state)
    n_params = sum(p.numel() for p in final_model.parameters())

    torch.save(
        dict(
            model=winner_state,
            architecture="lsc_hist_single_branch",
            lsc_lamps=list(DEFAULT_LSC_LAMPS),
            winner=winner_name,
            seed=seed,
            epochs=epochs,
            params=n_params,
            val_deg=win_val,
            teacher_free=True,
            manifest_sha256=pool["manifest_sha256"],
        ),
        OUT_DIR / "pico_ls.pt",
    )

    e2e = PicoEndToEnd(final_model, lsc, locus32_one.cpu()).eval()
    frozen = torch.jit.freeze(torch.jit.script(e2e), preserved_attrs=["forward_with_ablation"])
    ts_path = OUT_DIR / "pico_ls.ts"
    frozen.save(str(ts_path))
    size_mib = ts_path.stat().st_size / (1024 * 1024)
    print(f"Exported frozen single-file TorchScript: {ts_path} ({size_mib:.3f} MiB, {n_params:,} params)", flush=True)

    summary = dict(
        model="pico_ls_lsc_hist",
        architecture="single_branch_multi_lsc_hist",
        lsc_lamps=list(DEFAULT_LSC_LAMPS),
        teacher_free=True,
        winner=winner_name,
        params=n_params,
        torchscript_mib=round(size_mib, 3),
        seed=seed,
        epochs=epochs,
        clone_epochs=clone_epochs,
        base_val_deg=round(base_val, 4),
        clone_a_val_deg=round(a_val, 4),
        clone_b_val_deg=round(b_val, 4),
        soup_val_deg=round(soup_val, 4),
        selected_val_deg=round(win_val, 4),
        manifest_sha256=pool["manifest_sha256"],
        base_history=base_hist,
    )
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--clone-epochs", type=int, default=CLONE_EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train_pico_lsc_hist(args.epochs, args.clone_epochs, args.seed)
