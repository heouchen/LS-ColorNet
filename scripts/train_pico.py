"""Train PicoLSNet v2 (31.9K params) with Zero-IMX135 Virtual Data, Teacher Distillation,
Sharp GT Heatmap Supervision, Flip-Equivariance Consistency, and True Same-Basin 50/50 Model Soup.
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

from ls_colornet.context_color import SceneEncoder
from ls_colornet.eval_utils import angular_loss, output_rgb
from ls_colornet.mixed import MixedLSNet, torch_chroma_hist
from ls_colornet.pico import (
    PICO_BINS,
    PICO_LOW,
    PICO_STEP,
    PicoEndToEnd,
    PicoLSNet,
)
from ls_colornet.raw import TAU
from ls_colornet.spectral import angle
from ls_colornet.virtual import OpticalBankModel, camera_locus_maps, imx135_locus_wps
from scripts.train import BATCH, CALIB_REF, load_source_pool, make_batch

OUT_DIR = Path("models/pico_ls")
EPOCHS = 45
CLONE_EPOCHS = 8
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


@torch.inference_mode()
def evaluate_val(
    net: PicoLSNet,
    val_cache: list,
    locus32_one: torch.Tensor,
    opt_model: OpticalBankModel,
    seed: int = 7777,
) -> tuple[float, float]:
    net.eval()
    val_rgb_preds, val_opt_preds, val_gt = [], [], []
    eval_rng = np.random.default_rng(seed)
    for img72, msk72, wp in val_cache:
        loc32 = locus32_one.expand(len(wp), -1, -1, -1)
        rgb_uv, _, _, sp, rgb_aux, _ = net.forward_rgb(img72.float(), msk72.float(), loc32)
        val_rgb_preds.append(output_rgb(rgb_uv).cpu().numpy())
        gt_uv = (wp[:, [0, 2]].clamp_min(1e-5).log() - wp[:, 1:2].clamp_min(1e-5).log()).cpu().numpy()
        _, opt_feat_np = opt_model.synthesize_virtual_features(
            gt_uv, rgb_uv.cpu().numpy(), sp.cpu().numpy(), eval_rng
        )
        fused_uv = net.fuse_optics(rgb_uv, torch.from_numpy(opt_feat_np).cuda(), rgb_aux)
        val_opt_preds.append(output_rgb(fused_uv).cpu().numpy())
        val_gt.append(wp.cpu().numpy())
    y_gt = np.concatenate(val_gt)
    return (
        float(angle(np.concatenate(val_rgb_preds), y_gt).mean()),
        float(angle(np.concatenate(val_opt_preds), y_gt).mean()),
    )


def _train_stage(
    tag: str,
    seed: int,
    epochs: int,
    lr_max: float,
    lr_min: float,
    pool: dict,
    locus_wps: np.ndarray,
    opt_model: OpticalBankModel,
    t_enc: SceneEncoder,
    teacher: MixedLSNet,
    locus64_one: torch.Tensor,
    locus32_one: torch.Tensor,
    val_cache: list,
    init_state: dict[str, torch.Tensor] | None = None,
    freeze_bn: bool = False,
    l2_sp_weight: float = 0.0,
    kd_weight: float = 0.35,
) -> tuple[dict[str, torch.Tensor], float, float, list]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = PicoLSNet().cuda()
    if init_state is not None:
        model.load_state_dict(init_state)
    anchor_params = (
        {n: p.detach().clone() for n, p in model.named_parameters()}
        if (init_state is not None and l2_sp_weight > 0.0)
        else None
    )

    ema = PicoLSNet().cuda().eval()
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    train_ids = pool["train_ids"]

    best_val, best_rgb, best_epoch = float("inf"), float("inf"), 0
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
            batch = make_batch(pool, order[i : i + BATCH], locus_wps, rng, "virtual")
            bsz = len(batch["wp"])
            loc32 = locus32_one.expand(bsz, -1, -1, -1)

            with torch.no_grad():
                th, tsp = torch_chroma_hist(batch["image"], batch["mask"])
                td, ts, tg = t_enc(batch["image"], batch["mask"])
                t_uv = teacher.forward_rgb(th, td, ts, tg, tsp, locus64_one.expand(bsz, -1, -1, -1))["rgb_uv"]
                t_wp = output_rgb(t_uv)

            rgb_uv, chroma_uv, spatial_uv, spread, rgb_aux, chroma_logits = model.forward_rgb(
                batch["image"], batch["mask"], loc32
            )
            pred_rgb = output_rgb(rgb_uv)
            loss_gt = angular_loss(pred_rgb, batch["wp"])
            loss_kd = angular_loss(pred_rgb, t_wp)
            loss_aux = 0.25 * angular_loss(output_rgb(chroma_uv), batch["wp"]) + 0.25 * angular_loss(
                output_rgb(spatial_uv), batch["wp"]
            )
            loss_hm = 0.015 * _gt_heatmap_loss(chroma_logits, batch["wp"], model.chroma.grid, sigma_bins=0.75)

            rgb_uv_flip, _, _, _, _, _ = model.forward_rgb(
                batch["image"].flip(-1), batch["mask"].flip(-1), loc32
            )
            loss_flip = 0.25 * angular_loss(pred_rgb, output_rgb(rgb_uv_flip.detach()))

            loss_total = (1.0 - kd_weight) * loss_gt + kd_weight * loss_kd + loss_aux + loss_hm + loss_flip

            if init_state is not None or epoch >= 5:
                wp_im = batch["wp"]
                gt_uv = wp_im[:, [0, 2]].clamp_min(1e-5).log() - wp_im[:, 1:2].clamp_min(1e-5).log()
                prior_uv = rgb_uv.detach()
                _, opt_feat_np = opt_model.synthesize_virtual_features(
                    gt_uv.cpu().numpy(),
                    prior_uv.cpu().numpy(),
                    spread.detach().cpu().numpy(),
                    rng,
                )
                fused_uv = model.fuse_optics(
                    prior_uv, torch.from_numpy(opt_feat_np).cuda(), rgb_aux.detach()
                )
                loss_total = loss_total + 0.45 * angular_loss(output_rgb(fused_uv), wp_im)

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
        val_rgb_deg, val_opt_deg = evaluate_val(eval_net, val_cache, locus32_one, opt_model)
        score = val_opt_deg if (init_state is not None or epoch >= 5) else val_rgb_deg
        history.append(dict(epoch=epoch, lr=lr, val_rgb_deg=round(val_rgb_deg, 4), val_opt_deg=round(val_opt_deg, 4)))
        if (init_state is not None or epoch >= 5) and score < best_val:
            best_val, best_rgb, best_epoch = score, val_rgb_deg, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"[{tag}] ep {epoch:2d}/{epochs} | val_rgb={val_rgb_deg:.3f}° val_opt={val_opt_deg:.3f}° "
                f"(best={best_val:.3f}° @ep{best_epoch}) [{time.monotonic()-start:.0f}s]",
                flush=True,
            )

    return best_state, best_rgb, best_val, history


def train_pico_soup(epochs: int = EPOCHS, clone_epochs: int = CLONE_EPOCHS, seed: int = SEED):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    pool = load_source_pool()
    with np.load(CALIB_REF / "bank.npz") as f:
        bank = dict(f)
    locus_wps = imx135_locus_wps(TAU / "info/Info", bank)
    opt_model = OpticalBankModel(bank)

    t_enc = SceneEncoder().cuda().eval()
    t_enc.load_state_dict(torch.load(CALIB_REF / "encoder.pt", map_location="cuda", weights_only=True))
    t_payload = torch.load(CALIB_REF / "mixed_ls.pt", map_location="cuda", weights_only=True)
    teacher = MixedLSNet(*t_payload["dimensions"]).cuda().eval()
    teacher.load_state_dict(t_payload["model"])
    for m in (t_enc, teacher):
        for p in m.parameters():
            p.requires_grad_(False)

    cm_imx = torch.from_numpy(pool["imx_cm"]).float().cuda()[None]
    locus64_one = camera_locus_maps(cm_imx, bins=64, low=-2.5, step=0.0625)
    locus32_one = camera_locus_maps(cm_imx, bins=PICO_BINS, low=PICO_LOW, step=PICO_STEP)

    val_rng = np.random.default_rng(1041)
    val_cache = []
    with torch.inference_mode():
        for i in range(0, len(pool["val_ids"]), BATCH):
            b = make_batch(pool, pool["val_ids"][i : i + BATCH], locus_wps, val_rng, "val_virtual")
            img72 = F.interpolate(b["image"] * b["mask"], size=(72, 96), mode="area")
            msk72 = F.interpolate(b["mask"], size=(72, 96), mode="area")
            val_cache.append(((img72 / msk72.clamp_min(1e-8)).half(), msk72.half(), b["wp"]))

    # 1. Base model (45 epochs)
    base_state, base_rgb, base_opt, base_hist = _train_stage(
        "pico_v2_base", seed, epochs, 1.6e-3, 3e-5,
        pool, locus_wps, opt_model, t_enc, teacher, locus64_one, locus32_one, val_cache,
    )

    # 2. PicoCC-style Same-Basin 50/50 Model Soup: two complementary L2-SP clones from base_state
    clone_a, a_rgb, a_opt, _ = _train_stage(
        "clone_live_bn", seed + 101, clone_epochs, 2.5e-4, 2e-5,
        pool, locus_wps, opt_model, t_enc, teacher, locus64_one, locus32_one, val_cache,
        init_state=base_state, freeze_bn=False, l2_sp_weight=1e-4, kd_weight=0.25,
    )
    clone_b, b_rgb, b_opt, _ = _train_stage(
        "clone_frozen_bn", seed + 202, clone_epochs, 2.0e-4, 2e-5,
        pool, locus_wps, opt_model, t_enc, teacher, locus64_one, locus32_one, val_cache,
        init_state=base_state, freeze_bn=True, l2_sp_weight=2e-4, kd_weight=0.40,
    )

    soup_state = {}
    for k in clone_a:
        if clone_a[k].is_floating_point():
            soup_state[k] = 0.5 * (clone_a[k].float() + clone_b[k].float())
        else:
            soup_state[k] = clone_a[k].clone()

    cand = PicoLSNet().cuda()
    cand.load_state_dict(soup_state)
    soup_rgb, soup_opt = evaluate_val(cand, val_cache, locus32_one, opt_model)
    print(
        f"[pico_v2 summary] base={base_opt:.3f}° | cloneA={a_opt:.3f}° | cloneB={b_opt:.3f}° | SOUP={soup_opt:.3f}°",
        flush=True,
    )

    # Select best on validation (never allow degradation!)
    candidates = [
        ("soup", soup_state, soup_rgb, soup_opt),
        ("clone_a", clone_a, a_rgb, a_opt),
        ("clone_b", clone_b, b_rgb, b_opt),
        ("base", base_state, base_rgb, base_opt),
    ]
    winner_name, winner_state, win_rgb, win_opt = min(candidates, key=lambda x: x[3])
    print(f"Selected winner: {winner_name} (val_rgb={win_rgb:.3f}°, val_opt={win_opt:.3f}°)", flush=True)

    final_model = PicoLSNet().cpu().eval()
    final_model.load_state_dict(winner_state)
    n_params = sum(p.numel() for p in final_model.parameters())

    torch.save(
        dict(
            model=winner_state,
            winner=winner_name,
            seed=seed,
            epochs=epochs,
            params=n_params,
            val_rgb=win_rgb,
            val_opt=win_opt,
            manifest_sha256=pool["manifest_sha256"],
        ),
        OUT_DIR / "pico_ls.pt",
    )

    e2e = PicoEndToEnd(final_model, bank, locus32_one.cpu()).eval()
    frozen = torch.jit.freeze(torch.jit.script(e2e))
    ts_path = OUT_DIR / "pico_ls.ts"
    frozen.save(str(ts_path))
    size_mib = ts_path.stat().st_size / (1024 * 1024)
    print(f"Exported frozen single-file TorchScript: {ts_path} ({size_mib:.2f} MiB, {n_params:,} params)", flush=True)

    summary = dict(
        model="pico_ls_v2",
        winner=winner_name,
        params=n_params,
        torchscript_mib=round(size_mib, 3),
        seed=seed,
        epochs=epochs,
        clone_epochs=clone_epochs,
        base_val_opt=round(base_opt, 4),
        clone_a_val_opt=round(a_opt, 4),
        clone_b_val_opt=round(b_opt, 4),
        soup_val_opt=round(soup_opt, 4),
        selected_val_rgb=round(win_rgb, 4),
        selected_val_opt=round(win_opt, 4),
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
    train_pico_soup(args.epochs, args.clone_epochs, args.seed)
