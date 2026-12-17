"""Train PicoLSNet (29.4K params) via Zero-IMX135 Virtual Data + Teacher Distillation, and export pico_ls.ts."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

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
SEED = 42


def train_pico(epochs: int = EPOCHS, seed: int = SEED):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    pool = load_source_pool()
    with np.load(CALIB_REF / "bank.npz") as f:
        bank = dict(f)
    locus_wps = imx135_locus_wps(TAU / "info/Info", bank)
    opt_model = OpticalBankModel(bank)

    # Load frozen LS-Virtual teacher (1.07M params) for structural distillation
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

    model = PicoLSNet().cuda()
    ema = PicoLSNet().cuda().eval()
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training PicoLSNet ({n_params:,} params) for {epochs} epochs...", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    train_ids, val_ids = pool["train_ids"], pool["val_ids"]

    # Deterministic virtual IMX135 validation cache at native 72x96
    val_rng = np.random.default_rng(seed + 999)
    val_cache = []
    with torch.inference_mode():
        for i in range(0, len(val_ids), BATCH):
            b = make_batch(pool, val_ids[i : i + BATCH], locus_wps, val_rng, "val_virtual")
            img72 = torch.nn.functional.interpolate(b["image"] * b["mask"], size=(72, 96), mode="area")
            msk72 = torch.nn.functional.interpolate(b["mask"], size=(72, 96), mode="area")
            img72 = img72 / msk72.clamp_min(1e-8)
            val_cache.append((img72.half(), msk72.half(), b["wp"]))

    best_val, best_epoch = float("inf"), 0
    history = []
    start = time.monotonic()

    for epoch in range(1, epochs + 1):
        lr = 3e-5 + (1.5e-3 - 3e-5) * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1)))
        for g in optimizer.param_groups:
            g["lr"] = lr

        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(train_ids)
        model.train()
        rgb_losses, opt_losses = [], []

        for i in range(0, len(order), BATCH):
            batch = make_batch(pool, order[i : i + BATCH], locus_wps, rng, "virtual")
            bsz = len(batch["wp"])
            loc32 = locus32_one.expand(bsz, -1, -1, -1)

            # Frozen teacher RGB white point for distillation
            with torch.no_grad():
                th, tsp = torch_chroma_hist(batch["image"], batch["mask"])
                td, ts, tg = t_enc(batch["image"], batch["mask"])
                t_out = teacher.forward_rgb(th, td, ts, tg, tsp, locus64_one.expand(bsz, -1, -1, -1))
                t_wp = output_rgb(t_out["rgb_uv"])

            rgb_uv, chroma_uv, spatial_uv, spread, rgb_aux = model.forward_rgb(
                batch["image"], batch["mask"], loc32
            )
            pred_rgb = output_rgb(rgb_uv)
            loss_gt = angular_loss(pred_rgb, batch["wp"])
            loss_kd = angular_loss(pred_rgb, t_wp)
            loss_aux = 0.30 * angular_loss(output_rgb(chroma_uv), batch["wp"]) + 0.30 * angular_loss(
                output_rgb(spatial_uv), batch["wp"]
            )
            loss_rgb = 0.65 * loss_gt + 0.35 * loss_kd + loss_aux

            loss_total = loss_rgb
            if epoch >= 5:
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
                loss_opt = angular_loss(output_rgb(fused_uv), wp_im)
                loss_total = loss_rgb + 0.5 * loss_opt
                opt_losses.append(float(loss_opt.detach()) * 180.0 / math.pi)

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
                    p_ema.mul_(0.994).add_(p, alpha=0.006)
                for b_ema, b_src in zip(ema.buffers(), model.buffers(), strict=True):
                    b_ema.copy_(b_src)
            rgb_losses.append(float(loss_gt.detach()) * 180.0 / math.pi)

        # Validation on virtual IMX135 split
        eval_net = ema if epoch >= 5 else model
        eval_net.eval()
        val_rgb_preds, val_opt_preds, val_gt = [], [], []
        eval_rng = np.random.default_rng(seed + 7777)
        with torch.inference_mode():
            for img72, msk72, wp in val_cache:
                loc32 = locus32_one.expand(len(wp), -1, -1, -1)
                rgb_uv, _, _, sp, rgb_aux = eval_net.forward_rgb(img72.float(), msk72.float(), loc32)
                val_rgb_preds.append(output_rgb(rgb_uv).cpu().numpy())
                gt_uv = (wp[:, [0, 2]].clamp_min(1e-5).log() - wp[:, 1:2].clamp_min(1e-5).log()).cpu().numpy()
                _, opt_feat_np = opt_model.synthesize_virtual_features(
                    gt_uv, rgb_uv.cpu().numpy(), sp.cpu().numpy(), eval_rng
                )
                fused_uv = eval_net.fuse_optics(rgb_uv, torch.from_numpy(opt_feat_np).cuda(), rgb_aux)
                val_opt_preds.append(output_rgb(fused_uv).cpu().numpy())
                val_gt.append(wp.cpu().numpy())

        y_gt = np.concatenate(val_gt)
        val_rgb_deg = float(angle(np.concatenate(val_rgb_preds), y_gt).mean())
        val_opt_deg = float(angle(np.concatenate(val_opt_preds), y_gt).mean())
        score = val_opt_deg if epoch >= 5 else val_rgb_deg
        history.append(
            dict(
                epoch=epoch,
                lr=lr,
                train_rgb_deg=round(float(np.mean(rgb_losses)), 4),
                train_opt_deg=round(float(np.mean(opt_losses)), 4) if opt_losses else None,
                val_rgb_deg=round(val_rgb_deg, 4),
                val_opt_deg=round(val_opt_deg, 4),
            )
        )
        if epoch >= 5 and score < best_val:
            best_val, best_epoch = score, epoch
            torch.save(
                dict(
                    model=eval_net.state_dict(),
                    epoch=epoch,
                    seed=seed,
                    params=n_params,
                    manifest_sha256=pool["manifest_sha256"],
                ),
                OUT_DIR / "pico_ls.pt",
            )
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"[pico_ls] epoch {epoch:2d}/{epochs} | "
                f"val_rgb={val_rgb_deg:.3f}° val_opt={val_opt_deg:.3f}° "
                f"(best={best_val:.3f}° @ep{best_epoch}) [{time.monotonic()-start:.0f}s]",
                flush=True,
            )

    # Export single-file TorchScript (`models/pico_ls/pico_ls.ts`) from best EMA weights
    best_core = PicoLSNet().cpu().eval()
    best_core.load_state_dict(torch.load(OUT_DIR / "pico_ls.pt", map_location="cpu", weights_only=True)["model"])
    e2e = PicoEndToEnd(best_core, bank, locus32_one.cpu()).eval()
    scripted = torch.jit.script(e2e)
    ts_path = OUT_DIR / "pico_ls.ts"
    scripted.save(str(ts_path))
    size_mib = ts_path.stat().st_size / (1024 * 1024)
    print(f"Exported single-file TorchScript: {ts_path} ({size_mib:.2f} MiB, {n_params:,} learned params)", flush=True)

    summary = dict(
        model="pico_ls",
        params=n_params,
        torchscript_mib=round(size_mib, 3),
        seed=seed,
        epochs=epochs,
        batch_size=BATCH,
        selected_epoch=best_epoch,
        best_val_deg=best_val,
        elapsed_seconds=round(time.monotonic() - start, 1),
        manifest_sha256=pool["manifest_sha256"],
        history=history,
    )
    (OUT_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train_pico(args.epochs, args.seed)
