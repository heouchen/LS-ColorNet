"""Train Mixed Real+Virtual (or Pure Virtual) LS-ColorNet and matched open-source baselines.

Zero Sony IMX135 real images are used in training or validation. All real source
images come from the frozen cross-camera manifest (`models/baselines/manifest.csv`)
with all `field_3_cameras` counterparts excluded. Virtual IMX135 images and dual-green
optical lens-shading features are synthesized purely from IMX135 factory calibration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ls_colornet.context_color import SceneEncoder
from ls_colornet.eval_utils import angular_loss, output_rgb
from ls_colornet.mixed import MixedLSNet, torch_chroma_hist
from ls_colornet.raw import TAU
from ls_colornet.spectral import angle
from ls_colornet.virtual import (
    OpticalBankModel,
    camera_locus_maps,
    imx135_locus_wps,
    sensor_transfer_matrices,
    synthesize_procedural_batch,
)

COLORNET = Path("/home/chen/work/ColorNet")
sys.path.insert(0, str(COLORNET))
from colornet.models import build_model  # noqa: E402
from colornet.models.prediction import forward_batch  # noqa: E402
from colornet.training.batches import prepare_inputs  # noqa: E402

CACHE = Path("artifacts/joint")
MODELS_ROOT = Path("models")
CALIB_REF = MODELS_ROOT / "ls_virtual"
MANIFEST_CSV = MODELS_ROOT / "baselines/manifest.csv"
EPOCHS = 35
BATCH = 32
SEED = 42


def load_source_pool():
    digest = hashlib.sha256(MANIFEST_CSV.read_bytes()).hexdigest()
    if digest != (CACHE / "manifest.sha256").read_text().strip():
        raise ValueError("Source cache and manifest differ")
    with MANIFEST_CSV.open() as f:
        all_rows = list(csv.DictReader(f))
    indices = np.load(CACHE / "indices.npy")
    rows = [all_rows[i] for i in indices]
    rgb_mmap = np.load(CACHE / "rgb.npy", mmap_mode="r")
    truth = np.load(CACHE / "truth.npy").astype(np.float32)
    cm = np.load(CACHE / "cm.npy").astype(np.float32)
    imx_cm = np.load(CALIB_REF / "imx135_cm.npy").astype(np.float32)

    t_mats, imx_wp = sensor_transfer_matrices(cm, truth, imx_cm)
    train_ids = np.array([i for i, r in enumerate(rows) if r["role"] == "train"])
    val_ids = np.array([i for i, r in enumerate(rows) if r["role"] == "val"])
    return dict(
        rows=rows,
        rgb=rgb_mmap,
        truth=truth,
        cm=cm,
        imx_cm=imx_cm,
        t_mats=t_mats,
        imx_wp=imx_wp,
        train_ids=train_ids,
        val_ids=val_ids,
        manifest_sha256=digest,
    )


def _random_crop_flip(
    x: torch.Tensor,
    m: torch.Tensor,
    rng: np.random.Generator,
    min_scale: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rng.random() < 0.5:
        x = x.flip(-1)
        m = m.flip(-1)
    if rng.random() < 0.75:
        _, _, h, w = x.shape
        scale = float(rng.uniform(min_scale, 1.0))
        ah, aw = max(32, round(h * scale)), max(48, round(w * scale))
        sy = int(rng.integers(0, h - ah + 1))
        sx = int(rng.integers(0, w - aw + 1))
        x = F.interpolate(
            x[:, :, sy : sy + ah, sx : sx + aw],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        m = F.interpolate(
            m[:, :, sy : sy + ah, sx : sx + aw],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
    return x, m


def make_batch(
    pool: dict,
    ids: np.ndarray,
    locus_wps: np.ndarray,
    rng: np.random.Generator,
    mode: str,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    b = len(ids)
    raw_u16 = np.array(pool["rgb"][ids], dtype=np.float32)
    x = torch.from_numpy(raw_u16).to(device).permute(0, 3, 1, 2) / 65535.0
    m = ((x.amin(1, keepdim=True) > 0.0) & (x.amax(1, keepdim=True) < 0.98)).float()

    t_mat = torch.from_numpy(pool["t_mats"][ids]).to(device)
    wp_imx = torch.from_numpy(pool["imx_wp"][ids]).to(device)
    wp_real = torch.from_numpy(pool["truth"][ids]).to(device)
    cm_real = torch.from_numpy(pool["cm"][ids]).to(device)
    cm_imx = torch.from_numpy(pool["imx_cm"]).to(device)[None].expand(b, -1, -1, -1)

    if mode == "val_virtual":
        x_imx = torch.einsum("bij,bjhw->bihw", t_mat, x).clamp_min(1e-6)
        x_imx = x_imx / x_imx.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)
        return dict(
            image=x_imx,
            mask=m,
            wp=wp_imx,
            cm=cm_imx,
            is_imx=torch.ones(b, dtype=torch.bool, device=device),
        )

    if mode == "mixed":
        n_proc = max(1, round(b * 0.05)) if b >= 8 else 0
        n_real = max(1, round(b * 0.30)) if b >= 8 else 0
    elif mode == "virtual":
        n_proc = max(1, round(b * 0.10)) if b >= 8 else 0
        n_real = 0
    else:
        raise ValueError(f"Unknown mode: {mode}")
    n_virt = b - n_real - n_proc

    imgs, msks, wps, cms, is_imx_flags = [], [], [], [], []

    if n_virt > 0:
        xv = torch.einsum("bij,bjhw->bihw", t_mat[:n_virt], x[:n_virt]).clamp_min(1e-6)
        mv = m[:n_virt]
        wv = wp_imx[:n_virt].clone()

        relight_mask = rng.random(n_virt) < 0.60
        if relight_mask.any():
            n_rel = int(relight_mask.sum())
            chosen = locus_wps[rng.integers(len(locus_wps), size=n_rel)]
            jitter = np.exp(rng.normal(0.0, [0.04, 0.0, 0.04], size=(n_rel, 3))).astype(np.float32)
            target_w = chosen * jitter
            target_w = target_w / target_w[:, 1:2]
            t_w = torch.from_numpy(target_w).to(device)
            idx_r = torch.from_numpy(np.flatnonzero(relight_mask)).to(device)
            alpha = torch.from_numpy(rng.uniform(0.4, 1.0, size=(n_rel, 1)).astype(np.float32)).to(device)
            gain = ((t_w.log() - wv[idx_r].log()) * alpha).exp()
            xv[idx_r] = xv[idx_r] * gain[:, :, None, None]
            wv[idx_r] = wv[idx_r] * gain
            wv[idx_r] = wv[idx_r] / wv[idx_r, 1:2]

        min_s = 0.30 if rng.random() < 0.25 else 0.60
        xv, mv = _random_crop_flip(xv, mv, rng, min_scale=min_s)
        xv = xv / xv.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)
        imgs.append(xv)
        msks.append(mv)
        wps.append(wv)
        cms.append(cm_imx[:n_virt])
        is_imx_flags.append(torch.ones(n_virt, dtype=torch.bool, device=device))

    if n_real > 0:
        s0, s1 = n_virt, n_virt + n_real
        xr = x[s0:s1].clone()
        mr = m[s0:s1]
        wr = wp_real[s0:s1].clone()
        partner = torch.from_numpy(pool["truth"][rng.choice(pool["train_ids"], size=n_real)]).to(device)
        alpha = torch.from_numpy(rng.uniform(0.0, 0.5, size=(n_real, 1)).astype(np.float32)).to(device)
        gain = ((partner.clamp_min(1e-5).log() - wr.clamp_min(1e-5).log()) * alpha).exp()
        xr = xr * gain[:, :, None, None]
        wr = wr * gain
        wr = wr / wr[:, 1:2]
        xr, mr = _random_crop_flip(xr, mr, rng, min_scale=0.65)
        xr = xr / xr.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)
        imgs.append(xr)
        msks.append(mr)
        wps.append(wr)
        cms.append(cm_real[s0:s1])
        is_imx_flags.append(torch.zeros(n_real, dtype=torch.bool, device=device))

    if n_proc > 0:
        xp, mp, wp_p = synthesize_procedural_batch(n_proc, 256, 384, locus_wps, rng, device=device)
        imgs.append(xp)
        msks.append(mp)
        wps.append(wp_p)
        cms.append(cm_imx[:n_proc])
        is_imx_flags.append(torch.ones(n_proc, dtype=torch.bool, device=device))

    return dict(
        image=torch.cat(imgs, dim=0),
        mask=torch.cat(msks, dim=0),
        wp=torch.cat(wps, dim=0),
        cm=torch.cat(cms, dim=0),
        is_imx=torch.cat(is_imx_flags, dim=0),
    )


def train_ls(
    mode: str,
    out_dir: Path,
    pool: dict,
    bank: dict,
    locus_wps: np.ndarray,
    epochs: int = EPOCHS,
    seed: int = SEED,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("bank.npz", "encoder.pt", "imx135_cm.npy"):
        src, dst = CALIB_REF / fname, out_dir / fname
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    opt_model = OpticalBankModel(bank)

    encoder = SceneEncoder().cuda().eval()
    encoder.load_state_dict(torch.load(CALIB_REF / "encoder.pt", map_location="cuda", weights_only=True))
    for p in encoder.parameters():
        p.requires_grad_(False)

    model = MixedLSNet(26, 648).cuda()
    ema_model = MixedLSNet(26, 648).cuda().eval()
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)

    train_ids, val_ids = pool["train_ids"], pool["val_ids"]
    val_rng = np.random.default_rng(seed + 999)
    val_cache = []
    with torch.inference_mode():
        for i in range(0, len(val_ids), BATCH):
            batch = make_batch(pool, val_ids[i : i + BATCH], locus_wps, val_rng, "val_virtual")
            h, sp = torch_chroma_hist(batch["image"], batch["mask"])
            loc = camera_locus_maps(batch["cm"])
            desc, sem, gray = encoder(batch["image"], batch["mask"])
            val_cache.append((h.half(), loc.half(), desc.half(), sem.half(), gray.half(), sp, batch["wp"]))

    best_val, best_epoch = float("inf"), 0
    history = []
    start = time.monotonic()

    for epoch in range(1, epochs + 1):
        lr = 2e-5 + (8e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1)))
        for g in optimizer.param_groups:
            g["lr"] = lr

        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(train_ids)
        model.train()
        rgb_losses, opt_losses = [], []

        for i in range(0, len(order), BATCH):
            batch = make_batch(pool, order[i : i + BATCH], locus_wps, rng, mode)
            with torch.no_grad():
                hist, spread = torch_chroma_hist(batch["image"], batch["mask"])
                locus = camera_locus_maps(batch["cm"])
                desc, sem, gray = encoder(batch["image"], batch["mask"])

            out = model.forward_rgb(hist, desc, sem, gray, spread, locus)
            loss_rgb = (
                angular_loss(output_rgb(out["rgb_uv"]), batch["wp"])
                + 0.35 * angular_loss(output_rgb(out["chroma_uv"]), batch["wp"])
                + 0.35 * angular_loss(output_rgb(out["patch_uv"]), batch["wp"])
            )

            loss_total = loss_rgb
            if epoch >= 5 and batch["is_imx"].any():
                im_mask = batch["is_imx"]
                wp_im = batch["wp"][im_mask]
                gt_uv = wp_im[:, [0, 2]].clamp_min(1e-5).log() - wp_im[:, 1:2].clamp_min(1e-5).log()
                prior_uv = out["rgb_uv"][im_mask].detach()
                sp_np = spread[im_mask].detach().cpu().numpy()
                _, opt_feat_np = opt_model.synthesize_virtual_features(
                    gt_uv.cpu().numpy(), prior_uv.cpu().numpy(), sp_np, rng
                )
                fused_uv = model.fuse_optics(
                    prior_uv, torch.from_numpy(opt_feat_np).cuda(), out["rgb_aux"][im_mask].detach()
                )
                loss_opt = angular_loss(output_rgb(fused_uv), wp_im)
                loss_total = loss_rgb + 0.5 * loss_opt
                opt_losses.append(float(loss_opt.detach()) * 180.0 / math.pi)

            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
                    p_ema.mul_(0.992).add_(p, alpha=0.008)
                for b_ema, b_src in zip(ema_model.buffers(), model.buffers(), strict=True):
                    b_ema.copy_(b_src)
            rgb_losses.append(float(loss_rgb.detach()) * 180.0 / math.pi)

        eval_net = ema_model if epoch >= 5 else model
        eval_net.eval()
        val_rgb_preds, val_opt_preds, val_gt = [], [], []
        eval_rng = np.random.default_rng(seed + 7777)
        with torch.inference_mode():
            for h, loc, desc, sem, gray, sp, wp in val_cache:
                out = eval_net.forward_rgb(
                    h.float(), desc.float(), sem.float(), gray.float(), sp.float(), loc.float()
                )
                val_rgb_preds.append(output_rgb(out["rgb_uv"]).cpu().numpy())
                gt_uv = (wp[:, [0, 2]].clamp_min(1e-5).log() - wp[:, 1:2].clamp_min(1e-5).log()).cpu().numpy()
                _, opt_feat_np = opt_model.synthesize_virtual_features(
                    gt_uv, out["rgb_uv"].cpu().numpy(), sp.cpu().numpy(), eval_rng
                )
                fused_uv = eval_net.fuse_optics(
                    out["rgb_uv"], torch.from_numpy(opt_feat_np).cuda(), out["rgb_aux"]
                )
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
                    dimensions=[26, 648],
                    epoch=epoch,
                    mode=mode,
                    seed=seed,
                    manifest_sha256=pool["manifest_sha256"],
                ),
                out_dir / "mixed_ls.pt",
            )
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"[ls_{mode}] epoch {epoch:2d}/{epochs} | "
                f"val_rgb={val_rgb_deg:.3f}° val_opt={val_opt_deg:.3f}° "
                f"(best={best_val:.3f}° @ep{best_epoch}) [{time.monotonic()-start:.0f}s]",
                flush=True,
            )

    summary = dict(
        model=f"ls_{mode}",
        mode=mode,
        seed=seed,
        epochs=epochs,
        batch_size=BATCH,
        selected_epoch=best_epoch,
        best_val_deg=best_val,
        elapsed_seconds=round(time.monotonic() - start, 1),
        manifest_sha256=pool["manifest_sha256"],
        history=history,
    )
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def train_baseline(
    name: str,
    out_dir: Path,
    pool: dict,
    locus_wps: np.ndarray,
    epochs: int = 25,
    seed: int = SEED,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if name == "hybridcc":
        model = build_model(name, device="cuda", pretrained=True).to(memory_format=torch.channels_last)
        groups = [
            dict(
                params=[p for n, p in model.named_parameters() if n.startswith("backbone.") == bb],
                scale=0.1 if bb else 1.0,
            )
            for bb in (True, False)
        ]
    else:
        model = build_model(name, device="cuda")
        groups = [dict(params=list(model.parameters()), scale=1.0)]

    optimizer = torch.optim.AdamW(groups, lr=5e-4, weight_decay=5e-5)
    train_ids, val_ids = pool["train_ids"], pool["val_ids"]
    best_val, best_epoch = float("inf"), 0
    history = []
    start = time.monotonic()

    def forward_baseline(imgs: torch.Tensor, cms: torch.Tensor) -> torch.Tensor:
        if name == "hybridcc":
            x_in = F.interpolate(imgs, size=(384, 384), mode="bilinear", align_corners=False)
            inp = prepare_inputs(x_in, None, None, name)
        else:
            cm_flat = cms.flatten(2)
            inp = prepare_inputs(imgs, cm_flat[:, 0], cm_flat[:, 1], name)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "hybridcc"):
            return forward_batch(model, name, inp).illuminant.float()

    for epoch in range(1, epochs + 1):
        rate = 2e-5 + (5e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(epochs - 1, 1)))
        for g in optimizer.param_groups:
            g["lr"] = rate * g["scale"]

        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(train_ids)
        model.train()
        losses = []
        for i in range(0, len(order), BATCH):
            batch = make_batch(pool, order[i : i + BATCH], locus_wps, rng, "mixed")
            loss = angular_loss(forward_baseline(batch["image"], batch["cm"]), batch["wp"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()) * 180.0 / math.pi)

        model.eval()
        val_rng = np.random.default_rng(seed + 999)
        preds, gts = [], []
        with torch.inference_mode():
            for i in range(0, len(val_ids), BATCH):
                batch = make_batch(pool, val_ids[i : i + BATCH], locus_wps, val_rng, "val_virtual")
                preds.append(forward_baseline(batch["image"], batch["cm"]).cpu().numpy())
                gts.append(batch["wp"].cpu().numpy())
        val_deg = float(angle(np.concatenate(preds), np.concatenate(gts)).mean())
        history.append(dict(epoch=epoch, lr=rate, train_deg=round(float(np.mean(losses)), 4), val_deg=round(val_deg, 4)))
        if val_deg < best_val:
            best_val, best_epoch = val_deg, epoch
            torch.save(
                dict(model=model.state_dict(), epoch=epoch, seed=seed, manifest_sha256=pool["manifest_sha256"]),
                out_dir / f"{name}_mixed.pt",
            )
        if epoch % 5 == 0 or epoch == epochs:
            print(f"[{name}_mixed] epoch {epoch:2d}/{epochs} | val={val_deg:.3f}° (best={best_val:.3f}° @ep{best_epoch})", flush=True)

    summary = dict(
        model=f"{name}_mixed",
        seed=seed,
        epochs=epochs,
        batch_size=BATCH,
        selected_epoch=best_epoch,
        best_val_deg=best_val,
        elapsed_seconds=round(time.monotonic() - start, 1),
        manifest_sha256=pool["manifest_sha256"],
        history=history,
    )
    (out_dir / f"{name}_mixed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="*",
        default=["ls_virtual", "ls_mixed"],
        choices=["ls_virtual", "ls_mixed", "ccmnet_mixed", "hybridcc_mixed"],
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    pool = load_source_pool()
    with np.load(CALIB_REF / "bank.npz") as f:
        bank = dict(f)
    locus_wps = imx135_locus_wps(TAU / "info/Info", bank)

    for target in args.targets:
        if target == "ls_virtual":
            train_ls("virtual", MODELS_ROOT / "ls_virtual", pool, bank, locus_wps, args.epochs, args.seed)
        elif target == "ls_mixed":
            train_ls("mixed", MODELS_ROOT / "ls_mixed", pool, bank, locus_wps, args.epochs, args.seed)
        elif target == "ccmnet_mixed":
            train_baseline("ccmnet", MODELS_ROOT / "baselines", pool, locus_wps, args.epochs, args.seed)
        elif target == "hybridcc_mixed":
            train_baseline("hybridcc", MODELS_ROOT / "baselines", pool, locus_wps, args.epochs, args.seed)


if __name__ == "__main__":
    main()
