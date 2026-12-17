"""Evaluate LS-ColorNet (Virtual & Mixed) vs open-source baselines on 204 real IMX135 RAWs."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ls_colornet.aligned import aligned_grid
from ls_colornet.context_color import SceneEncoder
from ls_colornet.eval_utils import (
    capture_roles,
    optical_logrb,
    paired,
    serial,
    summarize,
    write_rows,
)
from ls_colornet.joint import JointLS, apply_optics, ls_hist, shared_rgb
from ls_colornet.mixed import MixedLSNet, torch_chroma_hist
from ls_colornet.pico import load_pico_model
from ls_colornet.raw import RAW, read_raw
from ls_colornet.scene import scene_grid
from ls_colornet.spectral import angle, rgb as logrb_to_rgb
from ls_colornet.virtual import OpticalBankModel, camera_locus_maps

COLORNET = Path("/home/chen/work/ColorNet")
C5_ROOT = Path("/home/chen/work/C5")
MODELS_ROOT = Path("models")
RESULTS_ROOT = Path("results")

sys.path.insert(0, str(COLORNET))
from colornet.models import build_model  # noqa: E402
from colornet.models.prediction import forward_batch  # noqa: E402
from colornet.training.batches import prepare_inputs  # noqa: E402


def load_real_test_sets():
    with np.load("artifacts/dataset.npz") as z:
        all_paths = z["path"]
    roles = capture_roles(all_paths)
    with (MODELS_ROOT / "baselines/field_chroma.csv").open() as f:
        dominant_set = {r["path"] for r in csv.DictReader(f) if r["in_subset"] == "1"}

    entries = []
    for p, role in zip(all_paths, roles, strict=True):
        p = str(p)
        if role in ("field", "lab_holdout", "print_holdout"):
            wp = np.insert(np.loadtxt((RAW / p).with_suffix(".wp")).reshape(2), 1, 1.0)
            entries.append(dict(path=p, role=str(role), dominant=int(p in dominant_set), truth=wp))
    entries.sort(key=lambda e: (e["role"], serial(e["path"]) if e["role"] == "field" else 0, e["path"]))
    return entries


def extract_all_raws(entries, bank):
    rgbs, masks, aligned_list, support_list = [], [], [], []
    for e in entries:
        raw = read_raw(RAW / e["path"])
        image, mask = scene_grid(raw, bank["black"], bank["gain"])
        x, m = shared_rgb(image, mask)
        al, sup = aligned_grid(raw, bank["black"])
        rgbs.append(x)
        masks.append(m)
        aligned_list.append(al)
        support_list.append(sup)
    return (
        np.stack(rgbs).astype(np.float32),
        np.stack(masks).astype(np.float32),
        np.stack(aligned_list).astype(np.float32),
        np.stack(support_list).astype(np.float32),
    )


def eval_classical(rgbs: np.ndarray, masks: np.ndarray) -> dict[str, np.ndarray]:
    gw, sog = [], []
    for x, m in zip(rgbs, masks, strict=True):
        w = m[..., None]
        mean = (x * w).sum((0, 1)) / max(float(w.sum()), 1e-8)
        gw.append(mean / max(float(mean[1]), 1e-8))
        p6 = ((np.maximum(x, 0.0) ** 6 * w).sum((0, 1)) / max(float(w.sum()), 1e-8)) ** (1.0 / 6.0)
        sog.append(p6 / max(float(p6[1]), 1e-8))
    return {"Gray-World": np.asarray(gw), "Shades-of-Gray": np.asarray(sog)}


@torch.inference_mode()
def eval_c5(rgbs: np.ndarray) -> np.ndarray | None:
    ckpt = C5_ROOT / "models/C5_m_7_h_64_w_G.pth"
    if not ckpt.exists():
        return None
    sys.path.insert(0, str(C5_ROOT))
    from src import c5 as c5_mod, ops as c5_ops

    net = c5_mod.network(input_size=64, learn_g=True, data_num=7, device="cuda")
    net.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False))
    net.eval()

    boundary = c5_ops.get_hist_boundary()
    u_coord, v_coord = c5_ops.get_uv_coord(64, tensor=False, normalize=True)
    uv = np.stack([u_coord, v_coord], axis=-1)

    hists = []
    for img in rgbs:
        h = np.zeros((64, 64, 2), dtype=np.float32)
        vc, vr = c5_ops.get_hist_colors(img, c5_ops.rgb_to_uv)
        h[:, :, 0] = c5_ops.compute_histogram(vc, boundary, 64, rgb_input=vr)
        edge = c5_ops.compute_edges(img)
        vce, vre = c5_ops.get_hist_colors(edge, c5_ops.rgb_to_uv)
        h[:, :, 1] = c5_ops.compute_histogram(vce, boundary, 64, rgb_input=vre)
        hists.append(h)

    rng = np.random.default_rng(42)
    preds = []
    n = len(hists)
    for i in range(n):
        others = rng.choice([j for j in range(n) if j != i], size=6, replace=False)
        stack = [np.concatenate([hists[i], uv], axis=-1)] + [
            np.concatenate([hists[j], uv], axis=-1) for j in others
        ]
        model_in = c5_ops.to_tensor(np.stack(stack, axis=-1), dims=4)[None].cuda().float()
        in_h = c5_ops.to_tensor(hists[i])[None].cuda().float()
        pred, _, _, _, _ = net(in_h, model_in_N=model_in)
        p = pred[0].cpu().numpy()
        preds.append(p / max(float(p[1]), 1e-8))
    return np.asarray(preds)


@torch.inference_mode()
def eval_colornet_baseline(name: str, ckpt_path: Path, rgbs: np.ndarray, imx_cm: np.ndarray) -> np.ndarray | None:
    if not ckpt_path.exists():
        return None
    model = build_model(name, device="cuda")
    model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True)["model"])
    model.eval()
    cm_t = torch.from_numpy(imx_cm).cuda().flatten(1)
    preds = []
    for i in range(0, len(rgbs), 16):
        x = torch.from_numpy(rgbs[i : i + 16]).permute(0, 3, 1, 2).cuda()
        if name == "hybridcc":
            x_in = F.interpolate(x, size=(384, 384), mode="bilinear", align_corners=False)
            inp = prepare_inputs(x_in, None, None, name)
        else:
            m_b = cm_t[None].expand(len(x), -1, -1)
            inp = prepare_inputs(x, m_b[:, 0], m_b[:, 1], name)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "hybridcc"):
            out = forward_batch(model, name, inp).illuminant.float().cpu().numpy()
        preds.extend(out / out[:, 1:2])
    return np.asarray(preds)


@torch.inference_mode()
def eval_original_joint_ls(rgbs, masks, aligned_list, support_list, bank, imx_cm):
    ckpt = MODELS_ROOT / "baselines/lscolornet_orig.pt"
    if not ckpt.exists():
        return None
    encoder = SceneEncoder().cuda().eval()
    encoder.load_state_dict(torch.load(MODELS_ROOT / "ls_virtual/encoder.pt", map_location="cuda", weights_only=True))
    state = torch.load(ckpt, map_location="cuda", weights_only=True)
    model = JointLS(*state["dimensions"]).cuda().eval()
    model.load_state_dict(state["model"])
    cm_t = torch.from_numpy(imx_cm).cuda()
    preds = []
    for i in range(0, len(rgbs), 16):
        x, m = rgbs[i : i + 16], masks[i : i + 16]
        t = torch.from_numpy(x).permute(0, 3, 1, 2).cuda()
        tm = torch.from_numpy(m)[:, None].cuda()
        h = torch.from_numpy(np.stack([ls_hist(im, w) for im, w in zip(x, m, strict=True)])).cuda()
        desc, sem, gray = encoder(t, tm)
        u = model(h, desc, sem, gray, cm_t[None].expand(len(t), -1, -1, -1))[0].cpu().numpy()
        opt = np.stack(
            [optical_logrb(al, sup, bank) for al, sup in zip(aligned_list[i : i + 16], support_list[i : i + 16], strict=True)]
        )
        preds.extend(logrb_to_rgb(apply_optics(u, opt)))
    return np.asarray(preds)


@torch.inference_mode()
def eval_mixed_ls(model_dir: Path, rgbs, masks, aligned_list, support_list, bank):
    ckpt = model_dir / "mixed_ls.pt"
    if not ckpt.exists():
        return None
    opt_model = OpticalBankModel(bank)
    encoder = SceneEncoder().cuda().eval()
    encoder.load_state_dict(torch.load(model_dir / "encoder.pt", map_location="cuda", weights_only=True))
    payload = torch.load(ckpt, map_location="cuda", weights_only=True)
    model = MixedLSNet(*payload["dimensions"]).cuda().eval()
    model.load_state_dict(payload["model"])
    cm_t = torch.from_numpy(np.load(model_dir / "imx135_cm.npy")).float().cuda()[None]
    locus_one = camera_locus_maps(cm_t)

    rgb_preds, full_preds = [], []
    for i in range(0, len(rgbs), 16):
        t = torch.from_numpy(rgbs[i : i + 16]).permute(0, 3, 1, 2).cuda()
        tm = torch.from_numpy(masks[i : i + 16])[:, None].cuda()
        loc = locus_one.expand(len(t), -1, -1, -1)

        hist1, spread = torch_chroma_hist(t, tm)
        desc1, sem1, gray1 = encoder(t, tm)
        out1 = model.forward_rgb(hist1, desc1, sem1, gray1, spread, loc)

        hist2, spread2 = torch_chroma_hist(t.flip(-1), tm.flip(-1))
        desc2, sem2, gray2 = encoder(t.flip(-1), tm.flip(-1))
        out2 = model.forward_rgb(hist2, desc2, sem2, gray2, spread2, loc)

        rgb_uv_t = 0.5 * (out1["rgb_uv"] + out2["rgb_uv"])
        rgb_aux_t = 0.5 * (out1["rgb_aux"] + out2["rgb_aux"])
        rgb_uv_np = rgb_uv_t.cpu().numpy()
        sp_np = spread.cpu().numpy()

        opt_feats = [
            opt_model.extract_from_aligned(aligned_list[i + j], support_list[i + j], rgb_uv_np[j], float(sp_np[j]))["features"]
            for j in range(len(rgb_uv_np))
        ]
        full_uv_np = model.fuse_optics(rgb_uv_t, torch.from_numpy(np.stack(opt_feats)).cuda(), rgb_aux_t).cpu().numpy()
        rgb_preds.extend(logrb_to_rgb(rgb_uv_np))
        full_preds.extend(logrb_to_rgb(full_uv_np))
    return np.asarray(rgb_preds), np.asarray(full_preds)


@torch.inference_mode()
def eval_pico_ls(entries) -> tuple[np.ndarray, np.ndarray] | None:
    ts_path = MODELS_ROOT / "pico_ls/pico_ls.ts"
    if not ts_path.exists():
        return None
    runner = load_pico_model(MODELS_ROOT / "pico_ls", device="cuda")
    rgb_preds, full_preds = [], []
    for e in entries:
        res = runner.predict_raw(RAW / e["path"])
        rgb_preds.append(res["rgb_only"])
        full_preds.append(res["rgb"])
    return np.asarray(rgb_preds), np.asarray(full_preds)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    with np.load(MODELS_ROOT / "ls_virtual/bank.npz") as f:
        bank = dict(f)
    imx_cm = np.load(MODELS_ROOT / "ls_virtual/imx135_cm.npy").astype(np.float32)

    entries = load_real_test_sets()
    print(f"Loaded {len(entries)} real Sony IMX135 native RAWs.", flush=True)
    rgbs, masks, aligned_list, support_list = extract_all_raws(entries, bank)
    truth = np.stack([e["truth"] for e in entries])

    preds = {}
    preds.update(eval_classical(rgbs, masks))
    if (c5_p := eval_c5(rgbs)) is not None:
        preds["C5 (Pretrained)"] = c5_p

    for label, name, path in [
        ("HybridCC (4-Dataset)", "hybridcc", MODELS_ROOT / "baselines/hybridcc_4ds.pt"),
        ("CCMNet (4-Dataset)", "ccmnet", MODELS_ROOT / "baselines/ccmnet_4ds.pt"),
        ("HybridCC-Mixed", "hybridcc", MODELS_ROOT / "baselines/hybridcc_mixed.pt"),
        ("CCMNet-Mixed", "ccmnet", MODELS_ROOT / "baselines/ccmnet_mixed.pt"),
    ]:
        if (p := eval_colornet_baseline(name, path, rgbs, imx_cm)) is not None:
            preds[label] = p

    if (orig_ls := eval_original_joint_ls(rgbs, masks, aligned_list, support_list, bank, imx_cm)) is not None:
        preds["LS-ColorNet (Original)"] = orig_ls

    if (virt_res := eval_mixed_ls(MODELS_ROOT / "ls_virtual", rgbs, masks, aligned_list, support_list, bank)) is not None:
        preds["LS-Virtual (RGB-only)"] = virt_res[0]
        preds["LS-Virtual (Full)"] = virt_res[1]

    if (mix_res := eval_mixed_ls(MODELS_ROOT / "ls_mixed", rgbs, masks, aligned_list, support_list, bank)) is not None:
        preds["LS-Mixed (RGB-only)"] = mix_res[0]
        preds["LS-Mixed (Full)"] = mix_res[1]

    if (pico_res := eval_pico_ls(entries)) is not None:
        preds["Pico-LS (RGB-only)"] = pico_res[0]
        preds["Pico-LS (Full)"] = pico_res[1]

    errors = {k: angle(v, truth) for k, v in preds.items()}
    roles = np.array([e["role"] for e in entries])
    dom = np.array([e["dominant"] == 1 for e in entries])
    paths = [e["path"] for e in entries]

    summary = {}
    for split_name, mask in [
        ("field", roles == "field"),
        ("dominant", dom),
        ("lab_holdout", roles == "lab_holdout"),
        ("print_holdout", roles == "print_holdout"),
        ("all_real_204", np.ones(len(entries), dtype=bool)),
    ]:
        metrics = {
            k: dict(**summarize(err[mask]), p95=float(np.percentile(err[mask], 95)), within2=int(np.sum(err[mask] <= 2.0)), count=int(mask.sum()))
            for k, err in errors.items()
        }
        entry_out = dict(metrics=metrics)
        if split_name in ("field", "dominant"):
            groups = [(serial(p) - 1) // 24 for p, m in zip(paths, mask, strict=True) if m]
            for primary_key, field_key in [
                ("LS-Virtual (Full)", "paired_vs_ls_virtual_full"),
                ("LS-Mixed (Full)", "paired_vs_ls_mixed_full"),
            ]:
                if primary_key in errors:
                    entry_out[field_key] = {
                        k: paired(errors[primary_key][mask], errors[k][mask], groups)
                        for k in errors
                        if k != primary_key
                    }
        summary[split_name] = entry_out

    rows = [
        dict(
            path=e["path"],
            role=e["role"],
            dominant=e["dominant"],
            model=k,
            r=float(arr[i, 0]),
            g=1.0,
            b=float(arr[i, 2]),
            gt_r=float(truth[i, 0]),
            gt_b=float(truth[i, 2]),
            deg=float(errors[k][i]),
        )
        for k, arr in preds.items()
        for i, e in enumerate(entries)
    ]
    write_rows(RESULTS_ROOT / "predictions.csv", rows)
    (RESULTS_ROOT / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== REAL SONY IMX135 NATIVE RAW EVALUATION (Mean Angular Error, deg) ===")
    header = f"{'Model':<26s} | {'Field(144)':>10s} | {'Dom(29)':>8s} | {'Lab(10)':>8s} | {'Print(50)':>9s} | {'All(204)':>8s}"
    print(header)
    print("-" * len(header))
    for k in preds:
        print(
            f"{k:<26s} | "
            f"{summary['field']['metrics'][k]['mean']:9.3f}° | "
            f"{summary['dominant']['metrics'][k]['mean']:7.3f}° | "
            f"{summary['lab_holdout']['metrics'][k]['mean']:7.3f}° | "
            f"{summary['print_holdout']['metrics'][k]['mean']:8.3f}° | "
            f"{summary['all_real_204']['metrics'][k]['mean']:7.3f}°"
        )


if __name__ == "__main__":
    main()
