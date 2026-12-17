"""Core unit tests for LS-ColorNet (virtual synthesis, GPU histograms, MixedLSNet, optics, utils)."""

from pathlib import Path

import numpy as np
import torch

from ls_colornet import (
    CompactModel,
    MixedLSNet,
    OpticalBankModel,
    camera_locus_maps,
    load_ls_model,
    sensor_transfer_matrices,
    torch_chroma_hist,
)
from ls_colornet.chroma import chroma_hist
from ls_colornet.eval_utils import angular_loss, capture_roles, paired, summarize
from ls_colornet.virtual import synthesize_procedural_batch


def test_sensor_transfer_preserves_neutral_and_positive():
    base = np.array([[0.55, 0.35, 0.10], [0.20, 0.70, 0.10], [0.05, 0.25, 0.70]])
    src_cm = np.stack([base * 1.05, base])[None]
    dst_cm = np.stack(
        [
            base * np.array([1.1, 1.0, 0.8])[:, None],
            base * np.array([1.05, 1.0, 0.75])[:, None],
        ]
    )
    src_wp = np.array([[0.62, 1.0, 0.78]])
    t_mats, dst_wp = sensor_transfer_matrices(src_cm, src_wp, dst_cm)
    assert t_mats.shape == (1, 3, 3)
    assert np.all(dst_wp > 0)
    assert np.isclose(dst_wp[0, 1], 1.0)
    mapped = t_mats[0] @ src_wp[0]
    np.testing.assert_allclose(mapped / mapped[1], dst_wp[0], atol=1e-5)


def test_camera_locus_maps_shape_and_range():
    cm_path = Path("models/ls_virtual/imx135_cm.npy")
    if not cm_path.exists():
        return
    cm = torch.from_numpy(np.load(cm_path)).float()[None]
    loc = camera_locus_maps(cm)
    assert loc.shape == (1, 1, 64, 64)
    assert float(loc.min()) >= 0.0 and float(loc.max()) <= 1.0
    assert float(loc.max()) > 0.9


def test_torch_chroma_hist_matches_cpu():
    rng = np.random.default_rng(12)
    locus = np.array([[0.55, 1.0, 0.65], [0.90, 1.0, 0.40]], dtype=np.float32)
    x, m, _ = synthesize_procedural_batch(2, 128, 192, locus, rng, device="cpu")
    h_torch, spread = torch_chroma_hist(x, m)
    assert h_torch.shape == (2, 6, 64, 64)
    assert spread.shape == (2,)
    assert torch.isfinite(h_torch).all() and (spread >= 0).all()
    h_cpu = chroma_hist(x[0].permute(1, 2, 0).numpy(), m[0, 0].numpy())
    np.testing.assert_allclose(h_torch[0].numpy(), h_cpu, atol=2e-3)


def test_optical_bank_and_mixed_lsnet_bounded():
    bank_path = Path("models/ls_virtual/bank.npz")
    if not bank_path.exists():
        return
    with np.load(bank_path) as z:
        bank = dict(z)
    opt = OpticalBankModel(bank)
    corr = float(np.corrcoef(opt.pc_scores[:, 0], opt.log_wp[:, 0])[0, 1])
    assert corr > 0.98

    rng = np.random.default_rng(3)
    gt_uv = bank["log_wp"][:4]
    prior_uv = gt_uv + rng.normal(0.0, 0.05, size=gt_uv.shape)
    optic_uv, feats = opt.synthesize_virtual_features(
        gt_uv, prior_uv, np.full(4, 0.15), rng
    )
    assert optic_uv.shape == (4, 2)
    assert feats.shape == (4, 9)
    assert np.isfinite(feats).all()

    net = MixedLSNet(26, 648).eval()
    h = torch.rand(4, 6, 64, 64) * 0.02
    desc = torch.randn(4, 26, 6, 8)
    sem = torch.randn(4, 648, 6, 8)
    gray = torch.zeros(4, 2)
    spread = torch.full((4,), 0.15)
    out = net.forward_rgb(h, desc, sem, gray, spread)
    fused = net.fuse_optics(out["rgb_uv"], torch.from_numpy(feats), out["rgb_aux"])
    delta = (fused - out["rgb_uv"]).norm(dim=1)
    assert (delta <= net.optical_fuse.max_update + 1e-5).all()


def test_eval_utils_and_model_loaders():
    a = torch.tensor([[1.0, 1.0, 1.0], [0.5, 1.0, 0.7]])
    assert float(angular_loss(a, a)) < 1e-6

    s = summarize(np.array([1.0, 2.0, 3.0, 4.0]))
    assert s["mean"] == 2.5 and s["max"] == 4.0

    p = paired(np.array([1.0, 1.0, 2.0, 2.0]), np.array([2.0, 2.0, 3.0, 3.0]), [0, 0, 1, 1], draws=500)
    assert p["mean_delta"] == -1.0 and p["wins"] == 4

    roles = capture_roles(["field_3_cameras/a_001.plain16", "lab_realscene/b_011.plain16", "lab_printouts/c_251.plain16"])
    assert list(roles) == ["field", "lab_holdout", "print_holdout"]

    if Path("models/ls_virtual/mixed_ls.pt").is_file():
        runner = load_ls_model("models/ls_virtual", device="cpu")
        assert runner.num_parameters > 100_000
    if Path("models/compact_fast/compact.ts").is_file():
        compact = CompactModel("models/compact_fast", device="cpu")
        assert len(compact.names) == 10


def test_pico_ls_core_and_torchscript():
    from ls_colornet import PicoLSNet, load_pico_model

    net = PicoLSNet().eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert 20_000 < n_params < 35_000

    img = torch.rand(2, 3, 72, 96)
    msk = torch.ones(2, 1, 72, 96)
    loc = torch.rand(2, 1, 32, 32)
    rgb_uv, c_uv, s_uv, sp, aux, logits = net.forward_rgb(img, msk, loc)
    assert rgb_uv.shape == (2, 2) and c_uv.shape == (2, 2) and s_uv.shape == (2, 2)
    assert logits.shape == (2, 1024)
    fused = net.fuse_optics(rgb_uv, torch.randn(2, 9) * 0.2, aux)
    delta = (fused - rgb_uv).norm(dim=1)
    assert (delta <= net.optical_fuse.max_update + 1e-5).all()

    if Path("models/pico_ls/pico_ls.ts").is_file():
        runner = load_pico_model("models/pico_ls", device="cpu")
        assert runner.graph is not None
