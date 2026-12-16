"""Physics-based virtual Sony IMX135 scene & dual-green lens-shading synthesizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from .spectral import angle, continuous_rgb, physical_rgb, rgb, spatial_cost

XYZ_A = np.array([1.09850, 1.0, 0.35585], dtype=np.float64)
XYZ_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def _planck_spd(wl_nm: np.ndarray, cct: float) -> np.ndarray:
    """Relative Planckian blackbody SPD at wavelengths wl_nm (nm)."""
    wl_m = wl_nm.astype(np.float64) * 1e-9
    c2 = 1.4388e-2
    x = np.clip(c2 / (wl_m * cct), 1e-6, 500.0)
    spd = (wl_m ** -5) / np.expm1(x)
    return spd / np.max(spd)


def imx135_locus_wps(info_dir: Path, bank: dict[str, np.ndarray]) -> np.ndarray:
    """Compute physical IMX135 illuminant locus (R/G, 1, B/G) from CSS + lamp bank.

    Uses only factory calibration files (sr_sonyimx135.mat, light_source_spds.mat,
    reference_wps_ccms_sonyimx135.mat) — zero real test scenes.
    """
    s = loadmat(info_dir / "sr_sonyimx135.mat", simplify_cells=True)["data"]
    wl = s[:, 0].astype(np.float64)
    # Columns: [wl, Gr, R, B, Gb] -> [R, (Gr+Gb)/2, B]
    q = np.column_stack((s[:, 2], s[:, [1, 4]].mean(1), s[:, 3])).astype(np.float64)

    # Calibrate channel scale factors against IE_D65 reference white point.
    spds = loadmat(info_dir / "light_source_spds.mat", simplify_cells=True)
    d65_idx = int(np.flatnonzero(bank["names"] == "IE_D65")[0])
    d65_wp = np.insert(np.exp(bank["log_wp"][d65_idx]), 1, 1.0)
    d65_spd = np.interp(wl, spds["wl"], spds["IE_D65"])
    raw_d65 = d65_spd @ q
    scale = d65_wp / (raw_d65 / raw_d65[1])

    wps = []
    # Uniform in mireds (1e6 / CCT) from 2500 K to 9500 K (chromatically balanced
    # across tungsten, fluorescent, daylight, and shade without ultra-blue skew).
    mireds = np.linspace(1e6 / 9500.0, 1e6 / 2500.0, 120)
    for mired in mireds:
        cct = float(1e6 / mired)
        resp = (_planck_spd(wl, cct) @ q) * scale
        wps.append(resp / resp[1])
    # Include all 10 calibrated lamps
    lamp_wps = rgb(bank["log_wp"])
    wps.extend(lamp_wps)
    return np.asarray(wps, dtype=np.float32)


def camera_locus_maps(
    cm: torch.Tensor,
    bins: int = 64,
    low: float = -2.5,
    step: float = 0.0625,
    sigma: float = 0.14,
) -> torch.Tensor:
    """Compute per-sample 64x64 physical illuminant locus heatmap from (cm1, cm2).

    Maps CIE Planckian/A-D65 XYZ white points through each camera's interpolated
    (cm1=A, cm2=D65) matrices onto the log-chroma grid. Works for any camera
    (both real multi-camera training images and virtual/real IMX135).
    Returns: (B, 1, bins, bins) float32 tensor in [0, 1].
    """
    device = cm.device
    # Standard CIE XYZ white points along 2500K..10000K (16 anchors, A->D65->cool)
    t_vals = torch.linspace(0.0, 1.0, 16, device=device, dtype=torch.float32)
    # Approximate Planckian chromaticity path in XYZ (Y=1) from 2600K to 9500K
    # Using exact CIE xy for 2600K..9500K
    xy = torch.tensor(
        [
            [0.4682, 0.4123],  # 2600K
            [0.4476, 0.4074],  # 2856K (Ill A)
            [0.4300, 0.4017],  # 3100K
            [0.4053, 0.3907],  # 3500K
            [0.3804, 0.3768],  # 4000K
            [0.3608, 0.3636],  # 4500K
            [0.3457, 0.3585],  # 5000K (D50)
            [0.3324, 0.3474],  # 5500K
            [0.3217, 0.3378],  # 6000K
            [0.3127, 0.3290],  # 6504K (D65)
            [0.3054, 0.3216],  # 7000K
            [0.2997, 0.3155],  # 7500K
            [0.2952, 0.3104],  # 8000K
            [0.2915, 0.3061],  # 8500K
            [0.2885, 0.3025],  # 9000K
            [0.2859, 0.2994],  # 9500K
        ],
        device=device,
        dtype=torch.float32,
    )
    xyz = torch.stack([xy[:, 0] / xy[:, 1], torch.ones_like(xy[:, 0]), (1.0 - xy[:, 0] - xy[:, 1]) / xy[:, 1]], dim=-1)  # (16, 3)
    # Interpolation weight lam in [0, 1]: 0 at Ill A (idx 1), 1 at D65 (idx 9)
    lam = ((t_vals - (1.0 / 15.0)) / (8.0 / 15.0)).clamp(0.0, 1.0)  # (16,)

    # Interpolate camera matrices: (B, 16, 3, 3)
    m_interp = (1.0 - lam[None, :, None, None]) * cm[:, 0:1] + lam[None, :, None, None] * cm[:, 1:2]
    cam_wp = torch.einsum("bkij,kj->bki", m_interp, xyz).clamp_min(1e-5)  # (B, 16, 3)
    locus_uv = cam_wp[:, :, [0, 2]].log() - cam_wp[:, :, 1:2].log()  # (B, 16, 2)

    axis = low + (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) * step
    gu, gv = torch.meshgrid(axis, axis, indexing="ij")  # (64, 64)
    du = gu[None, None, :, :] - locus_uv[:, :, 0, None, None]  # (B, 16, 64, 64)
    dv = gv[None, None, :, :] - locus_uv[:, :, 1, None, None]
    d2 = (du * du + dv * dv).amin(dim=1, keepdim=True)  # (B, 1, 64, 64)
    return torch.exp(-0.5 * d2 / (sigma * sigma))


def sensor_transfer_matrices(
    src_cm: np.ndarray,
    src_wp: np.ndarray,
    dst_cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample 3x3 linear RGB transfer M_dst @ inv(M_src) and mapped white point.

    Uses DNG-style A/D65 matrix interpolation based on each source sample's white point.
    """
    src_cm = np.asarray(src_cm, dtype=np.float64)  # (N, 2, 3, 3)
    src_wp = np.asarray(src_wp, dtype=np.float64)  # (N, 3)
    dst_cm = np.asarray(dst_cm, dtype=np.float64)  # (2, 3, 3)

    # Project source white point log(R/B) onto each camera's [A, D65] segment.
    wa = np.einsum("nij,j->ni", src_cm[:, 0], XYZ_A)
    wd = np.einsum("nij,j->ni", src_cm[:, 1], XYZ_D65)
    rb_a = np.log(np.clip(wa[:, 0] / wa[:, 2], 1e-4, 1e4))
    rb_d = np.log(np.clip(wd[:, 0] / wd[:, 2], 1e-4, 1e4))
    rb_s = np.log(np.clip(src_wp[:, 0] / src_wp[:, 2], 1e-4, 1e4))
    lam = np.clip((rb_s - rb_a) / np.where(np.abs(rb_d - rb_a) > 1e-6, rb_d - rb_a, 1.0), 0.0, 1.0)

    ms = (1.0 - lam[:, None, None]) * src_cm[:, 0] + lam[:, None, None] * src_cm[:, 1]
    mt = (1.0 - lam[:, None, None]) * dst_cm[None, 0] + lam[:, None, None] * dst_cm[None, 1]
    t_mat = mt @ np.linalg.inv(ms)  # (N, 3, 3)

    dst_wp = np.einsum("nij,nj->ni", t_mat, src_wp)
    dst_wp = np.clip(dst_wp, 1e-5, None)
    dst_wp = dst_wp / dst_wp[:, 1:2]
    return t_mat.astype(np.float32), dst_wp.astype(np.float32)


class OpticalBankModel:
    """Analytical & PCA model of IMX135 dual-green log(Gr/Gb) lens shading.

    Supports both:
      1. Feature extraction on real IMX135 aligned Bayer grids (`extract_features`),
      2. Physics-based virtual log(Gr/Gb) synthesis for arbitrary virtual illuminants
         (`synthesize_features`) so the RGB-Optics fusion head can be trained end-to-end.
    """

    def __init__(self, bank: dict[str, np.ndarray]):
        self.bank = bank
        self.templates = np.asarray(bank["template"], dtype=np.float64)  # (10, 72, 96)
        self.mask = np.asarray(bank["mask"][0], dtype=np.float64)  # (72, 96)
        self.log_wp = np.asarray(bank["log_wp"], dtype=np.float64)  # (10, 2)
        self.names = bank["names"]

        h, w = self.mask.shape
        yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        self.center_region = (xx**2 + yy**2) <= 0.5**2
        self.edge_region = ~self.center_region

        # Pairwise angular separation between lamps (for cost_gap >= 3 deg)
        lamp_rgb = rgb(self.log_wp)
        self.lamp_angles = np.zeros((len(lamp_rgb), len(lamp_rgb)), dtype=np.float64)
        for i in range(len(lamp_rgb)):
            self.lamp_angles[i] = angle(lamp_rgb[i : i + 1], lamp_rgb)

        # Weighted PCA of centered inter-lamp spatial templates
        wt = self.mask / np.maximum(self.mask.sum(), 1e-12)
        centered = self.templates - (self.templates * wt).sum((1, 2), keepdims=True)
        self.mean_template = centered.mean(0)  # (72, 96)
        resid = centered - self.mean_template[None]
        mat = (resid * np.sqrt(wt)[None]).reshape(len(self.templates), -1)
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        # Keep top 3 spatial basis modes (PC1 = 98.26%, PC2 = 0.86%, PC3 = 0.34%)
        self.pc_scores = u[:, :3] * s[:3]  # (10, 3)
        self.pc_maps = (vt[:3] / np.sqrt(np.maximum(wt.ravel(), 1e-12))[None]).reshape(3, h, w)
        self.pc_maps[:, self.mask <= 0] = 0.0

        # Ensure PC1 sign increases with log(R/G)
        if np.corrcoef(self.pc_scores[:, 0], self.log_wp[:, 0])[0, 1] < 0:
            self.pc_scores[:, 0] *= -1.0
            self.pc_maps[0] *= -1.0

        # Fit linear map: log_wp -> PC1 score, and PC1 score -> log_wp (continuous rank-1 estimator)
        x_wp = np.column_stack([self.log_wp, np.ones(len(self.log_wp))])
        self.wp_to_pc1 = np.linalg.lstsq(x_wp, self.pc_scores[:, 0], rcond=None)[0]  # (3,)
        x_pc1 = np.column_stack([self.pc_scores[:, 0], np.ones(len(self.log_wp))])
        self.pc1_to_wp = np.linalg.lstsq(x_pc1, self.log_wp, rcond=None)[0]  # (2, 2)
        self.pc23_std = self.pc_scores[:, 1:3].std(0)  # (2,)

    def _pc1_project(self, obs_log_grgb: np.ndarray, weight: np.ndarray) -> float:
        """Huber-robust weighted projection of observed log(Gr/Gb) onto PC1."""
        wt = weight / np.maximum(weight.sum(), 1e-12)
        y = obs_log_grgb - self.mean_template
        pc1 = self.pc_maps[0]
        # Iterative robust offset + slope fit: y ≈ a * pc1 + b
        b = float((y * wt).sum())
        a = 0.0
        for _ in range(4):
            res = y - (a * pc1 + b)
            rw = wt / np.maximum(0.005, np.abs(res))
            rw = rw / np.maximum(rw.sum(), 1e-12)
            p_mean = float((pc1 * rw).sum())
            y_mean = float((y * rw).sum())
            dp = pc1 - p_mean
            denom = float((rw * dp * dp).sum())
            if denom > 1e-12:
                a = float((rw * dp * (y - y_mean)).sum() / denom)
            b = y_mean - a * p_mean
        return a

    def extract_from_aligned(
        self,
        aligned: np.ndarray,
        coverage: np.ndarray,
        prior_uv: np.ndarray,
        chroma_spread: float,
    ) -> dict[str, np.ndarray | float]:
        """Extract calibrated optical white point + confidence features from a 4x72x96 aligned grid."""
        prior_uv = np.asarray(prior_uv, dtype=np.float64).reshape(2)
        cov = np.asarray(coverage[0], dtype=np.float64)
        mask = cov * self.mask
        gb = np.maximum(aligned[2].astype(np.float64), 0.0)
        weight = mask * (gb ** 0.7)
        if not np.any(weight > 0):
            return dict(
                optic_uv=prior_uv.astype(np.float32),
                pc1_uv=prior_uv.astype(np.float32),
                features=np.zeros(9, dtype=np.float32),
            )

        cost = spatial_cost(aligned, coverage, self.bank)
        colors = prior_uv.reshape(1, 2)
        optic_uv = 0.5 * (
            physical_rgb(cost, colors, self.bank)
            + continuous_rgb(aligned, coverage, cost, colors, self.bank)
        )

        obs_grgb = np.log(
            np.maximum(aligned[1].astype(np.float64), 1e-12)
            / np.maximum(aligned[2].astype(np.float64), 1e-12)
        )
        pc1_score = self._pc1_project(obs_grgb, weight)
        pc1_uv = np.array([pc1_score, 1.0]) @ self.pc1_to_wp

        best_i = int(np.argmin(cost))
        alt = np.flatnonzero(self.lamp_angles[best_i] >= 3.0)
        cost_gap = float(cost[alt].min() - cost[best_i]) if len(alt) else 0.0
        min_cost = float(cost[best_i])

        valid_m = self.mask > 0
        cov_center = float(cov[valid_m & self.center_region].mean())
        cov_edge = float(cov[valid_m & self.edge_region].mean())

        delta_optic = optic_uv - prior_uv
        delta_pc1 = pc1_uv - prior_uv

        # 9-D normalized optical evidence & confidence vector
        feat = np.array(
            [
                delta_optic[0],
                delta_optic[1],
                delta_pc1[0],
                delta_pc1[1],
                np.log1p(max(cost_gap, 0.0)),
                np.log1p(max(min_cost, 0.0)),
                cov_center,
                cov_edge,
                float(chroma_spread),
            ],
            dtype=np.float32,
        )
        return dict(
            optic_uv=optic_uv.astype(np.float32),
            pc1_uv=pc1_uv.astype(np.float32),
            features=feat,
        )

    def synthesize_virtual_features(
        self,
        gt_uv: np.ndarray,
        prior_uv: np.ndarray,
        chroma_spread: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized synthesis of physically realistic IMX135 optical features for training.

        Simulates:
          - Calibrated PC1 + PC2/3 spatial template response to `gt_uv`
          - Realistic spatial coverage variation (including edge-occluded / low-coverage cases)
          - Scene-material spectral crosstalk & sensor noise
          - Occasional optical misspecification/outliers so the fusion gate learns safe bounding
        Returns:
          optic_uv: (N, 2)
          features: (N, 9) matching `extract_from_aligned`
        """
        gt_uv = np.asarray(gt_uv, dtype=np.float64)
        prior_uv = np.asarray(prior_uv, dtype=np.float64)
        chroma_spread = np.asarray(chroma_spread, dtype=np.float64)
        n = len(gt_uv)

        # Predict physical PC1 score from ground-truth log_wp
        pc1_true = gt_uv[:, 0] * self.wp_to_pc1[0] + gt_uv[:, 1] * self.wp_to_pc1[1] + self.wp_to_pc1[2]

        # Simulate realistic center/edge coverage
        cov_center = np.clip(rng.beta(4.0, 1.2, size=n), 0.05, 1.0)
        cov_edge = np.clip(rng.beta(3.0, 1.5, size=n), 0.01, 1.0)
        # 10% hard low-edge-coverage cases (like printout 251)
        low_edge = rng.random(n) < 0.10
        cov_edge[low_edge] = rng.uniform(0.01, 0.12, size=int(low_edge.sum()))

        # Optical measurement noise scales inversely with edge coverage
        cov_factor = 1.0 / np.sqrt(np.clip(cov_edge * cov_center, 0.02, 1.0))
        base_sigma = rng.uniform(0.00025, 0.0012, size=n) * cov_factor
        # 10% outlier / strong material-crosstalk scenes where optical signal is biased
        outlier = rng.random(n) < 0.10
        pc1_noise = rng.normal(0.0, base_sigma)
        pc1_noise[outlier] += rng.normal(0.0, 0.0035, size=int(outlier.sum()))
        pc1_obs = pc1_true + pc1_noise

        # Continuous PC1 white-point estimate
        pc1_uv = np.column_stack([pc1_obs, np.ones(n)]) @ self.pc1_to_wp
        # Add realistic B/G orthogonal uncertainty (since PC1 mainly constrains R/G)
        pc1_uv[:, 1] += rng.normal(0.0, 0.035, size=n)

        # Simulate 10-lamp spatial cost matching + prior-conditioned optical_logrb
        pc1_lamps = self.pc_scores[:, 0]  # (10,)
        # Cost ~ (pc1_obs - pc1_lamp)^2 * scale + baseline noise floor
        noise_floor = (base_sigma ** 2) * 0.5e6 + rng.uniform(0.3, 2.5, size=n)
        lamp_costs = ((pc1_obs[:, None] - pc1_lamps[None, :]) ** 2) * 1.6e6 + noise_floor[:, None]
        lamp_costs += rng.uniform(0.0, 0.8, size=lamp_costs.shape)

        # Softmax posterior combining spatial cost and RGB prior (matching physical_rgb)
        prior_dist = np.mean(((prior_uv[:, None, :] - self.log_wp[None, :, :]) / 0.24) ** 2, axis=2)
        logits = -lamp_costs - 0.5 * prior_dist
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        optic_uv = probs @ self.log_wp

        best_i = np.argmin(lamp_costs, axis=1)
        min_cost = lamp_costs[np.arange(n), best_i]
        cost_gap = np.zeros(n, dtype=np.float64)
        for i in range(n):
            alt = np.flatnonzero(self.lamp_angles[best_i[i]] >= 3.0)
            if len(alt):
                cost_gap[i] = max(0.0, float(lamp_costs[i, alt].min() - min_cost[i]))

        delta_optic = optic_uv - prior_uv
        delta_pc1 = pc1_uv - prior_uv

        feat = np.column_stack(
            [
                delta_optic[:, 0],
                delta_optic[:, 1],
                delta_pc1[:, 0],
                delta_pc1[:, 1],
                np.log1p(cost_gap),
                np.log1p(np.maximum(min_cost, 0.0)),
                cov_center,
                cov_edge,
                chroma_spread,
            ]
        ).astype(np.float32)
        return optic_uv.astype(np.float32), feat


def synthesize_procedural_batch(
    batch_size: int,
    h: int,
    w: int,
    locus_wps: np.ndarray,
    rng: np.random.Generator,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate purely synthetic virtual IMX135 linear RGB scenes (no real photographs).

    Creates diverse multi-surface, gradient, and single-dominant-color scenes with
    physically plausible reflectances illuminated by IMX135-locus illuminants.
    """
    imgs = np.zeros((batch_size, 3, h, w), dtype=np.float32)
    masks = np.ones((batch_size, 1, h, w), dtype=np.float32)
    wps = np.zeros((batch_size, 3), dtype=np.float32)

    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    for i in range(batch_size):
        # Sample virtual IMX135 illuminant from physical locus + mild off-locus tint
        base_wp = locus_wps[rng.integers(len(locus_wps))].copy()
        jitter = np.exp(rng.normal(0.0, [0.04, 0.0, 0.04]))
        wp = base_wp * jitter
        wp = wp / wp[1]
        wps[i] = wp

        # Build canonical reflectance field: background + 1..6 colored regions + neutral/highlight patches
        # 30% single-dominant-color hard scenes, 70% multi-surface scenes
        dominant = rng.random() < 0.30
        n_regions = 1 if dominant else int(rng.integers(3, 9))
        # Soft Voronoi / smooth spatial regions
        cx = rng.uniform(-1.0, 1.0, size=n_regions)
        cy = rng.uniform(-1.0, 1.0, size=n_regions)
        # Canonical reflectance log-chroma centered near neutral with realistic saturation
        sigma_c = 0.35 if dominant else 0.45
        refl_uv = rng.normal(0.0, sigma_c, size=(n_regions, 2)).clip(-1.1, 1.1)
        if not dominant:
            # Ensure at least one near-neutral surface in multi-surface scenes
            refl_uv[0] *= 0.15
        refl_g = rng.uniform(0.15, 0.85, size=n_regions)
        refl_rgb = np.column_stack(
            [np.exp(refl_uv[:, 0]) * refl_g, refl_g, np.exp(refl_uv[:, 1]) * refl_g]
        )

        if n_regions == 1:
            field = np.broadcast_to(refl_rgb[0, :, None, None], (3, h, w)).copy()
        else:
            d2 = (xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2
            sharp = rng.uniform(8.0, 30.0)
            logits = -sharp * d2
            logits -= logits.max(axis=0, keepdims=True)
            weights = np.exp(logits)
            weights /= weights.sum(axis=0, keepdims=True)
            field = np.einsum("khw,kc->chw", weights, refl_rgb)

        # Add smooth shading gradient (Lambertian illumination falloff)
        gx, gy = rng.uniform(-0.35, 0.35, size=2)
        shading = np.clip(1.0 + gx * xx + gy * yy, 0.25, 1.8)
        field = field * shading[None]

        # Multiply by virtual illuminant and normalize peak
        img = field * wp[:, None, None]
        img *= rng.uniform(0.6, 1.0) / max(float(img.max()), 1e-6)
        imgs[i] = np.clip(img, 1e-6, 1.0)

    return (
        torch.from_numpy(imgs).to(device),
        torch.from_numpy(masks).to(device),
        torch.from_numpy(wps).to(device),
    )
