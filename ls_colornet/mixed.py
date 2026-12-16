"""Mixed real+virtual IMX135 LS-ColorNet: GPU histograms, upgraded RGB cues, and learned optical fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aligned import aligned_grid
from .chroma import BINS, LOW, STEP
from .context_color import PatchVotes, SceneEncoder
from .joint import shared_rgb
from .raw import read_raw
from .scene import scene_grid
from .spectral import rgb as logrb_to_rgb
from .virtual import OpticalBankModel, camera_locus_maps


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _gaussian_blur2d(x: torch.Tensor, sigma: float = 1.6) -> torch.Tensor:
    k = _gaussian_kernel1d(sigma, x.device, x.dtype)
    r = k.numel() // 2
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, kx, groups=c)
    x = F.conv2d(x, ky, groups=c)
    return x


def torch_chroma_hist(
    image: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-vectorized 6-channel masked log-chroma histogram + per-image chroma spread.

    Args:
      image: (B, 3, H, W) linear RGB tensor
      mask:  (B, 1, H, W) validity weight in [0, 1]
    Returns:
      hist:          (B, 6, 64, 64) float32
      chroma_spread: (B,) float32 weighted RMS log-chroma spread
    """
    if image.shape[-2:] != (128, 192):
        w = F.interpolate(mask, size=(128, 192), mode="area")
        x = F.interpolate(image * mask, size=(128, 192), mode="area") / w.clamp_min(1e-8)
    else:
        x = image
        w = mask

    b, _, h, ww = x.shape
    m = w[:, 0].clamp_min(0.0)
    valid = m > 0
    g = x[:, 1].clamp_min(0.0)
    # Exposure-invariant normalized green
    g_mean = (g * m).sum((1, 2), keepdim=True) / m.sum((1, 2), keepdim=True).clamp_min(1e-6)
    gn = g / g_mean.clamp_min(1e-7)

    def coords(rgb_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_c = rgb_t.clamp_min(1e-8).log()
        uv = log_c[:, [0, 2]] - log_c[:, 1:2]  # (B, 2, H, W)
        ij = torch.floor((uv - LOW) / STEP).long()
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < BINS) & (ij[:, 1] >= 0) & (ij[:, 1] < BINS)
        idx = ij[:, 0].clamp(0, BINS - 1) * BINS + ij[:, 1].clamp(0, BINS - 1)
        return idx, ok, uv

    def scatter_hist(idx: torch.Tensor, ok: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        wt = (weight * ok.to(weight.dtype)).reshape(b, -1)
        flat_idx = idx.reshape(b, -1)
        bins = torch.zeros(b, BINS * BINS, device=x.device, dtype=torch.float32)
        bins.scatter_add_(1, flat_idx, wt.float())
        bins = bins / bins.sum(1, keepdim=True).clamp_min(1e-10)
        return bins.sqrt().view(b, BINS, BINS)

    idx, ok, uv = coords(x)
    # Weighted RMS log-chroma spread (low for single-dominant-color scenes)
    m_sum = m.sum((1, 2), keepdim=True).clamp_min(1e-6)
    uv_mean = (uv * m[:, None]).sum((2, 3), keepdim=True) / m_sum[:, None]
    uv_var = (((uv - uv_mean) ** 2).sum(1) * m).sum((1, 2)) / m_sum[:, 0, 0]
    chroma_spread = uv_var.clamp_min(0.0).sqrt()

    channels = [
        scatter_hist(idx, ok, m),
        scatter_hist(idx, ok, m * gn.clamp(0.0, 8.0).pow(1.5)),
    ]

    # Top-10% brightest valid green pixels per image
    g_flat = torch.where(valid, g, torch.full_like(g, -1.0)).reshape(b, -1)
    q90 = torch.quantile(g_flat, 0.9, dim=1).view(b, 1, 1)
    bright_mask = (g >= q90) & valid
    channels.append(scatter_hist(idx, ok, m * bright_mask.to(m.dtype)))

    # 1-pixel and 4-pixel gradient edges
    for spacing in (1, 4):
        a = x[:, :, :-spacing, :-spacing]
        dx = x[:, :, :-spacing, spacing:] - a
        dy = x[:, :, spacing:, :-spacing] - a
        mw = torch.minimum(
            torch.minimum(m[:, :-spacing, :-spacing], m[:, :-spacing, spacing:]),
            m[:, spacing:, :-spacing],
        )
        edge = (dx * dx + dy * dy).clamp_min(1e-16).sqrt()
        ii, oo, _ = coords(edge)
        channels.append(scatter_hist(ii, oo, mw * edge[:, 1].clamp_min(0.0).pow(0.7)))

    # Parallel local channel-change weight
    smooth_num = _gaussian_blur2d(x * m[:, None], 1.6)
    smooth_den = _gaussian_blur2d(m[:, None], 1.6).clamp_min(1e-5)
    smooth = smooth_num / smooth_den
    delta = (x.clamp_min(1e-5).log() - smooth.clamp_min(1e-5).log()).abs()
    spread = delta.std(1, unbiased=False) / (delta.mean(1) + 0.01)
    channels.append(scatter_hist(idx, ok, m * (-5.0 * spread).exp() * gn.clamp_max(3.0)))

    return torch.stack(channels, dim=1), chroma_spread


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.GroupNorm(4, out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.GroupNorm(4, out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class MixedChromaNet(nn.Module):
    """Upgraded multi-scale residual 2D histogram network with camera locus & entropy."""

    def __init__(self):
        super().__init__()
        axis = LOW + (torch.arange(BINS) + 0.5) * STEP
        self.register_buffer(
            "grid", torch.stack(torch.meshgrid(axis, axis, indexing="ij"))
        )
        # 6 histogram channels + 1 physical camera locus heatmap + 2 UV coord planes = 9
        self.local = _ResBlock(9, 16, 1)
        self.medium = _ResBlock(16, 24, 2)
        self.coarse = _ResBlock(24, 36, 2)
        self.context = _ResBlock(36, 48, 2)
        self.score = nn.Sequential(
            nn.Conv2d(16 + 24 + 36 + 48, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )
        self.offset = nn.Conv2d(16, 2, 1)

    def forward(
        self, h: torch.Tensor, locus: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.grid.expand(len(h), -1, -1, -1)
        if locus is None:
            locus = torch.zeros(len(h), 1, BINS, BINS, device=h.device, dtype=h.dtype)
        a = self.local(torch.cat((h * 12.0, locus, pos), 1))
        b = self.medium(a)
        c = self.coarse(b)
        d = self.context(c)
        feats = torch.cat(
            [
                a,
                *[
                    F.interpolate(k, a.shape[-2:], mode="bilinear", align_corners=False)
                    for k in (b, c, d)
                ],
            ],
            dim=1,
        )
        logits = self.score(feats)[:, 0]
        flat = logits.flatten(1)
        prob_flat = flat.softmax(1)
        # Normalized spatial entropy in [0, 1] — high when histogram is ambiguous
        entropy = -(prob_flat * prob_flat.clamp_min(1e-12).log()).sum(1) / float(
            np.log(BINS * BINS)
        )
        prob = prob_flat.view_as(logits)
        point = (prob[:, None] * (pos + STEP * self.offset(a).tanh())).sum((2, 3))
        return point, entropy


class OpticalFusionHead(nn.Module):
    """Learned confidence-gated optical-RGB fusion head with bounded update."""

    def __init__(self, in_dim: int = 13, max_update: float = 0.085):
        super().__init__()
        self.max_update = max_update
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 3),  # [delta_u, delta_v, gate_logit]
        )
        # Initialize gate near physical Kalman prior (~0.22) and residual near zero
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.25]))

    def forward(
        self,
        rgb_uv: torch.Tensor,
        optic_feat: torch.Tensor,
        rgb_aux: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([optic_feat, rgb_aux], dim=1)
        out = self.net(x)
        # Base optical direction: learned blend of delta_optic (cols 0:2) & delta_pc1 (cols 2:4)
        gate = out[:, 2:3].sigmoid()
        raw_delta = gate * optic_feat[:, :2] + out[:, :2] * 0.15
        norm = raw_delta.norm(dim=1, keepdim=True).clamp_min(1e-9)
        scale = torch.clamp(self.max_update / norm, max=1.0)
        return rgb_uv + raw_delta * scale


class MixedLSNet(nn.Module):
    """Unified multi-cue RGB + calibrated dual-green lens-shading network."""

    def __init__(self, nstats: int = 26, ncontext: int = 648):
        super().__init__()
        self.chroma = MixedChromaNet()
        self.patch = PatchVotes(nstats, ncontext)
        # Camera-agnostic RGB branch fusion driven by scene uncertainty & disagreement
        self.rgb_fuse = nn.Sequential(
            nn.Linear(6, 24),
            nn.SiLU(),
            nn.Linear(24, 3),  # [res_u, res_v, blend_logit]
        )
        nn.init.zeros_(self.rgb_fuse[-1].weight)
        nn.init.zeros_(self.rgb_fuse[-1].bias)
        self.optical_fuse = OpticalFusionHead(in_dim=13, max_update=0.085)

    def forward_rgb(
        self,
        hist: torch.Tensor,
        desc: torch.Tensor,
        sem: torch.Tensor,
        gray: torch.Tensor,
        chroma_spread: torch.Tensor,
        locus: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        chroma_uv, entropy = self.chroma(hist, locus)
        patch_uv, _, _ = self.patch(desc, sem, gray)
        diff = chroma_uv - patch_uv
        gray_diff = gray - chroma_uv
        fuse_in = torch.cat(
            [diff, gray_diff, entropy[:, None], chroma_spread[:, None]], dim=1
        )
        f_out = self.rgb_fuse(fuse_in)
        alpha = f_out[:, 2:3].sigmoid()
        rgb_uv = torch.lerp(chroma_uv, patch_uv, alpha) + 0.05 * f_out[:, :2].tanh()
        rgb_aux = torch.cat(
            [diff, entropy[:, None], diff.norm(dim=1, keepdim=True)], dim=1
        )
        return dict(
            rgb_uv=rgb_uv,
            chroma_uv=chroma_uv,
            patch_uv=patch_uv,
            entropy=entropy,
            rgb_aux=rgb_aux,
        )

    def fuse_optics(
        self,
        rgb_uv: torch.Tensor,
        optic_feat: torch.Tensor,
        rgb_aux: torch.Tensor,
    ) -> torch.Tensor:
        return self.optical_fuse(rgb_uv, optic_feat, rgb_aux)


class LSColorNetRunner:
    """High-level reusable inference runner for Mixed/Virtual LS-ColorNet."""

    def __init__(self, model_dir: str | Path = "models/ls_virtual", device: str = "auto"):
        self.model_dir = Path(model_dir)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        with np.load(self.model_dir / "bank.npz") as f:
            self.bank = dict(f)
        self.opt_model = OpticalBankModel(self.bank)

        self.encoder = SceneEncoder().to(self.device).eval()
        self.encoder.load_state_dict(
            torch.load(self.model_dir / "encoder.pt", map_location=self.device, weights_only=True)
        )
        payload = torch.load(
            self.model_dir / "mixed_ls.pt", map_location=self.device, weights_only=True
        )
        self.model = MixedLSNet(*payload["dimensions"]).to(self.device).eval()
        self.model.load_state_dict(payload["model"])

        cm_t = torch.from_numpy(np.load(self.model_dir / "imx135_cm.npy")).float().to(self.device)[None]
        self.locus = camera_locus_maps(cm_t)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict_raw(self, path: str | Path) -> dict:
        """Predict camera-space illuminant `[R/G, 1, B/G]` from an uncorrected IMX135 RAW."""
        raw = read_raw(Path(path))
        image, mask = scene_grid(raw, self.bank["black"], self.bank["gain"])
        x, m = shared_rgb(image, mask)
        aligned, support = aligned_grid(raw, self.bank["black"])

        t_img = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float().to(self.device)
        t_msk = torch.from_numpy(np.ascontiguousarray(m))[None, None].float().to(self.device)
        t_imgs = torch.cat([t_img, t_img.flip(-1)], dim=0)
        t_msks = torch.cat([t_msk, t_msk.flip(-1)], dim=0)

        hist, spread = torch_chroma_hist(t_imgs, t_msks)
        desc, sem, gray = self.encoder(t_imgs, t_msks)
        out = self.model.forward_rgb(hist, desc, sem, gray, spread, self.locus.expand(2, -1, -1, -1))
        rgb_uv_t = out["rgb_uv"].mean(0, keepdim=True)
        rgb_aux_t = out["rgb_aux"].mean(0, keepdim=True)
        rgb_uv = rgb_uv_t[0].cpu().numpy()

        opt_info = self.opt_model.extract_from_aligned(
            aligned, support, rgb_uv, float(spread[0].cpu())
        )
        opt_feat = torch.from_numpy(opt_info["features"])[None].to(self.device)
        final_uv = self.model.fuse_optics(rgb_uv_t, opt_feat, rgb_aux_t)[0].cpu().numpy()
        return dict(
            rgb=logrb_to_rgb(final_uv).tolist(),
            rgb_only=logrb_to_rgb(rgb_uv).tolist(),
            optical_only=logrb_to_rgb(opt_info["optic_uv"]).tolist(),
            valid_fraction=float(support.mean()),
        )


def load_ls_model(
    model_dir: str | Path = "models/ls_virtual",
    device: str = "auto",
) -> LSColorNetRunner:
    """Load a reusable LS-ColorNet (Virtual / Mixed) inference runner."""
    return LSColorNetRunner(model_dir=model_dir, device=device)


@torch.inference_mode()
def predict_mixed_raw(directory: Path, path: str | Path, device: str = "cpu") -> dict:
    """Single-frame IMX135 native RAW prediction using a trained MixedLSNet."""
    return LSColorNetRunner(model_dir=directory, device=device).predict_raw(path)
