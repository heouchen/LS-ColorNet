"""PicoLSNet: Ultra-fast (<50K params, ~20M FLOPs) end-to-end Bayer + Dual-Green LS-ColorNet.

Inspired by PicoCC's depthwise-separable 32x32 histogram + micro spatial architecture,
combined with single-pass integer Bayer RAW pooling and GPU-native vectorized dual-green
(Gr/Gb) optical solving — exportable as a single TorchScript file (`pico_ls.ts`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .raw import WHITE, read_raw
from .virtual import OpticalBankModel

PICO_BINS = 32
PICO_LOW = -2.5
PICO_STEP = 0.125


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(2.5 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


class FastBayerPool(nn.Module):
    """Single-pass integer Bayer RAW pooling directly to aligned (4, 72, 96) & RGB (1, 3, 72, 96).

    Processes a native Sony IMX135 `uint16[2448, 3264]` GRBG frame in a single int16/int32
    pass on GPU or CPU, avoiding redundant float32 full-frame allocations and resize passes.
    """

    def __init__(self, black: np.ndarray, gain: np.ndarray):
        super().__init__()
        b_arr = np.asarray(black, dtype=np.float32)
        low_i = np.floor(b_arr + 3.0).astype(np.int16)
        high_i = np.ceil(b_arr + 0.98 * (float(WHITE) - b_arr)).astype(np.int16)
        self.register_buffer("black_i", torch.from_numpy(np.rint(b_arr).astype(np.int16)))
        self.register_buffer("low_i", torch.from_numpy(low_i))
        self.register_buffer("high_i", torch.from_numpy(high_i))
        # Common lens gain at native (72, 96) -> 3-channel RGB gain [R, (Gr+Gb)/2, B]
        g_t = torch.from_numpy(np.asarray(gain, dtype=np.float32))  # (4, 72, 96)
        rgb_gain = torch.stack([g_t[0], 0.5 * (g_t[1] + g_t[2]), g_t[3]], dim=0)[None]  # (1, 3, 72, 96)
        self.register_buffer("rgb_gain", rgb_gain)

    def forward(
        self, raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Input: uint16 [2448, 3264] GRBG Bayer frame.

        Returns:
          rgb:      (1, 3, 72, 96) normalized linear RGB
          mask:     (1, 1, 72, 96) valid fraction in [0, 1]
          aligned:  (4, 72, 96) co-located [R, Gr, Gb, B]
          support:  (1, 72, 96) valid fraction in [0, 1]
        """
        # 10-bit RAW fits in int16 (0..1023), halving memory bandwidth vs float32
        x16 = raw.to(torch.int16)
        r = x16[0::2, 1::2]
        gr = x16[0::2, 0::2]
        gb = x16[1::2, 1::2]
        b = x16[1::2, 0::2]

        ok = (
            (r > self.low_i[0])
            & (r < self.high_i[0])
            & (gr > self.low_i[1])
            & (gr < self.high_i[1])
            & (gb > self.low_i[2])
            & (gb < self.high_i[2])
            & (b > self.low_i[3])
            & (b < self.high_i[3])
        )
        valid4 = torch.zeros_like(ok)
        valid4[:-1, :-1] = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
        v4 = valid4.to(torch.int16)

        # Subtract black level in int16 (zeroing invalid quads directly)
        r = (r - self.black_i[0]).clamp_min(0)
        gr = (gr - self.black_i[1]).clamp_min(0)
        gb = (gb - self.black_i[2]).clamp_min(0)
        b = (b - self.black_i[3]).clamp_min(0)

        # Co-located integer sums at Gb location (scaled by 2, 4, 1, 2 to stay exact in int16!)
        sr = torch.zeros_like(r)
        sgr = torch.zeros_like(gr)
        sgb = torch.zeros_like(gb)
        sb = torch.zeros_like(b)
        sr[:-1, :-1] = (r[:-1, :-1] + r[1:, :-1]) * v4[:-1, :-1]
        sgr[:-1, :-1] = (gr[:-1, :-1] + gr[1:, :-1] + gr[:-1, 1:] + gr[1:, 1:]) * v4[:-1, :-1]
        sgb[:-1, :-1] = gb[:-1, :-1] * v4[:-1, :-1]
        sb[:-1, :-1] = (b[:-1, :-1] + b[:-1, 1:]) * v4[:-1, :-1]

        # Single integer 17x17 block sum -> (72, 96)
        count72 = v4.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32)
        denom = count72.clamp_min(1.0)
        ar = sr.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (2.0 * denom)
        agr = sgr.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (4.0 * denom)
        agb = sgb.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / denom
        ab = sb.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (2.0 * denom)

        aligned = torch.stack([ar, agr, agb, ab], dim=0)  # (4, 72, 96)
        support = (count72 / 289.0)[None]  # (1, 72, 96)

        # Derive gain-corrected linear RGB directly from aligned (zero extra full-frame pass!)
        rgb_lin = torch.stack([ar, 0.5 * (agr + agb), ab], dim=0)[None] * self.rgb_gain
        mask = support[None]  # (1, 1, 72, 96)
        rgb_lin = torch.where(mask > 0.0, rgb_lin, torch.zeros_like(rgb_lin))
        rgb_norm = rgb_lin / rgb_lin.amax().clamp_min(1e-6)
        return rgb_norm, mask, aligned, support


def torch_chroma_hist_32(
    image: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ultra-fast 6-channel 32x32 masked log-chroma histogram + chroma spread (TorchScript-safe)."""
    if image.shape[-2:] != (72, 96):
        w = F.interpolate(mask, size=(72, 96), mode="area")
        x = F.interpolate(image * mask, size=(72, 96), mode="area") / w.clamp_min(1e-8)
    else:
        x = image
        w = mask

    b = x.shape[0]
    m = w[:, 0].clamp_min(0.0)
    valid = m > 0.0
    g = x[:, 1].clamp_min(0.0)
    g_mean = (g * m).sum(dim=(1, 2), keepdim=True) / m.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    gn = g / g_mean.clamp_min(1e-7)

    # Coordinate helper inline for TorchScript compatibility
    log_c = x.clamp_min(1e-8).log()
    uv = log_c[:, [0, 2]] - log_c[:, 1:2]
    ij = torch.floor((uv + 2.5) / 0.125).to(torch.long)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < 32) & (ij[:, 1] >= 0) & (ij[:, 1] < 32)
    idx = ij[:, 0].clamp(0, 31) * 32 + ij[:, 1].clamp(0, 31)

    m_sum = m.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    uv_mean = (uv * m[:, None]).sum(dim=(2, 3), keepdim=True) / m_sum[:, None]
    uv_var = (((uv - uv_mean) ** 2).sum(dim=1) * m).sum(dim=(1, 2)) / m_sum[:, 0, 0]
    chroma_spread = uv_var.clamp_min(0.0).sqrt()

    flat_idx = idx.reshape(b, -1)
    okf = ok.to(torch.float32)

    # Ch 0: uniform
    wt0 = (m * okf).reshape(b, -1)
    b0 = torch.zeros(b, 1024, device=x.device, dtype=torch.float32)
    b0.scatter_add_(1, flat_idx, wt0)
    c0 = (b0 / b0.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)

    # Ch 1: brightness-weighted
    wt1 = (m * gn.clamp(0.0, 8.0).pow(1.5) * okf).reshape(b, -1)
    b1 = torch.zeros_like(b0)
    b1.scatter_add_(1, flat_idx, wt1)
    c1 = (b1 / b1.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)

    # Ch 2: top-10% brightest valid pixels (fast kthvalue / quantile approximation)
    g_flat = torch.where(valid, g, torch.full_like(g, -1.0)).reshape(b, -1)
    k90 = max(1, int(0.9 * g_flat.shape[1]))
    q90 = torch.kthvalue(g_flat, k90, dim=1).values.view(b, 1, 1)
    wt2 = (m * ((g >= q90) & valid).to(torch.float32) * okf).reshape(b, -1)
    b2 = torch.zeros_like(b0)
    b2.scatter_add_(1, flat_idx, wt2)
    c2 = (b2 / b2.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)

    # Ch 3 & Ch 4: 1-px and 3-px gradient edges (scaled for 96x128)
    edge_chans: list[torch.Tensor] = []
    for spacing in (1, 3):
        a = x[:, :, :-spacing, :-spacing]
        dx = x[:, :, :-spacing, spacing:] - a
        dy = x[:, :, spacing:, :-spacing] - a
        mw = torch.minimum(
            torch.minimum(m[:, :-spacing, :-spacing], m[:, :-spacing, spacing:]),
            m[:, spacing:, :-spacing],
        )
        edge = (dx * dx + dy * dy).clamp_min(1e-16).sqrt()
        el = edge.clamp_min(1e-8).log()
        euv = el[:, [0, 2]] - el[:, 1:2]
        eij = torch.floor((euv + 2.5) / 0.125).to(torch.long)
        eok = (
            (eij[:, 0] >= 0)
            & (eij[:, 0] < 32)
            & (eij[:, 1] >= 0)
            & (eij[:, 1] < 32)
        )
        eidx = (eij[:, 0].clamp(0, 31) * 32 + eij[:, 1].clamp(0, 31)).reshape(b, -1)
        ewt = (mw * edge[:, 1].clamp_min(0.0).pow(0.7) * eok.to(torch.float32)).reshape(b, -1)
        eb = torch.zeros_like(b0)
        eb.scatter_add_(1, eidx, ewt)
        edge_chans.append(
            (eb / eb.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)
        )

    # Ch 5: parallel local channel-change weight (fast separable avg_pool smooth)
    sm_num = F.avg_pool2d(x * m[:, None], kernel_size=5, stride=1, padding=2)
    sm_den = F.avg_pool2d(m[:, None], kernel_size=5, stride=1, padding=2).clamp_min(1e-5)
    smooth = sm_num / sm_den
    delta = (x.clamp_min(1e-5).log() - smooth.clamp_min(1e-5).log()).abs()
    spread = delta.std(dim=1, unbiased=False) / (delta.mean(dim=1) + 0.01)
    wt5 = (m * (-5.0 * spread).exp() * gn.clamp_max(3.0) * okf).reshape(b, -1)
    b5 = torch.zeros_like(b0)
    b5.scatter_add_(1, flat_idx, wt5)
    c5 = (b5 / b5.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)

    return torch.stack([c0, c1, c2, edge_chans[0], edge_chans[1], c5], dim=1), chroma_spread


class _DWSepResBlock(nn.Module):
    """PicoCC-style ultra-lightweight depthwise-separable residual block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_ch, in_ch, 3, stride=stride, padding=dilation, dilation=dilation, groups=in_ch, bias=False
            ),
            nn.GroupNorm(4, in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, groups=out_ch, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.GroupNorm(4, out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(4, out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class PicoChromaNet(nn.Module):
    """Ultra-compact (~18K params) 32x32 depthwise-separable histogram network with camera locus."""

    def __init__(self):
        super().__init__()
        axis = PICO_LOW + (torch.arange(PICO_BINS, dtype=torch.float32) + 0.5) * PICO_STEP
        self.register_buffer("grid", torch.stack(torch.meshgrid(axis, axis, indexing="ij")))
        # 6 hist + 1 locus + 2 coord = 9 -> 16
        self.stem = nn.Sequential(
            nn.Conv2d(9, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )
        self.s1 = _DWSepResBlock(16, 16, stride=1)   # 32x32
        self.s2 = _DWSepResBlock(16, 24, stride=2)   # 16x16
        self.s3 = _DWSepResBlock(24, 32, stride=2)   # 8x8
        self.s4 = _DWSepResBlock(32, 32, stride=2)   # 4x4
        # Pre-upsampling 1x1 projections (commute with bilinear upsampling for speed!)
        self.p1 = nn.Conv2d(16, 12, 1)
        self.p2 = nn.Conv2d(24, 12, 1)
        self.p3 = nn.Conv2d(32, 12, 1)
        self.p4 = nn.Conv2d(32, 12, 1)
        self.score = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(12, 1, 1))
        self.offset = nn.Conv2d(16, 2, 1)

    def forward(
        self, h: torch.Tensor, locus: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.grid.expand(h.shape[0], -1, -1, -1)
        a = self.s1(self.stem(torch.cat((h * 12.0, locus, pos), dim=1)))
        b = self.s2(a)
        c = self.s3(b)
        d = self.s4(c)
        sz = [32, 32]
        fused = (
            self.p1(a)
            + F.interpolate(self.p2(b), size=sz, mode="bilinear", align_corners=False)
            + F.interpolate(self.p3(c), size=sz, mode="bilinear", align_corners=False)
            + F.interpolate(self.p4(d), size=sz, mode="bilinear", align_corners=False)
        )
        logits = self.score(fused)[:, 0]
        flat = logits.flatten(1)
        prob_flat = flat.softmax(dim=1)
        entropy = -(prob_flat * prob_flat.clamp_min(1e-12).log()).sum(dim=1) / 6.931471805599453
        prob = prob_flat.view_as(logits)
        point = (prob[:, None] * (pos + 0.125 * self.offset(a).tanh())).sum(dim=(2, 3))
        return point, entropy


class PicoSpatialNet(nn.Module):
    """Ultra-compact (~26K params) micro spatial context + local reflectance voting branch.

    Replaces the 927K-param MobileNetV3-Small SceneEncoder + 70K PatchVotes with a
    ~38x smaller depthwise-separable micro CNN + local color statistics voter.
    """

    def __init__(self):
        super().__init__()
        # Micro spatial backbone on (72, 96) illumination-normalized RGB -> (6, 8)
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # 36x48
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            _DWSepResBlock(16, 24, stride=2),  # 18x24
            _DWSepResBlock(24, 32, stride=3),  # 6x8
            _DWSepResBlock(32, 32, stride=1),  # 6x8
        )
        # Local descriptors at 6x8: local_uv(2) + log_g(1) + sog3_uv(2) + edge_uv(2) + texture(1) + area(1) = 9
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 9, 32, 1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            _DWSepResBlock(32, 32, stride=1),
        )
        self.votes = nn.Conv2d(32, 4, 1)
        self.global_head = nn.Sequential(
            nn.Linear(32, 24),
            nn.SiLU(inplace=True),
            nn.Linear(24, 4),
        )
        nn.init.zeros_(self.votes.weight)
        nn.init.zeros_(self.votes.bias)
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)

    def forward(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image.shape[-2:] != (72, 96):
            m = F.interpolate(mask, size=(72, 96), mode="area")
            x = F.interpolate(image * mask, size=(72, 96), mode="area") / m.clamp_min(1e-8)
        else:
            x, m = image, mask

        # Exposure-invariant normalization
        g_avg = (x[:, 1:2] * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        norm = x / g_avg.clamp_min(1e-4)
        gray = (norm * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        gray_uv = (gray[:, [0, 2]] / gray[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20.0).log()  # (B, 2, 1, 1)

        # Illumination-normalized gamma display for micro semantic CNN
        disp = (norm / gray.clamp_min(0.01) * 0.23).clamp(0.0, 1.0).pow(0.4545) * m
        sem = self.backbone(disp)  # (B, 32, 6, 8)

        # Fast local reflectance descriptors at (6, 8)
        area = F.adaptive_avg_pool2d(m, (6, 8))
        avg = F.adaptive_avg_pool2d(norm * m, (6, 8)) / area.clamp_min(1e-6)
        local_uv = (avg[:, [0, 2]] / avg[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20.0).log()
        log_g = avg[:, 1:2].clamp_min(1e-5).log().clamp(-6.0, 4.0)

        avg3 = (F.adaptive_avg_pool2d(norm.clamp(0.0, 32.0).pow(3) * m, (6, 8)) / area.clamp_min(1e-6)).clamp_min(1e-12).pow(1.0 / 3.0)
        sog3_uv = (avg3[:, [0, 2]] / avg3[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20.0).log()

        sm = F.avg_pool2d(norm * m, 5, 1, 2) / F.avg_pool2d(m, 5, 1, 2).clamp_min(1e-6)
        edges = (norm - sm).abs()
        e1 = F.adaptive_avg_pool2d(edges * m, (6, 8)) / area.clamp_min(1e-6)
        edge_uv = (e1[:, [0, 2]] / e1[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20.0).log()
        tex = (e1[:, 1:2] / avg[:, 1:2].clamp_min(0.01)).clamp(0.0, 3.0)

        desc = torch.cat([local_uv, log_g, sog3_uv, edge_uv, tex, area], dim=1)  # (B, 9, 6, 8)
        feat = self.fuse(torch.cat([sem, desc], dim=1))  # (B, 32, 6, 8)
        out = self.votes(feat)

        prior = local_uv * out[:, 2:3].sigmoid() + gray_uv * (1.0 - out[:, 2:3].sigmoid())
        vote = prior + out[:, :2]
        weights = (out[:, 3:4] + area.clamp_min(1e-9).log()).flatten(2).softmax(dim=2).view_as(area)
        pooled = (feat * weights).sum(dim=(2, 3))
        res_gate = self.global_head(pooled)
        residual = res_gate[:, :2]
        gate = res_gate[:, 2:4].sigmoid()
        robust = (vote * weights).sum(dim=(2, 3))
        base = gray_uv.flatten(1)
        return robust * gate + (base + residual) * (1.0 - gate), base


class TorchOpticalSolver(nn.Module):
    """100% PyTorch/TorchScript vectorized dual-green (Gr/Gb) optical white-point solver."""

    def __init__(self, bank: dict[str, np.ndarray]):
        super().__init__()
        opt = OpticalBankModel(bank)
        self.register_buffer("templates", torch.from_numpy(opt.templates.astype(np.float32)))  # (10, 72, 96)
        self.register_buffer("bank_mask", torch.from_numpy(opt.mask.astype(np.float32)))       # (72, 96)
        self.register_buffer("log_wp", torch.from_numpy(opt.log_wp.astype(np.float32)))        # (10, 2)
        self.register_buffer("anchors", torch.from_numpy(np.exp(opt.log_wp).astype(np.float32)))
        self.register_buffer("mean_template", torch.from_numpy(opt.mean_template.astype(np.float32)))
        self.register_buffer("pc1_map", torch.from_numpy(opt.pc_maps[0].astype(np.float32)))
        self.register_buffer("pc1_to_wp", torch.from_numpy(opt.pc1_to_wp.astype(np.float32)))  # (2, 2)

        valid_m = opt.mask > 0
        self.register_buffer("center_mask", torch.from_numpy((valid_m & opt.center_region).astype(np.float32)))
        self.register_buffer("edge_mask", torch.from_numpy((valid_m & opt.edge_region).astype(np.float32)))
        self.register_buffer("alt_mask", torch.from_numpy((opt.lamp_angles >= 3.0).astype(np.float32)))

        # Precompute 45 lamp pairs x 21 mixture steps for continuous_rgb
        ia, ib = np.triu_indices(len(opt.log_wp), k=1)
        t = np.linspace(0.0, 1.0, 21, dtype=np.float32)
        u = 1.0 - t
        self.register_buffer("pair_a", torch.from_numpy(ia.astype(np.int64)))
        self.register_buffer("pair_b", torch.from_numpy(ib.astype(np.int64)))
        self.register_buffer("mix_t", torch.from_numpy(t))
        self.register_buffer("mix_u", torch.from_numpy(u))
        anc = np.exp(opt.log_wp).astype(np.float32)
        mix_rb = np.log(anc[ia, None] * u[None, :, None] + anc[ib, None] * t[None, :, None])
        self.register_buffer("mix_rb", torch.from_numpy(mix_rb))  # (45, 21, 2)

    def forward(
        self,
        aligned: torch.Tensor,
        support: torch.Tensor,
        prior_uv: torch.Tensor,
        chroma_spread: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 9-D optical evidence feature vector (1, 9) matching OpticalBankModel."""
        cov = support[0]
        weight = cov * self.bank_mask * aligned[2].clamp_min(0.0).pow(0.7)
        w_sum = weight.sum()
        if w_sum <= 1e-12:
            return torch.zeros(1, 9, device=aligned.device, dtype=torch.float32)
        wt = weight / w_sum

        obs = (aligned[1].clamp_min(1e-12) / aligned[2].clamp_min(1e-12)).log()  # (72, 96)
        diff = obs[None] - self.templates  # (10, 72, 96)
        offset = (diff * wt[None]).sum(dim=(1, 2), keepdim=True)
        for _ in range(4):
            rob = wt[None] / (diff - offset).abs().clamp_min(0.005)
            offset = (diff * rob).sum(dim=(1, 2), keepdim=True) / rob.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        err = (diff - offset).abs()
        huber = torch.where(err < 0.01, err * err, 0.02 * err - 0.0001)
        cost = (huber * wt[None]).sum(dim=(1, 2)) * 1e6  # (10,)

        # Discrete physical_rgb with prior_uv
        p_uv = prior_uv[0]  # (2,)
        p_dist = ((p_uv[None] - self.log_wp) / 0.3).pow(2).mean(dim=1)
        phys_uv = (-cost - 0.5 * p_dist).softmax(dim=0) @ self.log_wp

        # Continuous 2-lamp mixture
        best_i = torch.argmin(cost)
        ref = obs - self.templates[best_i]
        ref_off = (ref * wt).sum()
        wt_c = wt / (ref - ref_off).abs().clamp_min(0.005)
        wt_c = wt_c / wt_c.sum().clamp_min(1e-12)
        wt_f = wt_c.reshape(-1)
        t_flat = self.templates.reshape(10, -1)
        t_c = t_flat - (t_flat @ wt_f)[:, None]
        o_c = obs.reshape(-1) - (obs.reshape(-1) @ wt_f)
        gram = (t_c * wt_f[None]) @ t_c.T  # (10, 10)
        proj = t_c @ (wt_f * o_c)          # (10,)

        ga = gram[self.pair_a, self.pair_a][:, None] - 2.0 * proj[self.pair_a][:, None]
        gb = gram[self.pair_b, self.pair_b][:, None] - 2.0 * proj[self.pair_b][:, None]
        gab = gram[self.pair_a, self.pair_b] - proj[self.pair_a] - proj[self.pair_b]
        u2 = self.mix_u * self.mix_u
        t2 = self.mix_t * self.mix_t
        ut = self.mix_u * self.mix_t
        delta = ga * u2[None] + gb * t2[None] + 2.0 * gab[:, None] * ut[None]
        c_dist = ((self.mix_rb - p_uv[None, None, :]) / 0.18).pow(2).mean(dim=2)
        scores = -(delta - delta.min()) * 1e6 / 1.5 - 0.5 * c_dist
        cont_uv = scores.reshape(-1).softmax(dim=0) @ self.mix_rb.reshape(-1, 2)

        optic_uv = 0.5 * (phys_uv + cont_uv)

        # Continuous PC1 projection (4-iter Huber IRLS)
        y = obs - self.mean_template
        pc1 = self.pc1_map
        b_off = (y * wt).sum()
        a_slp = torch.zeros((), device=aligned.device, dtype=torch.float32)
        for _ in range(4):
            res = y - (a_slp * pc1 + b_off)
            rw = wt / res.abs().clamp_min(0.005)
            rw = rw / rw.sum().clamp_min(1e-12)
            p_m = (pc1 * rw).sum()
            y_m = (y * rw).sum()
            dp = pc1 - p_m
            denom = (rw * dp * dp).sum()
            if denom > 1e-12:
                a_slp = (rw * dp * (y - y_m)).sum() / denom
            b_off = y_m - a_slp * p_m
        pc1_uv = a_slp * self.pc1_to_wp[0] + self.pc1_to_wp[1]

        min_cost = cost[best_i]
        alt_costs = torch.where(self.alt_mask[best_i] > 0.5, cost, torch.full_like(cost, 1e9))
        cost_gap = (alt_costs.min() - min_cost).clamp_min(0.0)

        cov_center = (cov * self.center_mask).sum() / self.center_mask.sum().clamp_min(1.0)
        cov_edge = (cov * self.edge_mask).sum() / self.edge_mask.sum().clamp_min(1.0)

        d_opt = optic_uv - p_uv
        d_pc1 = pc1_uv - p_uv
        feat = torch.stack(
            [
                d_opt[0],
                d_opt[1],
                d_pc1[0],
                d_pc1[1],
                torch.log1p(cost_gap),
                torch.log1p(min_cost.clamp_min(0.0)),
                cov_center,
                cov_edge,
                chroma_spread[0],
            ]
        )[None]
        return feat


class PicoOpticalFusion(nn.Module):
    """Tiny (~1.2K params) physics-constrained confidence-gated optical-RGB fusion head.

    Moves strictly along the measured dual-green optical direction (no unconstrained
    synthetic bias term), bounded to `max_update`.
    """

    def __init__(self, in_dim: int = 13, max_update: float = 0.065):
        super().__init__()
        self.max_update = max_update
        self.net = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(24, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 1),  # scalar confidence gate logit
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.fill_(-1.1)  # ~0.25 * 0.5 = 0.125 initial physical gain

    def forward(
        self, rgb_uv: torch.Tensor, optic_feat: torch.Tensor, rgb_aux: torch.Tensor
    ) -> torch.Tensor:
        gate = 0.40 * self.net(torch.cat([optic_feat, rgb_aux], dim=1)).sigmoid()
        raw_delta = gate * optic_feat[:, :2]
        norm = (raw_delta * raw_delta).sum(dim=1, keepdim=True).clamp_min(1e-18).sqrt()
        scale = torch.clamp(self.max_update / norm, max=1.0)
        return rgb_uv + raw_delta * scale


class PicoLSNet(nn.Module):
    """PicoCC-class ultra-lightweight (~48K params) dual-cue RGB + Dual-Green LS-ColorNet."""

    def __init__(self):
        super().__init__()
        self.chroma = PicoChromaNet()
        self.spatial = PicoSpatialNet()
        self.rgb_fuse = nn.Sequential(
            nn.Linear(6, 20),
            nn.SiLU(inplace=True),
            nn.Linear(20, 3),
        )
        nn.init.zeros_(self.rgb_fuse[-1].weight)
        nn.init.zeros_(self.rgb_fuse[-1].bias)
        self.optical_fuse = PicoOpticalFusion(in_dim=13, max_update=0.065)

    def forward_rgb(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        locus32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hist, spread = torch_chroma_hist_32(image, mask)
        chroma_uv, entropy = self.chroma(hist, locus32)
        spatial_uv, gray_uv = self.spatial(image, mask)
        diff = chroma_uv - spatial_uv
        gray_diff = gray_uv - chroma_uv
        f_out = self.rgb_fuse(
            torch.cat([diff, gray_diff, entropy[:, None], spread[:, None]], dim=1)
        )
        alpha = f_out[:, 2:3].sigmoid()
        rgb_uv = torch.lerp(chroma_uv, spatial_uv, alpha) + 0.05 * f_out[:, :2].tanh()
        diff_norm = (diff * diff).sum(dim=1, keepdim=True).clamp_min(1e-18).sqrt()
        rgb_aux = torch.cat([diff, entropy[:, None], diff_norm], dim=1)
        return rgb_uv, chroma_uv, spatial_uv, spread, rgb_aux

    def fuse_optics(
        self, rgb_uv: torch.Tensor, optic_feat: torch.Tensor, rgb_aux: torch.Tensor
    ) -> torch.Tensor:
        return self.optical_fuse(rgb_uv, optic_feat, rgb_aux)


class PicoEndToEnd(nn.Module):
    """Single-file TorchScript end-to-end Bayer RAW -> Illuminant [R/G, 1, B/G] module."""

    def __init__(self, core: PicoLSNet, bank: dict[str, np.ndarray], locus32: torch.Tensor):
        super().__init__()
        self.pool = FastBayerPool(bank["black"], bank["gain"])
        self.core = core
        self.optics = TorchOpticalSolver(bank)
        self.register_buffer("locus32", locus32.clone())

    def forward(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb, mask, aligned, support = self.pool(raw)
        rgb_uv, _, _, spread, rgb_aux = self.core.forward_rgb(rgb, mask, self.locus32)
        opt_feat = self.optics(aligned, support, rgb_uv, spread)
        final_uv = self.core.fuse_optics(rgb_uv, opt_feat, rgb_aux)
        r = final_uv[0, 0].exp()
        b = final_uv[0, 1].exp()
        one = torch.ones_like(r)
        white = torch.stack([r, one, b])
        r0 = rgb_uv[0, 0].exp()
        b0 = rgb_uv[0, 1].exp()
        white_rgb = torch.stack([r0, one, b0])
        return white, white_rgb, support.mean()


class PicoLSRunner:
    """Zero-dependency runtime for exported single-file `pico_ls.ts`."""

    def __init__(self, model_dir: str | Path = "models/pico_ls", device: str = "auto"):
        self.model_dir = Path(model_dir)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.graph = torch.jit.load(
            str(self.model_dir / "pico_ls.ts"), map_location=self.device
        ).eval()

    @torch.inference_mode()
    def predict_raw(self, path: str | Path) -> dict:
        raw = torch.from_numpy(read_raw(Path(path)).copy()).to(self.device)
        white, white_rgb, valid_frac = self.graph(raw)
        return dict(
            rgb=white.cpu().tolist(),
            rgb_only=white_rgb.cpu().tolist(),
            valid_fraction=float(valid_frac.cpu().item()),
        )


def load_pico_model(
    model_dir: str | Path = "models/pico_ls", device: str = "auto"
) -> PicoLSRunner:
    """Load the ultra-fast single-file TorchScript PicoLSNet runner."""
    return PicoLSRunner(model_dir=model_dir, device=device)
