"""PicoLSNet (LSC-Hist): Standalone teacher-free, single-branch (~32K params, ~10M FLOPs)
BN-foldable, Multi-LSC-Table Histogram + CrossPatchAttention LS-ColorNet.

Applies K=3 calibrated RGB Lens Shading Correction (LSC) tables (SL_A, SL_CW, IE_D65) directly
to the linear Bayer frame and converts all corrected images into unified 32x32 log-chroma
histograms (full-frame + peripheral/corner-weighted), eliminating late optical branching and
external teacher models while exporting to a compact single-file TorchScript (`pico_ls.ts`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .raw import WHITE, read_raw

PICO_BINS = 32
PICO_LOW = -2.5
PICO_STEP = 0.125
DEFAULT_LSC_LAMPS: tuple[str, ...] = ("SL_A", "SL_CW", "IE_D65")


def build_lsc_bank(
    bank: dict[str, np.ndarray],
    lamp_names: tuple[str, ...] = DEFAULT_LSC_LAMPS,
) -> dict[str, np.ndarray | tuple[str, ...]]:
    """Extract center-normalized RGB spatial shading S_m and relative LSC tables G_rel_k."""
    flat = bank["flat"].astype(np.float64)    # (10, 4, 72, 96): R, Gr, Gb, B
    mask = bank["mask"][0].astype(np.float64) # (72, 96)
    names = [str(n) for n in bank["names"]]
    log_wp = bank["log_wp"].astype(np.float64)  # (10, 2)

    flat_rgb = np.stack([flat[:, 0], 0.5 * (flat[:, 1] + flat[:, 2]), flat[:, 3]], axis=1)
    h, w = mask.shape
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    ctr = (xx**2 + yy**2 <= 0.25**2) & (mask > 0)

    # Center-normalized pure spatial shading S_m(c, y, x): 1.0 at center, global white point removed
    ctr_mean = flat_rgb[:, :, ctr].mean(axis=2, keepdims=True)[:, :, :, None]
    s_all = np.clip(flat_rgb / np.maximum(ctr_mean, 1e-6), 0.15, 2.0)  # (10, 3, 72, 96)

    # Geometric mean shading & reference LSC gain
    s_mean = np.exp(np.log(s_all).mean(axis=0))  # (3, 72, 96)
    g_mean = (1.0 / s_mean).astype(np.float32)

    sel_idx = [names.index(n) for n in lamp_names]
    s_rel_all = (s_all / s_mean[None]).astype(np.float32)             # (10, 3, 72, 96)
    g_rel_tables = (s_mean[None] / s_all[sel_idx]).astype(np.float32) # (K, 3, 72, 96)

    r2 = np.clip(xx**2 + yy**2, 0.0, 2.0)
    periph_w = np.clip((r2 - 0.16) / 0.84, 0.0, 1.0).astype(np.float32)

    return dict(
        G_mean=g_mean,
        S_rel_all=s_rel_all,
        G_rel_tables=g_rel_tables,
        log_wp=log_wp.astype(np.float32),
        periph_w=periph_w,
        black=bank["black"].astype(np.float32),
        names=lamp_names,
    )


class FastBayerPool(nn.Module):
    """Single-pass integer Bayer RAW pooling to center-normalized reference RGB (1, 3, 72, 96)."""

    def __init__(self, black: np.ndarray, g_mean: np.ndarray):
        super().__init__()
        b_arr = np.asarray(black, dtype=np.float32)
        low_i = np.floor(b_arr + 3.0).astype(np.int16)
        high_i = np.ceil(b_arr + 0.98 * (float(WHITE) - b_arr)).astype(np.int16)
        self.register_buffer("black_i", torch.from_numpy(np.rint(b_arr).astype(np.int16)))
        self.register_buffer("low_i", torch.from_numpy(low_i))
        self.register_buffer("high_i", torch.from_numpy(high_i))
        g_t = torch.from_numpy(np.asarray(g_mean, dtype=np.float32))
        if g_t.ndim == 3 and g_t.shape[0] == 4:
            g_t = torch.stack([g_t[0], 0.5 * (g_t[1] + g_t[2]), g_t[3]], dim=0)
        self.register_buffer("rgb_gain", g_t[None])  # (1, 3, 72, 96)

    def forward(
        self, raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

        r = (r - self.black_i[0]).clamp_min(0)
        gr = (gr - self.black_i[1]).clamp_min(0)
        gb = (gb - self.black_i[2]).clamp_min(0)
        b = (b - self.black_i[3]).clamp_min(0)

        v4_sub = v4[:-1, :-1]
        sr = F.pad((r[:-1, :-1] + r[1:, :-1]) * v4_sub, (0, 1, 0, 1))
        sgr = F.pad(
            (gr[:-1, :-1] + gr[1:, :-1] + gr[:-1, 1:] + gr[1:, 1:]) * v4_sub,
            (0, 1, 0, 1),
        )
        sgb = gb * v4
        sb = F.pad((b[:-1, :-1] + b[:-1, 1:]) * v4_sub, (0, 1, 0, 1))

        count72 = v4.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32)
        denom = count72.clamp_min(1.0)
        ar = sr.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (2.0 * denom)
        agr = sgr.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (4.0 * denom)
        agb = sgb.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / denom
        ab = sb.view(72, 17, 96, 17).sum(dim=(1, 3), dtype=torch.int32).to(torch.float32) / (2.0 * denom)

        aligned = torch.stack([ar, agr, agb, ab], dim=0)
        support = (count72 / 289.0)[None]

        rgb_lin = torch.stack([ar, 0.5 * (agr + agb), ab], dim=0)[None] * self.rgb_gain
        mask = support[None]
        rgb_lin = torch.where(mask > 0.0, rgb_lin, torch.zeros_like(rgb_lin))
        rgb_norm = rgb_lin / rgb_lin.amax().clamp_min(1e-6)
        return rgb_norm, mask, aligned, support


def torch_chroma_hist_32(
    image: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync GPU/CPU 6-channel 32x32 masked log-chroma histogram + chroma spread."""
    if image.shape[-2:] != (72, 96):
        w = F.interpolate(mask, size=(72, 96), mode="area")
        x = F.interpolate(image * mask, size=(72, 96), mode="area") / w.clamp_min(1e-8)
    else:
        x = image
        w = mask

    b = x.shape[0]
    m = w[:, 0].clamp_min(0.0)
    g = x[:, 1].clamp_min(0.0)
    m_sum = m.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    g_mean = (g * m).sum(dim=(1, 2), keepdim=True) / m_sum
    gn = g / g_mean.clamp_min(1e-7)

    log_c = x.clamp_min(1e-8).log()
    uv = log_c[:, [0, 2]] - log_c[:, 1:2]
    ij = torch.floor((uv + 2.5) / 0.125).to(torch.long)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < 32) & (ij[:, 1] >= 0) & (ij[:, 1] < 32)
    idx = ij[:, 0].clamp(0, 31) * 32 + ij[:, 1].clamp(0, 31)

    uv_mean = (uv * m[:, None]).sum(dim=(2, 3), keepdim=True) / m_sum[:, None]
    uv_var = (((uv - uv_mean) ** 2).sum(dim=1) * m).sum(dim=(1, 2)) / m_sum[:, 0, 0]
    chroma_spread = uv_var.clamp_min(0.0).sqrt()

    flat_idx = idx.reshape(b, -1)
    okf = ok.to(torch.float32)

    g_var = (((g - g_mean) ** 2) * m).sum(dim=(1, 2), keepdim=True) / m_sum
    bright_thresh = g_mean + 1.25 * g_var.clamp_min(0.0).sqrt()
    bright_wt = ((g >= bright_thresh) & (m > 0.0)).to(torch.float32)

    sm_num = F.avg_pool2d(x * m[:, None], kernel_size=5, stride=1, padding=2)
    sm_den = F.avg_pool2d(m[:, None], kernel_size=5, stride=1, padding=2).clamp_min(1e-5)
    smooth = sm_num / sm_den
    delta = (x.clamp_min(1e-5).log() - smooth.clamp_min(1e-5).log()).abs()
    spread = delta.std(dim=1, unbiased=False) / (delta.mean(dim=1) + 0.01)

    w4 = torch.stack(
        [
            m * okf,
            m * gn.clamp(0.0, 8.0).pow(1.5) * okf,
            m * bright_wt * okf,
            m * (-5.0 * spread).exp() * gn.clamp_max(3.0) * okf,
        ],
        dim=1,
    ).reshape(b, 4, -1)
    bins4 = torch.zeros(b, 4, 1024, device=x.device, dtype=torch.float32)
    bins4.scatter_add_(2, flat_idx[:, None, :].expand(b, 4, -1), w4)
    bins4 = (bins4 / bins4.sum(dim=2, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 4, 32, 32)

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
        eb = torch.zeros(b, 1024, device=x.device, dtype=torch.float32)
        eb.scatter_add_(1, eidx, ewt)
        edge_chans.append(
            (eb / eb.sum(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().view(b, 32, 32)
        )

    return (
        torch.stack(
            [bins4[:, 0], bins4[:, 1], bins4[:, 2], edge_chans[0], edge_chans[1], bins4[:, 3]],
            dim=1,
        ),
        chroma_spread,
    )


def torch_lsc_extra_hists(
    img_ref: torch.Tensor,
    mask: torch.Tensor,
    g_rel_tables: torch.Tensor,
    periph_w: torch.Tensor,
) -> torch.Tensor:
    """Apply K relative LSC tables to img_ref and build 2*K unified 32x32 log-chroma histograms."""
    b = img_ref.shape[0]
    k = g_rel_tables.shape[0]
    m = mask[:, 0].clamp_min(0.0)
    pw = m * periph_w[None]

    corr = (img_ref[:, None] * g_rel_tables[None]).clamp_min(1e-8)
    log_c = corr.log()
    uv = log_c[:, :, [0, 2]] - log_c[:, :, 1:2]
    ij = torch.floor((uv + 2.5) / 0.125).to(torch.long)
    ok = (ij[:, :, 0] >= 0) & (ij[:, :, 0] < 32) & (ij[:, :, 1] >= 0) & (ij[:, :, 1] < 32)
    idx = (ij[:, :, 0].clamp(0, 31) * 32 + ij[:, :, 1].clamp(0, 31)).reshape(b, k, -1)
    okf = ok.to(torch.float32).reshape(b, k, -1)

    w_full = m[:, None].expand(b, k, 72, 96).reshape(b, k, -1) * okf
    w_peri = pw[:, None].expand(b, k, 72, 96).reshape(b, k, -1) * okf

    h_full = torch.zeros(b, k, 1024, device=img_ref.device, dtype=torch.float32)
    h_full.scatter_add_(2, idx, w_full)
    h_full = (h_full / h_full.sum(dim=2, keepdim=True).clamp_min(1e-10)).sqrt().view(b, k, 32, 32)

    h_peri = torch.zeros(b, k, 1024, device=img_ref.device, dtype=torch.float32)
    h_peri.scatter_add_(2, idx, w_peri)
    h_peri = (h_peri / h_peri.sum(dim=2, keepdim=True).clamp_min(1e-10)).sqrt().view(b, k, 32, 32)

    return torch.cat([h_full, h_peri], dim=1)


class _DWSepBNResBlock(nn.Module):
    """BN-foldable depthwise-separable residual block (zero norm overhead after freeze)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class CrossPatchAttention(nn.Module):
    """PicoCC-style ultra-lightweight 2-head self-attention across 48 (6x8) spatial tokens."""

    def __init__(self, dim: int = 32, num_heads: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)
        t = self.norm(tokens)
        qkv = self.qkv(t).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.proj(out)
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class PicoChromaNet(nn.Module):
    """BN-foldable (~13.8K params) 32x32 depthwise-separable multi-LSC histogram network."""

    def __init__(self, num_lsc_tables: int = 3):
        super().__init__()
        in_ch = 6 + 2 * num_lsc_tables + 1 + 2  # base(6) + LSC(2*K) + locus(1) + uv_grid(2)
        axis = PICO_LOW + (torch.arange(PICO_BINS, dtype=torch.float32) + 0.5) * PICO_STEP
        self.register_buffer("grid", torch.stack(torch.meshgrid(axis, axis, indexing="ij")))
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.s1 = _DWSepBNResBlock(16, 16, stride=1)  # 32x32
        self.s2 = _DWSepBNResBlock(16, 24, stride=2)  # 16x16
        self.s3 = _DWSepBNResBlock(24, 32, stride=2)  # 8x8
        self.s4 = _DWSepBNResBlock(32, 32, stride=2)  # 4x4
        self.p1 = nn.Conv2d(16, 12, 1)
        self.p2 = nn.Conv2d(24, 12, 1)
        self.p3 = nn.Conv2d(32, 12, 1)
        self.p4 = nn.Conv2d(32, 12, 1)
        self.score = nn.Sequential(nn.SiLU(inplace=True), nn.Conv2d(12, 1, 1))
        self.offset = nn.Conv2d(16, 2, 1)

    def forward(
        self, h: torch.Tensor, locus: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return point, entropy, flat


class PicoSpatialNet(nn.Module):
    """BN-foldable (~18K params) micro spatial CNN + 2-head CrossPatchAttention + PatchVotes."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # 36x48
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            _DWSepBNResBlock(16, 24, stride=2),  # 18x24
            _DWSepBNResBlock(24, 32, stride=3),  # 6x8
            _DWSepBNResBlock(32, 32, stride=1),  # 6x8
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 9, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            _DWSepBNResBlock(32, 32, stride=1),
        )
        self.attn = CrossPatchAttention(dim=32, num_heads=2)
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

        g_avg = (x[:, 1:2] * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        norm = x / g_avg.clamp_min(1e-4)
        gray = (norm * m).sum(dim=(2, 3), keepdim=True) / m.sum(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        gray_uv = (gray[:, [0, 2]] / gray[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20.0).log()

        disp = (norm / gray.clamp_min(0.01) * 0.23).clamp(0.0, 1.0).pow(0.4545) * m
        sem = self.backbone(disp)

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

        desc = torch.cat([local_uv, log_g, sog3_uv, edge_uv, tex, area], dim=1)
        feat = self.attn(self.fuse(torch.cat([sem, desc], dim=1)))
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


class PicoLSNet(nn.Module):
    """Default LS-ColorNet (LSC-Hist): single-branch 32.0K-param Multi-LSC-Table Histogram network."""

    def __init__(
        self,
        g_rel_tables: np.ndarray | None = None,
        periph_w: np.ndarray | None = None,
        num_lsc_tables: int = 3,
    ):
        super().__init__()
        if g_rel_tables is None:
            g_t = torch.ones(num_lsc_tables, 3, 72, 96, dtype=torch.float32)
        else:
            g_t = torch.from_numpy(np.asarray(g_rel_tables, dtype=np.float32))
            num_lsc_tables = int(g_t.shape[0])
        if periph_w is None:
            pw_t = torch.ones(72, 96, dtype=torch.float32)
        else:
            pw_t = torch.from_numpy(np.asarray(periph_w, dtype=np.float32))

        self.register_buffer("g_rel_tables", g_t)
        self.register_buffer("periph_w", pw_t)
        self.chroma = PicoChromaNet(num_lsc_tables=num_lsc_tables)
        self.spatial = PicoSpatialNet()
        self.rgb_fuse = nn.Sequential(
            nn.Linear(6, 20),
            nn.SiLU(inplace=True),
            nn.Linear(20, 3),
        )
        nn.init.zeros_(self.rgb_fuse[-1].weight)
        nn.init.zeros_(self.rgb_fuse[-1].bias)

    def forward_with_tables(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        locus32: torch.Tensor,
        g_rel: torch.Tensor,
        periph_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if image.shape[-2:] != (72, 96):
            m = F.interpolate(mask, size=(72, 96), mode="area")
            x = F.interpolate(image * mask, size=(72, 96), mode="area") / m.clamp_min(1e-8)
        else:
            x, m = image, mask

        hist6, spread = torch_chroma_hist_32(x, m)
        hist_lsc = torch_lsc_extra_hists(x, m, g_rel, periph_w)
        h_all = torch.cat([hist6, hist_lsc], dim=1)

        chroma_uv, entropy, chroma_logits = self.chroma(h_all, locus32)
        spatial_uv, gray_uv = self.spatial(x, m)
        diff = chroma_uv - spatial_uv
        gray_diff = gray_uv - chroma_uv
        f_out = self.rgb_fuse(
            torch.cat([diff, gray_diff, entropy[:, None], spread[:, None]], dim=1)
        )
        alpha = f_out[:, 2:3].sigmoid()
        out_uv = torch.lerp(chroma_uv, spatial_uv, alpha) + 0.05 * f_out[:, :2].tanh()
        return out_uv, chroma_uv, spatial_uv, chroma_logits

    def forward(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        locus32: torch.Tensor,
        disable_lsc: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g_rel = torch.ones_like(self.g_rel_tables) if disable_lsc else self.g_rel_tables
        return self.forward_with_tables(image, mask, locus32, g_rel, self.periph_w)


class PicoEndToEnd(nn.Module):
    """Single-file frozen/optimized TorchScript Bayer RAW -> Illuminant [R/G, 1, B/G]."""

    def __init__(self, core: PicoLSNet, lsc: dict, locus32: torch.Tensor):
        super().__init__()
        self.pool = FastBayerPool(lsc["black"], lsc["G_mean"])
        self.core = core
        self.register_buffer("locus32", locus32.clone())

    def forward(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_ref, mask, _, support = self.pool(raw)
        out_uv, _, _, _ = self.core(rgb_ref, mask, self.locus32, False)
        r = out_uv[0, 0].exp()
        b = out_uv[0, 1].exp()
        one = torch.ones_like(r)
        white = torch.stack([r, one, b])
        return white, support.mean()

    @torch.jit.export
    def forward_with_ablation(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb_ref, mask, _, support = self.pool(raw)
        out_uv, _, _, _ = self.core(rgb_ref, mask, self.locus32, False)
        id_uv, _, _, _ = self.core(rgb_ref, mask, self.locus32, True)
        one = torch.ones_like(out_uv[0, 0])
        white = torch.stack([out_uv[0, 0].exp(), one, out_uv[0, 1].exp()])
        white_id = torch.stack([id_uv[0, 0].exp(), one, id_uv[0, 1].exp()])
        return white, white_id, support.mean()


class PicoLSRunner:
    """Zero-dependency runtime for exported frozen single-file `pico_ls.ts`."""

    def __init__(self, model_dir: str | Path = "models/pico_ls", device: str = "auto"):
        self.model_dir = Path(model_dir)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.graph = torch.jit.load(
            str(self.model_dir / "pico_ls.ts"), map_location=self.device
        ).eval()

    @torch.inference_mode()
    def predict_raw(self, path: str | Path, include_ablation: bool = False) -> dict:
        raw = torch.from_numpy(read_raw(Path(path)).copy()).to(self.device)
        if include_ablation:
            white, white_id, valid_frac = self.graph.forward_with_ablation(raw)
            return dict(
                rgb=white.cpu().tolist(),
                rgb_only=white_id.cpu().tolist(),
                valid_fraction=float(valid_frac.cpu().item()),
            )
        white, valid_frac = self.graph(raw)
        return dict(
            rgb=white.cpu().tolist(),
            valid_fraction=float(valid_frac.cpu().item()),
        )


def load_pico_model(
    model_dir: str | Path = "models/pico_ls", device: str = "auto"
) -> PicoLSRunner:
    """Load the ultra-fast single-file TorchScript PicoLSNet (LSC-Hist) runner."""
    return PicoLSRunner(model_dir=model_dir, device=device)
