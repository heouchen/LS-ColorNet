"""Masked sensor log-chrominance histograms and a continuous white-point head."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BINS = 64
LOW = -2.5
STEP = 0.0625


def chroma_hist(image, mask):
    x = image.astype(np.float32)
    m = mask.astype(np.float32)
    if m.max() > 1:
        m /= 255
    valid = m > 0
    if not valid.any():
        raise ValueError("No valid scene pixels")
    r, g, b = x.transpose(2, 0, 1)
    # A scene exposure multiplier cancels in the relative green weights.
    gn = g / max(float(g[valid].mean()), 1e-7)

    def coord(rgb):
        log = np.log(rgb.clip(1e-8))
        ij = np.floor((log[:, :, [0, 2]] - log[:, :, 1:2] - LOW) / STEP).astype(int)
        within = ((ij >= 0) & (ij < BINS)).all(2)
        return ij[:, :, 0].clip(0, BINS - 1) * BINS + ij[:, :, 1].clip(
            0, BINS - 1
        ), within

    channels = []

    def hist(indices, valid_color, weight):
        bins = np.bincount(
            indices.ravel(), (weight * valid_color).ravel(), minlength=BINS**2
        )
        channels.append(np.sqrt(bins / max(bins.sum(), 1e-10)).reshape(BINS, BINS))

    idx, ok = coord(x)
    hist(idx, ok, m)
    hist(idx, ok, m * gn.clip(0, 8) ** 1.5)
    hist(idx, ok, m * (g >= np.quantile(g[valid], 0.9)))
    for spacing in (1, 4):
        # Count only pairs with both endpoints valid. Flat/dark noisy
        # differences carry little directional information.
        a = x[:-spacing, :-spacing]
        dx = x[:-spacing, spacing:] - a
        dy = x[spacing:, :-spacing] - a
        weight = np.minimum(
            np.minimum(m[:-spacing, :-spacing], m[:-spacing, spacing:]),
            m[spacing:, :-spacing],
        )
        edge = np.sqrt(dx**2 + dy**2)
        ii, oo = coord(edge)
        hist(ii, oo, weight * edge[:, :, 1] ** 0.7)
    # Weight nearly parallel local channel changes more heavily.
    smooth = cv2.GaussianBlur(x * m[:, :, None], (0, 0), 1.6) / cv2.GaussianBlur(
        m, (0, 0), 1.6
    )[:, :, None].clip(1e-5)
    delta = np.abs(np.log(x.clip(1e-5)) - np.log(smooth.clip(1e-5)))
    spread = delta.std(2) / (delta.mean(2) + 0.01)
    hist(idx, ok, m * np.exp(-5 * spread) * np.minimum(gn, 3))
    return np.asarray(channels, np.float32)


class ChromaNet(nn.Module):
    def __init__(self):
        super().__init__()
        axis = LOW + (torch.arange(BINS) + 0.5) * STEP
        self.register_buffer(
            "grid", torch.stack(torch.meshgrid(axis, axis, indexing="ij"))
        )

        def block(n, m, stride=1):
            return nn.Sequential(
                nn.Conv2d(n, m, 3, stride, 1, bias=False),
                nn.GroupNorm(4, m),
                nn.SiLU(),
                nn.Conv2d(m, m, 3, padding=1, bias=False),
                nn.GroupNorm(4, m),
                nn.SiLU(),
            )

        self.local = block(8, 12)
        self.medium = block(12, 20, 2)
        self.coarse = block(20, 32, 2)
        self.context = block(32, 32, 2)
        self.score = nn.Sequential(nn.Conv2d(96, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        self.offset = nn.Conv2d(12, 2, 1)

    def forward(self, h):
        pos = self.grid.expand(len(h), -1, -1, -1)
        a = self.local(torch.cat((h * 12, pos), 1))
        b = self.medium(a)
        c = self.coarse(b)
        d = self.context(c)
        features = torch.cat(
            [
                a,
                *[
                    F.interpolate(k, a.shape[-2:], mode="bilinear", align_corners=False)
                    for k in (b, c, d)
                ],
            ],
            1,
        )
        logits = self.score(features)[:, 0]
        prob = logits.flatten(1).softmax(1).reshape_as(logits)
        point = (prob[:, None] * (pos + STEP * self.offset(a).tanh())).sum((2, 3))
        return point, logits
