"""Local reflectance cues and illumination-normalized scene context for IMX135."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small


class SceneEncoder(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        if weights is not None:
            base.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        self.layers = base.features
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, image, mask):
        # Area pooling of masked signals throughout, before rendering for the
        # ImageNet encoder. A per-frame scalar normalizes arbitrary exposure.
        shape = (6, 8)

        def pool(im):
            return F.adaptive_avg_pool2d(im, shape)

        def smooth(a):
            return F.avg_pool2d(a, 5, 1, 2, count_include_pad=False)

        area = pool(mask)
        norm = image / (
            image[:, 1:2].mul(mask).sum((2, 3), keepdim=True)
            / mask.sum((2, 3), keepdim=True).clamp_min(1)
        ).clamp_min(1e-4)
        gray = (norm * mask).sum((2, 3), keepdim=True) / mask.sum(
            (2, 3), keepdim=True
        ).clamp_min(1)

        def relative(x):
            return (x[:, [0, 2]] / x[:, 1:2].clamp_min(1e-6)).clamp(0.005, 20).log()

        gray_uv = relative(gray)
        texture = []
        descriptors = []
        # Local mean colour, shades-of-gray, gradient colour and reliability.
        x, m = norm, mask
        for level in (0, 1, 2):
            if level:
                reduced_mask = F.avg_pool2d(m, 2)
                x = F.avg_pool2d(x * m, 2) / reduced_mask.clamp_min(1e-7)
                m = reduced_mask
            avg = pool(x * m) / pool(m).clamp_min(1e-6)
            if level == 0:
                descriptors.extend(
                    [relative(avg), avg[:, 1:2].clamp_min(1e-5).log().clamp(-6, 4)]
                )
                for exponent in (3, 6):
                    avgp = (
                        (pool(x.clamp(0, 32).pow(exponent) * m) / area.clamp_min(1e-6))
                        .clamp_min(1e-12)
                        .pow(1 / exponent)
                    )
                    descriptors.append(relative(avgp))
            edges = (x - smooth(x * m) / smooth(m).clamp_min(1e-7)).abs()
            for exponent in (1, 3):
                e = (
                    (
                        pool(edges.clamp(0, 32).pow(exponent) * m)
                        / pool(m).clamp_min(1e-6)
                    )
                    .clamp_min(1e-12)
                    .pow(1 / exponent)
                )
                descriptors.append(relative(e))
                texture.append((e[:, 1:2] / avg[:, 1:2].clamp_min(0.01)).clamp(0, 3))
        descriptors.extend(texture)
        descriptors.append(area)
        # Rendering is used only to extract scene context. Keep the Bayer
        # measurements and the colour estimation head in linear sensor space.
        display = (norm / gray.clamp_min(0.01) * 0.23).clamp(0, 1).pow(1 / 2.2)
        im = F.interpolate(
            display * mask, (144, 192), mode="bilinear", align_corners=False
        )
        out = (im - self.mean) / self.std
        context = []
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i in (3, 8, 12):
                context.append(pool(out))
        return torch.cat(descriptors, 1), torch.cat(context, 1), gray_uv.flatten(1)


@torch.inference_mode()
def encode(encoder, images, masks, device):
    x = torch.tensor(np.asarray(images), device=device, dtype=torch.float32).permute(
        0, 3, 1, 2
    )
    m = (
        torch.tensor(np.asarray(masks), device=device, dtype=torch.float32)[:, None]
        / 255
    )
    return [a.cpu().numpy() for a in encoder(x, m)]


def prepare(folder, encoder, device):
    images = np.load(folder / "rgb.npy", mmap_mode="r")
    masks = np.load(folder / "mask.npy", mmap_mode="r")
    chunks = [
        encode(encoder, images[i : i + 8], masks[i : i + 8], device)
        for i in range(0, len(images), 8)
    ]
    desc, sem, gray = [np.concatenate(k) for k in zip(*chunks)]
    np.savez_compressed(
        folder / "context.npz", desc=desc, sem=sem.astype("f2"), gray=gray
    )


class PatchVotes(nn.Module):
    def __init__(self, nstats, ncontext):
        super().__init__()
        self.semantic = nn.Sequential(
            nn.Conv2d(ncontext, 40, 1),
            nn.GroupNorm(5, 40),
            nn.SiLU(),
            nn.Dropout2d(0.15),
        )
        self.local = nn.Sequential(
            nn.Conv2d(nstats + 40, 64, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
        )
        self.votes = nn.Conv2d(48, 4, 1)
        self.global_head = nn.Sequential(
            nn.Linear(48 + 40, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 4)
        )
        nn.init.zeros_(self.votes.weight)
        nn.init.zeros_(self.votes.bias)
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)

    def forward(self, desc, sem, base):
        area = desc[:, -1:].clamp(0, 1)
        s = self.semantic(sem)
        local = self.local(torch.cat([desc, s], 1))
        out = self.votes(local)
        # A vote interpolates a local surface colour and a global colour
        # estimate, followed by a learned reflectance correction.
        local_uv = desc[:, :2]
        prior = local_uv * out[:, 2:3].sigmoid() + base[:, :, None, None] * (
            1 - out[:, 2:3].sigmoid()
        )
        vote = prior + out[:, :2]
        weights = (
            (out[:, 3:4] + area.clamp_min(1e-9).log())
            .flatten(2)
            .softmax(2)
            .view_as(area)
        )
        pooled = (torch.cat((local, s), 1) * weights).sum((2, 3))
        residual, gate = self.global_head(pooled).chunk(2, 1)
        robust = (vote * weights).sum((2, 3))
        return (
            robust * gate.sigmoid() + (base + residual) * (1 - gate.sigmoid()),
            vote,
            weights,
        )
