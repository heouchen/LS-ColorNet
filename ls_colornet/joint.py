"""Four-dataset LS-ColorNet: source RGB cues and calibrated native Bayer evidence."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .chroma import ChromaNet, chroma_hist
from .context_color import PatchVotes, SceneEncoder
from .eval_utils import optical_logrb
from .raw import read_raw
from .aligned import aligned_grid
from .scene import scene_grid


class JointLS(nn.Module):
    def __init__(self, stats, context):
        super().__init__()
        self.chroma = ChromaNet()
        self.patch = PatchVotes(stats, context)
        self.camera = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.camera[-1].weight)
        nn.init.zeros_(self.camera[-1].bias)

    def forward(self, hist, stats, context, gray, matrices):
        chroma, _ = self.chroma(hist)
        patch, _, _ = self.patch(stats, context, gray)
        offset = self.camera(matrices.flatten(1))
        prediction = torch.lerp(chroma, patch, offset[:, 2:].sigmoid()) + offset[:, :2]
        return prediction, chroma, patch


def shared_rgb(image, mask):
    size = (384, 256)

    def resize(x):
        return cv2.resize(x, size, interpolation=cv2.INTER_AREA)

    weight = resize(mask.astype("f"))
    rgb = resize(image.astype("f") * mask[..., None]) / weight[..., None].clip(1e-8)
    rgb[weight <= 0] = 0
    peak = rgb.max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("No valid linear sensor signal")
    return rgb / peak, weight


def ls_hist(x, mask):
    size = (192, 128)
    m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(x * mask[..., None], size, interpolation=cv2.INTER_AREA)
    return chroma_hist(a / m[..., None].clip(1e-8), m)


def apply_optics(prior, optical):
    # RGB-only source sensors provide no differential-green supervision.
    # Use a fixed, bounded log-chroma update with the measured target flat fields.
    delta = 0.25 * (optical - prior)
    return prior + delta * np.minimum(
        1, 0.065 / np.linalg.norm(delta, axis=-1, keepdims=True).clip(1e-9)
    )


def raw_inputs(path, bank):
    raw = read_raw(path)
    image, mask = scene_grid(raw, bank["black"], bank["gain"])
    x, m = shared_rgb(image, mask)
    aligned, support = aligned_grid(raw, bank["black"])
    return x, m, optical_logrb(aligned, support, bank)


def predict_raw(directory, path, device):
    from .spectral import rgb

    with np.load(directory / "bank.npz") as f:
        bank = dict(f)
    x, m, optic = raw_inputs(Path(path), bank)
    payload = torch.load(
        directory / "lscolornet.pt", map_location=device, weights_only=True
    )
    encoder = SceneEncoder().to(device).eval()
    encoder.load_state_dict(
        torch.load(directory / "encoder.pt", map_location=device, weights_only=True)
    )
    model = JointLS(*payload["dimensions"]).to(device).eval()
    model.load_state_dict(payload["model"])

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float().to(device)

    with torch.inference_mode():
        desc, sem, gray = encoder(
            tensor(x.transpose(2, 0, 1))[None], tensor(m)[None, None]
        )
        prior = model(
            tensor(ls_hist(x, m))[None],
            desc,
            sem,
            gray,
            tensor(np.load(directory / "imx135_cm.npy"))[None],
        )[0]
    return rgb(apply_optics(prior.cpu().numpy()[0], optic)).tolist()
