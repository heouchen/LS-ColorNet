"""Masked linear sensor RGB for dense scene statistics and reference models."""

from pathlib import Path

import cv2
import numpy as np

from .raw import PHASES, WHITE, read_raw


def scene_grid(raw, black, gain, size=(384, 288), plane_scale=None):
    planes = [raw[y::2, x::2] for y, x in PHASES]
    valid = np.ones(planes[0].shape, bool)
    for plane, floor in zip(planes, black, strict=True):
        valid &= (plane > floor + 3) & (plane < floor + 0.98 * (WHITE - floor))

    def area(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    mask = area(valid.astype(np.float32))
    if not mask.any():
        raise ValueError("No valid Bayer quads")
    corrected = []
    for plane, floor, table in zip(planes, black, gain, strict=True):
        linear = area((plane.astype(np.float32) - floor) * valid) / mask.clip(1e-8)
        corrected.append(
            linear * cv2.resize(table, size, interpolation=cv2.INTER_LINEAR)
        )
    if plane_scale is not None:
        corrected = [v * s for v, s in zip(corrected, plane_scale, strict=True)]
    r, gr, gb, b = corrected
    return np.stack([r, (gr + gb) / 2, b], -1), mask


def _encode(args):
    path, black, gain = args
    image, mask = scene_grid(read_raw(path), black, gain)
    return image.astype(np.float16), np.round(mask * 255).astype("u1")


def prepare_scene(dataset, bank_path, root, output):
    from concurrent.futures import ProcessPoolExecutor

    with np.load(dataset) as z, np.load(bank_path) as bank:
        names = z["path"]
        black = bank["black"]
        gain = bank["gain"]
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    image = np.lib.format.open_memmap(
        output / "rgb.npy", mode="w+", dtype="f2", shape=(len(names), 288, 384, 3)
    )
    mask = np.lib.format.open_memmap(
        output / "mask.npy", mode="w+", dtype="u1", shape=(len(names), 288, 384)
    )
    with ProcessPoolExecutor(4) as pool:
        for i, (a, b) in enumerate(
            pool.map(_encode, ((root / n, black, gain) for n in names), chunksize=2)
        ):
            image[i], mask[i] = a, b
    image.flush()
    mask.flush()
    np.save(output / "path.npy", names)
