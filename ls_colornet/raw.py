"""Intel-TAU uncorrected IMX135 plain16 in native sensor coordinates."""

from pathlib import Path

import numpy as np

TAU = Path("/home/chen/data/ill/tau")
RAW = TAU / "Sony_IMX135"
CAL = TAU / "info/Sony_IMX135_BLCCSC_Info/Sony_IMX135_BLCCSC_characterization"
SHAPE = (2448, 3264)
GRID = (24, 32)
WHITE = 1023
# GRBG mosaic, packed below in R, Gr, Gb, B order.
PHASES = ((0, 1), (0, 0), (1, 1), (1, 0))


def read_raw(path):
    if path.suffix != ".plain16" or path.stat().st_size != 2 * SHAPE[0] * SHAPE[1]:
        raise ValueError(f"{path}: expected uncorrected {SHAPE} little-endian plain16")
    return np.memmap(path, dtype="<u2", mode="r", shape=SHAPE)


def grid_stats(raw, black, grid=GRID):
    """Four linear means and shared valid fraction for each spatial cell."""
    rows, cols = grid
    h, w = raw.shape
    if h % (2 * rows) or w % (2 * cols):
        raise ValueError("Bayer plane dimensions must be divisible by the grid")
    planes = [raw[y::2, x::2] for y, x in PHASES]
    valid = np.ones(planes[0].shape, dtype=bool)
    for plane, floor in zip(planes, black, strict=True):
        valid &= (plane > floor + 3) & (plane < floor + 0.98 * (WHITE - floor))

    def block_sum(a):
        return a.reshape(rows, h // (2 * rows), cols, w // (2 * cols)).sum(
            axis=(1, 3), dtype=np.float64
        )

    count = block_sum(valid)
    means = []
    for plane, floor in zip(planes, black, strict=True):
        total = block_sum(plane * valid)
        means.append(np.where(count > 0, total / np.maximum(count, 1) - floor, 0))
    coverage = count / (valid.size // (rows * cols))
    return np.asarray(means, np.float32), coverage[None].astype(np.float32)


def calibrate(root, output):
    dark_files = sorted((root / "black_level").glob("*.plain16"))
    if len(dark_files) != 1:
        raise ValueError(f"{root}: expected one black-level flat")
    dark = read_raw(dark_files[0])
    black = np.array([np.median(dark[y::2, x::2]) for y, x in PHASES], np.float32)
    files = sorted((root / "shading").glob("*.plain16"))
    if not files:
        raise ValueError(f"No shading flats in {root}")
    gains, masks, centers = [], [], []
    for file in files:
        mean, mask = grid_stats(read_raw(file), black)
        # Reference is the valid-quad-weighted central 2x2 grid region.
        y, x = GRID[0] // 2, GRID[1] // 2
        region = np.s_[:, y - 1 : y + 1, x - 1 : x + 1]
        weight = mask[region]
        if weight.sum() == 0:
            raise ValueError(f"{file}: no valid central samples")
        center = (mean[region] * weight).sum((1, 2)) / weight.sum()
        gain = np.ones_like(mean)
        np.divide(center[:, None, None], mean, where=mask > 0, out=gain)
        gains.append(gain)
        masks.append(mask)
        centers.append(center)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            gain=gains,
            mask=masks,
            center=centers,
            black=black,
            names=[p.stem for p in files],
            channels=["R", "Gr", "Gb", "B"],
            source=str(root),
            dark=dark_files[0].name,
        )
