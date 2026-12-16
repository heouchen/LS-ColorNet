"""Co-located green measurements for sub-percent spatial colour shading."""

import numpy as np

from .raw import PHASES, WHITE, read_raw

FINE_GRID = (72, 96)


def aligned_grid(raw, black, grid=FINE_GRID):
    # Estimate all planes at the Gb location. Four adjoining GRBG quads must
    # pass the original saturation/dark test before any interpolation.
    planes = [raw[y::2, x::2] for y, x in PHASES]
    ok = np.ones(planes[0].shape, bool)
    for p, floor in zip(planes, black, strict=True):
        ok &= (p > floor + 3) & (p < floor + 0.98 * (WHITE - floor))
    valid = np.zeros_like(ok)
    valid[:-1, :-1] = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]
    h, w = valid.shape
    rows, cols = grid

    def total(a):
        return a.reshape(rows, h // rows, cols, w // cols).sum((1, 3), dtype=np.float64)

    count = total(valid)
    means = []
    r, gr, gb, b = [
        p.astype(np.float32) - floor for p, floor in zip(planes, black, strict=True)
    ]
    samples = (
        (r[:-1, :-1] + r[1:, :-1]) / 2,
        (gr[:-1, :-1] + gr[1:, :-1] + gr[:-1, 1:] + gr[1:, 1:]) / 4,
        gb[:-1, :-1],
        (b[:-1, :-1] + b[:-1, 1:]) / 2,
    )
    work = np.zeros((h, w), np.float32)
    for sample in samples:
        work[:-1, :-1] = sample
        means.append(total(work * valid) / np.maximum(count, 1))
    return np.asarray(means, np.float32), (
        count[None] / (h * w // (rows * cols))
    ).astype(np.float32)


def extract_file(args):
    path, black = args
    return aligned_grid(read_raw(path), black)


def prepare_aligned(dataset, raw_root, calibration_root, output, workers):
    from concurrent.futures import ProcessPoolExecutor

    with np.load(dataset) as z:
        names, paths, black = z["names"], z["path"], z["black"]
    files = [calibration_root / "shading" / (n + ".plain16") for n in names]
    files.extend(raw_root / p for p in paths)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(extract_file, [(p, black) for p in files], chunksize=3))
    image, mask = map(np.stack, zip(*data))
    n = len(names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as f:
        np.savez_compressed(
            f,
            cal=image[:n],
            cal_mask=mask[:n],
            image=image[n:],
            coverage=mask[n:],
            path=paths,
            names=names,
        )
