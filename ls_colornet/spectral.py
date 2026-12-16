"""IMX135 lamp matching by spatial (global-chroma-invariant) green imbalance."""

from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.io import loadmat
from scipy.special import softmax

# Only lamps with both a spectrum and a reference white point are candidates.
LAMP_FILES = {
    "SL_D": "SpectraLight_D",
    "SL_CW": "SpectraLight_CW",
    "SL_Hor": "SpectraLight_Hor",
    "SL_A": "SpectraLight_A",
    "SL_TL84": "SpectraLight_TL84",
    "IE_D65": "LightSTUDIO_D65",
    "IE_D50": "LightSTUDIO_D50",
    "IE_F11": "LightSTUDIO_F11",
    "IE_F12": "LightSTUDIO_F12",
    "IE_A": "LightSTUDIO_A",
}


def angle(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.degrees(
        np.arccos(
            np.clip(
                (a * b).sum(-1)
                / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)),
                -1,
                1,
            )
        )
    )


def rgb(log_rb):
    r, b = np.moveaxis(np.exp(log_rb), -1, 0)
    return np.stack((r, np.ones_like(r), b), -1)


def make_bank(cal, mask, names, info):
    ref = {
        r["name"].replace("TL84U30", "TL84"): r
        for r in loadmat(
            info / "reference_wps_ccms_sonyimx135.mat", simplify_cells=True
        )["wps_ccms"]
    }
    spectra = loadmat(info / "light_source_spds.mat", simplify_cells=True)
    indices = []
    for suffix in LAMP_FILES.values():
        matches = [i for i, name in enumerate(names) if name.endswith("_" + suffix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one flat for {suffix}")
        indices.append(matches[0])
    cal, mask = cal[indices], mask[indices]
    # Smooth with support normalization. Use common support for fair scoring.
    den = gaussian_filter(mask, (0, 0, 2, 2))
    flat = gaussian_filter(cal * mask, (0, 0, 2, 2)) / den.clip(1e-8)
    wp = np.array([ref[k]["wp"] for k in LAMP_FILES])
    spd = np.stack([spectra[k] for k in LAMP_FILES])
    center = flat[:, :, flat.shape[2] // 2, flat.shape[3] // 2]
    return dict(
        names=np.array(list(LAMP_FILES)),
        flat=flat,
        mask=mask.min(0),
        template=np.log(flat[:, 1].clip(1e-12) / flat[:, 2].clip(1e-12)),
        gain=np.median(center[:, :, None, None] / flat.clip(1e-8), axis=0),
        log_wp=np.log(wp),
        spectrum=spd,
        wavelength_nm=spectra["wl"],
        ccm=np.stack([ref[k]["ccm"] for k in LAMP_FILES]),
    )


def labelled_lamp(path, ccm):
    matrix = np.loadtxt(path.with_suffix(".ccm")).reshape(-1)
    ids = np.flatnonzero(np.max(abs(ccm - matrix), axis=1) < 1e-6)
    if len(ids) != 1:
        raise ValueError(f"Unmatched lab reference matrix: {path}")
    return ids[0]


def hard_pairs(bank):
    pairs = []
    for a, b in combinations(range(len(bank["names"])), 2):
        wp = float(angle(*rgb(bank["log_wp"][[a, b]])))
        spd = float(angle(*bank["spectrum"][[a, b]]))
        if wp <= 3 and spd >= 20:
            pairs.append((a, b, wp, spd))
    return pairs


def spatial_cost(image, coverage, bank):
    # A common brightness weight and fitted constant make the scores invariant
    # to independent positive per-plane scale changes, including Gr and Gb.
    weight = coverage[0] * bank["mask"][0] * np.maximum(image[2], 0) ** 0.7
    if not weight.any():
        raise ValueError("No valid scene/calibration overlap")
    weight = weight / weight.sum()
    observed = np.log(np.maximum(image[1], 1e-12) / np.maximum(image[2], 1e-12))
    template = bank["template"]
    diff = observed - template
    offset = (diff * weight).sum((1, 2), keepdims=True)
    for _ in range(4):
        robust = weight / np.maximum(0.005, abs(diff - offset))
        offset = (diff * robust).sum((1, 2), keepdims=True) / robust.sum(
            (1, 2), keepdims=True
        )
    err = abs(diff - offset)
    return (np.where(err < 0.01, err**2, 0.02 * err - 0.0001) * weight).sum(
        (1, 2)
    ) * 1e6


def features(image, coverage, bank):
    cost = spatial_cost(image, coverage, bank)
    gain = bank["gain"]
    wt = coverage[0] * bank["mask"][0]
    corrected = image * gain
    green = corrected[1:3].mean(0)

    def ratios(v):
        return np.log(v[[0, 3]].clip(1e-8) / max(v[1:3].mean(), 1e-8))

    colors = []
    for power in (0, 1, 3):
        colors.append(ratios((corrected * (wt * green**power)).sum((1, 2))))
    # Colour of spatial transitions; invalid neighbours contribute zero.
    for power in (1, 2):
        a = (
            abs(np.diff(corrected, axis=1)) ** power * np.minimum(wt[1:], wt[:-1])
        ).sum((1, 2))
        b = (
            abs(np.diff(corrected, axis=2)) ** power * np.minimum(wt[:, 1:], wt[:, :-1])
        ).sum((1, 2))
        colors.append(
            colors[0] if (a + b).min() <= 0 else ratios((a + b) ** (1 / power))
        )
    return cost, np.array(colors)


def physical_rgb(cost, colors, bank):
    color = np.median(colors, axis=0)
    log_wp = bank["log_wp"]
    prob = softmax(-cost - 0.5 * np.mean(((color - log_wp) / 0.3) ** 2, axis=1))
    return prob @ log_wp


def continuous_rgb(image, coverage, cost, colors, bank):
    """Estimate a continuous white point along two-lamp mixture segments."""
    temp = bank["template"].reshape(len(cost), -1)
    obs = np.log(image[1].clip(1e-12) / image[2].clip(1e-12)).ravel()
    wt = (coverage[0] * bank["mask"][0] * np.maximum(image[2], 0) ** 0.7).ravel()
    ref = obs - temp[np.argmin(cost)]
    offset = np.average(ref, weights=wt)
    wt = wt / np.maximum(0.005, abs(ref - offset))
    wt /= wt.sum()
    temp = temp - (temp @ wt)[:, None]
    obs = obs - obs @ wt
    gram = (temp * wt) @ temp.T
    projection = temp @ (wt * obs)
    a, b = np.triu_indices(len(cost), k=1)
    t = np.linspace(0, 1, 21)
    u = 1 - t
    delta = (gram[a, a, None] - 2 * projection[a, None]) * u**2 + (
        gram[b, b, None] - 2 * projection[b, None]
    ) * t**2
    delta += 2 * (gram[a, b] - projection[a] - projection[b])[:, None] * u * t
    anchors = np.exp(bank["log_wp"])
    rb = np.log(
        anchors[a, None] * u[None, :, None] + anchors[b, None] * t[None, :, None]
    )
    center = np.median(colors, axis=0)
    scores = -(delta - delta.min()) * 1e6 / 1.5 - 0.5 * np.mean(
        ((rb - center) / 0.18) ** 2, axis=2
    )
    return softmax(scores.ravel()) @ rb.reshape(-1, 2)


def lamp_cost(image, coverage, bank):
    """Profile out within-scene material colour and one global green offset."""
    red, gr, gb, blue = np.maximum(image, 1e-12)
    yy, xx = np.meshgrid(
        np.linspace(-1, 1, gr.shape[0]), np.linspace(-1, 1, gr.shape[1]), indexing="ij"
    )
    weight = (coverage[0] * bank["mask"][0] * np.maximum(image[2], 0) ** 0.7).ravel()
    used = weight > 0
    if not used.any():
        raise ValueError("No valid scene/calibration overlap")
    wt = weight[used] / weight.sum()
    log_rb = np.log(np.stack((red / gb, blue / gb)))
    green = np.log(gr / gb).ravel()[used]
    basis = bank["flat"].clip(1e-12)
    costs = []
    ridge = 0.0003
    penalty = np.diag([ridge] * 6 + [0])
    for flat, template in zip(basis, bank["template"], strict=True):
        colors = (log_rb - np.log(flat[[0, 3]] / flat[2])).reshape(2, -1)[:, used]
        colors = colors - (colors @ wt)[:, None]
        r, b = colors
        u, v = xx.ravel()[used], yy.ravel()[used]
        design = np.stack((r, b, r * u, r * v, b * u, b * v, np.ones_like(r)), axis=1)
        y = green - template.ravel()[used]
        coef = np.zeros(7)
        coef[-1] = wt @ y
        for _ in range(3):
            w = wt / np.maximum(1, abs(y - design @ coef) / 0.005)
            weighted = w[:, None] * design
            coef = np.linalg.solve(weighted.T @ design + penalty, weighted.T @ y)
        e = abs(y - design @ coef)
        costs.append(
            (
                (np.where(e < 0.01, e**2, 0.02 * e - 0.0001) * wt).sum()
                + ridge * (coef[:6] @ coef[:6])
            )
            * 1e6
        )
    return np.array(costs)
