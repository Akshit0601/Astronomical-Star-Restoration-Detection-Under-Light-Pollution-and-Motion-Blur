"""
lp_qc.py

Pure quality-control metrics for top-hat pseudo-labels (no file I/O).
Used by build_lp_unet_dataset.py to decide which images / patches are
trustworthy (input, target) pairs for U-Net training.
"""

import cv2
import numpy as np
from astropy.stats import mad_std
from scipy.spatial import cKDTree


def match_sources(xy_pred, xy_ref, r=3.0):
    """Greedy one-to-one matching of predicted vs reference source positions.

    Returns dict with tp, fp, fn, precision, recall, f1.
    """
    xy_pred = np.asarray(xy_pred, dtype=np.float64).reshape(-1, 2)
    xy_ref = np.asarray(xy_ref, dtype=np.float64).reshape(-1, 2)
    n_pred, n_ref = len(xy_pred), len(xy_ref)
    tp = 0
    if n_pred and n_ref:
        tree = cKDTree(xy_ref)
        dists, idxs = tree.query(xy_pred, k=min(5, n_ref), distance_upper_bound=r)
        dists = np.atleast_2d(dists.reshape(n_pred, -1))
        idxs = np.atleast_2d(idxs.reshape(n_pred, -1))
        used = np.zeros(n_ref, dtype=bool)
        # Process closest predictions first
        for i in np.argsort(dists[:, 0]):
            for d, j in zip(dists[i], idxs[i]):
                if not np.isfinite(d):
                    break
                if not used[j]:
                    used[j] = True
                    tp += 1
                    break
    fp = n_pred - tp
    fn = n_ref - tp
    precision = tp / n_pred if n_pred else 1.0
    recall = tp / n_ref if n_ref else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def darkness_metrics(treated_bgr, pedestal=20.0):
    """Is the treated image a dark, flat, color-neutral sky?"""
    gray = cv2.cvtColor(treated_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h = gray.shape[0]
    sky_median = float(np.median(gray))
    top = float(gray[: max(1, int(h * 0.35)), :].mean())
    bot = float(gray[int(h * 0.65):, :].mean())
    ch_medians = [float(np.median(treated_bgr[:, :, c])) for c in range(3)]
    return {
        "sky_median": sky_median,
        "pedestal_offset": sky_median - pedestal,
        "bkg_sigma": float(mad_std(gray)),
        "p99": float(np.percentile(gray, 99)),
        "residual_gradient": bot - top,
        "channel_spread": max(ch_medians) - min(ch_medians),
    }


def artifact_metrics(treated_bgr, lowfreq_sigma=15.0, ext_k=5.0, ext_min_area=1590):
    """Detect residue the top-hat failed to remove.

    - clip0_frac / sat_frac: fraction of pixels clipped to 0 / >= 240.
    - lowfreq_std: std of heavily blurred image (leftover glow / banding).
    - ext_area_max / n_extended: connected bright regions larger than the
      structuring element (stars are tiny; anything this large is residue:
      foreground edges, lamps, moon, ...).
    """
    gray = cv2.cvtColor(treated_bgr, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    n = g.size
    clip0 = float(np.mean(np.all(treated_bgr == 0, axis=2)))
    sat = float(np.sum(gray >= 240) / n)
    low = cv2.GaussianBlur(g, (0, 0), lowfreq_sigma)
    lowfreq_std = float(low.std())

    med = float(np.median(g))
    sig = max(1.0, float(mad_std(g)))
    mask = (g > med + ext_k * sig).astype(np.uint8)
    # Dilate a little so a fragmented structure counts as one region
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n_lab, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_lab > 1 else np.array([0])
    return {
        "clip0_frac": clip0,
        "sat_frac": sat,
        "lowfreq_std": lowfreq_std,
        "ext_area_max": int(areas.max()),
        "n_extended": int(np.sum(areas >= ext_min_area)),
    }
