"""Star detection, noise estimation, patch validity and sharp/blurred classification."""
import numpy as np
import cv2
from scipy import ndimage as ndi

SIGMA_FLOOR = 4e-4
_LAP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(img):
    """Robust Immerkaer noise estimate (stars/gradients barely affect the median)."""
    r = cv2.filter2D(np.ascontiguousarray(img, np.float32), -1, _LAP, borderType=cv2.BORDER_REFLECT)
    return float(max(1.4826 * np.median(np.abs(r - np.median(r))) / 6.0, 1e-5))


def background(img):
    h, w = img.shape
    small = cv2.resize(img, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(ndi.median_filter(small, size=9, mode="reflect"), (w, h), interpolation=cv2.INTER_LINEAR)


def measure_stars(img, k=5.0, min_area=5, max_area=600, min_peak_snr=12.0):
    """Threshold + connected components + intensity-weighted second moments.
    elongation = sqrt(l1/l2); a motion streak has a large elongation with a common orientation,
    and its MINOR axis still measures the true star width (used to pick the rescale factor)."""
    img = np.ascontiguousarray(img, np.float32)
    H, W = img.shape
    resid = img - background(img)
    sigma = max(1.4826 * np.median(np.abs(resid - np.median(resid))), SIGMA_FLOOR)
    lab, n = ndi.label(resid > k * sigma, structure=np.ones((3, 3)))
    out = dict(n_all=0, big_frac=0.0, sigma=float(sigma), elong=[], theta=[], minor=[], major=[], snr=[])
    big = 0
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        ys, xs = sl
        m = lab[sl] == i
        area = int(m.sum())
        if area > max_area:
            big += area
            continue
        if area < 3:
            continue
        out["n_all"] += 1
        if area < min_area or ys.start == 0 or xs.start == 0 or ys.stop == H or xs.stop == W:
            continue
        w = resid[sl][m].astype(np.float64)
        snr = w.max() / sigma
        if snr < min_peak_snr:
            continue
        yy, xx = np.nonzero(m)
        ws = w.sum()
        cx, cy = (w * xx).sum() / ws, (w * yy).sum() / ws
        cxx = (w * (xx - cx) ** 2).sum() / ws + 1 / 12
        cyy = (w * (yy - cy) ** 2).sum() / ws + 1 / 12
        cxy = (w * (xx - cx) * (yy - cy)).sum() / ws
        tr, disc = cxx + cyy, np.sqrt(max((cxx - cyy) ** 2 / 4 + cxy ** 2, 0))
        l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-3)
        out["elong"].append(np.sqrt(l1 / l2)); out["theta"].append(0.5 * np.arctan2(2 * cxy, cxx - cyy))
        out["minor"].append(2.355 * np.sqrt(l2)); out["major"].append(2.355 * np.sqrt(l1)); out["snr"].append(snr)
    out["big_frac"] = big / (H * W)
    for k_ in ("elong", "theta", "minor", "major", "snr"):
        out[k_] = np.asarray(out[k_], np.float64)
    return out


def analyze_patch(p, cfg):
    m = measure_stars(p, cfg.star_k, 5, cfg.max_star_area, cfg.min_peak_snr)
    sat = float((p >= 0.999).mean())
    ok = m["n_all"] >= cfg.min_stars and m["big_frac"] <= cfg.max_big_frac and sat <= cfg.max_sat_frac
    return dict(valid=bool(ok), n_stars=m["n_all"], big_frac=m["big_frac"], sat=sat, noise=noise_sigma(p),
                bg=float(np.median(p)), elong=m["elong"], theta=m["theta"],
                med_elong=float(np.median(m["elong"])) if len(m["elong"]) else float("nan"))


def classify(elong, theta, cfg):
    n = len(elong)
    if n < cfg.min_label_stars:
        return "unusable", dict(n_meas=n)
    med, frac = float(np.median(elong)), float((elong > 1.8).mean())
    sel = elong > 1.4
    coh = float(abs(np.mean(np.exp(2j * theta[sel])))) if sel.sum() >= 5 else 0.0   # shared streak direction
    if med <= cfg.sharp_elong_max and frac < 0.25:
        label = "sharp"
    elif med >= cfg.blur_elong_min or (med >= 1.5 and coh >= 0.7):
        label = "blurred"
    else:
        label = "ambiguous"
    return label, dict(n_meas=n, med_elong=med, frac_elong=frac, coherence=coh)
