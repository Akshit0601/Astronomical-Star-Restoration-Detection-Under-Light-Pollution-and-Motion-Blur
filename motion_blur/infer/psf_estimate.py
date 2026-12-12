"""
Blind estimate of a LINEAR motion-blur kernel from the star streaks themselves.
A star (width sigma) smeared by a uniform line of length L has second moments
    along-streak variance = sigma^2 + L^2/12 ,  across-streak variance = sigma^2
so  L = sqrt(12 * (lambda_major - lambda_minor))  and the streak orientation gives the angle.
Uses only bright, well-measured stars and reports how coherent their orientations are (confidence).
"""
import numpy as np
from data_prep.quality import measure_stars, classify

CAL = 1.05         # empirical length correction (threshold truncation), calibrated on synthetic blurs


def _crops(g, size=1024, n=3, seed=0):
    h, w = g.shape
    if h <= size and w <= size:
        return [g]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        y = int(rng.integers(0, max(h - size, 0) + 1)); x = int(rng.integers(0, max(w - size, 0) + 1))
        out.append(g[y:y + size, x:x + size])
    return out


def diagnose(g, cfg):
    """label (sharp/blurred/ambiguous/unusable) + PSF estimate (std-image pixels)."""
    el, th, l1, l2, snr = [], [], [], [], []
    for c in _crops(g):
        m = measure_stars(c, cfg.star_k, 5, cfg.max_star_area, cfg.min_peak_snr)
        el.append(m["elong"]); th.append(m["theta"]); snr.append(m["snr"])
        l1.append((m["major"] / 2.355) ** 2); l2.append((m["minor"] / 2.355) ** 2)
    el, th, l1, l2, snr = (np.concatenate(a) if len(a) else np.array([]) for a in (el, th, l1, l2, snr))
    label, st = classify(el, th, cfg)
    out = dict(label=label, n_stars=len(el), length=None, angle=None, coherence=st.get("coherence", 0.0),
               med_elong=st.get("med_elong", float("nan")))
    sel = (el > 1.25) & (snr >= np.median(snr) if len(snr) else False)
    if sel.sum() >= 5:
        w = snr[sel]
        z = np.sum(w * np.exp(2j * th[sel])) / w.sum()
        theta = 0.5 * np.angle(z)                                   # image coords: x right, y down
        out["coherence"] = float(abs(z))
        out["angle"] = float((-np.degrees(theta)) % 180)            # -> convention of common.psf.motion_psf
        out["length"] = float(CAL * np.median(np.sqrt(12 * np.maximum(l1[sel] - l2[sel], 0))))
    return out
