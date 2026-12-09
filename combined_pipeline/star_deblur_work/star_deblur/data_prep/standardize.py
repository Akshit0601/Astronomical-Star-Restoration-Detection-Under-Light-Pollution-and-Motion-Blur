"""Standardisation: any source -> linear-light grayscale float32, sky-normalised, star-scale matched."""
import numpy as np
import cv2
from data_prep.quality import measure_stars, SIGMA_FLOOR

_W = (0.2126, 0.7152, 0.0722)          # Rec.709 luma weights (applied to LINEAR rgb)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


_LUT8 = srgb_to_linear(np.arange(256, dtype=np.float32) / 255)


def to_linear_gray(arr, encoding="srgb", linearize=True):
    if arr.ndim == 2:
        arr = arr[..., None]
    chans = [(0, 1.0)] if arr.shape[2] < 3 else list(zip(range(3), _W))
    out = None
    for c, wt in chans:
        ch = arr[..., c]
        if ch.dtype == np.uint8:
            f = _LUT8[ch] if (linearize and encoding == "srgb") else ch.astype(np.float32) / 255
        else:
            f = ch.astype(np.float32) / (65535 if ch.dtype == np.uint16 else 1)
            if linearize and encoding == "srgb":
                f = srgb_to_linear(np.clip(f, 0, 1))
        out = wt * f if out is None else out + wt * f
    return np.ascontiguousarray(out, np.float32)


def normalize_sky(g, level=0.03, clamp=(0.25, 30.0)):
    """Single multiplicative gain so the sky background median sits at `level` (keeps linearity)."""
    sky = max(float(np.percentile(g[::4, ::4], 40)), 1e-4)
    gain = float(np.clip(level / sky, *clamp))
    return g * gain, gain, sky


_NB = np.ones((3, 3), np.uint8); _NB[1, 1] = 0


def remove_hot_pixels(g, k=8.0, ratio=0.12):
    """Isolated single-pixel spikes whose neighbours are all at sky level (sensor defects).
    Undersampled real stars always have bright neighbours, so they are kept."""
    med = cv2.medianBlur(g, 5)
    resid = g - med
    sig = max(1.4826 * float(np.median(np.abs(resid[::3, ::3]))), SIGMA_FLOOR)
    nb = cv2.dilate(g, _NB)
    hot = (resid > k * sig) & ((nb - med) < ratio * resid)
    g = g.copy()
    g[hot] = med[hot]
    return g, int(hot.sum())


def rescale(g, s):
    h, w = g.shape
    return cv2.resize(g, (max(int(round(w * s)), 1), max(int(round(h * s)), 1)), interpolation=cv2.INTER_AREA)


def estimate_scale(g, cfg, max_side):
    """Downscale factor (<=1) that brings the star width to ~target_fwhm. Uses the stars' MINOR axis,
    so it also works on motion-blurred frames. Never upscales."""
    h, w = g.shape
    cap = min(1.0, max_side / max(h, w))
    cy, cx = h // 2, w // 2
    crop = g[max(cy - 512, 0):cy + 512, max(cx - 512, 0):cx + 512]
    m = measure_stars(crop, cfg.star_k, 5, 4000, 15.0)
    s = 1.0
    if len(m["minor"]) >= 8:
        f = float(np.median(m["minor"]))
        if f > cfg.max_fwhm:
            s = max(cfg.target_fwhm / f, 0.2)
    return min(s, cap)


def stretch8(g, soft=0.02):
    """asinh display stretch for thumbnails / previews (never used for training data)."""
    v = np.arcsinh(np.clip(g, 0, None) / soft) / np.arcsinh(1.0 / soft)
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)
