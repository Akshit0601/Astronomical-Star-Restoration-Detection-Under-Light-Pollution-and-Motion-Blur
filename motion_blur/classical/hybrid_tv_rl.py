"""
Improved TV-regularised Richardson-Lucy hybrid for motion-blurred star fields.

Improvements over a plain TV-RL:
  1. Spatially adaptive TV weight: strong smoothing on the sky background (noise suppression),
     weak on stars (keeps peaks/flux, avoids blocky "staircase" stars).
  2. Biggs-Andrews vector extrapolation -> same quality in ~2-3x fewer iterations.
  3. Reflective boundary padding (no FFT wrap-around ringing).
  4. Relative-change early stopping and bounded TV denominator for stability.
  5. Optional light TV post-denoise on the background only.
"""
from dataclasses import dataclass, asdict, field
import numpy as np
from scipy.ndimage import gaussian_filter
from common.psf import convolve


@dataclass
class HybridParams:
    iters: int = 35
    lam: float = 0.015          # TV weight on background
    star_scale: float = 0.5     # TV weight multiplier on stars (0 = pure RL on stars)
    star_k: float = 6.5         # star threshold = median + k * robust sigma
    mask_sigma: float = 2.5     # feathering of star mask (px)
    tv_eps: float = 7.5e-4       # TV smoothing constant
    accel: bool = True          # Biggs-Andrews acceleration
    tol: float = 1e-5           # relative-change stop criterion
    post_tv: float = 0.0        # background-only Chambolle denoise weight (0 = off)
    pad_mode: str = "reflect"

    def to_dict(self):
        return asdict(self)


def _grad(u):
    return np.roll(u, -1, 1) - u, np.roll(u, -1, 0) - u


def _tv_div(u, eps):
    gx, gy = _grad(u)
    n = np.sqrt(gx * gx + gy * gy + eps * eps)
    px, py = gx / n, gy / n
    return (px - np.roll(px, 1, 1)) + (py - np.roll(py, 1, 0))


def star_mask(y, k=4.0, sigma=2.0):
    """Soft [0,1] mask of bright (star / streak) pixels."""
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med)) + 1e-6
    m = (y > med + k * mad).astype(np.float64)
    return np.clip(gaussian_filter(m, sigma) * 2.0, 0, 1) if sigma > 0 else m


def hybrid_tv_rl(y, psf, params: HybridParams | None = None, return_info=False):
    p = params or HybridParams()
    eps = 1e-6
    y = np.clip(y.astype(np.float64), 0, None)
    pad = min(max(psf.shape), min(y.shape) - 1)
    yp = np.pad(y, pad, mode=p.pad_mode)
    psf_flip = psf[::-1, ::-1]

    m = star_mask(yp, p.star_k, p.mask_sigma)
    lam_map = p.lam * (1.0 - m * (1.0 - p.star_scale))

    x = yp.copy()
    yk, x_old, g_prev = x.copy(), x.copy(), None
    used = p.iters
    for k in range(p.iters):
        Hy = convolve(yk, psf, "reflect") + eps
        corr = convolve(yp / Hy, psf_flip, "reflect")
        reg = np.clip(1.0 - lam_map * _tv_div(yk, p.tv_eps), 0.5, 2.0)
        x_new = np.clip(yk * corr / reg, 0, None)

        g = x_new - yk
        alpha = 0.0
        if p.accel and g_prev is not None:
            alpha = float(np.clip((g * g_prev).sum() / ((g_prev * g_prev).sum() + 1e-12), 0, 1))
        yk = np.clip(x_new + alpha * (x_new - x_old), 0, None)

        rel = np.linalg.norm(x_new - x_old) / (np.linalg.norm(x_old) + 1e-12)
        x_old, g_prev, x = x_new, g, x_new
        if rel < p.tol:
            used = k + 1
            break

    out = x[pad:-pad, pad:-pad]
    if p.post_tv > 0:
        from skimage.restoration import denoise_tv_chambolle
        den = denoise_tv_chambolle(out, weight=p.post_tv)
        mc = m[pad:-pad, pad:-pad]
        out = mc * out + (1 - mc) * den
    out = np.clip(out, 0, 1).astype(np.float32)
    return (out, {"iters_used": used}) if return_info else out
