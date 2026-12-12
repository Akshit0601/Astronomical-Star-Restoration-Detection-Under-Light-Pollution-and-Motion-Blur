"""Point-spread-function helpers and FFT convolution with reflective boundary handling."""
import numpy as np
from scipy.signal import fftconvolve


def motion_psf(length: float, angle_deg: float, size: int | None = None) -> np.ndarray:
    """Sub-pixel accurate linear motion-blur kernel (odd size, sums to 1)."""
    length = max(float(length), 1.0)
    if size is None:
        size = int(2 * np.ceil(length / 2) + 3)
    size += int(size % 2 == 0)
    psf = np.zeros((size, size), np.float64)
    c = size // 2
    th = np.deg2rad(angle_deg)
    dx, dy = np.cos(th), -np.sin(th)
    for t in np.linspace(-length / 2, length / 2, int(np.ceil(length * 8)) + 1):
        x, y = c + t * dx, c + t * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for yy, xx, w in ((y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx),
                          (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)):
            if 0 <= yy < size and 0 <= xx < size:
                psf[yy, xx] += w
    return psf / psf.sum()


def random_motion_psf(rng: np.random.Generator, lmin=5, lmax=31):
    length = rng.uniform(lmin, lmax)
    angle = rng.uniform(0, 180)
    return motion_psf(length, angle), length, angle


def convolve(img: np.ndarray, psf: np.ndarray, pad_mode: str = "reflect") -> np.ndarray:
    """H @ img with boundary padding (avoids FFT wrap-around ringing)."""
    p = max(psf.shape) // 2 + 1
    p = min(p, min(img.shape) - 1)
    padded = np.pad(img, p, mode=pad_mode)
    out = fftconvolve(padded, psf, mode="same")
    return out[p:-p, p:-p]
