"""Kernels from arbitrary camera paths (used for real video blur AND curved hand-shake synthesis)."""
import numpy as np
from common.psf import motion_psf


def _splat(psf, xs, ys, w):
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    n = psf.shape[0]
    for yy, xx, ww in ((y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx),
                       (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)):
        ok = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
        np.add.at(psf, (yy[ok], xx[ok]), (ww * w)[ok])


def path_to_psf(offsets, samples=24, max_size=129):
    """offsets: (N,2) x,y positions relative to the path centroid (px). Consecutive points are joined by
    uniform-speed segments (continuous exposure). Returns an odd-sized kernel summing to 1."""
    off = np.asarray(offsets, np.float64)
    r = float(np.abs(off).max())
    size = int(2 * np.ceil(r) + 5)
    size = min(size + (size % 2 == 0), max_size - (max_size % 2 == 0))
    c = size // 2
    psf = np.zeros((size, size))
    t = (np.arange(samples) + 0.5) / samples
    for a, b in zip(off[:-1], off[1:]):
        pts = a[None] + (b - a)[None] * t[:, None]
        _splat(psf, c + pts[:, 0], c + pts[:, 1], np.ones(samples))
    return psf / psf.sum()


def random_trajectory_psf(rng, lmin=5, lmax=31, curved_frac=0.3):
    """Linear motion (like our original model) or a smooth random-walk path (hand shake)."""
    L = rng.uniform(lmin, lmax)
    if rng.random() >= curved_frac:
        ang = rng.uniform(0, 180)
        return motion_psf(L, ang), dict(ktype="linear", length=float(L), angle=float(ang))
    T, th0, curv = 48, rng.uniform(0, 2 * np.pi), rng.uniform(0.03, 0.18)
    heading = th0 + np.cumsum(rng.normal(0, curv, T))
    pos = np.vstack([[0, 0], np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1), 0)])
    pos *= L / np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()
    pos -= pos.mean(0)
    chord = pos[-1] - pos[0]
    return path_to_psf(pos, samples=6), dict(ktype="curved", length=float(L),
                                              angle=float(np.degrees(np.arctan2(-chord[1], chord[0])) % 180))
