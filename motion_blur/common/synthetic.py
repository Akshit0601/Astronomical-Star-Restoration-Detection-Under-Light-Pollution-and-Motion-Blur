"""Synthetic star-field generator + degradation model (motion blur + Poisson/Gaussian noise)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .psf import convolve, random_motion_psf


def make_star_field(h=256, w=256, rng=None):
    rng = rng or np.random.default_rng()
    area = h * w / 256**2
    n = int(rng.integers(40, 300) * area) + 5
    fwhm = rng.uniform(1.8, 3.5)                       # "seeing"
    beta = rng.uniform(2.5, 4.5)                       # Moffat wings
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    sky = rng.uniform(0.01, 0.06)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w), sky, np.float32)
    img += (rng.uniform(-0.02, 0.02) * (xx / w - .5) + rng.uniform(-0.02, 0.02) * (yy / h - .5)).astype(np.float32)
    neb = gaussian_filter(rng.normal(size=(h, w)), 25)
    img += (rng.uniform(0, 0.03) * neb / (np.abs(neb).max() + 1e-9)).astype(np.float32)

    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h, n)
    amp = np.clip((rng.pareto(1.1, n) + 1) * 0.02, 0.01, 2.0)   # power-law brightness
    r = 12
    for x, y, a in zip(xs, ys, amp):
        x0, y0 = int(x), int(y)
        xa, xb, ya, yb = max(x0 - r, 0), min(x0 + r + 1, w), max(y0 - r, 0), min(y0 + r + 1, h)
        if xa >= xb or ya >= yb:
            continue
        gx, gy = np.meshgrid(np.arange(xa, xb) - x, np.arange(ya, yb) - y)
        img[ya:yb, xa:xb] += (a * (1 + (gx**2 + gy**2) / alpha**2) ** (-beta)).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


def add_noise(img, rng, photon_scale=None, read_sigma=None):
    photon_scale = photon_scale or float(np.exp(rng.uniform(np.log(300), np.log(5000))))
    read_sigma = read_sigma if read_sigma is not None else rng.uniform(0.001, 0.01)
    noisy = rng.poisson(np.clip(img, 0, None) * photon_scale) / photon_scale
    noisy = noisy + rng.normal(0, read_sigma, img.shape)
    return np.clip(noisy, 0, 1).astype(np.float32)


def degrade(sharp, rng, lmin=5, lmax=31):
    psf, length, angle = random_motion_psf(rng, lmin, lmax)
    blurred = convolve(sharp, psf)
    return add_noise(blurred, rng), {"psf": psf, "length": length, "angle": angle}


def make_pair(h=256, w=256, seed=None, lmin=5, lmax=31):
    rng = np.random.default_rng(seed)
    sharp = make_star_field(h, w, rng)
    blur, info = degrade(sharp, rng, lmin, lmax)
    return blur, sharp, info
