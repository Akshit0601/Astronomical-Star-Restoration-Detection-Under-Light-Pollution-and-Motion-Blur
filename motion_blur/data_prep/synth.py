"""Synthetic motion blur for a sharp patch, with noise matched to the source's measured noise."""
import numpy as np
from common.psf import convolve
from common.synthetic import add_noise
from data_prep.psf_tools import random_trajectory_psf


def add_matched_noise(img, rng, sigma_ref=None, mode="match", min_sigma=0.0015):
    if mode != "match" or sigma_ref is None:
        return add_noise(img, rng)
    sky = max(float(np.median(img)), 1e-3)
    target = max(sigma_ref * rng.uniform(0.7, 1.4), min_sigma)   # floor: denoised/stacked sources still get realistic noise
    ps = float(np.exp(rng.uniform(np.log(300), np.log(5000))))
    ps = max(ps, sky / (0.7 * target ** 2))                    # Poisson part <= 70% of the noise budget
    read = float(np.sqrt(max(target ** 2 - sky / ps, 1e-6)))
    return add_noise(img, rng, ps, read)


def synth_pair(sharp, rng, cfg, noise_ref=None):
    psf, meta = random_trajectory_psf(rng, cfg.lmin, cfg.lmax, cfg.curved_frac)
    blur = add_matched_noise(convolve(sharp, psf), rng, noise_ref, cfg.noise_mode)
    return blur, psf, meta
