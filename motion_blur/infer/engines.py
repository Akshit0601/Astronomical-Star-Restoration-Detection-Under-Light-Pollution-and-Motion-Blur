"""Both models behind the same tiny interface. torch is imported lazily so the classical path works without it."""
import json
from dataclasses import replace
import numpy as np
from classical.hybrid_tv_rl import HybridParams, hybrid_tv_rl
from data_prep.quality import noise_sigma

NOISE_REF = 0.007     # typical noise (sky-normalised image) of the tuning data; TV weight scales with noise / NOISE_REF


class ClassicalEngine:
    """Tuned TV-RL hybrid. Needs a PSF (estimated blindly from the stars, or given)."""
    needs_psf = True

    def __init__(self, params_path=None, auto_noise=True):
        self.params = HybridParams(**json.load(open(params_path))) if params_path else HybridParams()
        self.auto_noise, self.last_lam = auto_noise, self.params.lam

    def __call__(self, g, psf):
        p = self.params
        if self.auto_noise:
            # the best TV weight grows with image noise (validated across 4 noise levels: stays at/above the best fixed weight)
            p = replace(p, lam=p.lam * float(np.clip(noise_sigma(g) / NOISE_REF, 0.5, 4.0)))
        self.last_lam = p.lam
        return hybrid_tv_rl(g, psf, p)


class NafnetEngine:
    """Blind NAFNet (no PSF needed); tiled inference so large frames fit in memory."""
    needs_psf = False

    def __init__(self, ckpt, tile=512, overlap=64, device=None, raw=False):
        import torch
        from ml.predict import load_model, predict_array
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(ckpt, self.dev, not raw)
        self._predict, self.tile, self.overlap = predict_array, tile, overlap
        print(f"NAFNet loaded on {self.dev}" + (" (CPU inference is slow for big images/videos)" if self.dev == "cpu" else ""))

    def __call__(self, g):
        return self._predict(self.model, np.ascontiguousarray(g, np.float32), self.dev, self.tile, self.overlap)
