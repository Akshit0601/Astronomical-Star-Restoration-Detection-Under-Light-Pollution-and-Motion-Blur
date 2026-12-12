import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def evaluate(gt: np.ndarray, pred: np.ndarray) -> dict:
    """PSNR/SSIM plus astro-specific checks (flux conservation, background noise)."""
    pred = np.clip(pred, 0, 1)
    star = gt > np.median(gt) + 0.15
    bg = ~star
    return {
        "psnr": peak_signal_noise_ratio(gt, pred, data_range=1.0),
        "ssim": structural_similarity(gt, pred, data_range=1.0),
        "flux_ratio": float(pred[star].sum() / max(gt[star].sum(), 1e-9)) if star.any() else float("nan"),
        "bg_rmse": float(np.sqrt(np.mean((pred[bg] - gt[bg]) ** 2))),
    }
