"""
Benchmark all methods on a held-out synthetic test set (seeds never used in tuning/training).
  python -m scripts.compare --params tuned_params.json --ckpt runs/nafnet_small/best.pt --n 50
Classical methods get the true PSF perturbed by --psf-jitter (realistic PSF-estimation error);
NAFNet is blind (no PSF needed).
"""
import argparse, json
from pathlib import Path
import numpy as np
from common.synthetic import make_pair
from common.psf import motion_psf
from common.metrics import evaluate
from common.io_utils import save_image
from classical.hybrid_tv_rl import HybridParams, hybrid_tv_rl

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--params", default=None); ap.add_argument("--ckpt", default=None)
ap.add_argument("--psf-jitter", type=float, default=0.5)
ap.add_argument("--save-samples", default=None)
a = ap.parse_args()

methods = {"blurred": None,
           "RL (no TV)": HybridParams(lam=0.0, accel=False, iters=30),
           "hybrid default": HybridParams()}
if a.params:
    methods["hybrid tuned"] = HybridParams(**json.load(open(a.params)))

net = None
if a.ckpt:
    import torch
    from ml.predict import load_model, predict_array
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = (load_model(a.ckpt, dev), dev, predict_array)

res = {k: [] for k in list(methods) + (["NAFNet"] if net else [])}
rng = np.random.default_rng(7)
for i in range(a.n):
    blur, gt, info = make_pair(a.size, a.size, seed=50_000_000 + i)
    L = max(info["length"] + rng.uniform(-a.psf_jitter, a.psf_jitter), 1)
    psf = motion_psf(L, info["angle"] + rng.uniform(-2 * a.psf_jitter, 2 * a.psf_jitter))
    outs = {k: blur if p is None else hybrid_tv_rl(blur, psf, p) for k, p in methods.items()}
    if net:
        m, dev, pa = net
        outs["NAFNet"] = pa(m, blur, dev)
    for k, o in outs.items():
        res[k].append(evaluate(gt, o))
    if a.save_samples and i < 5:
        d = Path(a.save_samples); d.mkdir(parents=True, exist_ok=True)
        save_image(d / f"{i}.png", np.hstack([blur, *[outs[k] for k in list(outs)[1:]], gt]), bit16=False)

print(f"\n{'method':<16}{'PSNR':>8}{'SSIM':>8}{'flux':>8}{'bgRMSE':>9}")
for k, v in res.items():
    mean = lambda m: float(np.nanmean([x[m] for x in v]))
    print(f"{k:<16}{mean('psnr'):8.2f}{mean('ssim'):8.3f}{mean('flux_ratio'):8.3f}{mean('bg_rmse'):9.4f}")
print("(flux = restored/true flux on stars, ideal 1.0; columns in saved samples: blur | methods... | ground truth)")
