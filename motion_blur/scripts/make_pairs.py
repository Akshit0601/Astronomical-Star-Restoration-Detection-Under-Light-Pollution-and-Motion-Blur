"""
Preprocessing: turn a folder of SHARP star images into fixed blur/sharp training pairs on disk
(useful for reproducible experiments or for training other tools).
  python -m scripts.make_pairs --src data/sharp --dst data/pairs --patch 256 --per-image 20
Also writes psf_info.json (length/angle per file) for evaluating the classical hybrid.
"""
import argparse, json
from pathlib import Path
import numpy as np
from common.io_utils import load_image, save_image
from common.synthetic import degrade
from ml.dataset import EXTS

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
ap.add_argument("--patch", type=int, default=256); ap.add_argument("--per-image", type=int, default=20)
ap.add_argument("--lmin", type=float, default=5); ap.add_argument("--lmax", type=float, default=31)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
dst = Path(a.dst)
(dst / "blur").mkdir(parents=True, exist_ok=True); (dst / "sharp").mkdir(exist_ok=True)
info = {}
for f in sorted(p for p in Path(a.src).iterdir() if p.suffix.lower() in EXTS):
    img = load_image(f)
    h, w = img.shape
    for i in range(a.per_image):
        y, x = int(rng.integers(0, h - a.patch + 1)), int(rng.integers(0, w - a.patch + 1))
        sharp = img[y:y + a.patch, x:x + a.patch]
        blur, d = degrade(sharp, rng, a.lmin, a.lmax)
        name = f"{f.stem}_{i:03d}"
        save_image(dst / "sharp" / f"{name}.png", sharp); save_image(dst / "blur" / f"{name}.png", blur)
        info[name] = {"length": d["length"], "angle": d["angle"]}
json.dump(info, open(dst / "psf_info.json", "w"), indent=1)
print("wrote", len(info), "pairs to", dst)
