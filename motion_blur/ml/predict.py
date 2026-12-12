"""
python -m ml.predict --ckpt runs/nafnet_small/best.pt --input blurred.png --output out/
python -m ml.predict --ckpt ... --input folder_of_images --output out/ --tile 512 --overlap 64
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from ml.nafnet import build_nafnet
from common.io_utils import load_image, save_image
from ml.dataset import EXTS


def load_model(ckpt, dev, use_ema=True):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    m = build_nafnet(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["ema" if use_ema else "raw"])
    return m.eval()


def _starts(n, tile, stride):
    s = list(range(0, max(n - tile, 0) + 1, stride))
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


@torch.no_grad()
def predict_array(model, img, dev, tile=512, overlap=64):
    """img: (H,W) float [0,1]. Tiled inference with feathered blending (handles large astro frames)."""
    h, w = img.shape
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None, None].to(dev)
    if h <= tile and w <= tile:
        return model(t(img)).clamp(0, 1)[0, 0].cpu().numpy()
    tile = min(tile, h, w)
    overlap = min(overlap, tile // 2 - 1)
    ramp = np.ones(tile, np.float32)
    if overlap > 0:
        r = np.linspace(0, 1, overlap + 2, dtype=np.float32)[1:-1]
        ramp[:overlap], ramp[-overlap:] = r, r[::-1]
    win = np.outer(ramp, ramp)
    acc, wsum = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for y in _starts(h, tile, tile - overlap):
        for x in _starts(w, tile, tile - overlap):
            o = model(t(img[y:y + tile, x:x + tile]))[0, 0].cpu().numpy()
            acc[y:y + tile, x:x + tile] += o * win
            wsum[y:y + tile, x:x + tile] += win
    return np.clip(acc / wsum, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--raw", action="store_true", help="use raw instead of EMA weights")
    ap.add_argument("--bit8", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, dev, not a.raw)
    src = Path(a.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS) if src.is_dir() else [src]
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    for f in files:
        res = predict_array(model, load_image(f), dev, a.tile, a.overlap)
        save_image(out / f"{f.stem}_deblur.png", res, bit16=not a.bit8)
        print("saved", out / f"{f.stem}_deblur.png")


if __name__ == "__main__":
    main()
