"""
Contact sheets + statistics of a prepared dataset (asinh-stretched so dark sky is visible).
  python -m data_prep.inspect_dataset --root prepared
Writes prepared/_preview/*.png : pairs_synthetic, pairs_video (blur|sharp|blur|sharp ...), sharp_pool, real_blur
"""
import argparse, csv
from collections import Counter
from pathlib import Path
import numpy as np, cv2
from common.io_utils import load_image
from data_prep.standardize import stretch8


def sheet(tiles, cols, tile=256):
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--split", default="train"); a = ap.parse_args()
    root, rng = Path(a.root), np.random.default_rng(0)
    rows = list(csv.DictReader(open(root / "manifest.csv")))
    out = root / "_preview"; out.mkdir(exist_ok=True)
    pick = lambda origin: [r for r in rows if r["origin"] == origin and r["split"] == a.split]

    for origin, fname in (("synthetic", "pairs_synthetic"), ("video_pair", "pairs_video")):
        rs = pick(origin)
        if not rs: continue
        tiles = []
        for r in [rs[i] for i in rng.permutation(len(rs))[:a.n]]:
            p = root / "pairs" / a.split
            tiles += [stretch8(load_image(p / "blur" / f"{r['name']}.png")), stretch8(load_image(p / "sharp" / f"{r['name']}.png"))]
        cv2.imwrite(str(out / f"{fname}.png"), sheet(tiles, 4))
    for origin, sub, fname in (("image_sharp", "sharp", "sharp_pool"), ("real_blur", "real_blur", "real_blur")):
        rs = pick(origin)
        if rs:
            tiles = [stretch8(load_image(root / sub / a.split / f"{r['name']}.png")) for r in [rs[i] for i in rng.permutation(len(rs))[:a.n * 2]]]
            cv2.imwrite(str(out / f"{fname}.png"), sheet(tiles, 4))

    print("patches per split/origin:")
    for s in ("train", "val", "test"):
        print(f"  {s:<5}", dict(Counter(r["origin"] for r in rows if r["split"] == s)))
    syn = [r for r in rows if r["origin"] == "synthetic"]
    if syn:
        L = np.array([float(r["length"]) for r in syn]); ns = np.array([float(r["noise"]) for r in syn])
        print(f"synthetic blur length px: min {L.min():.1f} median {np.median(L):.1f} max {L.max():.1f}; "
              f"curved kernels {np.mean([r['ktype']=='curved' for r in syn]):.0%}")
        print(f"synthetic noise sigma: median {np.median(ns):.4f} (p10 {np.percentile(ns,10):.4f}, p90 {np.percentile(ns,90):.4f})")
    print("previews in", out)


if __name__ == "__main__":
    main()
