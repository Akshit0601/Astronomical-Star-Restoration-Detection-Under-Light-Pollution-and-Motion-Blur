"""
End-to-end sanity check on fabricated sources with KNOWN ground truth:
  python -m data_prep.selftest [--keep]
Verifies: all formats read, sharp/blurred labelling, no split leakage, video pairs are physically consistent
(conv(sharp, measured psf) == blur) and that the measured camera path matches the simulated one.
"""
import argparse, csv, shutil, tempfile, sys
from pathlib import Path
import numpy as np, cv2
from common.synthetic import make_star_field, add_noise
from common.psf import motion_psf, convolve
from common.io_utils import load_image
from common.metrics import evaluate
from data_prep.config import PrepConfig
from data_prep.standardize import srgb_to_linear


def lin2srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def to8(lin, tint=(1.0, 0.95, 0.9)):
    s = lin2srgb(lin)
    return (np.stack([s * t for t in tint[::-1]], -1) * 255 + .5).astype(np.uint8)       # BGR


def make_sources(d, rng):
    d.mkdir(parents=True, exist_ok=True)
    for i, (h, w) in enumerate([(800, 1100), (700, 900), (900, 700)]):
        cv2.imwrite(str(d / f"sharp_{i}.png"), to8(make_star_field(h, w, rng)))
    tif = make_star_field(768, 1024, rng)
    cv2.imwrite(str(d / "sharp_linear16.tif"), (np.clip(tif, 0, 1) * 65535).astype(np.uint16))
    cv2.imwrite(str(d / "sharp_jpg.jpg"), to8(make_star_field(800, 800, rng)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    for i, (L, A) in enumerate([(15, 30), (22, 100)]):
        f = make_star_field(800, 1000, rng)
        b = add_noise(convolve(f, motion_psf(L, A)), rng, 2000, 0.004)
        cv2.imwrite(str(d / f"blurred_{i}.{'jpg' if i == 0 else 'png'}"), to8(b))
    # videos: 540x960, 8-bit sRGB, lossy mp4v
    base = make_star_field(540, 960, rng)
    for name, vel in [("static", (0, 0)), ("moving", (1.2, 0.6)), ("fast", (6.0, 2.0))]:
        vw = cv2.VideoWriter(str(d / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
        for i in range(90):
            M = np.float32([[1, 0, vel[0] * i], [0, 1, vel[1] * i]])
            fr = cv2.warpAffine(base, M, (960, 540), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            vw.write(to8(add_noise(np.clip(fr, 0, 1), rng, 3000, 0.003)))
        vw.release()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="starprep_")); src, dst = tmp / "src", tmp / "out"
    rng = np.random.default_rng(0)
    make_sources(src, rng)
    from data_prep import build_dataset
    sys.argv = ["x", "--src", str(src), "--dst", str(dst), "--max-bins", "3", "--max-patches-per-image", "6",
                "--patches-per-bin", "4", "--val-frac", "0.2", "--test-frac", "0.2"]
    build_dataset.main()

    rows = list(csv.DictReader(open(dst / "manifest.csv")))
    ok = True
    def check(cond, msg):
        nonlocal ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + msg)

    src_lab = {}
    for r in rows:
        src_lab.setdefault(r["source"], r["label"] if "label" in r and r["label"] else r["origin"])
    print("\nlabels:", {k: v for k, v in src_lab.items()})
    for k, v in src_lab.items():
        if k.startswith("sharp"): check(v == "sharp", f"{k} labelled sharp")
        if k.startswith("blurred"): check(v == "blurred", f"{k} labelled blurred")
    splits = {}
    for r in rows: splits.setdefault(r["source"], set()).add(r["split"])
    check(all(len(s) == 1 for s in splits.values()), "no source appears in more than one split")
    check((dst / "real_blur").exists() and any((dst / "real_blur").rglob("*.png")), "real_blur patches written")

    # video pair consistency
    vp = [r for r in rows if r["origin"] == "video_pair"]
    print(f"\nvideo pairs: {len(vp)} (from {sorted({r['source'] for r in vp})})")
    check(vp and all("moving" in r["source"] for r in vp), "pairs come only from the slow-moving video (not static / fast)")
    if vp:
        psnrs, lens = [], []
        for r in vp:
            sp = dst / "pairs" / r["split"]
            blur, sharp = load_image(sp / "blur" / f"{r['name']}.png"), load_image(sp / "sharp" / f"{r['name']}.png")
            psf = np.load(sp / "psf" / f"{r['name']}.npy")
            psnrs.append(evaluate(blur, convolve(sharp, psf))["psnr"]); lens.append(float(r["path_px"]))
        print(f"   conv(sharp, measured psf) vs blur PSNR: mean {np.mean(psnrs):.1f} dB;  measured path {np.mean(lens):.1f}px "
              f"(simulated 14 steps x {np.hypot(1.2, .6):.2f} = {14*np.hypot(1.2,.6):.1f}px)")
        check(np.mean(psnrs) > 35, "video pair is physically consistent (blur == sharp (*) measured PSF)")
        check(abs(np.mean(lens) - 14 * np.hypot(1.2, .6)) < 1.5, "measured camera path matches simulated path")
    stacks = {r["source"] for r in rows if r["origin"] == "video_stack"}
    check({"static.mp4", "moving.mp4", "fast.mp4"} <= stacks, f"clean stacked ground truth from all videos {sorted(stacks)}")
    syn = [r for r in rows if r["origin"] == "synthetic"]
    check(len(syn) > 10, f"{len(syn)} synthetic pairs written")
    print("\nSELFTEST", "PASSED" if ok else "FAILED", "| output kept at" if a.keep else "")
    if a.keep: print(tmp)
    else: shutil.rmtree(tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
