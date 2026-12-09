"""
python -m infer.selftest [--ckpt runs/nafnet_small/best.pt]
Fabricates an unprepared blurred photo + video with KNOWN blur, runs the full inference path and checks it.
Without --ckpt the ML engine is replaced by an identity stand-in (tests plumbing only, not the network).
"""
import argparse, sys, tempfile, shutil
from pathlib import Path
import numpy as np, cv2
from common.synthetic import make_star_field, add_noise
from common.psf import motion_psf, convolve
from common.metrics import evaluate
from data_prep.config import PrepConfig
from data_prep.standardize import to_linear_gray
from data_prep.selftest import to8
from infer.engines import ClassicalEngine
from infer.pipeline import deblur_array


class Identity:
    needs_psf = False
    def __call__(self, g): return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt"); a = ap.parse_args()
    cfg, ok = PrepConfig(), True
    tmp = Path(tempfile.mkdtemp(prefix="infer_"))
    def check(c, m):
        nonlocal ok; ok &= bool(c); print(("PASS  " if c else "FAIL  ") + m)

    rng = np.random.default_rng(11)
    L, A = 18.0, 40.0
    sharp = make_star_field(800, 1100, rng)
    blur = add_noise(convolve(sharp, motion_psf(L, A)), rng, 2500, 0.004)
    cv2.imwrite(str(tmp / "new_photo.png"), to8(blur)); cv2.imwrite(str(tmp / "truth.png"), to8(sharp))
    arr = cv2.imread(str(tmp / "new_photo.png"), cv2.IMREAD_UNCHANGED)[..., ::-1]
    gt = to_linear_gray(cv2.imread(str(tmp / "truth.png"), cv2.IMREAD_UNCHANGED)[..., ::-1], "srgb")
    bl = to_linear_gray(arr, "srgb")

    engines = {"classical": ClassicalEngine(), "ml": Identity()}
    if a.ckpt:
        from infer.engines import NafnetEngine
        engines["ml"] = NafnetEngine(a.ckpt)
    r = deblur_array(arr, "srgb", engines, cfg)
    d = r["diag"]
    print("notes:", *r["notes"], sep="\n  - ")
    check(d["label"] == "blurred", f"new photo diagnosed as blurred (label={d['label']})")
    check(abs(d["length"] - L) < 0.1 * L and min(abs(d["angle"] - A), 180 - abs(d["angle"] - A)) < 4,
          f"blind PSF estimate L={d['length']:.1f} (true {L}), angle={d['angle']:.0f} (true {A:.0f})")
    m0, m1 = evaluate(gt, bl), evaluate(gt, r["lin_out"]["classical"])
    print(f"      blurred   PSNR {m0['psnr']:.2f}  SSIM {m0['ssim']:.3f}  flux {m0['flux_ratio']:.2f}")
    print(f"      classical PSNR {m1['psnr']:.2f}  SSIM {m1['ssim']:.3f}  flux {m1['flux_ratio']:.2f}   (blind PSF)")
    check(m1["psnr"] > m0["psnr"] + 1.0 and m1["flux_ratio"] > m0["flux_ratio"], "classical (blind PSF) clearly improves on the blurred input")
    if a.ckpt:
        m2 = evaluate(gt, r["lin_out"]["ml"])
        print(f"      NAFNet    PSNR {m2['psnr']:.2f}  SSIM {m2['ssim']:.3f}  flux {m2['flux_ratio']:.2f}")
        check(m2["psnr"] > m0["psnr"], "NAFNet improves on the blurred input")

    # ---- CLI on image + video ---------------------------------------------------------------------------
    vid_src = tmp / "clips"; vid_src.mkdir()
    base = make_star_field(540, 960, rng)
    vw = cv2.VideoWriter(str(vid_src / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for i in range(10):
        f = add_noise(convolve(base, motion_psf(14, 20)), rng, 3000, 0.003)
        vw.write(to8(f))
    vw.release()
    shutil.copy(tmp / "new_photo.png", vid_src / "new_photo.png")
    from infer import deblur
    sys.argv = ["x", "--input", str(vid_src), "--output", str(tmp / "res"), "--method", "classical", "--side-by-side", "--psf-frames", "4"]
    deblur.main()
    res = tmp / "res"
    check((res / "new_photo_classical.png").exists() and (res / "new_photo_compare.jpg").exists() and (res / "report.csv").exists(),
          "image outputs written (deblurred png, compare sheet, report.csv)")
    cap = cv2.VideoCapture(str(res / "clip_classical.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); cap.release()
    check(n == 10 and w == 1920, f"video output has {n} frames, side-by-side width {w}")
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    shutil.rmtree(tmp)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
