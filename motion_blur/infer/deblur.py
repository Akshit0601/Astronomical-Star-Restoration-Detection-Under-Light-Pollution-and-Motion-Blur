"""
Deblur NEW, unprepared photos / videos with the trained models. Handles heic/tif/jpg/png and mov/mp4 automatically.

  # ML only (blind, no PSF needed)
  python -m infer.deblur --input new_photo.heic --output results --method ml --ckpt runs/nafnet_small/best.pt
  # classical only (PSF estimated from star streaks, or --length/--angle in ORIGINAL pixels)
  python -m infer.deblur --input photos_folder --output results --method classical --params tuned_params.json
  # both + side-by-side comparison sheet
  python -m infer.deblur --input clip.mp4 --output results --method both --ckpt ... --params ... --side-by-side
"""
import argparse, csv
from pathlib import Path
import numpy as np
import cv2
from common.io_utils import save_image
from data_prep.config import PrepConfig
from data_prep.readers import read_image, IMAGE_EXTS, VIDEO_EXTS
from data_prep.standardize import stretch8
from infer.engines import ClassicalEngine, NafnetEngine
from infer.pipeline import deblur_array
from infer.video import deblur_video


def compare_sheet(std_in, std_out, max_w=700):
    panels = [("input", std_in)] + [(k, v) for k, v in std_out.items()]
    tiles = []
    for name, im in panels:
        s = min(1.0, max_w / im.shape[1])
        t = cv2.cvtColor(stretch8(cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)), cv2.COLOR_GRAY2BGR)
        cv2.putText(t, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    return np.hstack(tiles)


def run_image(path, out, engines, cfg, a, rows):
    arr, enc = read_image(path, cfg.tif16_linear)
    manual = (a.length, a.angle) if a.length is not None and a.angle is not None else None
    r = deblur_array(arr, enc, engines, cfg, manual, a.restore_size)
    std, info, stem = r["std"], r["info"], Path(path).stem
    print(f"\n{Path(path).name}: label={r['diag']['label']} scale={info.scale:.2f} gain={info.gain:.1f} "
          f"stars={r['diag']['n_stars']}")
    for n in r["notes"]:
        print("   -", n)
    for name, lin in r["lin_out"].items():
        save_image(out / f"{stem}_{name}.png", std.display(lin, info), bit16=True)
        if a.save_linear:
            save_image(out / f"{stem}_{name}_linear.png", lin, bit16=True)
    if r["std_out"]:
        cv2.imwrite(str(out / f"{stem}_compare.jpg"), compare_sheet(r["std_in"], r["std_out"]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    d = r["diag"]
    rows.append(dict(file=Path(path).name, label=d["label"], n_stars=d["n_stars"], est_length_px=None if d["length"] is None else round(d["length"] / info.scale, 1),
                     est_angle=None if d["angle"] is None else round(d["angle"]), coherence=round(d["coherence"], 2),
                     gain=round(info.gain, 2), scale=round(info.scale, 3), outputs=",".join(r["lin_out"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--method", choices=["ml", "classical", "both"], default="both")
    ap.add_argument("--ckpt"); ap.add_argument("--params")
    ap.add_argument("--no-auto-noise", action="store_true", help="classical: use the tuned TV weight as-is (no noise scaling)")
    ap.add_argument("--length", type=float, help="blur length in ORIGINAL pixels (classical; default: estimated)")
    ap.add_argument("--angle", type=float, help="blur angle in degrees (classical; default: estimated)")
    ap.add_argument("--restore-size", action="store_true", help="resize result back to the source resolution")
    ap.add_argument("--save-linear", action="store_true")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--tile", type=int, default=512); ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--every", type=int, default=1, help="video: process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=None); ap.add_argument("--psf-frames", type=int, default=8)
    ap.add_argument("--side-by-side", action="store_true", help="video: write input|output")
    a = ap.parse_args()

    cfg = PrepConfig()
    if a.max_side: cfg.max_side = a.max_side
    engines = {}
    if a.method in ("classical", "both"):
        engines["classical"] = ClassicalEngine(a.params, auto_noise=not a.no_auto_noise)
    if a.method in ("ml", "both"):
        if not a.ckpt:
            ap.error("--ckpt is required for --method ml/both")
        engines["ml"] = NafnetEngine(a.ckpt, a.tile, a.overlap)

    src, out = Path(a.input), Path(a.output); out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS) if src.is_dir() else [src]
    rows = []
    for f in files:
        try:
            if f.suffix.lower() in VIDEO_EXTS:
                manual = (a.length, a.angle) if a.length is not None and a.angle is not None else None
                deblur_video(f, out, engines, cfg, manual, a.every, a.max_frames, a.psf_frames, a.restore_size, a.side_by_side)
            else:
                run_image(f, out, engines, cfg, a, rows)
        except Exception as e:
            print(f"{f.name}: FAILED ({type(e).__name__}: {e})")
    if rows:
        with open(out / "report.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\ndone -> {out}")


if __name__ == "__main__":
    main()
