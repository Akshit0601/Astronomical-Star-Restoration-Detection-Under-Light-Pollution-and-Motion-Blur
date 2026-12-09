"""
run_combined_pipeline.py

Combined astrophotography restoration pipeline:
  1. Load motion-blurred images from combined_pipeline/og/
  2. Add synthetic light pollution B(x,y) + noise via src/lp_synth.py -> noisy (mb + lp)
  3. Run DAOStarFinder on noisy (mb + lp)
  4. Treat light pollution with LPUNet (train_results/best.pt) -> lp_ml
  5. Treat motion blur with NAFNet (combined_pipeline/star_deblur_work/runs/nafnet_small/best.pt) -> mb_ml
  6. Run DAOStarFinder on treated (lp_ml + mb_ml)
  7. Save noisy, treated, detection overlays, stacked comparisons, and metadata (CSV + JSON).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
STAR_DEBLUR_ROOT = REPO_ROOT / "combined_pipeline" / "star_deblur_work" / "star_deblur"
SRC_ROOT = REPO_ROOT / "src"

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(STAR_DEBLUR_ROOT))

from benchmark_star_detector import run_detection  # noqa: E402
from compare_tophat_unet import load_unet, panel, run_unet, xy  # noqa: E402
from lp_synth import synthesize  # noqa: E402

from data_prep.config import PrepConfig  # noqa: E402
from infer.engines import NafnetEngine  # noqa: E402
from infer.pipeline import deblur_array  # noqa: E402


def _json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _draw_detections(im_bgr, det, color=(0, 255, 255), center_color=(0, 0, 255)):
    out = im_bgr.copy()
    for x, y in zip(det["xs"], det["ys"]):
        cx, cy = int(round(float(x))), int(round(float(y)))
        cv2.circle(out, (cx, cy), 8, color, 1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 1, center_color, -1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=str(REPO_ROOT / "combined_pipeline" / "og"))
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "combined_pipeline" / "results"))
    ap.add_argument("--lp-ckpt", default=str(REPO_ROOT / "train_results" / "best.pt"))
    ap.add_argument(
        "--mb-ckpt",
        default=str(REPO_ROOT / "combined_pipeline" / "star_deblur_work" / "runs" / "nafnet_small" / "best.pt"),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gain", type=float, default=1.0, help="Display gain for comparison panels")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    dirs = {
        "noisy": out_dir / "noisy",
        "noisy_dets": out_dir / "noisy_detections",
        "lp_only": out_dir / "lp_only",
        "treated": out_dir / "treated",
        "treated_dets": out_dir / "treated_detections",
        "comparisons": out_dir / "comparisons",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    lp_model = load_unet(args.lp_ckpt, device)
    mb_engine = NafnetEngine(args.mb_ckpt, tile=512, overlap=64, device=str(device))
    prep_cfg = PrepConfig()

    image_paths = sorted(in_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG images found in {in_dir}")

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    metadata_records = []

    CYAN = (255, 255, 0)
    GREEN = (0, 255, 0)

    for idx, img_path in enumerate(image_paths):
        stem = img_path.stem
        og_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if og_bgr is None:
            raise RuntimeError(f"Failed to read {img_path}")

        # 1. Add synthetic light pollution B(x,y) + noise -> noisy (mb + lp)
        noisy_bgr, B_field, lp_params = synthesize(og_bgr, rng)

        # 2. DAOStarFinder on noisy (mb + lp)
        noisy_det = run_detection(noisy_bgr)

        # 3. Light pollution treatment (LPUNet)
        lp_bgr = run_unet(lp_model, noisy_bgr, device)
        lp_det = run_detection(lp_bgr)

        # 4. Motion blur treatment (NAFNet runs on grayscale; recombine with lp_bgr chrominance for RGB output)
        lp_rgb = cv2.cvtColor(lp_bgr, cv2.COLOR_BGR2RGB)
        deblur_res = deblur_array(lp_rgb, "srgb", {"ml": mb_engine}, cfg=prep_cfg)
        disp_gray = deblur_res["std"].display(deblur_res["lin_out"]["ml"], deblur_res["info"])
        treated_gray_u8 = np.clip(np.round(disp_gray * 255.0), 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(lp_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = treated_gray_u8
        treated_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        # 5. DAOStarFinder on treated (lp_ml + mb_ml)
        treated_det = run_detection(treated_bgr)

        # 6. Save images and detection overlays
        cv2.imwrite(str(dirs["noisy"] / f"{stem}_noisy.png"), noisy_bgr)
        cv2.imwrite(str(dirs["noisy_dets"] / f"{stem}_noisy_dets.png"), _draw_detections(noisy_bgr, noisy_det))
        cv2.imwrite(str(dirs["lp_only"] / f"{stem}_lp_ml.png"), lp_bgr)
        cv2.imwrite(str(dirs["treated"] / f"{stem}_treated.png"), treated_bgr)
        cv2.imwrite(str(dirs["treated_dets"] / f"{stem}_treated_dets.png"), _draw_detections(treated_bgr, treated_det))

        # 7. Save 3-panel stacked comparison: noisy (mb+lp) -> lp_treated -> mb_treated
        panels = [
            panel(noisy_bgr, f"noisy (mb+lp)  dets {noisy_det['count']}", args.gain, xy(noisy_det), [CYAN] * noisy_det["count"]),
            panel(lp_bgr, f"lp_treated  dets {lp_det['count']}", args.gain, xy(lp_det), [CYAN] * lp_det["count"]),
            panel(treated_bgr, f"mb_treated  dets {treated_det['count']}", args.gain, xy(treated_det), [GREEN] * treated_det["count"]),
        ]
        cv2.imwrite(str(dirs["comparisons"] / f"{stem}_compare.png"), cv2.hconcat(panels))

        diag = deblur_res["diag"]
        info = deblur_res["info"]
        est_len = None if diag["length"] is None else round(float(diag["length"] / info.scale), 2)
        est_ang = None if diag["angle"] is None else round(float(diag["angle"]), 2)

        row = {
            "index": idx,
            "filename": img_path.name,
            "noisy_dets": noisy_det["count"],
            "lp_ml_dets": lp_det["count"],
            "treated_dets": treated_det["count"],
            "noisy_bkg_median": round(noisy_det["bkg_median"], 3),
            "noisy_bkg_sigma": round(noisy_det["bkg_sigma"], 3),
            "lp_ml_bkg_median": round(lp_det["bkg_median"], 3),
            "lp_ml_bkg_sigma": round(lp_det["bkg_sigma"], 3),
            "treated_bkg_median": round(treated_det["bkg_median"], 3),
            "treated_bkg_sigma": round(treated_det["bkg_sigma"], 3),
            "B_mean": round(float(B_field.mean()), 3),
            "B_max": round(float(B_field.max()), 3),
            "lp_scale": round(lp_params["scale"], 3),
            "lp_base": round(lp_params["base"], 3),
            "lp_horizon_amp": round(lp_params["horizon_amp"], 3),
            "lp_n_domes": len(lp_params["domes"]),
            "mb_diag_label": diag["label"],
            "mb_diag_n_stars": diag["n_stars"],
            "mb_est_length_px": est_len,
            "mb_est_angle_deg": est_ang,
            "mb_coherence": round(float(diag["coherence"]), 3),
            "mb_std_gain": round(float(info.gain), 3),
        }
        summary_rows.append(row)

        lp_params_clean = {k: v for k, v in lp_params.items() if k != "lowfreq_grid"}
        metadata_records.append(
            _json_safe(
                {
                    "index": idx,
                    "filename": img_path.name,
                    "image_shape": list(og_bgr.shape),
                    "lp_synth_params": lp_params_clean,
                    "B_stats": {
                        "mean": float(B_field.mean()),
                        "std": float(B_field.std()),
                        "min": float(B_field.min()),
                        "max": float(B_field.max()),
                    },
                    "deblur_diag": {
                        "label": diag["label"],
                        "n_stars": diag["n_stars"],
                        "est_length_px": est_len,
                        "est_angle_deg": est_ang,
                        "coherence": float(diag["coherence"]),
                        "std_gain": float(info.gain),
                        "std_scale": float(info.scale),
                        "notes": deblur_res["notes"],
                    },
                    "detections": {
                        "noisy_mb_lp": noisy_det,
                        "lp_ml": lp_det,
                        "treated_lp_mb": treated_det,
                    },
                }
            )
        )

        print(
            f"[{idx + 1:2d}/{len(image_paths)}] {img_path.name} | "
            f"noisy(mb+lp)={noisy_det['count']:2d} | "
            f"lp_treated={lp_det['count']:2d} | mb_treated={treated_det['count']:2d}",
            flush=True,
        )

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(
            {
                "config": {
                    "input_dir": str(in_dir),
                    "output_dir": str(out_dir),
                    "lp_ckpt": args.lp_ckpt,
                    "mb_ckpt": args.mb_ckpt,
                    "seed": args.seed,
                    "pipeline_order": "og (mb) -> lp_synth (mb+lp) -> LPUNet (lp_ml) -> NAFNet (mb_ml)",
                },
                "images": metadata_records,
            },
            f,
            indent=2,
        )

    print(f"\nSaved all results and metadata to {out_dir}")
    print(
        f"Mean detections: noisy={df['noisy_dets'].mean():.1f}, "
        f"lp_treated={df['lp_ml_dets'].mean():.1f}, "
        f"mb_treated={df['treated_dets'].mean():.1f}"
    )


if __name__ == "__main__":
    main()
