"""
compare_tophat_unet.py

Minimal benchmark: top-hat vs a trained LPUNet checkpoint on N light-polluted frames from data/light_pollution/lp_fixed_synth/.
Stars found by DAOStarFinder on each output are matched (3 px) to stars found on the clean frame.

Per image it saves a stacked PNG:
    [input] | [top-hat + dets] | [U-Net + dets] | [clean + dets]
    circles: green = matched to a clean star (TP), red = false positive, yellow (clean panel) = missed by both

Outputs in --out: <image_id>_stacked.png, summary.csv

    python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --n 20
    python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --n 20 --split all   # include training frames
    python light_pollution/infer/compare.py --ckpt ckpt/light_pollution/best.pt --real --out results/light_pollution/unet/real
        # real photos (data/light_pollution/test_images/WhatsApp Image*.jpeg): no clean frame, panels input | top-hat | U-Net
"""

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from light_pollution.classical.tophat import treat_light_pollution_tophat, run_detection  # noqa: E402
from light_pollution.infer.metrics import match_sources  # noqa: E402
from light_pollution.ml.unet import LPUNet  # noqa: E402


def load_unet(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    model = LPUNet(base=a.get("base", 32), mode=a.get("mode", "background"))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def run_unet(model, bgr, device):
    x = torch.from_numpy(bgr[:, :, ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(x)["output"].float()
    rgb = (out[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def xy(det):
    return np.c_[det["xs"], det["ys"]] if det["count"] else np.zeros((0, 2))


def matched_mask(pred, ref, r=3.0):
    """Boolean per pred point: within r px of some ref point (for drawing only)."""
    if not len(pred) or not len(ref):
        return np.zeros(len(pred), bool)
    d = np.linalg.norm(pred[:, None] - ref[None], axis=2)
    return d.min(1) <= r


def panel(im, title, gain, pts=(), colors=()):
    out = np.clip(im.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    for (x, y), c in zip(pts, colors):
        cv2.circle(out, (int(round(x)), int(round(y))), 9, c, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run_real(args, model, device):
    """No ground truth: show detections on each output (cyan) and report counts only."""
    import glob
    rows = []
    for i, path in enumerate(sorted(glob.glob(args.real_glob))):
        inp = cv2.imread(path)
        outs = {"tophat": treat_light_pollution_tophat(inp)[0], "unet": run_unet(model, inp, device)}
        n_in = run_detection(inp)["count"]
        row = {"image_id": f"real_photo_{i:02d}", "file": os.path.basename(path), "input_dets": n_in}
        panels = [panel(inp, f"input  dets {n_in}", 1.0)]
        for name, im in outs.items():
            p = xy(run_detection(im))
            row[f"{name}_dets"] = len(p)
            panels.append(panel(im, f"{name}  dets {len(p)}", args.gain, p, [(255, 255, 0)] * len(p)))
        cv2.imwrite(os.path.join(args.out, f"{row['image_id']}_stacked.png"), cv2.hconcat(panels))
        rows.append(row)
        print(f"{row['image_id']}  input {n_in:3d} | top-hat {row['tophat_dets']:4d} | U-Net {row['unet_dets']:4d}"
              f"   ({row['file']})", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"saved -> {args.out}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="ckpt/light_pollution/best.pt")
    ap.add_argument("--root", default="data/light_pollution/lp_unet", help="dataset dir with images.csv + clean PNGs")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--split", default="test", help="test | val | train | all (sample frames from this split)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gain", type=float, default=3.0, help="display brightness for output panels")
    ap.add_argument("--out", default="results/light_pollution/unet")
    ap.add_argument("--real", action="store_true", help="run on real photos in --real_glob instead")
    ap.add_argument("--real_glob", default="data/light_pollution/test_images/WhatsApp Image*.jpeg")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_unet(args.ckpt, device)
    if args.real:
        return run_real(args, model, device)

    img = pd.read_csv(os.path.join(args.root, "images.csv"))
    img = img[(img.split != "eval_real") & img.clean_file.notna()]
    if args.split != "all":
        img = img[img.split == args.split]
    img = img.sample(n=min(args.n, len(img)), random_state=args.seed).sort_values("image_id")

    GREEN, RED, YELLOW = (0, 255, 0), (0, 0, 255), (0, 255, 255)
    rows = []
    for r in img.itertuples():
        inp = cv2.imread(r.fixed_input)
        clean = cv2.imread(os.path.join(args.root, "images", r.clean_file))
        outs = {"tophat": treat_light_pollution_tophat(inp)[0], "unet": run_unet(model, inp, device)}
        ref = xy(run_detection(clean))
        row = {"image_id": r.image_id, "split": r.split, "n_clean": len(ref)}
        panels, found = [panel(inp, "input", 1.0)], np.zeros(len(ref), bool)
        for name, im in outs.items():
            p = xy(run_detection(im))
            m = match_sources(p, ref)
            ok = matched_mask(p, ref)
            found |= matched_mask(ref, p)
            row.update({f"{name}_{k}": m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")})
            row[f"{name}_mae"] = float(np.abs(im.astype(np.float32) - clean).mean())
            panels.append(panel(im, f"{name}  TP {m['tp']} FP {m['fp']} FN {m['fn']}", args.gain,
                                p, [GREEN if o else RED for o in ok]))
        panels.append(panel(clean, f"clean  {len(ref)} stars", args.gain,
                            ref, [GREEN if f else YELLOW for f in found]))
        cv2.imwrite(os.path.join(args.out, f"{r.image_id}_stacked.png"), cv2.hconcat(panels))
        rows.append(row)
        print(f"{r.image_id}  clean {len(ref):3d} | top-hat TP {row['tophat_tp']:3d} FP {row['tophat_fp']:4d} "
              f"| U-Net TP {row['unet_tp']:3d} FP {row['unet_fp']:4d}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"\n{len(df)} images ({args.split}), pooled vs clean-frame detections:")
    for name in ("tophat", "unet"):
        tp, fp, fn = (df[f"{name}_{k}"].sum() for k in ("tp", "fp", "fn"))
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        print(f"  {name:7s} TP {tp:4d} FP {fp:5d} FN {fn:4d}  P {P:.3f} R {R:.3f} "
              f"F1 {2 * P * R / max(P + R, 1e-9):.3f}  MAE {df[f'{name}_mae'].mean():.2f}")
    print(f"saved -> {args.out}/")


if __name__ == "__main__":
    main()
