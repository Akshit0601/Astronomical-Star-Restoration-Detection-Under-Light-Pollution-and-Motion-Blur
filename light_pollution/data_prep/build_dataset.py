"""
build_lp_unet_dataset.py  (v2 — clean-frame targets)

Builds the patch index for the light-pollution U-Net:

  target = clean video frame (re-extracted from data/light_pollution/videos/*.mp4)
  input  = target + RANDOMIZED synthetic light pollution, generated on the fly
           at training time by light_pollution/data_prep/lp_synth.py (see light_pollution/ml/dataset.py)

Because inputs are synthesized on the fly, this script only stores clean frames
and decides which frames / patches are valid TARGETS. QC therefore checks the
target, not a pseudo-label:

  - target must be dark: the clean frame's own sky background (morphological
    opening, 45 px) must be low and flat; some "clean" frames contain twilight or
    city glow, and training on them would teach the net to keep light pollution.
  - target must not be saturated.
  - DAOStarFinder on the clean frame is used ONLY for preprocessing: tagging
    has_stars (patch balancing) and writing a star catalogue for evaluation.

Evaluation sets recorded in images.csv:
  - val / test   : clean frames; inputs synthesized deterministically (seeded)
  - fixed_input  : data/light_pollution/lp_fixed_synth/*.jpeg (original fixed-B synthetic frames) for the same
                   frames -> a fixed synthetic test set comparable with earlier results
  - eval_real    : 6 real WhatsApp photos (data/light_pollution/test_images/; no target)

Outputs (data/light_pollution/lp_unet/):
  images/<id>_clean.png, images.csv, patches.csv, stars.csv,
  qc_report.md, qc_histograms.png, qc_montage_{accepted,rejected}.png

Usage:
  python light_pollution/data_prep/build_dataset.py
  python light_pollution/data_prep/build_dataset.py --limit 20
  python light_pollution/data_prep/build_dataset.py --refilter --patch_max_bkg_p90 30
"""

import os
import sys
import glob
import zlib
import argparse
import warnings
from dataclasses import dataclass, fields, asdict
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from light_pollution.classical.tophat import run_detection  # noqa: E402
from light_pollution.data_prep.lp_synth import synthesize, LPSynthConfig  # noqa: E402

warnings.filterwarnings("ignore", module="photutils")
try:
    from astropy.utils.exceptions import AstropyUserWarning
    warnings.filterwarnings("ignore", category=AstropyUserWarning)
except Exception:
    pass


@dataclass
class QCConfig:
    # --- generation (changing these requires a full rebuild) ---
    kernel_size: int = 45             # opening kernel used to estimate the clean frame's own sky
    patch: int = 256
    stride: int = 128
    # --- image-level thresholds on the clean target (re-applicable with --refilter) ---
    # Frame level only catches catastrophic frames (twilight, glare); the patch check does the fine selection.
    max_bkg_median: float = 25.0      # clean sky background median (0-255)
    max_bkg_gradient: float = 40.0    # |bottom 35% - top 35%| of clean background
    max_sat_frac: float = 0.02
    # --- patch-level thresholds ---
    patch_max_bkg_p90: float = 15.0   # 90th pct of clean background inside the patch
    patch_max_sat_frac: float = 0.01
    starless_cap: float = 0.30        # max fraction of kept patches without stars (per split)
    # --- split ---
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_block: int = 160            # frame indices per split block (~6.5 s); blocks are interleaved
    split_gap: int = 16               # frame indices dropped on each side of a block boundary where the split changes
    min_frames_for_split: int = 20    # smaller videos go entirely to train
    seed: int = 0


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _tiles(h, w, p, s):
    ys = list(range(0, max(1, h - p) + 1, s))
    xs = list(range(0, max(1, w - p) + 1, s))
    if ys[-1] + p < h:
        ys.append(h - p)
    if xs[-1] + p < w:
        xs.append(w - p)
    return [(y, x) for y in ys for x in xs]


def clean_background(im_bgr, kernel_size):
    """Sky background of the clean frame (grey): morphological opening removes stars."""
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, k).astype(np.float32), gray


def extract_clean_frames(meta, raw_dir, out_dir):
    """Read each video sequentially once and save the frames listed in meta."""
    paths = {}
    for vid, grp in meta.groupby("source_video"):
        vpath = os.path.join(raw_dir, vid)
        wanted = {int(f): iid for f, iid in zip(grp.frame_index, grp.image_id)}
        for iid in wanted.values():
            paths[iid] = os.path.join(out_dir, f"{iid}_clean.png")
        todo = {f: iid for f, iid in wanted.items() if not os.path.exists(paths[iid])}
        if not todo:
            continue
        if not os.path.exists(vpath):
            print(f"  ! missing video {vpath}")
            for iid in todo.values():
                paths[iid] = None
            continue
        cap = cv2.VideoCapture(vpath)
        last, idx = max(todo), 0
        with tqdm(total=len(todo), desc=f"clean frames {vid[-12:]}") as bar:
            while idx <= last:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in todo:
                    cv2.imwrite(paths[todo[idx]], frame)
                    bar.update(1)
                idx += 1
        cap.release()
        for iid in todo.values():
            if not os.path.exists(paths[iid]):
                paths[iid] = None
    return paths


# ----------------------------------------------------------------------------
# Stage A/B: per clean frame (worker)
# ----------------------------------------------------------------------------

def process_image(job):
    cfg = QCConfig(**job["cfg"])
    clean = cv2.imread(job["clean_path"])
    if clean is None:
        return None, [], []
    h, w = clean.shape[:2]
    bkg, gray = clean_background(clean, cfg.kernel_size)
    det = run_detection(clean)
    xs, ys = (np.asarray(det["xs"]), np.asarray(det["ys"])) if det["count"] else (np.zeros(0), np.zeros(0))

    rec = {"image_id": job["image_id"], "source": job["source"], "frame_index": job["frame_index"],
           "clean_file": os.path.basename(job["clean_path"]), "fixed_input": job["fixed_input"],
           "height": h, "width": w,
           "mean": float(gray.mean()),
           "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
           "bkg_median": float(np.median(bkg)),
           "bkg_p90": float(np.percentile(bkg, 90)),
           "bkg_gradient": float(bkg[int(h * 0.65):].mean() - bkg[: int(h * 0.35)].mean()),
           "sat_frac": float(np.mean(gray >= 240)),
           "n_stars": int(det["count"])}

    stars = [{"image_id": job["image_id"], "x": float(x), "y": float(y)} for x, y in zip(xs, ys)]
    patches = []
    p = cfg.patch
    for (y, x) in _tiles(h, w, p, cfg.stride):
        b = bkg[y:y + p, x:x + p]
        n = int(np.sum((xs >= x) & (xs < x + p) & (ys >= y) & (ys < y + p)))
        patches.append({"image_id": job["image_id"], "y": y, "x": x, "size": p,
                        "p_bkg_median": float(np.median(b)),
                        "p_bkg_p90": float(np.percentile(b, 90)),
                        "p_sat_frac": float(np.mean(gray[y:y + p, x:x + p] >= 240)),
                        "p_n_stars": n})
    return rec, patches, stars


# ----------------------------------------------------------------------------
# Stage C: splits, QC, report
# ----------------------------------------------------------------------------

def assign_splits(img, cfg):
    img = img.copy()
    img["split"] = "train"
    for src, g in img.groupby("source"):
        g = g.sort_values("frame_index")
        if len(g) < cfg.min_frames_for_split:
            continue
        fi = g["frame_index"].values
        blk = fi // cfg.split_block
        ublk = np.unique(blk)
        n_b = len(ublk)
        n_va = max(1, int(round(n_b * cfg.val_frac)))
        n_te = max(1, int(round(n_b * cfg.test_frac)))
        rng = np.random.default_rng(cfg.seed + zlib.crc32(src.encode()) % 1000)
        labels = np.array(["val"] * n_va + ["test"] * n_te + ["train"] * (n_b - n_va - n_te))
        blk_split = dict(zip(ublk, labels[rng.permutation(n_b)]))
        split = np.array([blk_split[b] for b in blk], dtype=object)
        gap = np.zeros(len(fi), dtype=bool)
        for b0, b1 in zip(ublk[:-1], ublk[1:]):
            if blk_split[b0] != blk_split[b1]:
                edge = b1 * cfg.split_block
                gap |= (fi >= edge - cfg.split_gap) & (fi < edge + cfg.split_gap)
        img.loc[g.index, "split"] = np.where(gap, "gap", split)
    return img


def check_leakage(img, min_sep):
    """No two frames from different splits of one video may be closer than min_sep indices."""
    for src, g in img[img["split"].isin(["train", "val", "test"])].groupby("source"):
        g = g.sort_values("frame_index")
        fi, sp = g["frame_index"].values, g["split"].values
        for k in range(1, len(fi)):
            if sp[k] != sp[k - 1]:
                assert fi[k] - fi[k - 1] >= min_sep, f"leakage in {src}: {fi[k-1]}({sp[k-1]}) vs {fi[k]}({sp[k]})"


def _reasons(conds):
    return conds.apply(lambda r: ";".join(k for k, v in r.items() if v), axis=1)


def apply_qc(img, pat, cfg):
    img, pat = img.copy(), pat.copy()
    c = pd.DataFrame(index=img.index)
    c["target_bright"] = img["bkg_median"] > cfg.max_bkg_median
    c["target_gradient"] = img["bkg_gradient"].abs() > cfg.max_bkg_gradient
    c["target_saturated"] = img["sat_frac"] > cfg.max_sat_frac
    img["reject_reason"] = _reasons(c)
    img["keep"] = img["reject_reason"] == ""

    pat = pat.merge(img[["image_id", "keep", "split"]].rename(columns={"keep": "img_keep"}),
                    on="image_id", how="left")
    pc = pd.DataFrame(index=pat.index)
    pc["image_rejected"] = ~pat["img_keep"].astype(bool)
    pc["excluded_split"] = pat["split"] == "gap"
    pc["target_not_dark"] = pat["p_bkg_p90"] > cfg.patch_max_bkg_p90
    pc["target_saturated"] = pat["p_sat_frac"] > cfg.patch_max_sat_frac
    pat["reject_reason"] = _reasons(pc)
    pat["keep"] = pat["reject_reason"] == ""
    pat["has_stars"] = pat["p_n_stars"] > 0

    rng = np.random.default_rng(cfg.seed)
    for split in sorted(pat["split"].unique()):
        m = (pat["split"] == split) & pat["keep"]
        starry = int((m & pat["has_stars"]).sum())
        starless_idx = pat.index[m & ~pat["has_stars"]]
        allow = int(np.floor(cfg.starless_cap / (1 - cfg.starless_cap) * starry))
        if len(starless_idx) > allow:
            drop = rng.choice(starless_idx, len(starless_idx) - allow, replace=False)
            pat.loc[drop, "keep"] = False
            pat.loc[drop, "reject_reason"] = "starless_cap"
    return img, pat.drop(columns=["img_keep"])


def write_report(img, pat, real, cfg, out_root):
    L = ["# Light-Pollution U-Net Dataset (v2) — QC Report", "",
         "Target = clean video frame. Inputs are synthesized on the fly with randomized light "
         "pollution (`light_pollution/data_prep/lp_synth.py`). QC checks that the *target* is a dark, unsaturated sky.", "",
         "## Frames", "", "| split | total | kept | rejected | mean stars (kept) |", "|---|---|---|---|---|"]
    for s, g in img.groupby("split"):
        L.append(f"| {s} | {len(g)} | {int(g.keep.sum())} | {int((~g.keep).sum())} | "
                 f"{g[g.keep].n_stars.mean():.1f} |")
    L.append(f"| eval_real (photos, no target) | {len(real)} | — | — | — |")
    rr = img.loc[~img.keep, "reject_reason"].str.split(";").explode().value_counts()
    L += ["", "Frame reject reasons:", ""] + ([f"- `{k}`: {v}" for k, v in rr.items()] or ["- none"])
    L += ["", "Rejected frames per video:", ""]
    for src, g in img.groupby("source"):
        L.append(f"- `{src}`: {int((~g.keep).sum())}/{len(g)} rejected")

    L += ["", "## Patches", "", f"{cfg.patch}x{cfg.patch}, stride {cfg.stride}, "
          f"starless cap {cfg.starless_cap:.0%}.", "",
          "| split | total | kept | kept w/ stars | kept starless | stars in kept |", "|---|---|---|---|---|---|"]
    for s, g in pat.groupby("split"):
        k = g[g.keep]
        L.append(f"| {s} | {len(g)} | {len(k)} | {int(k.has_stars.sum())} | {int((~k.has_stars).sum())} | "
                 f"{int(k.p_n_stars.sum())} |")
    pr = pat.loc[~pat.keep, "reject_reason"].str.split(";").explode().value_counts()
    L += ["", "Patch reject reasons:", ""] + [f"- `{k}`: {v}" for k, v in pr.items()]
    L += ["", "## Thresholds", "", "```"] + [f"{k} = {v}" for k, v in asdict(cfg).items()] + ["```", "",
          "Synthesis ranges (`LPSynthConfig`):", "", "```"] + \
         [f"{k} = {v}" for k, v in asdict(LPSynthConfig()).items()] + ["```", "",
          "Figures: `qc_histograms.png`, `qc_montage_accepted.png` (synthetic input | clean target), "
          "`qc_montage_rejected.png` (rejected clean targets)."]
    with open(os.path.join(out_root, "qc_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def plot_histograms(img, pat, cfg, out_root):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a, data, title, thr in [
        (ax[0], img.bkg_median, "frame: clean sky background median", cfg.max_bkg_median),
        (ax[1], img.bkg_gradient.abs(), "frame: |clean background gradient|", cfg.max_bkg_gradient),
        (ax[2], pat.p_bkg_p90, "patch: clean background p90", cfg.patch_max_bkg_p90)]:
        a.hist(data, bins=60, color="#3b82f6", alpha=0.8)
        a.axvline(thr, color="#dc2626", ls="--", label=f"threshold {thr}")
        a.set_title(title)
        a.set_yscale("log")
        a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_root, "qc_histograms.png"), dpi=110)
    plt.close()


def _stretch(im, gain=3.0):
    return np.clip(im.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def plot_montage_accepted(pat, img, img_dir, out_path, n=12, seed=0):
    """Kept patches: synthetic input (one random draw) | clean target (contrast x3)."""
    if len(pat) == 0:
        return
    sample = pat.sample(min(n, len(pat)), random_state=seed)
    hw = img.set_index("image_id")[["height", "width"]]
    rng = np.random.default_rng(seed)
    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 2.2, rows * 2.6))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for k, (_, r) in enumerate(sample.iterrows()):
        y, x, p = int(r.y), int(r.x), int(r["size"])
        clean = cv2.imread(os.path.join(img_dir, f"{r.image_id}_clean.png"))[y:y + p, x:x + p]
        H, W = hw.loc[r.image_id]
        lp, _, prm = synthesize(clean, rng, crop=(y, x, p, p), frame_hw=(int(H), int(W)))
        a0, a1 = axes[k // cols, (k % cols) * 2], axes[k // cols, (k % cols) * 2 + 1]
        a0.imshow(cv2.cvtColor(lp, cv2.COLOR_BGR2RGB))
        a0.set_title(f"{r.image_id[9:]} ({y},{x})\nsynth s={prm['scale']:.2f} q={prm['jpeg_q']}", fontsize=6)
        a1.imshow(cv2.cvtColor(_stretch(clean), cv2.COLOR_BGR2RGB))
        a1.set_title(f"clean target x3\nstars={int(r.p_n_stars)}", fontsize=6)
    fig.suptitle("ACCEPTED patches  [synthetic input (random draw) | clean target (contrast x3)]", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_montage_rejected(pat, img_dir, out_path, n=16, seed=0):
    if len(pat) == 0:
        return
    sample = pat.sample(min(n, len(pat)), random_state=seed)
    cols = 8
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.6))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for k, (_, r) in enumerate(sample.iterrows()):
        y, x, p = int(r.y), int(r.x), int(r["size"])
        clean = cv2.imread(os.path.join(img_dir, f"{r.image_id}_clean.png"))[y:y + p, x:x + p]
        a = axes[k // cols, k % cols]
        a.imshow(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
        a.set_title(f"{r.image_id[9:]}\n{r.reject_reason[:30]}\np90={r.p_bkg_p90:.0f}", fontsize=6)
    fig.suptitle("REJECTED clean targets (no contrast stretch)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def finalize(img, pat, real, cfg, out_root):
    img = assign_splits(img, cfg)
    check_leakage(img, cfg.split_gap)
    img, pat = apply_qc(img, pat, cfg)
    all_img = pd.concat([img, real], ignore_index=True)
    all_img.to_csv(os.path.join(out_root, "images.csv"), index=False)
    pat.to_csv(os.path.join(out_root, "patches.csv"), index=False)
    write_report(img, pat, real, cfg, out_root)
    plot_histograms(img, pat, cfg, out_root)
    img_dir = os.path.join(out_root, "images")
    plot_montage_accepted(pat[pat.keep], img, img_dir, os.path.join(out_root, "qc_montage_accepted.png"), seed=cfg.seed)
    rej = pat[~pat.keep & ~pat.reject_reason.isin(["starless_cap", "excluded_split"])]
    plot_montage_rejected(rej, img_dir, os.path.join(out_root, "qc_montage_rejected.png"), seed=cfg.seed)
    print(f"\nFrames kept: {int(img.keep.sum())}/{len(img)}   Patches kept: {int(pat.keep.sum())}/{len(pat)}")
    print(pat[pat.keep].groupby("split").size().to_string())
    print(f"Report: {os.path.join(out_root, 'qc_report.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/light_pollution/lp_fixed_synth")
    ap.add_argument("--raw_dir", default="data/light_pollution/videos")
    ap.add_argument("--real_dir", default="data/light_pollution/test_images")
    ap.add_argument("--out_dir", default="data/light_pollution/lp_unet")
    ap.add_argument("--limit", type=int, default=0, help="process only N evenly spaced frames (smoke test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--refilter", action="store_true", help="re-apply thresholds to cached metrics only")
    for f in fields(QCConfig):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args()
    cfg = QCConfig(**{f.name: getattr(args, f.name) for f in fields(QCConfig)})

    out_root = args.out_dir
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)

    if args.refilter:
        allimg = pd.read_csv(os.path.join(out_root, "images.csv"))
        real = allimg[allimg.split == "eval_real"]
        img = allimg[allimg.split != "eval_real"].drop(columns=["keep", "reject_reason", "split"])
        pat = pd.read_csv(os.path.join(out_root, "patches.csv")).drop(
            columns=["keep", "reject_reason", "split", "has_stars"])
        finalize(img.reset_index(drop=True), pat, real, cfg, out_root)
        return

    meta = pd.read_csv(os.path.join(args.data_dir, "light_polluted_dataset_metadata.csv"))
    if args.limit:
        meta = meta.iloc[np.linspace(0, len(meta) - 1, args.limit, dtype=int)]
    meta = meta.copy()
    meta["image_id"] = meta["filename"].str.replace(r"\.jpe?g$", "", regex=True)
    clean_paths = extract_clean_frames(meta, args.raw_dir, img_dir)
    jobs = [{"image_id": r.image_id, "clean_path": clean_paths[r.image_id], "source": r.source_video,
             "frame_index": int(r.frame_index), "fixed_input": os.path.join(args.data_dir, r.filename),
             "cfg": asdict(cfg)}
            for r in meta.itertuples() if clean_paths.get(r.image_id)]

    recs, pats, stars = [], [], []
    with Pool(args.workers) as pool:
        for rec, p, s in tqdm(pool.imap_unordered(process_image, jobs, chunksize=4),
                              total=len(jobs), desc="clean-frame QC"):
            if rec is not None:
                recs.append(rec)
                pats.extend(p)
                stars.extend(s)
    img = pd.DataFrame(recs).sort_values("image_id").reset_index(drop=True)
    pat = pd.DataFrame(pats).sort_values(["image_id", "y", "x"]).reset_index(drop=True)
    pd.DataFrame(stars, columns=["image_id", "x", "y"]).to_csv(os.path.join(out_root, "stars.csv"), index=False)

    photos = sorted(glob.glob(os.path.join(args.real_dir, "WhatsApp Image*.jp*g"))) or sorted(glob.glob(os.path.join(args.raw_dir, "WhatsApp Image*.jp*g")))
    real = pd.DataFrame([{"image_id": f"real_photo_{i:02d}", "source": os.path.basename(p), "frame_index": -1,
                          "fixed_input": p, "split": "eval_real", "keep": True, "reject_reason": ""}
                         for i, p in enumerate(photos)])
    finalize(img, pat, real, cfg, out_root)


if __name__ == "__main__":
    main()
