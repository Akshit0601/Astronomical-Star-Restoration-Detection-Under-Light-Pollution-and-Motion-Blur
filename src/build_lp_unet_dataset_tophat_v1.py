"""
build_lp_unet_dataset_tophat_v1.py  (LEGACY v1 — superseded by build_lp_unet_dataset.py, see doc/lp_dataset_v1_tophat_pseudolabels.md)

Builds (input, target) training pairs for the light-pollution U-Net, where
target = Morphological Top-Hat output (pseudo-label). Pairs whose pseudo-label
is unreliable are rejected at image and patch level:

  - FP jump : DAOStarFinder finds far more sources on the treated image than on
              the clean source frame (re-extracted from raw_data/*.mp4). The clean
              frame is ONLY used for grading, never as a training target.
  - darkness: treated sky must sit near the pedestal, be flat and color neutral.
  - artifact: no clipping, no low-frequency residue, no extended bright
              structures larger than the structuring element.

Stages:
  A  per image : top-hat + DAO on input / treated / clean, image-level metrics
  B  per patch : 256x256 tiles (stride 128), patch-level metrics
  C  filter + split + report (re-runnable alone with --refilter)

Outputs (datasets/lp_unet_tophat_v1/):
  images/<id>_{input,target,bkg,clean}.png, images.csv, patches.csv,
  qc_report.md, qc_histograms.png, qc_montage_{accepted,rejected}.png

Usage:
  python src/build_lp_unet_dataset_tophat_v1.py                 # full build
  python src/build_lp_unet_dataset_tophat_v1.py --limit 20      # smoke test
  python src/build_lp_unet_dataset_tophat_v1.py --refilter --tau_jump 2.5   # re-threshold only
"""

import os
import sys
import glob
import argparse
import warnings
import zlib
from dataclasses import dataclass, fields, asdict
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_star_detector import treat_light_pollution_tophat, run_detection  # noqa: E402
from lp_qc import match_sources, darkness_metrics, artifact_metrics  # noqa: E402

warnings.filterwarnings("ignore", module="photutils")
try:
    from astropy.utils.exceptions import AstropyUserWarning
    warnings.filterwarnings("ignore", category=AstropyUserWarning)
except Exception:
    pass


@dataclass
class QCConfig:
    # --- generation (changing these requires a full rebuild) ---
    kernel_size: int = 45
    pedestal: float = 20.0
    patch: int = 256
    stride: int = 128
    match_radius: float = 3.0
    ext_k: float = 5.0                # extended structure: pixels > median + k*sigma
    ext_min_area: int = 1590          # ~ area of the 45px structuring element
    # --- image-level thresholds (re-applicable with --refilter) ---
    # Image level only catches catastrophic frames; the patch filter does the fine selection.
    tau_jump: float = 5.0             # reject if fp > max(img_fp_abs, tau_jump * n_clean)
    img_fp_abs: int = 40
    p_min: float = 0.1                # reject if precision < p_min (only when n_treated >= p_min_count)
    p_min_count: int = 10
    max_pedestal_offset: float = 8.0
    max_residual_gradient: float = 5.0
    max_channel_spread: float = 6.0
    max_clip0_frac: float = 0.02
    max_sat_frac: float = 0.01
    max_lowfreq_std: float = 3.0
    # --- patch-level thresholds ---
    patch_fp_abs: int = 2             # reject if fp > max(patch_fp_abs, patch_fp_ratio * n_clean)
    patch_fp_ratio: float = 0.3
    patch_max_pedestal_offset: float = 8.0
    patch_max_lowfreq_std: float = 2.0
    starless_cap: float = 0.30        # max fraction of kept patches without stars
    # --- split ---
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_block: int = 160            # frame indices per split block (~6.5 s); blocks are interleaved
    split_gap: int = 16               # frame indices dropped on each side of a block boundary where the split changes
    min_frames_for_split: int = 20    # smaller videos go entirely to train
    seed: int = 0


# ----------------------------------------------------------------------------
# Stage A/B: per-image processing (runs in worker processes)
# ----------------------------------------------------------------------------

def _xy(det):
    return np.c_[det["xs"], det["ys"]] if det["count"] else np.zeros((0, 2))


def _tiles(h, w, p, s):
    ys = list(range(0, max(1, h - p) + 1, s))
    xs = list(range(0, max(1, w - p) + 1, s))
    if ys[-1] + p < h:
        ys.append(h - p)
    if xs[-1] + p < w:
        xs.append(w - p)
    return [(y, x) for y in ys for x in xs]


def _in_box(xy, y, x, p):
    if len(xy) == 0:
        return xy
    m = (xy[:, 0] >= x) & (xy[:, 0] < x + p) & (xy[:, 1] >= y) & (xy[:, 1] < y + p)
    return xy[m]


def _extended_mask(treated, cfg):
    g = cv2.cvtColor(treated, cv2.COLOR_BGR2GRAY).astype(np.float32)
    from astropy.stats import mad_std
    sig = max(1.0, float(mad_std(g)))
    mask = (g > np.median(g) + cfg.ext_k * sig).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = np.where(stats[:, cv2.CC_STAT_AREA] >= cfg.ext_min_area)[0]
    big = big[big != 0]
    return np.isin(lab, big)


def process_image(job):
    """job: dict(image_id, input_path, clean_path|None, out_dir, split_hint, cfg)."""
    cfg = QCConfig(**job["cfg"])
    im = cv2.imread(job["input_path"])
    if im is None:
        return None, []
    clean = cv2.imread(job["clean_path"]) if job["clean_path"] else None
    if clean is not None and clean.shape != im.shape:
        clean = None

    treated, bkg = treat_light_pollution_tophat(im, kernel_size=cfg.kernel_size,
                                                target_pedestal=cfg.pedestal)
    iid = job["image_id"]
    out = job["out_dir"]
    cv2.imwrite(os.path.join(out, f"{iid}_input.png"), im)
    cv2.imwrite(os.path.join(out, f"{iid}_target.png"), treated)
    cv2.imwrite(os.path.join(out, f"{iid}_bkg.png"), bkg)

    det_in = run_detection(im)
    det_tr = run_detection(treated)
    xy_tr = _xy(det_tr)
    has_ref = clean is not None
    xy_cl = _xy(run_detection(clean)) if has_ref else np.zeros((0, 2))

    h, w = im.shape[:2]
    rec = {"image_id": iid, "input_file": os.path.basename(job["input_path"]),
           "source": job["source"], "frame_index": job["frame_index"],
           "height": h, "width": w, "has_ref": has_ref,
           "n_input": det_in["count"], "n_treated": det_tr["count"],
           "n_clean": len(xy_cl) if has_ref else np.nan}
    if has_ref:
        m = match_sources(xy_tr, xy_cl, cfg.match_radius)
        rec.update({k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")})
    rec.update(darkness_metrics(treated, cfg.pedestal))
    rec.update(artifact_metrics(treated, ext_k=cfg.ext_k, ext_min_area=cfg.ext_min_area))

    # ---- Stage B: patches ----
    ext_mask = _extended_mask(treated, cfg)
    gray = cv2.cvtColor(treated, cv2.COLOR_BGR2GRAY).astype(np.float32)
    low = cv2.GaussianBlur(gray, (0, 0), 15.0)
    patches = []
    for (y, x) in _tiles(h, w, cfg.patch, cfg.stride):
        p = cfg.patch
        g = gray[y:y + p, x:x + p]
        ptr = _in_box(xy_tr, y, x, p)
        prec = {"image_id": iid, "y": y, "x": x, "size": p,
                "p_median": float(np.median(g)),
                "p_lowfreq_std": float(low[y:y + p, x:x + p].std()),
                "p_ext_px": int(ext_mask[y:y + p, x:x + p].sum()),
                "p_n_treated": len(ptr)}
        if has_ref:
            pcl = _in_box(xy_cl, y, x, p)
            pm = match_sources(ptr, pcl, cfg.match_radius)
            prec.update({"p_n_clean": len(pcl), "p_tp": pm["tp"], "p_fp": pm["fp"], "p_fn": pm["fn"]})
        else:
            prec.update({"p_n_clean": np.nan, "p_tp": np.nan, "p_fp": np.nan, "p_fn": np.nan})
        patches.append(prec)
    return rec, patches


# ----------------------------------------------------------------------------
# Clean-frame extraction (sequential video read, once per video)
# ----------------------------------------------------------------------------

def extract_clean_frames(meta, raw_dir, out_dir):
    paths = {}
    for vid, grp in meta.groupby("source_video"):
        vpath = os.path.join(raw_dir, vid)
        wanted = {int(f): iid for f, iid in zip(grp.frame_index, grp.image_id)}
        todo = {f: iid for f, iid in wanted.items()
                if not os.path.exists(os.path.join(out_dir, f"{iid}_clean.png"))}
        for f, iid in wanted.items():
            paths[iid] = os.path.join(out_dir, f"{iid}_clean.png")
        if not todo:
            continue
        if not os.path.exists(vpath):
            print(f"  ! missing video {vpath}; those frames get no clean reference")
            for iid in todo.values():
                paths[iid] = None
            continue
        cap = cv2.VideoCapture(vpath)
        last = max(todo)
        idx = 0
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
        for f, iid in todo.items():
            if not os.path.exists(paths[iid]):
                paths[iid] = None
    return paths


# ----------------------------------------------------------------------------
# Stage C: filtering, splitting, reporting
# ----------------------------------------------------------------------------

def _reasons(conds):
    return conds.apply(lambda r: ";".join(k for k, v in r.items() if v), axis=1)


def apply_qc(img, pat, cfg):
    img = img.copy()
    pat = pat.copy()
    ref = img["has_ref"].astype(bool)
    c = pd.DataFrame(index=img.index)
    c["fp_jump"] = ref & (img["fp"] > np.maximum(cfg.img_fp_abs, cfg.tau_jump * img["n_clean"].fillna(0)))
    c["low_precision"] = ref & (img["n_treated"] >= cfg.p_min_count) & (img["precision"] < cfg.p_min)
    c["not_dark"] = img["pedestal_offset"].abs() > cfg.max_pedestal_offset
    c["gradient"] = img["residual_gradient"].abs() > cfg.max_residual_gradient
    c["color_cast"] = img["channel_spread"] > cfg.max_channel_spread
    c["clipping"] = (img["clip0_frac"] > cfg.max_clip0_frac) | (img["sat_frac"] > cfg.max_sat_frac)
    c["lowfreq_residue"] = img["lowfreq_std"] > cfg.max_lowfreq_std
    img["reject_reason"] = _reasons(c)
    img["keep"] = img["reject_reason"] == ""

    pat = pat.merge(img[["image_id", "keep", "split", "has_ref"]].rename(columns={"keep": "img_keep"}),
                    on="image_id", how="left")
    pref = pat["has_ref"].astype(bool)
    pc = pd.DataFrame(index=pat.index)
    pc["image_rejected"] = ~pat["img_keep"].astype(bool)
    pc["excluded_split"] = pat["split"] == "gap"
    pc["extended_artifact"] = pat["p_ext_px"] > 0
    pc["fp_excess"] = pref & (pat["p_fp"] > np.maximum(cfg.patch_fp_abs, cfg.patch_fp_ratio * pat["p_n_clean"].fillna(0)))
    pc["not_dark"] = (pat["p_median"] - cfg.pedestal).abs() > cfg.patch_max_pedestal_offset
    pc["lowfreq_residue"] = pat["p_lowfreq_std"] > cfg.patch_max_lowfreq_std
    pat["reject_reason"] = _reasons(pc)
    pat["keep"] = pat["reject_reason"] == ""
    # has_stars: real stars (clean ref) when available, else treated detections
    pat["has_stars"] = np.where(pref, pat["p_n_clean"].fillna(0) > 0, pat["p_n_treated"] > 0)

    # Cap starless patches per split
    rng = np.random.default_rng(cfg.seed)
    for split in pat["split"].unique():
        m = (pat["split"] == split) & pat["keep"]
        starry = int((m & pat["has_stars"]).sum())
        starless_idx = pat.index[m & ~pat["has_stars"]]
        allow = int(np.floor(cfg.starless_cap / (1 - cfg.starless_cap) * starry)) if cfg.starless_cap < 1 else len(starless_idx)
        if len(starless_idx) > allow:
            drop = rng.choice(starless_idx, len(starless_idx) - allow, replace=False)
            pat.loc[drop, "keep"] = False
            pat.loc[drop, "reject_reason"] = "starless_cap"
    pat = pat.drop(columns=["img_keep", "has_ref"])
    return img, pat


def assign_splits(img, cfg):
    img = img.copy()
    img["split"] = "eval_real"
    for src, grp in img[img["has_ref"].astype(bool)].groupby("source"):
        g = grp.sort_values("frame_index")
        if len(g) < cfg.min_frames_for_split:
            img.loc[g.index, "split"] = "train"
            continue
        fi = g["frame_index"].values
        blk = fi // cfg.split_block
        ublk = np.unique(blk)
        n_b = len(ublk)
        n_va = max(1, int(round(n_b * cfg.val_frac)))
        n_te = max(1, int(round(n_b * cfg.test_frac)))
        rng = np.random.default_rng(cfg.seed + zlib.crc32(src.encode()) % 1000)
        labels = np.array(["val"] * n_va + ["test"] * n_te + ["train"] * (n_b - n_va - n_te))
        labels = labels[rng.permutation(n_b)]
        blk_split = dict(zip(ublk, labels))
        split = np.array([blk_split[b] for b in blk], dtype=object)
        # Drop frames near a boundary between blocks of different splits
        gap = np.zeros(len(fi), dtype=bool)
        for b0, b1 in zip(ublk[:-1], ublk[1:]):
            if blk_split[b0] != blk_split[b1]:
                edge = b1 * cfg.split_block
                gap |= (fi >= edge - cfg.split_gap) & (fi < edge + cfg.split_gap)
        split = np.where(gap, "gap", split)
        img.loc[g.index, "split"] = split
    return img


def check_leakage(img, min_sep):
    """No two frames from different splits of the same video may be closer than min_sep indices."""
    for src, g in img[img["split"].isin(["train", "val", "test"])].groupby("source"):
        g = g.sort_values("frame_index")
        fi, sp = g["frame_index"].values, g["split"].values
        for k in range(1, len(fi)):
            if sp[k] != sp[k - 1]:
                assert fi[k] - fi[k - 1] >= min_sep, f"leakage in {src}: {fi[k-1]}({sp[k-1]}) vs {fi[k]}({sp[k]})"


def write_report(img, pat, cfg, out_root):
    lines = ["# Light-Pollution U-Net Dataset — QC Report", ""]
    lines += ["Target = Morphological Top-Hat output (pseudo-label). Clean video frames are used "
              "only to grade pseudo-label quality (DAOStarFinder matching, r = "
              f"{cfg.match_radius}px).", ""]

    lines += ["## Images", "", "| split | total | kept | rejected |", "|---|---|---|---|"]
    for s, g in img.groupby("split"):
        lines.append(f"| {s} | {len(g)} | {int(g.keep.sum())} | {int((~g.keep).sum())} |")
    rr = img.loc[~img.keep, "reject_reason"].str.split(";").explode().value_counts()
    lines += ["", "Image reject reasons (an image can have several):", ""]
    lines += [f"- `{k}`: {v}" for k, v in rr.items()] or ["- none"]

    ref = img[img.has_ref.astype(bool)]
    lines += ["", "### Pseudo-label quality vs clean frame (images with reference)", "",
              "| group | n | mean n_clean | mean n_treated | mean FP | precision (pooled) | recall (pooled) | F1 (pooled) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, g in [("kept", ref[ref.keep]), ("rejected", ref[~ref.keep]), ("all", ref)]:
        if len(g) == 0:
            continue
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        P = tp / (tp + fp) if tp + fp else 1.0
        R = tp / (tp + fn) if tp + fn else 1.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        lines.append(f"| {name} | {len(g)} | {g.n_clean.mean():.1f} | {g.n_treated.mean():.1f} | "
                     f"{g.fp.mean():.1f} | {P:.3f} | {R:.3f} | {F:.3f} |")

    lines += ["", "## Patches", "",
              f"{cfg.patch}x{cfg.patch}, stride {cfg.stride}. Starless cap: {cfg.starless_cap:.0%} of kept.", "",
              "| split | total | kept | kept w/ stars | kept starless |", "|---|---|---|---|---|"]
    for s, g in pat.groupby("split"):
        k = g[g.keep]
        lines.append(f"| {s} | {len(g)} | {len(k)} | {int(k.has_stars.sum())} | {int((~k.has_stars).sum())} |")
    pr = pat.loc[~pat.keep, "reject_reason"].str.split(";").explode().value_counts()
    lines += ["", "Patch reject reasons:", ""] + [f"- `{k}`: {v}" for k, v in pr.items()]

    pref = pat[pat.p_tp.notna()]
    lines += ["", "### Patch-level pseudo-label quality (with reference)", "",
              "| group | n | TP | FP | FN | precision | recall |", "|---|---|---|---|---|---|---|"]
    for name, g in [("kept", pref[pref.keep]), ("rejected", pref[~pref.keep])]:
        tp, fp, fn = g.p_tp.sum(), g.p_fp.sum(), g.p_fn.sum()
        P = tp / (tp + fp) if tp + fp else 1.0
        R = tp / (tp + fn) if tp + fn else 1.0
        lines.append(f"| {name} | {len(g)} | {int(tp)} | {int(fp)} | {int(fn)} | {P:.3f} | {R:.3f} |")

    lines += ["", "## Thresholds", "", "```"] + [f"{k} = {v}" for k, v in asdict(cfg).items()] + ["```", "",
              "Figures: `qc_histograms.png`, `qc_montage_accepted.png`, `qc_montage_rejected.png`."]
    with open(os.path.join(out_root, "qc_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_histograms(img, pat, cfg, out_root):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    ref = img[img.has_ref.astype(bool)]
    specs = [
        (ax[0, 0], ref.fp, "image FP vs clean", cfg.img_fp_abs),
        (ax[0, 1], ref.precision, "image precision vs clean", cfg.p_min),
        (ax[0, 2], img.lowfreq_std, "image low-freq std", cfg.max_lowfreq_std),
        (ax[1, 0], pat.p_fp.dropna(), "patch FP", cfg.patch_fp_abs),
        (ax[1, 1], pat.p_lowfreq_std, "patch low-freq std", cfg.patch_max_lowfreq_std),
        (ax[1, 2], img.ext_area_max, "image largest bright component (px)", cfg.ext_min_area),
    ]
    for a, data, title, thr in specs:
        a.hist(data, bins=50, color="#3b82f6", alpha=0.8)
        a.axvline(thr, color="#dc2626", ls="--", label=f"threshold {thr}")
        a.set_title(title)
        a.set_yscale("log")
        a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_root, "qc_histograms.png"), dpi=110)
    plt.close()


def plot_montage(pat, img_dir, out_path, title, n=16, seed=0):
    if len(pat) == 0:
        return
    sample = pat.sample(min(n, len(pat)), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 2.2, rows * 2.5))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for k, (_, r) in enumerate(sample.iterrows()):
        y, x, p = int(r.y), int(r.x), int(r["size"])
        inp = cv2.imread(os.path.join(img_dir, f"{r.image_id}_input.png"))[y:y + p, x:x + p]
        tgt = cv2.imread(os.path.join(img_dir, f"{r.image_id}_target.png"))[y:y + p, x:x + p]
        # stretch target for visibility (pedestal 20 -> dark grey, stars bright)
        tgt_v = np.clip((tgt.astype(np.float32) - 10) * 4, 0, 255).astype(np.uint8)
        a0, a1 = axes[k // cols, (k % cols) * 2], axes[k // cols, (k % cols) * 2 + 1]
        a0.imshow(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
        a1.imshow(cv2.cvtColor(tgt_v, cv2.COLOR_BGR2RGB))
        a0.set_title(f"{r.image_id}\n({y},{x})", fontsize=6)
        reason = r.reject_reason if r.reject_reason else ("stars" if r.has_stars else "starless")
        a1.set_title(f"target x4\n{reason[:28]}", fontsize=6)
    fig.suptitle(title + "  [input | target (contrast x4)]", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def finalize(img, pat, cfg, out_root):
    img = assign_splits(img, cfg)
    check_leakage(img, cfg.split_gap)
    img, pat = apply_qc(img, pat, cfg)
    img.to_csv(os.path.join(out_root, "images.csv"), index=False)
    pat.to_csv(os.path.join(out_root, "patches.csv"), index=False)
    write_report(img, pat, cfg, out_root)
    plot_histograms(img, pat, cfg, out_root)
    img_dir = os.path.join(out_root, "images")
    plot_montage(pat[pat.keep], img_dir, os.path.join(out_root, "qc_montage_accepted.png"), "ACCEPTED patches", seed=cfg.seed)
    rej = pat[~pat.keep & ~pat.reject_reason.isin(["starless_cap", "excluded_split"])]
    plot_montage(rej, img_dir, os.path.join(out_root, "qc_montage_rejected.png"), "REJECTED patches", seed=cfg.seed)
    plot_montage(rej[rej.reject_reason.str.contains("fp_excess|image_rejected")], img_dir,
                 os.path.join(out_root, "qc_montage_rejected_fp.png"), "REJECTED patches (FP-related)", seed=cfg.seed)

    print(f"\nImages kept: {int(img.keep.sum())}/{len(img)}   "
          f"Patches kept: {int(pat.keep.sum())}/{len(pat)}")
    print(pat[pat.keep].groupby("split").size().to_string())
    print(f"Report: {os.path.join(out_root, 'qc_report.md')}")


# ----------------------------------------------------------------------------

def build_jobs(data_dir, raw_dir, img_dir, cfg, limit):
    meta = pd.read_csv(os.path.join(data_dir, "light_polluted_dataset_metadata.csv"))
    if limit:
        meta = meta.iloc[np.linspace(0, len(meta) - 1, limit, dtype=int)]
    meta = meta.copy()
    meta["image_id"] = meta["filename"].str.replace(r"\.jpe?g$", "", regex=True)
    clean_paths = extract_clean_frames(meta, raw_dir, img_dir)
    jobs = []
    for _, r in meta.iterrows():
        jobs.append({"image_id": r.image_id, "input_path": os.path.join(data_dir, r.filename),
                     "clean_path": clean_paths.get(r.image_id), "source": r.source_video,
                     "frame_index": int(r.frame_index), "out_dir": img_dir, "cfg": asdict(cfg)})
    photos = sorted(glob.glob(os.path.join(raw_dir, "WhatsApp Image*.jp*g")))
    if limit:
        photos = photos[:2]
    for i, p in enumerate(photos):
        jobs.append({"image_id": f"real_photo_{i:02d}", "input_path": p, "clean_path": None,
                     "source": os.path.basename(p), "frame_index": -1, "out_dir": img_dir,
                     "cfg": asdict(cfg)})
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--raw_dir", default="raw_data")
    ap.add_argument("--out_dir", default="datasets/lp_unet_tophat_v1")
    ap.add_argument("--limit", type=int, default=0, help="process only N evenly spaced frames (smoke test)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--refilter", action="store_true", help="re-apply thresholds to cached metrics only")
    for f in fields(QCConfig):
        ap.add_argument(f"--{f.name}", type=f.type if isinstance(f.type, type) else type(f.default), default=f.default)
    args = ap.parse_args()
    cfg = QCConfig(**{f.name: getattr(args, f.name) for f in fields(QCConfig)})

    out_root = args.out_dir
    img_dir = os.path.join(out_root, "images")
    os.makedirs(img_dir, exist_ok=True)

    if args.refilter:
        img = pd.read_csv(os.path.join(out_root, "images.csv"))
        pat = pd.read_csv(os.path.join(out_root, "patches.csv"))
        img = img.drop(columns=[c for c in ("keep", "reject_reason", "split") if c in img])
        pat = pat[[c for c in pat.columns if not c.startswith(("keep", "reject_reason", "split", "has_stars"))]]
        finalize(img, pat, cfg, out_root)
        return

    jobs = build_jobs(args.data_dir, args.raw_dir, img_dir, cfg, args.limit)
    recs, pats = [], []
    with Pool(args.workers) as pool:
        for rec, p in tqdm(pool.imap_unordered(process_image, jobs, chunksize=4),
                           total=len(jobs), desc="top-hat + QC"):
            if rec is not None:
                recs.append(rec)
                pats.extend(p)
    img = pd.DataFrame(recs).sort_values("image_id").reset_index(drop=True)
    pat = pd.DataFrame(pats).sort_values(["image_id", "y", "x"]).reset_index(drop=True)
    finalize(img, pat, cfg, out_root)


if __name__ == "__main__":
    main()
