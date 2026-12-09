"""
Build the standardised dataset from a mixed folder of photos and videos.

  python -m data_prep.build_dataset --src /path/to/nightsky --dst prepared --workers 4

Output
  prepared/sharp/{train,val,test}/            clean 256x256 16-bit PNG patches (ground-truth pool; blur on the fly)
  prepared/pairs/{split}/{blur,sharp,psf}/    fixed pairs: syn_* (synthetic) and vid_* (real frame-averaged blur)
  prepared/real_blur/{split}/                 naturally blurred photos, NO ground truth (visual / blind testing)
  prepared/_overview/{sharp,blurred,...}/     thumbnails of every photo by assigned label  <- CHECK THESE
  prepared/manifest.csv, skipped.csv, report.json, config.json
Optional  --labels labels.csv   (columns: file,label with label in sharp|blurred|skip) to override auto-labels.
"""
import argparse, csv, json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path
import numpy as np
try:
    from tqdm import tqdm
except ImportError:                      # progress bar is optional
    def tqdm(it, **kw):
        return it
from data_prep.config import PrepConfig
from data_prep.readers import scan
from data_prep.process_images import process_image
from data_prep.video_pairs import process_video
from data_prep.writer import Writer


def _run(task):
    kind, path, rel, cfg, root, forced = task
    return process_image(path, rel, cfg, root, forced) if kind == "image" else process_video(path, rel, cfg, root)


def assign_splits(sids, cfg, rng):
    """Split SOURCES (never patches) so no photo/video leaks across train/val/test."""
    sids = [sids[i] for i in rng.permutation(len(sids))]
    n = len(sids)
    if n == 0:
        return {}
    n_val, n_test = round(n * cfg.val_frac), round(n * cfg.test_frac)
    if n >= 3:
        n_val, n_test = max(n_val, 1 if cfg.val_frac > 0 else 0), max(n_test, 1 if cfg.test_frac > 0 else 0)
    while n_val + n_test > n - 1 and (n_val + n_test) > 0:
        if n_val >= n_test and n_val > 0: n_val -= 1
        elif n_test > 0: n_test -= 1
    out = {s: "val" for s in sids[:n_val]}
    out.update({s: "test" for s in sids[n_val:n_val + n_test]})
    out.update({s: "train" for s in sids[n_val + n_test:]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--no-video", action="store_true"); ap.add_argument("--no-images", action="store_true")
    for f in fields(PrepConfig):                                   # every config field is a CLI flag
        if f.type in (int, float, str):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, default=None)
    ap.add_argument("--no-linearize", action="store_true"); ap.add_argument("--tif16-srgb", action="store_true")
    a = ap.parse_args()

    cfg = PrepConfig(**{f.name: getattr(a, f.name) for f in fields(PrepConfig)
                        if f.type in (int, float, str) and getattr(a, f.name) is not None})
    if a.no_linearize: cfg.linearize = False
    if a.tif16_srgb: cfg.tif16_linear = False
    root = Path(a.dst); root.mkdir(parents=True, exist_ok=True)
    json.dump(asdict(cfg), open(root / "config.json", "w"), indent=2)

    imgs, vids = scan(a.src)
    if a.no_video: vids = []
    if a.no_images: imgs = []
    print(f"found {len(imgs)} images, {len(vids)} videos")
    forced = {}
    if a.labels:
        for r in csv.DictReader(open(a.labels)):
            forced[r["file"]] = r["label"].strip()
    src = Path(a.src)
    tasks = [("image", p, str(p.relative_to(src)), cfg, str(root), forced.get(p.name) or forced.get(str(p.relative_to(src))))
             for p in imgs] + [("video", p, str(p.relative_to(src)), cfg, str(root), None) for p in vids]

    results = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(tqdm(ex.map(_run, tasks, chunksize=1), total=len(tasks), desc="processing"))
    else:
        results = [_run(t) for t in tqdm(tasks, desc="processing")]

    # ---- split by source, stratified by source class ------------------------------------------------
    rng = np.random.default_rng(cfg.seed)
    by_cls = defaultdict(list)
    for r in results:
        if r["cls"]:
            by_cls[r["cls"]].append(r["sid"])
    split_of = {}
    for cls in sorted(by_cls):
        split_of.update(assign_splits(by_cls[cls], cfg, rng))
    w = Writer(root)
    for r in results:
        if r["sid"] in split_of:
            w.finalize(r["sid"], split_of[r["sid"]])
    stage = root / "_stage"
    if stage.exists() and not any(stage.iterdir()):
        stage.rmdir()

    rows = []
    for r in results:
        for row in r["rows"]:
            rows.append(dict(row, split=split_of.get(r["sid"], "")))
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with open(root / "manifest.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
    with open(root / "skipped.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["source", "reason"])
        for r in results:
            if r["skip"]:
                wr.writerow([r["source"], r["skip"]])

    rep = dict(sources=Counter(r["cls"] or "skipped" for r in results),
               patches={s: dict(Counter(r["origin"] for r in rows if r["split"] == s)) for s in ("train", "val", "test")})
    json.dump(rep, open(root / "report.json", "w"), indent=2, default=dict)
    print("\nsources:", dict(rep["sources"]))
    for s, c in rep["patches"].items():
        print(f"  {s:<5}", c)
    print(f"skipped sources listed in {root/'skipped.csv'}; check {root/'_overview'} to verify sharp/blurred labels")


if __name__ == "__main__":
    main()
