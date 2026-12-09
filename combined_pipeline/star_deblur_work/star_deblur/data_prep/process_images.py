"""Photo pipeline: read -> linear gray -> sky-normalise -> hot pixels -> rescale -> patches -> label -> outputs."""
import re, zlib
from pathlib import Path
import numpy as np
from data_prep.readers import read_image
from data_prep.standardize import to_linear_gray, normalize_sky, remove_hot_pixels, estimate_scale, rescale
from data_prep.quality import analyze_patch, classify
from data_prep.synth import synth_pair
from data_prep.writer import Writer


def source_id(rel):
    return f"{zlib.crc32(rel.encode()):08x}"


def safe_name(rel, sid):
    return f"{re.sub(r'[^A-Za-z0-9]+', '-', Path(rel).stem)[:20]}-{sid}"


def process_image(path, rel, cfg, root, forced=None):
    sid = source_id(rel)
    res = dict(sid=sid, source=rel, kind="image", cls=None, rows=[], skip=None)
    try:
        return _process(path, rel, cfg, root, forced, sid, res)
    except Exception as e:                                   # one bad file must not kill the run
        res["skip"] = f"error: {type(e).__name__}: {e}"
        return res


def _process(path, rel, cfg, root, forced, sid, res):
    rng = np.random.default_rng([cfg.seed, int(sid, 16)])
    w, P = Writer(root), cfg.patch
    arr, enc = read_image(path, cfg.tif16_linear)
    g = to_linear_gray(arr, enc, cfg.linearize)
    g, gain, sky = normalize_sky(g, cfg.sky_level, cfg.gain_clamp)
    n_hot = 0
    if cfg.remove_hot_pixels:
        g, n_hot = remove_hot_pixels(g)
    scale = estimate_scale(g, cfg, cfg.max_side)
    if scale < 0.999:
        g = rescale(g, scale)
    h, wd = g.shape
    if min(h, wd) < P:
        res["skip"] = f"too small after standardisation ({wd}x{h})"
        return res

    pos = [(y, x) for y in range(0, h - P + 1, cfg.stride) for x in range(0, wd - P + 1, cfg.stride)]
    pos = [pos[i] for i in rng.permutation(len(pos))]
    analysed = []
    def analyse(upto):
        while len(analysed) < min(upto, len(pos)):
            y, x = pos[len(analysed)]
            analysed.append(((y, x), g[y:y + P, x:x + P], analyze_patch(g[y:y + P, x:x + P], cfg)))

    analyse(cfg.label_sample)
    elong = np.concatenate([a[2]["elong"] for a in analysed]) if analysed else np.array([])
    theta = np.concatenate([a[2]["theta"] for a in analysed]) if analysed else np.array([])
    label, lstats = classify(elong, theta, cfg)
    if forced:
        label = forced
    res["cls"] = {"sharp": "sharp_image", "blurred": "blurred_image"}.get(label)
    base = safe_name(rel, sid)
    w.thumb(label, base, g)
    meta = dict(gain=round(gain, 3), scale=round(scale, 3), hot_pixels=n_hot, label=label,
                **{k: round(v, 3) for k, v in lstats.items()})

    if label not in ("sharp", "blurred"):
        res["skip"] = f"label={label} {lstats}"
        return res
    quota = cfg.max_patches_per_image
    analyse(6 * quota)
    chosen = [a for a in analysed if a[2]["valid"]][:quota]
    if not chosen:
        res["skip"] = "no valid patches (not enough stars / too bright / saturated)"
        return res

    for (y, x), p, st in chosen:
        name = f"{base}_{y}x{x}"
        row = dict(source=rel, sid=sid, n_stars=st["n_stars"], noise=round(st["noise"], 5), **meta)
        if label == "blurred":
            w.put(sid, "real_blur", f"rb_{name}", p)
            res["rows"].append(dict(row, origin="real_blur", name=f"rb_{name}"))
            continue
        w.put(sid, "sharp", f"im_{name}", p)
        res["rows"].append(dict(row, origin="image_sharp", name=f"im_{name}"))
        for k in range(cfg.synth_per_patch):
            blur, psf, km = synth_pair(p, rng, cfg, noise_ref=st["noise"])
            pn = f"syn_{name}_{k}"
            w.put(sid, "pairs_blur", pn, blur); w.put(sid, "pairs_sharp", pn, p); w.put(sid, "pairs_psf", pn, psf)
            res["rows"].append(dict(row, origin="synthetic", name=pn, **km))
    return res
