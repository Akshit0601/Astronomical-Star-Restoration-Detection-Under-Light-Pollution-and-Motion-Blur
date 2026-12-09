"""
Video pipeline. For every bin of N consecutive frames (linear light, NO histogram equalisation):
  1. measure the global shift of every frame (phase correlation on star features)
  2. align all frames to the path centroid and average  -> clean sharp ground truth  (always, if alignment is reliable)
  3. if the camera really moved a little per frame (<= max_step_px, path >= min_blur_px):
        blur = plain average of the UNALIGNED frames (what a long exposure would have recorded)
        psf  = the measured camera path
     -> a real motion-blur pair whose sharp target is geometrically consistent with the blur.
  Bins with larger per-frame steps are not used for pairs (averaging would give dotted ghost trails, not streaks).
"""
from collections import Counter
import numpy as np
import cv2
from data_prep.readers import video_info, read_bins
from data_prep.standardize import to_linear_gray, normalize_sky, estimate_scale, rescale
from data_prep.quality import analyze_patch, noise_sigma
from data_prep.psf_tools import path_to_psf
from data_prep.synth import synth_pair
from data_prep.writer import Writer
from data_prep.process_images import source_id, safe_name


class FrameConverter:
    def __init__(self, cfg):
        self.cfg, self.scale = cfg, None

    def __call__(self, bgr):
        g = to_linear_gray(bgr[..., ::-1], "srgb", self.cfg.linearize)
        if self.scale is None:
            gn, *_ = normalize_sky(g, self.cfg.sky_level, self.cfg.gain_clamp)
            self.scale = estimate_scale(gn, self.cfg, self.cfg.video_max_side)
        return rescale(g, self.scale) if self.scale < 0.999 else g


def _prep(g, crop):
    y0, x0, hh, ww = crop
    c = g[y0:y0 + hh, x0:x0 + ww]
    hp = c - cv2.GaussianBlur(c, (0, 0), 6)
    s = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-6
    return np.arcsinh(np.clip(hp, 0, None) / (3 * s)).astype(np.float32)


def measure_shifts(frames):
    """Content displacement of every frame relative to frame 0 (px, (x,y)); + confidences."""
    h, w = frames[0].shape
    ch, cw = min(h, 1024) // 2 * 2, min(w, 1024) // 2 * 2
    crop = ((h - ch) // 2, (w - cw) // 2, ch, cw)
    P = [_prep(f, crop) for f in frames]
    win = cv2.createHanningWindow((cw, ch), cv2.CV_32F)
    pos, resp = [np.zeros(2)], [1.0]
    for p in P[1:]:
        (dx, dy), r = cv2.phaseCorrelate(P[0], p, win)
        pos.append(np.array([dx, dy])); resp.append(r)
    return np.array(pos), np.array(resp), P


def _warp(img, tx, ty):
    return cv2.warpAffine(img, np.float32([[1, 0, tx], [0, 1, ty]]), (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def process_bin(frames, cfg):
    n = len(frames)
    gain = normalize_sky(frames[n // 2], cfg.sky_level, cfg.gain_clamp)[1]
    frames = [f * gain for f in frames]
    pos, resp, P = measure_shifts(frames)
    if resp[1:].min() < cfg.min_response:
        return dict(status="low_alignment_confidence")
    q = pos.mean(0)
    off = pos - q
    # sanity: aligned feature maps must agree
    warped = [_warp(p, -o[0], -o[1]) for p, o in zip(P, off)]
    ref = np.mean(warped, 0)
    ncc = float(np.median([np.corrcoef(w_.ravel(), ref.ravel())[0, 1] for w_ in warped]))
    if ncc < cfg.min_ncc:
        return dict(status="bad_alignment")
    stack = np.mean([_warp(f, -o[0], -o[1]) for f, o in zip(frames, off)], 0).astype(np.float32)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    path = float(steps.sum())
    out = dict(status="stack", stack=stack, center=frames[n // 2], path=path, max_step=float(steps.max()),
               margin=int(np.ceil(np.abs(off).max())) + 4, gain=gain, ncc=ncc)
    if path >= cfg.min_blur_px and steps.max() <= cfg.max_step_px:
        out.update(status="pair", blur=np.mean(frames, 0).astype(np.float32), psf=path_to_psf(off))
    elif path >= cfg.min_blur_px:
        out["note"] = "steps_too_large_for_pair"
    return out


def process_video(path, rel, cfg, root):
    sid = source_id(rel)
    res = dict(sid=sid, source=rel, kind="video", cls=None, rows=[], skip=None)
    try:
        return _process(path, rel, cfg, root, sid, res)
    except Exception as e:
        res["skip"] = f"error: {type(e).__name__}: {e}"
        return res


def _process(path, rel, cfg, root, sid, res):
    rng = np.random.default_rng([cfg.seed, int(sid, 16)])
    w, P, N = Writer(root), cfg.patch, cfg.bin_size
    info = video_info(path)
    if 0 < info["n"] < N:
        res["skip"] = f"video shorter than one bin ({info['n']} frames)"
        return res
    if info["n"] > 0:
        k = max(1, min(cfg.max_bins, (info["n"] - N) // N + 1))
        starts = sorted(set(np.linspace(0, info["n"] - N, k).astype(int).tolist()))
    else:
        starts = [i * 4 * N for i in range(cfg.max_bins)]
    base, counts, conv = safe_name(rel, sid), Counter(), FrameConverter(cfg)

    for bi, (s, frames) in enumerate(read_bins(path, starts, N, conv)):
        b = process_bin(frames, cfg)
        counts[b["status"] + (":" + b["note"] if "note" in b else "")] += 1
        if b["status"] not in ("stack", "pair"):
            continue
        m = b["margin"]
        gt = b["stack"][m:-m, m:-m]
        h, wd = gt.shape
        if min(h, wd) < P:
            counts["too_small"] += 1
            continue
        pos = [(y, x) for y in range(0, h - P + 1, cfg.stride) for x in range(0, wd - P + 1, cfg.stride)]
        cand = []
        for i in rng.permutation(len(pos)):
            y, x = pos[i]
            st = analyze_patch(gt[y:y + P, x:x + P], cfg)
            if st["valid"]:
                cand.append(((y, x), st))
            if len(cand) >= cfg.patches_per_bin:
                break
        for (y, x), st in cand:
            name = f"{base}_b{bi:03d}_{y}x{x}"
            g_patch = gt[y:y + P, x:x + P]
            row = dict(source=rel, sid=sid, n_stars=st["n_stars"], gain=round(b["gain"], 3), ncc=round(b["ncc"], 3),
                       path_px=round(b["path"], 2), max_step=round(b["max_step"], 2), bin=bi)
            w.put(sid, "sharp", f"vs_{name}", g_patch)
            res["rows"].append(dict(row, origin="video_stack", name=f"vs_{name}", noise=round(st["noise"], 5)))
            # noise reference for synthetic pairs: single-frame noise, reduced by a random exposure multiple
            cf = b["center"][m + y:m + y + P, m + x:m + x + P]
            nref = noise_sigma(cf) / np.sqrt(rng.uniform(1, N))
            for k in range(cfg.synth_per_patch):
                blur, psf, km = synth_pair(g_patch, rng, cfg, noise_ref=nref)
                pn = f"syn_vs_{name}_{k}"
                w.put(sid, "pairs_blur", pn, blur); w.put(sid, "pairs_sharp", pn, g_patch); w.put(sid, "pairs_psf", pn, psf)
                res["rows"].append(dict(row, origin="synthetic", name=pn, noise=round(float(nref), 5), **km))
            if b["status"] == "pair":
                pn = f"vid_{name}"
                w.put(sid, "pairs_blur", pn, b["blur"][m:-m, m:-m][y:y + P, x:x + P])
                w.put(sid, "pairs_sharp", pn, g_patch); w.put(sid, "pairs_psf", pn, b["psf"])
                res["rows"].append(dict(row, origin="video_pair", name=pn, noise=round(st["noise"], 5),
                                        ktype="measured", length=round(b["path"], 2)))
    if not res["rows"]:
        res["skip"] = f"no usable bins {dict(counts)}"
    else:
        res["cls"] = "video"
        res["bins"] = dict(counts)
    return res
