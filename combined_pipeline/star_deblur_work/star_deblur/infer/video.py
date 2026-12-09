"""
Frame-by-frame video deblurring. Resolution scale is fixed from the first frame (stable output size); the sky gain is
re-measured per frame and undone afterwards, so brightness always matches the source. Audio is not carried over.
Classical engine: ONE PSF per video (median of estimates over `psf_frames` sampled frames) - best for steady pans;
the ML engine is blind and handles changing blur frame by frame.
"""
import numpy as np
import cv2
from data_prep.standardize import to_linear_gray, normalize_sky, estimate_scale
from data_prep.readers import video_info
from infer.prepare import Standardizer
from infer.psf_estimate import diagnose
from infer.pipeline import make_psf


def _sample_psf(path, std, cfg, n_frames, n_samples):
    cap = cv2.VideoCapture(str(path))
    ests = []
    for i in np.linspace(0, max(n_frames - 1, 0), n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        g, info = std(fr[..., ::-1], "srgb")
        d = diagnose(g, cfg)
        if d["length"] is not None and d["length"] >= 2 and d["coherence"] >= 0.5:
            ests.append((d["length"], d["angle"]))
    cap.release()
    if len(ests) < max(2, n_samples // 4):
        return None
    L = float(np.median([e[0] for e in ests]))
    A = float((0.5 * np.degrees(np.angle(np.mean([np.exp(2j * np.radians(e[1])) for e in ests])))) % 180)
    return L, A


def _even(img):
    h, w = img.shape[:2]
    return img[:h - h % 2, :w - w % 2]


def _bgr8(x):
    return cv2.cvtColor((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def deblur_video(path, out_dir, engines, cfg, psf_manual=None, every=1, max_frames=None,
                 psf_frames=8, restore_size=False, side_by_side=False):
    from pathlib import Path
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    vi = video_info(path)
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    if not ok:
        raise RuntimeError("cannot read first frame")
    g0 = to_linear_gray(first[..., ::-1], "srgb", cfg.linearize)
    scale = estimate_scale(normalize_sky(g0, cfg.sky_level, cfg.gain_clamp)[0], cfg, cfg.video_max_side)
    std = Standardizer(cfg, fixed_scale=scale, hot_pixels=False)
    print(f"{Path(path).name}: {vi['w']}x{vi['h']} @ {vi['fps']:.1f} fps, {vi['n']} frames; working scale {scale:.2f}")

    psf = None
    if "classical" in engines:
        if psf_manual is not None:
            psf = make_psf(psf_manual[0] * scale, psf_manual[1])
            print(f"classical: using given PSF L={psf_manual[0]}px angle={psf_manual[1]}deg")
        else:
            est = _sample_psf(path, std, cfg, vi["n"], psf_frames)
            if est is None:
                print("classical SKIPPED: could not estimate a consistent linear blur (pass --length/--angle)")
                engines = {k: v for k, v in engines.items() if k != "classical"}
            else:
                psf = make_psf(*est)
                print(f"classical: estimated PSF L={est[0] / scale:.1f}px angle={est[1]:.0f}deg (median over sampled frames)")
    if not engines:
        raise RuntimeError("no engine left to run")

    writers, fps = {}, max(vi["fps"], 1.0) / every
    done, idx = 0, 0
    stem = Path(path).stem
    while True:
        if idx > 0:
            ok, fr = cap.read()
            if not ok:
                break
        else:
            fr = first
        if idx % every == 0:
            g, info = std(fr[..., ::-1], "srgb")
            outs = {}
            if "classical" in engines:
                outs["classical"] = engines["classical"](g, psf)
            if "ml" in engines:
                outs["ml"] = engines["ml"](g)
            src = std.display(std.restore(g, info, restore_size), info)
            for name, o in outs.items():
                y = std.display(std.restore(o, info, restore_size), info)
                frame = _even(np.hstack([_bgr8(src), _bgr8(y)]) if side_by_side else _bgr8(y))
                if name not in writers:
                    p = out_dir / f"{stem}_{name}.mp4"
                    writers[name] = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
                writers[name].write(frame)
            done += 1
            if done % 25 == 0:
                print(f"  {done} frames processed")
            if max_frames and done >= max_frames:
                break
        idx += 1
    cap.release()
    for w in writers.values():
        w.release()
    print(f"wrote {done} frames per method to {out_dir}")
    return dict(frames=done, methods=list(writers), scale=scale)
