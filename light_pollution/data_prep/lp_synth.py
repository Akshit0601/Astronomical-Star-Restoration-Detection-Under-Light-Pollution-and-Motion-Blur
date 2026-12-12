"""
lp_synth.py

Randomized synthetic light pollution, used to build U-Net training inputs on the
fly from clean video frames:

    I_p = clip( I_clean + B(x, y) + n )          (Eq. 2 of the project report)

The original generator (light_pollution/data_prep/extract_frames.py) used ONE fixed
B(x, y) for every frame, so a network could memorize it. Here every sample draws
new parameters:

  - B = scale * (base + horizon_amp * t^gamma + sum(domes) + lowfreq_field)
      t      : position along a random "horizon direction" (mostly downward)
      domes  : 0-3 anisotropic Gaussian urban light domes near the horizon side
      lowfreq: smooth random field (breaks the purely parametric shape)
  - color   : mix of sodium/amber and white-LED spectra, plus per-channel jitter
  - noise   : Gaussian read noise + signal-dependent shot noise ~ sqrt(B)
  - JPEG    : random recompression (phone pipeline)

Geometry is always computed in FULL-FRAME normalized coordinates, so a patch
crop sees the correct local piece of a frame-sized light-pollution field.
"""

from dataclasses import dataclass

import cv2
import numpy as np

AMBER_BGR = np.array([0.70, 0.90, 1.15], dtype=np.float32)   # sodium vapour (original model)
LED_BGR = np.array([1.00, 1.00, 0.95], dtype=np.float32)     # white LED


@dataclass
class LPSynthConfig:
    scale: tuple = (0.3, 1.2)
    base: tuple = (3.0, 35.0)
    horizon_amp: tuple = (0.0, 90.0)
    gamma: tuple = (1.2, 4.0)
    p_down: float = 0.8                 # horizon roughly at the bottom (theta ~ N(0, 30deg))
    theta_std_deg: float = 30.0
    n_domes_p: tuple = (0.25, 0.40, 0.25, 0.10)   # P(0..3 domes)
    dome_amp: tuple = (0.0, 70.0)
    dome_sigma: tuple = (0.08, 0.40)
    lowfreq_amp: tuple = (0.0, 6.0)
    amber_mix: tuple = (0.0, 1.0)        # 1 = pure amber, 0 = pure LED
    color_jitter: float = 0.04
    read_noise: tuple = (0.5, 3.0)
    shot_k: tuple = (0.0, 0.5)
    p_jpeg: float = 0.7
    jpeg_q: tuple = (75, 98)


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def sample_params(rng, cfg=LPSynthConfig()):
    if rng.random() < cfg.p_down:
        theta = np.deg2rad(rng.normal(0.0, cfg.theta_std_deg))
    else:
        theta = rng.uniform(-np.pi, np.pi)
    d = np.array([np.sin(theta), np.cos(theta)])          # (du, dv); theta=0 -> horizon at bottom
    perp = np.array([d[1], -d[0]])
    n_domes = int(rng.choice(len(cfg.n_domes_p), p=cfg.n_domes_p))
    domes = []
    for _ in range(n_domes):
        c = np.array([0.5, 0.5]) + d * rng.uniform(0.25, 0.75) + perp * rng.uniform(-0.6, 0.6)
        domes.append({"cu": float(c[0]), "cv": float(c[1]), "amp": _u(rng, cfg.dome_amp),
                      "su": _u(rng, cfg.dome_sigma), "sv": _u(rng, cfg.dome_sigma)})
    mix = _u(rng, cfg.amber_mix)
    color = mix * AMBER_BGR + (1 - mix) * LED_BGR + rng.normal(0, cfg.color_jitter, 3).astype(np.float32)
    return {
        "scale": _u(rng, cfg.scale), "base": _u(rng, cfg.base),
        "horizon_amp": _u(rng, cfg.horizon_amp), "gamma": _u(rng, cfg.gamma),
        "theta": float(theta), "domes": domes,
        "lowfreq_amp": _u(rng, cfg.lowfreq_amp),
        "lowfreq_grid": rng.normal(0, 1, (3, 5)).astype(np.float32),
        "color": np.clip(color, 0.4, 1.4).astype(np.float32),
        "read_noise": _u(rng, cfg.read_noise), "shot_k": _u(rng, cfg.shot_k),
        "jpeg_q": int(rng.integers(cfg.jpeg_q[0], cfg.jpeg_q[1] + 1)) if rng.random() < cfg.p_jpeg else None,
    }


def legacy_params():
    """Parameters reproducing the fixed model of parse_and_transform_video_frames.py
    (approximately: same horizon curve, one dome, amber color, sigma=1.5, no JPEG)."""
    return {"scale": 0.85, "base": 20.0, "horizon_amp": 60.0, "gamma": 2.2, "theta": 0.0,
            "domes": [{"cu": 0.55, "cv": 1.0, "amp": 35.0, "su": 0.25, "sv": 0.35}],
            "lowfreq_amp": 0.0, "lowfreq_grid": np.zeros((3, 5), np.float32),
            "color": AMBER_BGR.copy(), "read_noise": 1.5, "shot_k": 0.0, "jpeg_q": 95}


def render_background(params, crop, frame_hw):
    """Noise-free background B for a crop (y0, x0, h, w) of a frame of size frame_hw.
    Returns float32 (h, w, 3) in BGR order."""
    y0, x0, h, w = crop
    H, W = frame_hw
    v = ((np.arange(h, dtype=np.float32) + y0) / max(H - 1, 1))[:, None]
    u = ((np.arange(w, dtype=np.float32) + x0) / max(W - 1, 1))[None, :]
    du, dv = np.sin(params["theta"]), np.cos(params["theta"])
    ext = 0.5 * (abs(du) + abs(dv))      # max |projection| of the frame corners onto d
    t = np.clip(0.5 + ((u - 0.5) * du + (v - 0.5) * dv) / (2 * ext), 0.0, 1.0)
    B = params["base"] + params["horizon_amp"] * np.power(t, params["gamma"])
    for dm in params["domes"]:
        B = B + dm["amp"] * np.exp(-((u - dm["cu"]) ** 2 / (2 * dm["su"] ** 2)
                                     + (v - dm["cv"]) ** 2 / (2 * dm["sv"] ** 2)))
    if params["lowfreq_amp"] > 0:
        field = cv2.resize(params["lowfreq_grid"], (W, H), interpolation=cv2.INTER_CUBIC)
        B = B + params["lowfreq_amp"] * field[y0:y0 + h, x0:x0 + w]
    B = np.maximum(params["scale"] * B, 0.0).astype(np.float32)
    return B[:, :, None] * params["color"][None, None, :]


def apply_light_pollution(clean_u8, params, rng, crop=None, frame_hw=None):
    """Degrade a clean BGR uint8 image (or crop of a frame). Returns (lp_u8, B_float32)."""
    h, w = clean_u8.shape[:2]
    if crop is None:
        crop = (0, 0, h, w)
    if frame_hw is None:
        frame_hw = (h, w)
    B = render_background(params, (crop[0], crop[1], h, w), frame_hw)
    noise = rng.normal(0, 1, B.shape).astype(np.float32) * np.sqrt(
        params["read_noise"] ** 2 + (params["shot_k"] ** 2) * B)
    lp = np.clip(clean_u8.astype(np.float32) + B + noise, 0, 255).astype(np.uint8)
    if params["jpeg_q"] is not None:
        ok, buf = cv2.imencode(".jpg", lp, [int(cv2.IMWRITE_JPEG_QUALITY), params["jpeg_q"]])
        lp = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return lp, B


def synthesize(clean_u8, rng, cfg=LPSynthConfig(), crop=None, frame_hw=None):
    params = sample_params(rng, cfg)
    lp, B = apply_light_pollution(clean_u8, params, rng, crop, frame_hw)
    return lp, B, params
