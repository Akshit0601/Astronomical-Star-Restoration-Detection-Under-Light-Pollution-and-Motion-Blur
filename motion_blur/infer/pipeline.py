"""Core: new image array -> standardise -> diagnose -> (estimate PSF) -> run engines -> restore."""
import numpy as np
from common.psf import motion_psf
from data_prep.config import PrepConfig
from infer.prepare import Standardizer
from infer.psf_estimate import diagnose

MAX_PSF_LEN = 80


def make_psf(length_std, angle):
    return motion_psf(float(np.clip(length_std, 1.0, MAX_PSF_LEN)), angle)


def deblur_array(arr, encoding, engines: dict, cfg: PrepConfig | None = None, psf_manual=None,
                 restore_size=False, std: Standardizer | None = None):
    """engines: {'classical': ClassicalEngine, 'ml': NafnetEngine}. psf_manual=(length_px, angle_deg) in ORIGINAL pixels.
    Returns dict(std_in, std_out{name}, lin_in, lin_out{name}, info, diag, psf, notes)."""
    cfg = cfg or PrepConfig()
    std = std or Standardizer(cfg)
    g, info = std(arr, encoding)
    diag = diagnose(g, cfg)
    notes, psf, std_out = [], None, {}

    if diag["label"] == "sharp":
        notes.append("image already looks sharp (round stars) - deblurring may not help")
    elif diag["label"] == "unusable":
        notes.append("too few measurable stars to judge blur")

    if "classical" in engines:
        if psf_manual is not None:
            L, A = psf_manual[0] * info.scale, psf_manual[1]
            notes.append(f"classical: using given PSF L={psf_manual[0]:.1f}px angle={A:.0f}deg")
        elif diag["length"] is None or diag["length"] < 2.0:
            L = A = None
            notes.append("classical SKIPPED: no significant linear motion blur detected (pass --length/--angle to force)")
        else:
            L, A = diag["length"], diag["angle"]
            conf = "" if diag["coherence"] >= 0.5 else "  [LOW CONFIDENCE: streaks not aligned - blur may be curved/non-linear]"
            notes.append(f"classical: estimated PSF L={L / info.scale:.1f}px angle={A:.0f}deg coherence={diag['coherence']:.2f}{conf}")
        if L is not None:
            psf = make_psf(L, A)
            std_out["classical"] = engines["classical"](g, psf)
    if "ml" in engines:
        std_out["ml"] = engines["ml"](g)

    lin = lambda x: std.restore(x, info, restore_size)
    return dict(std_in=g, std_out=std_out, lin_in=lin(g), lin_out={k: lin(v) for k, v in std_out.items()},
                info=info, diag=diag, psf=psf, notes=notes, std=std)
