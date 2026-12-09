"""Standardise ONE new image/frame exactly like the training data, and invert it after deblurring."""
from dataclasses import dataclass
import numpy as np
import cv2
from data_prep.config import PrepConfig
from data_prep.standardize import (to_linear_gray, normalize_sky, remove_hot_pixels, estimate_scale, rescale)


@dataclass
class StdInfo:
    gain: float
    scale: float
    orig_shape: tuple
    std_shape: tuple
    encoding: str


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


class Standardizer:
    """arr (uint8/uint16/float, gray or RGB) -> float32 [0,1] gray, linear light, sky gain-normalised, star-scale matched."""
    def __init__(self, cfg: PrepConfig | None = None, max_side: int | None = None, fixed_scale=None, hot_pixels=True):
        self.cfg = cfg or PrepConfig()
        self.max_side = max_side or self.cfg.max_side
        self.fixed_scale, self.hot_pixels = fixed_scale, hot_pixels

    def __call__(self, arr, encoding="srgb"):
        c = self.cfg
        g = to_linear_gray(arr, encoding, c.linearize)
        orig = g.shape
        g, gain, _ = normalize_sky(g, c.sky_level, c.gain_clamp)
        if self.hot_pixels and c.remove_hot_pixels:
            g, _ = remove_hot_pixels(g)
        scale = self.fixed_scale if self.fixed_scale is not None else estimate_scale(g, c, self.max_side)
        if scale < 0.999:
            g = rescale(g, scale)
        g = np.clip(g, 0, 1).astype(np.float32)
        return g, StdInfo(gain, float(min(scale, 1.0)), orig, g.shape, encoding)

    @staticmethod
    def restore(x_std, info: StdInfo, restore_size=False):
        """Undo the sky gain (-> original exposure, linear light); optionally resize back to the source size."""
        x = x_std / info.gain
        if restore_size and x.shape != tuple(info.orig_shape):
            x = cv2.resize(x, (info.orig_shape[1], info.orig_shape[0]), interpolation=cv2.INTER_CUBIC)
        return x

    def display(self, lin, info: StdInfo):
        """Linear light -> the encoding the source had (sRGB for ordinary photos/videos)."""
        return linear_to_srgb(lin) if (self.cfg.linearize and info.encoding == "srgb") else np.clip(lin, 0, 1).astype(np.float32)
