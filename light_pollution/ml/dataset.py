"""
lp_dataset.py

On-the-fly (input, target) patch pairs for the light-pollution U-Net, built from
data/light_pollution/lp_unet/ (see build_dataset.py):

  target     = clean patch (float32 [0,1], CHW, RGB)
  input      = target + randomized synthetic light pollution (lp_synth.py)
  background = the noise-free B(x, y) that was added (for a background-estimation head)

- train : new random light pollution every call, random position jitter and flips
- val/test : deterministic per index (seed + idx), no jitter or flips, so metrics are comparable

The core (LPPatchSampler) is numpy-only; LPTorchDataset wraps it when torch is installed.
"""

import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from light_pollution.data_prep.lp_synth import synthesize, LPSynthConfig  # noqa: E402


def _to_chw01(im_bgr):
    return np.ascontiguousarray(im_bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0


class LPPatchSampler:
    def __init__(self, root="data/light_pollution/lp_unet", split="train", synth_cfg=LPSynthConfig(),
                 seed=0, jitter=64, augment=None, cache=True):
        self.root = root
        self.split = split
        self.synth_cfg = synth_cfg
        self.seed = seed
        self.train = split == "train"
        self.jitter = jitter if self.train else 0
        self.augment = self.train if augment is None else augment
        pat = pd.read_csv(os.path.join(root, "patches.csv"))
        self.patches = pat[(pat.split == split) & pat.keep].reset_index(drop=True)
        img = pd.read_csv(os.path.join(root, "images.csv"))
        self.hw = img.set_index("image_id")[["height", "width"]].to_dict("index")
        self._cache = {} if cache else None
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.patches)

    def preload(self):
        """Load all clean frames of this split now. Call before DataLoader workers fork so
        the frames are shared copy-on-write instead of cached once per worker."""
        if self._cache is None:
            self._cache = {}
        for iid in self.patches.image_id.unique():
            self._clean(iid)
        return self

    def _clean(self, image_id):
        if self._cache is not None and image_id in self._cache:
            return self._cache[image_id]
        im = cv2.imread(os.path.join(self.root, "images", f"{image_id}_clean.png"))
        if self._cache is not None:
            self._cache[image_id] = im
        return im

    def get(self, idx, rng=None):
        r = self.patches.iloc[idx]
        if rng is None:
            rng = self._rng if self.train else np.random.default_rng(self.seed * 1_000_003 + idx)
        clean_full = self._clean(r.image_id)
        H, W = clean_full.shape[:2]
        p = int(r["size"])
        y, x = int(r.y), int(r.x)
        if self.jitter:
            y = int(np.clip(y + rng.integers(-self.jitter, self.jitter + 1), 0, H - p))
            x = int(np.clip(x + rng.integers(-self.jitter, self.jitter + 1), 0, W - p))
        clean = clean_full[y:y + p, x:x + p]
        lp, B, _ = synthesize(clean, rng, self.synth_cfg, crop=(y, x, p, p), frame_hw=(H, W))
        if self.augment:
            if rng.random() < 0.5:
                clean, lp, B = clean[:, ::-1], lp[:, ::-1], B[:, ::-1]
            if rng.random() < 0.5:
                clean, lp, B = clean[::-1], lp[::-1], B[::-1]
        return {"input": _to_chw01(lp), "target": _to_chw01(clean),
                "background": np.ascontiguousarray(B[:, :, ::-1].transpose(2, 0, 1)) / 255.0,
                "image_id": r.image_id, "y": y, "x": x}


def fixed_test_pairs(root="data/light_pollution/lp_unet", split="test"):
    """Full-frame pairs from the ORIGINAL fixed-B synthetic set (data/light_pollution/lp_fixed_synth/*.jpeg) for frames
    in `split`, so results are comparable with the top-hat benchmark. Yields
    (image_id, input_bgr_u8, clean_bgr_u8)."""
    img = pd.read_csv(os.path.join(root, "images.csv"))
    for r in img[(img.split == split) & img.keep.astype(bool)].itertuples():
        yield (r.image_id, cv2.imread(r.fixed_input),
               cv2.imread(os.path.join(root, "images", f"{r.image_id}_clean.png")))


def real_eval_images(root="data/light_pollution/lp_unet"):
    """Real light-polluted photos (no target). Yields (image_id, input_bgr_u8)."""
    img = pd.read_csv(os.path.join(root, "images.csv"))
    for r in img[img.split == "eval_real"].itertuples():
        yield r.image_id, cv2.imread(r.fixed_input)


try:
    import torch
    from torch.utils.data import Dataset, get_worker_info

    class LPTorchDataset(Dataset):
        """Returns (input, target, background) float tensors in [0,1], CHW, RGB."""

        def __init__(self, *args, preload=True, **kwargs):
            self.s = LPPatchSampler(*args, **kwargs)
            if preload:
                self.s.preload()

        def __len__(self):
            return len(self.s)

        def __getitem__(self, idx):
            rng = None
            if self.s.train:
                wi = get_worker_info()
                # independent stream per worker and per epoch-step
                rng = np.random.default_rng([self.s.seed, wi.id if wi else 0, idx,
                                             int(torch.randint(0, 2**31 - 1, (1,)).item())])
            d = self.s.get(idx, rng)
            return (torch.from_numpy(d["input"]), torch.from_numpy(d["target"]),
                    torch.from_numpy(np.ascontiguousarray(d["background"], dtype=np.float32)))
except ImportError:  # torch not installed yet; numpy sampler still usable
    pass
