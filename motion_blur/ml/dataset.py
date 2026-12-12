"""
Three data sources:
  synthetic     - infinite on-the-fly star fields + random motion blur + noise (no files needed)
  sharp_folder  - your own SHARP images; random crop, then random motion blur + noise on the fly
  paired        - existing blur/ and sharp/ folders with matching file names
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from common.io_utils import load_image
from common.synthetic import make_pair, degrade

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _list(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in EXTS)


def _to_t(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None]


def _aug(rng, *arrs):
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    out = []
    for a in arrs:
        a = np.rot90(a, k)
        out.append(np.fliplr(a) if flip else a)
    return out


def _crop(rng, patch, *arrs):
    h, w = arrs[0].shape
    if h < patch or w < patch:
        raise ValueError(f"image {h}x{w} smaller than patch {patch}")
    y, x = int(rng.integers(0, h - patch + 1)), int(rng.integers(0, w - patch + 1))
    return [a[y:y + patch, x:x + patch] for a in arrs]


class SyntheticStarDataset(Dataset):
    def __init__(self, patch=256, length=4000, fixed_seed=None, lmin=5, lmax=31):
        self.patch, self.length, self.seed, self.lmin, self.lmax = patch, length, fixed_seed, lmin, lmax

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        seed = None if self.seed is None else self.seed + i
        blur, sharp, _ = make_pair(self.patch, self.patch, seed, self.lmin, self.lmax)
        return _to_t(blur), _to_t(sharp)


class SharpFolderDataset(Dataset):
    def __init__(self, sharp_dir, patch=256, length=4000, train=True, fixed_seed=None, lmin=5, lmax=31):
        self.files, self.patch, self.length, self.train = _list(sharp_dir), patch, length, train
        self.seed, self.lmin, self.lmax = fixed_seed, lmin, lmax
        assert self.files, f"no images in {sharp_dir}"

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        sharp = load_image(self.files[int(rng.integers(len(self.files)))])
        (sharp,) = _crop(rng, self.patch, sharp)
        if self.train:
            (sharp,) = _aug(rng, sharp)
        sharp = np.ascontiguousarray(sharp)
        blur, _ = degrade(sharp, rng, self.lmin, self.lmax)
        return _to_t(blur), _to_t(sharp)


class PairedFolderDataset(Dataset):
    def __init__(self, blur_dir, sharp_dir, patch=256, train=True, repeat=1):
        b, s = {p.stem: p for p in _list(blur_dir)}, {p.stem: p for p in _list(sharp_dir)}
        self.pairs = [(b[k], s[k]) for k in sorted(b) if k in s]
        assert self.pairs, "no matching blur/sharp file names"
        self.patch, self.train, self.repeat = patch, train, repeat

    def __len__(self):
        return len(self.pairs) * self.repeat

    def __getitem__(self, i):
        rng = np.random.default_rng()
        bp, sp = self.pairs[i % len(self.pairs)]
        blur, sharp = load_image(bp), load_image(sp)
        if self.patch:
            blur, sharp = _crop(rng, self.patch, blur, sharp)
        if self.train:
            blur, sharp = _aug(rng, blur, sharp)
        return _to_t(blur), _to_t(sharp)


def _prepared(args):
    """Output of data_prep.build_dataset: on-the-fly blur of the sharp pool + fixed synthetic/video pairs
    (+ optional fully synthetic star fields). Validation = fixed val pairs (reproducible)."""
    from torch.utils.data import ConcatDataset
    root = Path(args.prepared_dir)
    parts = []
    sd = root / "sharp" / "train"
    if sd.exists() and _list(sd):
        parts.append(SharpFolderDataset(sd, args.patch, int(args.epoch_len * 0.5), True))
    pb = root / "pairs" / "train" / "blur"
    if pb.exists() and _list(pb):
        parts.append(PairedFolderDataset(pb, root / "pairs" / "train" / "sharp", args.patch, True, repeat=args.pair_repeat))
    if args.synthetic_frac > 0:
        parts.append(SyntheticStarDataset(args.patch, int(args.epoch_len * args.synthetic_frac)))
    assert parts, f"nothing usable in {root}/(sharp|pairs)/train"
    vb = root / "pairs" / "val" / "blur"
    assert vb.exists() and _list(vb), "no validation pairs: add more source files or raise --val-frac in data_prep"
    return ConcatDataset(parts), PairedFolderDataset(vb, root / "pairs" / "val" / "sharp", args.patch, False)


def build_datasets(args):
    """returns (train_ds, val_ds)"""
    if args.data == "prepared":
        return _prepared(args)
    if args.data == "synthetic":
        return (SyntheticStarDataset(args.patch, args.epoch_len),
                SyntheticStarDataset(args.patch, args.val_size, fixed_seed=10_000_000))
    if args.data == "sharp_folder":
        return (SharpFolderDataset(args.train_dir, args.patch, args.epoch_len, True),
                SharpFolderDataset(args.val_dir or args.train_dir, args.patch, args.val_size, False, fixed_seed=10_000_000))
    if args.data == "paired":
        return (PairedFolderDataset(args.train_blur, args.train_sharp, args.patch, True),
                PairedFolderDataset(args.val_blur, args.val_sharp, args.patch, False))
    raise ValueError(args.data)
