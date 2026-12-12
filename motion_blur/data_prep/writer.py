"""Writes into a per-source staging dir; finalize() moves files into train/val/test once splits are known."""
import shutil
from pathlib import Path
import numpy as np
import cv2
from common.io_utils import save_image
from data_prep.standardize import stretch8


class Writer:
    def __init__(self, root):
        self.root = Path(root)

    def put(self, sid, kind, name, arr):
        d = self.root / "_stage" / sid / kind
        d.mkdir(parents=True, exist_ok=True)
        if kind == "pairs_psf":
            np.save(d / f"{name}.npy", np.asarray(arr, np.float32))
        else:
            save_image(d / f"{name}.png", arr)

    def thumb(self, label, name, img, max_side=800):
        d = self.root / "_overview" / label
        d.mkdir(parents=True, exist_ok=True)
        s = min(1.0, max_side / max(img.shape))
        t = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        cv2.imwrite(str(d / f"{name}.jpg"), stretch8(t), [cv2.IMWRITE_JPEG_QUALITY, 85])

    def _dest(self, kind, split):
        r = self.root
        return {"sharp": r / "sharp" / split, "real_blur": r / "real_blur" / split,
                "pairs_blur": r / "pairs" / split / "blur", "pairs_sharp": r / "pairs" / split / "sharp",
                "pairs_psf": r / "pairs" / split / "psf"}[kind]

    def finalize(self, sid, split):
        base = self.root / "_stage" / sid
        if not base.exists():
            return
        for kd in base.iterdir():
            dst = self._dest(kd.name, split)
            dst.mkdir(parents=True, exist_ok=True)
            for f in kd.iterdir():
                shutil.move(str(f), dst / f.name)
        shutil.rmtree(base)
