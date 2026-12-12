"""Readers for photos (heic/tif/jpg/jpeg/png) and videos (mov/mp4)."""
from pathlib import Path
import numpy as np
import cv2

IMAGE_EXTS = {".heic", ".heif", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v"}


def scan(src):
    files = sorted(p for p in Path(src).rglob("*") if p.is_file() and not p.name.startswith("."))
    return ([p for p in files if p.suffix.lower() in IMAGE_EXTS],
            [p for p in files if p.suffix.lower() in VIDEO_EXTS])


def read_image(path, tif16_linear=True):
    """-> (array HxW or HxWx3 in RGB order, encoding 'srgb'|'linear')"""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
        except ImportError as e:
            raise RuntimeError("HEIC support needs: pip install pillow-heif") from e
        from PIL import Image, ImageOps
        register_heif_opener()
        return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), "srgb"

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    rgb_already = False
    if arr is None and ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(str(path))
        rgb_already = True
    if arr is None:
        raise RuntimeError("unreadable image")
    if arr.ndim == 3:
        arr = arr[..., :3] if arr.shape[2] >= 3 else arr[..., 0]
        if arr.ndim == 3 and not rgb_already:
            arr = arr[..., ::-1]                       # BGR -> RGB
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        enc = "linear"
    elif arr.dtype == np.uint16 and ext in (".tif", ".tiff") and tif16_linear:
        enc = "linear"
    else:
        enc = "srgb"
    return np.ascontiguousarray(arr), enc


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def read_bins(path, starts, n, convert):
    """Sequentially decode; for every start index yield (start, [convert(frame) x n]).
    `convert` turns a BGR uint8 frame into a processed float array immediately (keeps RAM low)."""
    cap = cv2.VideoCapture(str(path))
    idx = 0
    try:
        for s in starts:
            if s < idx:
                continue
            while idx < s:
                if not cap.grab():
                    return
                idx += 1
            frames = []
            for _ in range(n):
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(convert(f))
                idx += 1
            if len(frames) < n:
                return
            yield s, frames
    finally:
        cap.release()
