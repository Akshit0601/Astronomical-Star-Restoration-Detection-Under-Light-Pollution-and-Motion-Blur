import cv2
import numpy as np


def load_image(path, gray=True) -> np.ndarray:
    """Load png/jpg/tif (8 or 16-bit) -> float32 in [0,1], shape (H,W)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    scale = {np.dtype("uint8"): 255.0, np.dtype("uint16"): 65535.0}.get(img.dtype, 1.0)
    img = img.astype(np.float32) / scale
    if img.ndim == 3 and gray:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.clip(img, 0, 1)


def save_image(path, img, bit16=True):
    img = np.clip(img, 0, 1)
    out = (img * 65535 + .5).astype(np.uint16) if bit16 else (img * 255 + .5).astype(np.uint8)
    cv2.imwrite(str(path), out)
