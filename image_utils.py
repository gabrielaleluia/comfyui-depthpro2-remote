"""Conversions between ComfyUI images (float 0-1, HWC) and the Space's files. NumPy/PIL only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def save_png(rgb: np.ndarray, path: Path) -> None:
    """Float HWC (0-1, 1/3/4 channels) -> lossless 8-bit RGB PNG for upload."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]  # the Space reads RGB; alpha is dropped
    elif arr.shape[-1] != 3:
        raise ValueError(f"Imagem com {arr.shape[-1]} canais não suportada.")
    arr = np.clip(np.nan_to_num(arr), 0.0, 1.0)
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path, compress_level=1)


def load_depth16(path: Path) -> np.ndarray:
    """The Space's ``-depth16.png`` (inverse depth, white = near, 0 = infinity) -> float HW 0-1."""
    with Image.open(path) as im:
        arr = np.array(im)
        mode = im.mode
    if arr.ndim == 3:  # unexpected RGB(A): use the first channel
        arr = arr[..., 0]
    if mode in ("L", "P") or arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)


def load_rgb(path: Path) -> np.ndarray:
    """An 8-bit image -> float HWC 0-1, RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def resize_gray(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32))
    return np.asarray(img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def resize_rgb(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    img = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(img.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0


def min_max(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)
