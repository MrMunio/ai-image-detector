"""Preprocessing shared by training and inference.

Every image goes through exactly this path, so a raw PNG from a generator, a 24 MP
camera JPEG and a WhatsApp forward all reach the network in the same form:
decode -> drop metadata and alpha -> cap the long side -> 256 px crops.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Large enough for modern camera files, small enough to stop a decompression bomb.
Image.MAX_IMAGE_PIXELS = 80_000_000

CROP = 256
LONG_SIDE = 1024


def to_rgb(im: Image.Image) -> Image.Image:
    """Rebuild the image from pixels only: upright, no alpha, no metadata."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        base = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(base, im)
    im = im.convert("RGB")
    return Image.frombytes("RGB", im.size, im.tobytes())


def load_rgb(source, draft_long_side: int | None = None) -> Image.Image:
    """`source` is a path, raw bytes or a file object.

    draft_long_side: for JPEG files, let libjpeg decode at a reduced scale that still
    keeps the long side >= this value (much faster for large camera photos; the image
    is still capped later by canonicalise).
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    elif isinstance(source, str):
        source = Path(source)
    with Image.open(source) as im:
        if draft_long_side and im.format == "JPEG":
            w, h = im.size
            s = draft_long_side / max(w, h)
            if s < 1:
                im.draft("RGB", (max(1, int(w * s)), max(1, int(h * s))))
        return to_rgb(im)


def canonicalise(im: Image.Image, long_side: int | None = LONG_SIDE) -> Image.Image:
    """Cap the long side, and make sure one full crop fits. `None` keeps native size."""
    w, h = im.size
    scale = 1.0
    if long_side and max(w, h) > long_side:
        scale = long_side / max(w, h)
    if min(w, h) * scale < CROP:
        scale = CROP / min(w, h)
    if scale != 1.0:
        size = (max(CROP, round(w * scale)), max(CROP, round(h * scale)))
        im = im.resize(size, Image.LANCZOS)
    return im


def five_crops(im: Image.Image, size: int = CROP) -> np.ndarray:
    """Centre plus four corners, uint8 array [5, 3, size, size]."""
    a = np.asarray(im)
    h, w = a.shape[:2]
    c = size
    spots = [((h - c) // 2, (w - c) // 2), (0, 0), (0, w - c), (h - c, 0), (h - c, w - c)]
    return np.stack([a[t:t + c, l:l + c].transpose(2, 0, 1) for t, l in spots])


def grid_crops(im: Image.Image, n: int = 4) -> np.ndarray:
    """n x n evenly spaced crops covering the image, uint8 [n*n, 3, 256, 256]."""
    a = np.asarray(im)
    h, w = a.shape[:2]
    tops = np.linspace(0, h - CROP, n).astype(int)
    lefts = np.linspace(0, w - CROP, n).astype(int)
    return np.stack([a[t:t + CROP, l:l + CROP].transpose(2, 0, 1) for t in tops for l in lefts])
