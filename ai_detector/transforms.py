"""Image transformations.

`SUITE`   fixed, named variants used for testing (Bhargav's 11 plus a few extras).
`augment` random chains used to multiply the training data.

Families marked unseen in SUITE are never produced by `augment`, so they show whether
robustness carries over to edits the model was not trained on.
"""
from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

RESAMPLERS = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX]


# ---- primitives -------------------------------------------------------------
def encode(im, fmt, quality, **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, quality=int(quality), **kw)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def jpeg(im, q, subsampling=2):
    return encode(im, "JPEG", q, subsampling=subsampling)


def webp(im, q):
    return encode(im, "WEBP", q)


def resize(im, f, interp=Image.LANCZOS):
    w, h = im.size
    return im.resize((max(64, round(w * f)), max(64, round(h * f))), interp)


def down_up(im, f, interp=Image.BICUBIC):
    return resize(im, f, Image.LANCZOS).resize(im.size, interp)


def blur(im, r):
    return im.filter(ImageFilter.GaussianBlur(r))


def noise(im, sigma, seed=0):
    a = np.asarray(im, dtype=np.float32)
    a = a + np.random.default_rng(seed).normal(0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def crop_edges(im, f):
    w, h = im.size
    dx, dy = int(w * f), int(h * f)
    return im.crop((dx, dy, w - dx, h - dy))


def cap(im, long_side, interp=Image.LANCZOS):
    f = long_side / max(im.size)
    return resize(im, f, interp) if f < 1 else im


def contrast(im, f):
    return ImageEnhance.Contrast(im).enhance(f)


# ---- fixed test suite -------------------------------------------------------
# name -> (function, group). Groups: bhargav | extra | unseen
SUITE = {
    "01 original pixels (metadata stripped)": (lambda im: im, "bhargav"),
    "02 JPEG quality 90": (lambda im: jpeg(im, 90), "bhargav"),
    "03 JPEG quality 70": (lambda im: jpeg(im, 70), "bhargav"),
    "04 JPEG quality 50": (lambda im: jpeg(im, 50), "bhargav"),
    "05 resized to 50 percent": (lambda im: resize(im, 0.5), "bhargav"),
    "06 downscaled then upscaled": (lambda im: down_up(im, 0.5), "bhargav"),
    "07 cropped 5 percent each edge": (lambda im: crop_edges(im, 0.05), "bhargav"),
    "08 Gaussian noise sigma 2": (lambda im: noise(im, 2), "bhargav"),
    "09 Gaussian noise sigma 5": (lambda im: noise(im, 5), "bhargav"),
    "10 Gaussian blur radius 1": (lambda im: blur(im, 1), "bhargav"),
    "11 chain: resize 80 + blur 0.5 + JPEG 75": (lambda im: jpeg(blur(resize(im, 0.8), 0.5), 75), "bhargav"),
    "12 WhatsApp style: 1280 px + JPEG 65": (lambda im: jpeg(cap(im, 1280), 65), "extra"),
    "13 reshared twice": (lambda im: jpeg(resize(jpeg(resize(im, 0.6), 80), 0.8), 60), "extra"),
    "14 WebP quality 60": (lambda im: webp(im, 60), "extra"),
    "15 unseen: median filter": (lambda im: im.filter(ImageFilter.MedianFilter(3)), "unseen"),
    "16 unseen: contrast +20 percent": (lambda im: contrast(im, 1.2), "unseen"),
    "17 unseen: rotate 3 degrees + crop": (
        lambda im: crop_edges(im.rotate(3, Image.BICUBIC), 0.08), "unseen"),
    "18 unseen: unsharp mask + JPEG 60": (
        lambda im: jpeg(im.filter(ImageFilter.UnsharpMask(2, 120, 2)), 60), "unseen"),
}
BHARGAV_CHAIN = "11 chain: resize 80 + blur 0.5 + JPEG 75"


# ---- random training augmentation -------------------------------------------
def _r_resize(im, r):
    return resize(im, r.uniform(0.45, 0.95), r.choice(RESAMPLERS))


def _r_jpeg(im, r):
    return jpeg(im, r.randint(30, 95), r.choice([0, 2]))


def _r_webp(im, r):
    return webp(im, r.randint(35, 95))


def _r_blur(im, r):
    return blur(im, r.uniform(0.3, 1.4))


def _r_noise(im, r):
    return noise(im, r.uniform(1, 7), r.randrange(2**31))


def _r_downup(im, r):
    return down_up(im, r.uniform(0.45, 0.85), r.choice(RESAMPLERS[:3]))


def _r_crop(im, r):
    w, h = im.size
    s = r.uniform(0.6, 0.95)
    cw, ch = int(w * s), int(h * s)
    x, y = int(r.random() * (w - cw)), int(r.random() * (h - ch))
    return im.crop((x, y, x + cw, y + ch))


def _r_bhargav(im, r):
    im = resize(im, r.uniform(0.6, 0.95), r.choice(RESAMPLERS))
    return jpeg(blur(im, r.uniform(0.3, 0.9)), r.randint(50, 90))


def _r_whatsapp(im, r):
    return jpeg(cap(im, r.choice([960, 1080, 1280, 1600])), r.randint(50, 80))


def _r_reshare(im, r):
    for _ in range(2):
        im = jpeg(resize(im, r.uniform(0.6, 0.95), r.choice(RESAMPLERS)), r.randint(50, 90))
    return im


def _r_chain(im, r):
    for op in r.sample([_r_resize, _r_blur, _r_noise, _r_crop, _r_downup], r.randint(1, 2)):
        im = op(im, r)
    return r.choice([_r_jpeg, _r_webp])(im, r)


AUGMENTATIONS = {
    "original": lambda im, r: im,
    "jpeg": _r_jpeg,
    "resize": _r_resize,
    "blur": _r_blur,
    "noise": _r_noise,
    "down_up": _r_downup,
    "crop": _r_crop,
    "resize_blur_jpeg": _r_bhargav,
    "whatsapp": _r_whatsapp,
    "reshare_twice": _r_reshare,
    "webp": _r_webp,
    "random_chain": _r_chain,
}


def random_source_scale(im: Image.Image, r: random.Random) -> Image.Image:
    """Break the link between class and source resolution.

    Reals here are up to 24 MP and fakes about 1.5 MP. Half the time take a window of
    random size (so a big photo is sometimes seen near 1:1), then land on a random
    working size. Same rule for both classes.
    """
    w, h = im.size
    if r.random() < 0.5 and max(w, h) > 1024:
        s = r.uniform(1024, max(w, h)) / max(w, h)
        cw, ch = int(w * s), int(h * s)
        x, y = int(r.random() * (w - cw)), int(r.random() * (h - ch))
        im = im.crop((x, y, x + cw, y + ch))
    return cap(im, r.uniform(900, 1700), r.choice(RESAMPLERS))


def augment(im: Image.Image, kind: str, seed: int) -> Image.Image:
    """Reproducible: the same (kind, seed) gives both classes the same random draws."""
    r = random.Random(seed)
    return AUGMENTATIONS[kind](random_source_scale(im, r), random.Random(seed + 10_000_000))
