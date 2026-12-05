import io

import numpy as np
import pytest
import torch
from PIL import Image

from ai_detector.model import DegradationFeatures, Detector, srm_kernels
from ai_detector.preprocessing import canonicalise, five_crops, load_rgb
from ai_detector.transforms import AUGMENTATIONS, SUITE, augment
from training.build_augmented_dataset import list_pairs
from training.train import folds


def sample(w=1300, h=900, mode="RGB"):
    a = np.random.default_rng(0).integers(0, 255, (h, w, len(mode)), dtype=np.uint8)
    return Image.fromarray(a, mode)


def test_twenty_pairs():
    assert [i for i, _, _ in list_pairs()] == list(range(1, 21))


def test_folds_cover_every_pair_once():
    parts = folds(range(1, 21))
    assert sorted(sum(parts, [])) == list(range(1, 21)) and all(len(p) == 4 for p in parts)


@pytest.mark.parametrize("size", [(6000, 4000), (800, 600), (40, 900), (256, 256)])
def test_canonical_sizes(size):
    im = canonicalise(Image.new("RGB", size))
    assert min(im.size) >= 256
    assert five_crops(im).shape == (5, 3, 256, 256)
    assert five_crops(im, 224).shape == (5, 3, 224, 224)


def test_metadata_and_alpha_are_dropped():
    buf = io.BytesIO()
    sample(300, 300, "RGBA").save(buf, "PNG", dpi=(144, 144))
    im = load_rgb(buf.getvalue())
    assert im.mode == "RGB" and not im.info


def test_exif_rotation_applied():
    buf, exif = io.BytesIO(), Image.Exif()
    exif[274] = 6
    Image.new("RGB", (300, 200)).save(buf, "JPEG", exif=exif)
    assert load_rgb(buf.getvalue()).size == (200, 300)


@pytest.mark.parametrize("kind", list(AUGMENTATIONS))
def test_augment_is_reproducible(kind):
    im = sample()
    assert augment(im, kind, 5).tobytes() == augment(im, kind, 5).tobytes()


@pytest.mark.parametrize("name", list(SUITE))
def test_suite_runs(name):
    assert min(SUITE[name][0](sample()).size) > 100


def test_srm_is_fixed_and_blind_to_flat_colour():
    net = Detector(pretrained=False)
    assert "srm.weight" not in dict(net.named_parameters())
    assert torch.allclose(srm_kernels().sum((1, 2)), torch.zeros(3), atol=1e-6)


def test_degradation_features_and_gated_heads():
    deg = DegradationFeatures()
    assert not dict(deg.named_parameters())
    x = torch.rand(2, 3, 256, 256) * 255.0
    feats = deg(x)
    assert feats.shape == (2, 21) and torch.isfinite(feats).all()

    for head in ("gated_3", "gated_3_hybrid", "res_gated_3"):
        net = Detector(pretrained=False, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head=head).eval()
        logit, gate_logits, head_logits = net.forward_with_gate(x)
        assert logit.shape == (2,)
        assert gate_logits.shape == (2, 3)
        assert head_logits.shape == (2, 3)
        assert torch.allclose(net(x), logit)


