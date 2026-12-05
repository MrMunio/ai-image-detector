"""SRM high-pass front-end + CNN stem + torchvision backbone -> binary logit."""
import torch
from torch import nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    convnext_tiny,
    efficientnet_b0,
    mobilenet_v3_large,
    mobilenet_v3_small,
    resnet18,
    resnet34,
)

BACKBONES = {
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1, 576, "MobileNetV3-Small"),
    "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V1, 960, "MobileNetV3-Large"),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, 1280, "EfficientNet-B0"),
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1, 512, "ResNet-18"),
    "resnet18_avg": (resnet18, ResNet18_Weights.IMAGENET1K_V1, 512, "ResNet-18-AvgPool"),
    "resnet34": (resnet34, ResNet34_Weights.IMAGENET1K_V1, 512, "ResNet-34"),
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 768, "ConvNeXt-Tiny"),
}


def _make_backbone(name: str, pretrained: bool):
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone {name!r}; expected one of {sorted(BACKBONES)}")
    fn, weights, dim, _ = BACKBONES[name]
    net = fn(weights=weights if pretrained else None)
    if name == "resnet18_avg":
        net.maxpool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
    features = nn.Sequential(*list(net.children())[:-2]) if name in ("resnet18", "resnet18_avg", "resnet34") else net.features
    return features, dim


def _make_stem(in_ch: int, stem: str, rgb: bool):
    if stem == "1x1":
        mod = nn.Sequential(nn.Conv2d(in_ch, 3, 1), nn.BatchNorm2d(3))
        if rgb:  # start close to a plain ImageNet input, residuals mixed in
            nn.init.normal_(mod[0].weight, std=0.3)
            with torch.no_grad():
                mod[0].weight[:, -3:, 0, 0] += torch.eye(3)
        return mod
    if stem == "conv3_lite":
        return nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 3, 1, bias=False),
            nn.BatchNorm2d(3),
        )
    if stem == "conv3":
        return nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1, bias=False),
            nn.BatchNorm2d(3),
        )
    raise ValueError(f"Unknown stem {stem!r}; expected '1x1', 'conv3_lite', or 'conv3'")


def _make_head(dim: int, head: str):
    if head == "linear":
        return nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 1))
    if head == "avgmax_mlp":
        return nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Dropout(0.4),
            nn.Linear(dim * 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
    raise ValueError(f"Unknown head {head!r}; expected 'linear' or 'avgmax_mlp'")


def srm_kernels(directional: bool = False) -> torch.Tensor:
    k3 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]]) / 4
    k5 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                       [-1, 2, -2, 2, -1]]) / 12
    k1 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]) / 2
    if not directional:
        return torch.stack([k3, k5, k1]).float()
    k1v = k1.T
    kd1 = torch.tensor([[0, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, -2, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 0]]) / 2
    kd2 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, -2, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]) / 2
    return torch.stack([k3, k5, k1, k1v, kd1, kd2]).float()


class SRM(nn.Module):
    """SRM high-pass filters on each RGB channel (9 or 18 maps), truncated. Not trainable."""

    def __init__(self, limit: float = 10.0, directional: bool = False):
        super().__init__()
        self.limit = limit
        self.register_buffer("weight", srm_kernels(directional).unsqueeze(1).repeat(3, 1, 1, 1))

    def forward(self, x):  # x in 0..255
        y = nn.functional.conv2d(x, self.weight, padding=2, groups=3)
        return y.clamp(-self.limit, self.limit) / self.limit


class DegradationFeatures(nn.Module):
    """Non-trainable 21-d degradation descriptor (blockiness, multi-scale energy, smooth-patch noise floor)."""

    def __init__(self):
        super().__init__()
        k = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        self.register_buffer("lap_k", k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            y = 0.299 * xf[:, 0:1] + 0.587 * xf[:, 1:2] + 0.114 * xf[:, 2:3]
            cb = xf[:, 2:3] - y
            cr = xf[:, 0:1] - y

            dx = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs()
            dy = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs()
            bx = dx[:, :, :, 7::8].mean((1, 2, 3)) / (dx.mean((1, 2, 3)) + 1e-4)
            by = dy[:, :, 7::8, :].mean((1, 2, 3)) / (dy.mean((1, 2, 3)) + 1e-4)
            blk8 = 0.5 * (bx + by)

            y2 = nn.functional.avg_pool2d(y, 2)
            y4 = nn.functional.avg_pool2d(y2, 2)
            cb2 = nn.functional.avg_pool2d(cb, 2)
            cr2 = nn.functional.avg_pool2d(cr, 2)

            a1 = nn.functional.conv2d(y, self.lap_k, padding=1).abs()
            a2 = nn.functional.conv2d(y2, self.lap_k, padding=1).abs()
            a4 = nn.functional.conv2d(y4, self.lap_k, padding=1).abs()
            ca1 = 0.5 * (
                nn.functional.conv2d(cb, self.lap_k, padding=1).abs()
                + nn.functional.conv2d(cr, self.lap_k, padding=1).abs()
            )
            ca2 = 0.5 * (
                nn.functional.conv2d(cb2, self.lap_k, padding=1).abs()
                + nn.functional.conv2d(cr2, self.lap_k, padding=1).abs()
            )

            e1, e2, e4 = a1.mean((1, 2, 3)), a2.mean((1, 2, 3)), a4.mean((1, 2, 3))
            t1 = a1.clamp(max=10.0).mean((1, 2, 3))
            t2 = a2.clamp(max=10.0).mean((1, 2, 3))
            t4 = a4.clamp(max=10.0).mean((1, 2, 3))
            ce1, ce2 = ca1.mean((1, 2, 3)), ca2.mean((1, 2, 3))

            mad1 = nn.functional.avg_pool2d(a1[:, :, 1:241, 1:241], 16).flatten(1)
            s1 = torch.sort(mad1, dim=1).values
            q10, q25, q50 = s1[:, 22], s1[:, 56], s1[:, 112]

            mad2 = nn.functional.avg_pool2d(a2[:, :, 1:113, 1:113], 16).flatten(1)
            s2 = torch.sort(mad2, dim=1).values
            q10_2, q50_2 = s2[:, 4], s2[:, 24]

            z1 = (a1 < 0.25).float().mean((1, 2, 3))
            z2 = (a2 < 0.25).float().mean((1, 2, 3))

            eps = 1e-3
            return torch.stack(
                [
                    blk8,
                    torch.log(e1 + eps),
                    torch.log(e2 + eps),
                    torch.log(e4 + eps),
                    torch.log(t1 + eps),
                    torch.log(t2 + eps),
                    torch.log(t4 + eps),
                    torch.log((e1 + eps) / (e4 + eps)),
                    torch.log((e1 + eps) / (e2 + eps)),
                    torch.log((e2 + eps) / (e4 + eps)),
                    torch.log(ce1 + eps),
                    torch.log(ce2 + eps),
                    torch.log((ce1 + eps) / (ce2 + eps)),
                    torch.log(q10 + eps),
                    torch.log(q25 + eps),
                    torch.log(q50 + eps),
                    torch.log((q10 + eps) / (q50 + eps)),
                    torch.log((q10_2 + eps) / (q50_2 + eps)),
                    torch.log((q10 + eps) / (q10_2 + eps)),
                    z1,
                    z2,
                ],
                dim=1,
            )


class GatedMultiHead(nn.Module):
    """Soft-gated mixture of 3 specialist linear heads (clean/spatial, compressed, noisy)."""

    def __init__(self, dim: int, mode: str = "signal", n_regimes: int = 3, deg_dim: int = 21):
        super().__init__()
        if mode not in ("signal", "feat", "hybrid"):
            raise ValueError(f"Unknown gate mode {mode!r}; expected 'signal', 'feat', or 'hybrid'")
        self.mode = mode
        self.deg_norm = nn.BatchNorm1d(deg_dim) if mode in ("signal", "hybrid") else None
        self.gate_deg = nn.Linear(deg_dim, n_regimes) if mode in ("signal", "hybrid") else None
        self.gate_feat = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, n_regimes)) if mode in ("feat", "hybrid") else None
        self.heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 1)) for _ in range(n_regimes)])

    def forward(self, pooled: torch.Tensor, deg: torch.Tensor | None = None):
        gate_logits = 0.0
        if self.gate_deg is not None:
            gate_logits = gate_logits + self.gate_deg(self.deg_norm(deg))
        if self.gate_feat is not None:
            gate_logits = gate_logits + self.gate_feat(pooled)
        w = torch.softmax(gate_logits, dim=1)
        head_logits = torch.cat([h(pooled) for h in self.heads], dim=1)
        logit = (w * head_logits).sum(dim=1)
        return logit, gate_logits, head_logits


class ResidualGatedHead(nn.Module):
    """Base linear head on all data + signal-gated residual specialist deltas for compressed/noisy."""

    def __init__(self, dim: int, deg_dim: int = 21):
        super().__init__()
        self.deg_norm = nn.BatchNorm1d(deg_dim)
        self.gate_deg = nn.Linear(deg_dim, 3)
        self.head_base = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 1))
        self.head_comp = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 1))
        self.head_noisy = nn.Sequential(nn.Dropout(0.4), nn.Linear(dim, 1))
        nn.init.zeros_(self.head_comp[1].weight)
        nn.init.zeros_(self.head_comp[1].bias)
        nn.init.zeros_(self.head_noisy[1].weight)
        nn.init.zeros_(self.head_noisy[1].bias)

    def forward(self, pooled: torch.Tensor, deg: torch.Tensor):
        gate_logits = self.gate_deg(self.deg_norm(deg))
        w = torch.softmax(gate_logits, dim=1)
        base = self.head_base(pooled)
        d_comp = self.head_comp(pooled)
        d_noisy = self.head_noisy(pooled)
        logit = (base + w[:, 1:2] * d_comp + w[:, 2:3] * d_noisy).squeeze(1)
        head_logits = torch.cat([base, base + d_comp, base + d_noisy], dim=1)
        return logit, gate_logits, head_logits


class Detector(nn.Module):
    """`rgb=True` also feeds the plain pixels to the adapter (ablation option)."""

    def __init__(
        self,
        pretrained: bool = True,
        rgb: bool = False,
        scales=(1,),
        backbone: str = "mobilenet_v3_small",
        stem: str = "1x1",
        head: str = "linear",
        npr: bool = False,
        srm_dir: bool = False,
    ):
        super().__init__()
        self.rgb, self.scales, self.npr, self.srm_dir = rgb, tuple(scales), npr, srm_dir
        self.backbone_name, self.stem_name, self.head_name = backbone, stem, head
        self.srm = SRM(directional=srm_dir)
        srm_ch = 18 if srm_dir else 9
        in_ch = srm_ch * len(self.scales) + (6 if npr else 0) + (3 if rgb else 0)
        self.adapter = _make_stem(in_ch, stem, rgb)
        self.backbone, dim = _make_backbone(backbone, pretrained)
        if head == "res_gated_3":
            self.deg_feats = DegradationFeatures()
            self.head = ResidualGatedHead(dim)
        elif head.startswith("gated_3"):
            mode = "signal" if head == "gated_3" else head.removeprefix("gated_3_")
            self.deg_feats = DegradationFeatures() if mode in ("signal", "hybrid") else None
            self.head = GatedMultiHead(dim, mode=mode)
        else:
            self.deg_feats = None
            self.head = _make_head(dim, head)

    def _npr_maps(self, x):
        # Neighboring Pixel Relationship residuals at 1x and 2x (captures upsampling grid traces)
        d1 = nn.functional.avg_pool2d(x, 2)
        n1 = (x - nn.functional.interpolate(d1, size=x.shape[2:], mode="bilinear", align_corners=False)).clamp(-25.0, 25.0) / 25.0
        d2 = nn.functional.avg_pool2d(d1, 2)
        n2 = (d1 - nn.functional.interpolate(d2, size=d1.shape[2:], mode="bilinear", align_corners=False)).clamp(-25.0, 25.0) / 25.0
        n2 = nn.functional.interpolate(n2, size=x.shape[2:], mode="nearest")
        return n1, n2

    def _pool_features(self, x):
        maps = []
        for s in self.scales:  # residuals at coarser scales survive JPEG and resizing better
            r = self.srm(x if s == 1 else nn.functional.avg_pool2d(x, s))
            maps.append(r if s == 1 else nn.functional.interpolate(r, size=x.shape[2:], mode="nearest"))
        if self.npr:
            maps.extend(self._npr_maps(x))
        z = torch.cat(maps, 1)
        if self.rgb:
            z = torch.cat([z, (x - 118.0) / 60.0], 1)
        feat = self.backbone(self.adapter(z))
        if self.head_name == "avgmax_mlp":
            return torch.cat([feat.mean((2, 3)), feat.amax((2, 3))], 1)
        return feat.mean((2, 3))

    def forward_with_gate(self, x):
        """Return (blended_logit, gate_logits, head_logits) for gated heads."""
        pooled = self._pool_features(x)
        deg = self.deg_feats(x) if self.deg_feats is not None else None
        return self.head(pooled, deg)

    def forward(self, x):
        """x: float [N,3,256,256] in 0..255. Returns logits [N]; sigmoid gives P(AI)."""
        if self.head_name == "res_gated_3" or self.head_name.startswith("gated_3"):
            return self.forward_with_gate(x)[0]
        return self.head(self._pool_features(x)).squeeze(1)
