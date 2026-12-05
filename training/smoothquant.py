"""SmoothQuant (Xiao et al. 2023) for the truncated ViT backbone of training.export_fm: per-channel scales move
activation outliers into the weights (folded into LayerNorm / qkv v-rows, one Mul before fc2), so every weight MatMul,
including attention qkv, can use dynamic int8 without the accuracy loss. Function-preserving in fp32; calibration is label-free.
"""
import numpy as np
import torch


class Scale(torch.nn.Module):
    def __init__(self, inv_s: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("inv_s", inv_s)

    def forward(self, x):
        return x * self.inv_s


@torch.no_grad()
def act_absmax(net: torch.nn.Module, x: np.ndarray) -> dict[str, torch.Tensor]:
    """Per-input-channel max |x| at every quantizable Linear."""
    stats, hooks = {}, []
    for name, mod in net.named_modules():
        if isinstance(mod, torch.nn.Linear):
            def hook(_m, inp, _o, name=name):
                a = inp[0].abs().flatten(0, -2).amax(0)
                stats[name] = torch.maximum(stats[name], a) if name in stats else a
            hooks.append(mod.register_forward_hook(hook))
    for i in range(0, len(x), 16):
        net(torch.from_numpy(x[i:i + 16]))
    for h in hooks:
        h.remove()
    return stats


@torch.no_grad()
def smooth(net: torch.nn.Module, stats: dict[str, torch.Tensor], alpha: float) -> None:
    """Apply SmoothQuant scales in place (function-preserving in fp32)."""
    def scale(amax, w):  # w: Linear weight [out, in]
        s = amax.clamp(min=1e-5).pow(alpha) / w.abs().amax(0).clamp(min=1e-5).pow(1 - alpha)
        return s.clamp(min=1e-5)

    for i, blk in enumerate(net.m.blocks):
        p = f"m.blocks.{i}"
        # LN1 -> qkv
        s = scale(stats[f"{p}.attn.qkv"], blk.attn.qkv.weight)
        blk.norm1.weight.div_(s); blk.norm1.bias.div_(s); blk.attn.qkv.weight.mul_(s)
        # attention output -> proj: fold 1/s into the v rows of qkv (attention is linear in v)
        s = scale(stats[f"{p}.attn.proj"], blk.attn.proj.weight)
        c = blk.attn.proj.in_features
        blk.attn.qkv.weight[2 * c:].div_(s[:, None]); blk.attn.qkv.bias[2 * c:].div_(s)
        blk.attn.proj.weight.mul_(s)
        # LN2 -> fc1
        s = scale(stats[f"{p}.mlp.fc1"], blk.mlp.fc1.weight)
        blk.norm2.weight.div_(s); blk.norm2.bias.div_(s); blk.mlp.fc1.weight.mul_(s)
        # GELU -> fc2: explicit Mul (GELU is not scale-equivariant)
        s = scale(stats[f"{p}.mlp.fc2"], blk.mlp.fc2.weight)
        blk.mlp.norm = Scale(1.0 / s)
        blk.mlp.fc2.weight.mul_(s)
