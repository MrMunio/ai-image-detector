"""Train and cross-validate.

Five folds by pair: each fold trains on 16 pairs and tests on the 4 pairs it never saw
(real, fake and every augmented copy of both stay on the same side of the split).

    python -m training.train cv --config baseline --config robust
    python -m training.train final --config robust
"""
import argparse
import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from ai_detector.model import Detector
from ai_detector.preprocessing import CROP, canonicalise, load_rgb
from ai_detector.transforms import blur, jpeg, noise, webp
from training.build_augmented_dataset import OUT as AUG, ROOT, list_pairs
from training.evalset import CONDITIONS, FIVE, external_set, pairs_set

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    torch.backends.cudnn.benchmark = True
POOL = ThreadPoolExecutor(12)
RESULTS = ROOT / "dev_space" / "results"

CONFIGS = {
    # The initial POC as specified: native resolution, one JPEG 75-90 pass, random crops.
    "baseline": dict(factor=0, side=None),
    # Baseline plus augmented data, same architecture.
    "robust10": dict(factor=10),
    "robust": dict(factor=20),
    # Ablation: the adapter also sees RGB.
    "robust_rgb": dict(factor=20, rgb=True),
    # Extra random compression on every crop, on top of the 20x set.
    "online": dict(factor=20, online=True),
    # SRM residuals at several scales.
    "multi": dict(factor=20, online=True, scales=(1, 2, 4)),
    # Same model reading a smaller copy of the image.
    "s512": dict(factor=20, online=True, side=512),
    # ImageNet backbone left frozen for the whole run.
    "multi_frozen": dict(factor=20, online=True, scales=(1, 2, 4), frozen=True),
    "multi_rgb": dict(factor=20, online=True, scales=(1, 2, 4), rgb=True),
    "multi_long": dict(factor=20, online=True, scales=(1, 2, 4), epochs=80),
    # Stepped-up lightweight architectures (same 20x mirror-pair data, online=False first for pure arch comparison).
    "v2_mnv3s_plus": dict(factor=20, scales=(1, 2, 4), npr=True, backbone="mobilenet_v3_small", stem="conv3_lite", head="avgmax_mlp"),
    "v2_mnv3l": dict(factor=20, scales=(1, 2, 4), backbone="mobilenet_v3_large", stem="conv3_lite", head="avgmax_mlp"),
    "v2_effb0": dict(factor=20, scales=(1, 2, 4), backbone="efficientnet_b0", stem="conv3_lite", head="avgmax_mlp"),
    "v2_resnet18": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="avgmax_mlp", lr_back=2e-4),
    "v2_resnet18_lin": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v2_resnet18_s6_lite": dict(factor=20, scales=(1, 2, 4), srm_dir=True, backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v2_resnet18_conv3": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3", head="linear", lr_back=2e-4),
    "v2_resnet18_s6": dict(factor=20, scales=(1, 2, 4), srm_dir=True, backbone="resnet18", stem="conv3", head="linear", lr_back=2e-4),
    "v2_resnet18_lin_on": dict(factor=20, online=True, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v2_resnet18_avg": dict(factor=20, scales=(1, 2, 4), backbone="resnet18_avg", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v2_resnet18_avg_s6": dict(factor=20, scales=(1, 2, 4), srm_dir=True, backbone="resnet18_avg", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v2_mnv3l_lin": dict(factor=20, scales=(1, 2, 4), backbone="mobilenet_v3_large", stem="conv3_lite", head="linear"),
    "v2_effb0_npr": dict(factor=20, scales=(1, 2, 4), npr=True, backbone="efficientnet_b0", stem="conv3_lite", head="avgmax_mlp"),
    "v2_effb0_npr_on": dict(factor=20, online=True, scales=(1, 2, 4), npr=True, backbone="efficientnet_b0", stem="conv3_lite", head="avgmax_mlp"),
    "v2_resnet18_npr": dict(factor=20, scales=(1, 2, 4), npr=True, backbone="resnet18", stem="conv3_lite", head="avgmax_mlp", lr_back=2e-4),
    # Option 1: Compressed Specialist candidates (paired with v2_resnet18_lin via hard router).
    "spec2_aug_s248": dict(factor=20, data_filter="compressed", scales=(2, 4, 8), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "spec2_aug_s124": dict(factor=20, data_filter="compressed", scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "spec2_on_s248": dict(factor=20, data_filter="clean", online="compressed", scales=(2, 4, 8), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "spec2_on_s124": dict(factor=20, data_filter="clean", online="compressed", scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "spec2_allcomp_s248": dict(factor=20, data_filter="all", online="to_compressed", scales=(2, 4, 8), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    # Option 2: Soft-Gated Multi-Head ResNet-18 (single backbone + 3 specialist linear heads).
    "v4_gated_sig": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="gated_3", lr_back=2e-4, gate_w=0.5, spec_w=0.5),
    "v4_gated_hyb": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="gated_3_hybrid", lr_back=2e-4, gate_w=0.5, spec_w=0.5),
    "v4_gated_sig_s1248": dict(factor=20, scales=(1, 2, 4, 8), backbone="resnet18", stem="conv3_lite", head="gated_3", lr_back=2e-4, gate_w=0.5, spec_w=0.5),
    "v4_s1248_lin": dict(factor=20, scales=(1, 2, 4, 8), backbone="resnet18", stem="conv3_lite", head="linear", lr_back=2e-4),
    "v4_res_gated": dict(factor=20, scales=(1, 2, 4), backbone="resnet18", stem="conv3_lite", head="res_gated_3", lr_back=2e-4, gate_w=0.3, spec_w=0.0),
}
for c in CONFIGS.values():
    c.setdefault("side", 1024), c.setdefault("rgb", False)
    c.setdefault("scales", (1,)), c.setdefault("online", False)
    c.setdefault("frozen", False), c.setdefault("epochs", 30)
    c.setdefault("backbone", "mobilenet_v3_small"), c.setdefault("stem", "1x1")
    c.setdefault("head", "linear"), c.setdefault("lr_back", 4e-4), c.setdefault("lr_rest", 2e-3)
    c.setdefault("npr", False), c.setdefault("srm_dir", False)
    c.setdefault("data_filter", "all"), c.setdefault("gate_w", 0.5), c.setdefault("spec_w", 0.5)

KIND_TO_REGIME = {
    "original": 0, "resize": 0, "blur": 0, "down_up": 0, "crop": 0,
    "jpeg": 1, "resize_blur_jpeg": 1, "whatsapp": 1, "reshare_twice": 1, "webp": 1, "random_chain": 1,
    "noise": 2,
}


def load_baseline():
    """{pair: ([real image], [fake image])} uint8 HWC, native size, JPEG 75-90."""
    data = {}
    for i, rp, fp in list_pairs():
        q = random.Random(i).randint(75, 90)
        data[i] = tuple([np.asarray(canonicalise(jpeg(load_rgb(p), q), None))] for p in (rp, fp))
    return data


def load_augmented(factor, side, data_filter="all"):
    data, regimes = {}, {}
    with open(AUG / "manifest.csv") as fh:
        for row in csv.DictReader(fh):
            k = int(row["file"].split("/")[1].split("_")[1])
            if k >= factor:
                continue
            reg = KIND_TO_REGIME[row["kind"]]
            if data_filter == "compressed" and reg != 1:
                continue
            if data_filter == "clean" and reg != 0:
                continue
            a = np.asarray(canonicalise(Image.open(AUG / row["file"]).convert("RGB"), side))
            pid = int(row["pair"])
            is_fake = row["label"] == "fake"
            data.setdefault(pid, ([], []))[is_fake].append(a)
            if not is_fake:
                regimes.setdefault(pid, []).append(reg)
    return data, regimes


def random_crop(a, rel):
    h, w = a.shape[:2]
    t, l = int(rel[0] * (h - CROP)), int(rel[1] * (w - CROP))
    return a[t:t + CROP, l:l + CROP]


def degrade(a, seed):
    """One extra random degradation, with the same draws for both crops of a pair."""
    r = random.Random(seed)
    kind = r.choice(["none", "none", "jpeg", "jpeg", "webp", "blur", "noise"])
    if kind == "none":
        return a
    im = Image.fromarray(a)
    im = {"jpeg": lambda: jpeg(im, r.randint(30, 95), r.choice([0, 2])), "webp": lambda: webp(im, r.randint(35, 95)),
          "blur": lambda: blur(im, r.uniform(0.2, 1.0)), "noise": lambda: noise(im, r.uniform(1, 6), seed)}[kind]()
    return np.asarray(im)


def degrade_compressed(a, seed):
    """Paired compression degradation (no double-compression) preserving 256x256 shape."""
    from ai_detector.transforms import down_up
    r = random.Random(seed)
    kind = r.choice(["jpeg", "jpeg", "webp", "blur_jpeg", "downup_jpeg", "reshare"])
    im = Image.fromarray(a)
    if kind == "jpeg":
        im = jpeg(im, r.randint(35, 95), r.choice([0, 2]))
    elif kind == "webp":
        im = webp(im, r.randint(40, 95))
    elif kind == "blur_jpeg":
        im = jpeg(blur(im, r.uniform(0.3, 0.9)), r.randint(50, 90), r.choice([0, 2]))
    elif kind == "downup_jpeg":
        im = jpeg(down_up(im, r.uniform(0.55, 0.9), r.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])), r.randint(50, 90), r.choice([0, 2]))
    else:
        im = jpeg(jpeg(im, r.randint(65, 90), 2), r.randint(45, 80), 2)
    return np.asarray(im)


def batches(data, pairs, crops_per_epoch, rng, online, pairs_per_batch=16, regimes=None):
    """Half real, half fake, each real crop next to the matching crop of its mirror fake."""
    order = []
    while len(order) < crops_per_epoch // 2:
        order += rng.sample(list(pairs), len(pairs))
    deg_fn = degrade_compressed if online in ("compressed", "to_compressed") else degrade
    for s in range(0, crops_per_epoch // 2 - pairs_per_batch + 1, pairs_per_batch):
        jobs, regs = [], []
        for p in order[s:s + pairs_per_batch]:
            k = rng.randrange(len(data[p][0]))
            rel = (rng.random(), rng.random())
            seed = rng.randrange(2**31)
            r_k = regimes[p][k] if regimes is not None else 0
            jobs += [(random_crop(data[p][c][k], rel), seed, r_k) for c in (0, 1)]
            if regimes is not None:
                regs += [r_k, r_k]
        if online == "to_compressed":
            xs = list(POOL.map(lambda j: j[0] if j[2] == 1 else degrade_compressed(j[0], j[1]), jobs))
        elif online:
            xs = list(POOL.map(lambda j: deg_fn(j[0], j[1]), jobs))
        else:
            xs = [a for a, _, _ in jobs]
        x = torch.from_numpy(np.stack(xs)).to(DEV).permute(0, 3, 1, 2).float()
        # same flip / rotation within a pair
        for j in range(0, len(x), 2):
            kr, fl = rng.randrange(4), rng.random() < 0.5
            v = torch.rot90(x[j:j + 2], kr, (2, 3))
            x[j:j + 2] = v.flip(3) if fl else v
        y_t = torch.tensor([0.0, 1.0] * (len(xs) // 2), device=DEV)
        r_t = torch.tensor(regs, dtype=torch.long, device=DEV) if regimes is not None else None
        yield x, y_t, r_t


def fit(data, pairs, cfg, seed, freeze=4, crops_per_epoch=640, log=None, regimes=None):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    rng, epochs = random.Random(seed), cfg["epochs"]
    net = Detector(rgb=cfg["rgb"], scales=cfg["scales"], backbone=cfg["backbone"],
                   stem=cfg["stem"], head=cfg["head"], npr=cfg["npr"], srm_dir=cfg["srm_dir"]).to(DEV)
    back = list(net.backbone.parameters())
    rest = list(net.adapter.parameters()) + list(net.head.parameters())
    opt = torch.optim.AdamW([{"params": rest, "lr": cfg["lr_rest"]}, {"params": back, "lr": cfg["lr_back"]}],
                            weight_decay=1e-2, fused=DEV == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    use_amp = DEV == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    is_gated = cfg["head"] == "res_gated_3" or cfg["head"].startswith("gated_3")
    gate_cls_w = torch.tensor([1.0, 1.0, 2.5], device=DEV)
    for ep in range(epochs):
        net.train()
        frozen = cfg["frozen"] or ep < freeze
        for p in back:
            p.requires_grad_(not frozen)
        if frozen:
            net.backbone.eval()
        tot = n = 0
        for x, y, reg in batches(data, pairs, crops_per_epoch, rng, cfg["online"], regimes=regimes):
            # label smoothing keeps the scores from saturating on 20 pairs
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                y_smooth = y * 0.9 + 0.05
                if is_gated:
                    logit, gate_logits, head_logits = net.forward_with_gate(x)
                    loss_main = torch.nn.functional.binary_cross_entropy_with_logits(logit, y_smooth)
                    loss_gate = torch.nn.functional.cross_entropy(gate_logits, reg, weight=gate_cls_w)
                    spec_logits = head_logits[torch.arange(len(reg), device=DEV), reg]
                    loss_spec = torch.nn.functional.binary_cross_entropy_with_logits(spec_logits, y_smooth)
                    loss = loss_main + cfg["gate_w"] * loss_gate + cfg["spec_w"] * loss_spec
                else:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), y_smooth)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot, n = tot + loss.item(), n + 1
        sched.step()
        if log is not None:
            log.append(round(tot / n, 4))
    return net.eval()


@torch.no_grad()
def predict(net, crops):
    """crops: [images, conditions, 9, 3, 256, 256] -> probabilities per crop [I, C, 9]."""
    i, c, g = crops.shape[:3]
    out = np.zeros((i, c, g), np.float32)
    use_amp = DEV == "cuda"
    for k in range(i):
        x = torch.from_numpy(np.array(crops[k])).to(DEV).flatten(0, 1).float()
        with torch.amp.autocast("cuda", enabled=use_amp):
            out[k] = torch.cat([torch.sigmoid(net(b)) for b in x.split(128)]).float().cpu().numpy().reshape(c, g)
    return out


def summarise(prob, y):
    """prob [images, conditions]; per condition AUC, accuracy, fake recall, false alarms."""
    rows = {}
    for j, name in enumerate(CONDITIONS):
        p = prob[:, j]
        rows[name] = dict(auc=roc_auc_score(y, p), acc=((p >= .5) == y).mean(),
                          recall=(p[y == 1] >= .5).mean(), false_alarm=(p[y == 0] >= .5).mean())
    return {k: {m: round(float(v), 4) for m, v in r.items()} for k, r in rows.items()}


_DATA_CACHE = {}


def get_data(cfg):
    key = (cfg["factor"], cfg["side"], cfg["data_filter"])
    if key not in _DATA_CACHE:
        if cfg["factor"]:
            _DATA_CACHE[key] = load_augmented(cfg["factor"], cfg["side"], cfg["data_filter"])
        else:
            _DATA_CACHE[key] = (load_baseline(), None)
    return _DATA_CACHE[key]


def folds(pairs, n=5, seed=7):
    p = sorted(pairs)
    random.Random(seed).shuffle(p)
    return [p[k::n] for k in range(n)]


def cross_validate(name, seeds):
    cfg = CONFIGS[name]
    data, regimes = get_data(cfg)
    crops, y, pid = pairs_set(cfg["side"])
    probs, t0 = [], time.time()
    for seed in seeds:
        prob = np.zeros(crops.shape[:3], np.float32)
        for f, test in enumerate(folds(data)):
            tf = time.time()
            net = fit(data, [p for p in data if p not in test], cfg, seed * 100 + f, regimes=regimes)
            idx = np.where(np.isin(pid, test))[0]
            prob[idx] = predict(net, crops[idx])
            del net
            if DEV == "cuda":
                torch.cuda.empty_cache()
            print(f"   [{name} seed {seed}] fold {f + 1}/5 done in {time.time() - tf:.1f}s", flush=True)
        probs.append(prob)
        s = summarise(prob[..., FIVE].mean(-1), y)
        print(name, "seed", seed, f"{time.time() - t0:.0f}s", flush=True)
        for k, v in s.items():
            print(f"   {k:45s} auc {v['auc']:.3f} acc {v['acc']:.3f} recall {v['recall']:.2f} fa {v['false_alarm']:.2f}")
        print("   MEAN acc", np.mean([v["acc"] for v in s.values()]), "auc",
              np.mean([v["auc"] for v in s.values()]), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / f"cv_{name}.npz", prob=np.stack(probs), y=y, pid=pid)
    (RESULTS / f"cv_{name}.json").write_text(json.dumps(
        [summarise(p[..., FIVE].mean(-1), y) for p in probs], indent=1))


def train_final(name, seed):
    cfg = CONFIGS[name]
    (data, regimes), log = get_data(cfg), []
    net = fit(data, list(data), cfg, seed, log=log, regimes=regimes)
    out = ROOT / "dev_space" / "scratch" / f"final_{name}.pt"
    torch.save({"state": net.state_dict(), "cfg": cfg, "loss": log}, out)
    print("loss per epoch", log)
    crops, y, _ = external_set(cfg["side"])
    p = predict(net, crops)
    np.savez_compressed(RESULTS / f"external_{name}.npz", prob=p, y=y)
    for k, v in summarise(p[..., FIVE].mean(-1), y).items():
        print(f"   {k:45s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "final"])
    ap.add_argument("--config", action="append", required=True)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    for c in a.config:
        cross_validate(c, range(1, a.seeds + 1)) if a.mode == "cv" else train_final(c, 1)
