"""CIFAR-100 held entirely on the training device, with GPU-side augmentation (SHITViT.md §10,
§19.2.5). Colab VMs have 2 vCPUs, so a CPU DataLoader would dominate the timings.

Splits: a stratified validation split of `val_per_class` images per class (default 50, so 5,000)
from the official training set, leaving 45,000 for training; nested stratified training subsets
(5/10/25/50/100%) taken as per-class prefixes of one seeded permutation, so every smaller
subset is contained in every larger one and indices are identical across architectures. The
split seed is independent of model and filter seeds.
"""

from __future__ import annotations

import hashlib
import json

import torch

FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)


# content_digest of the official CIFAR-100 python archive (md5 eb9058c3a382ffc7106e4002c42a8d85),
# decoded; the Hugging Face mirror decodes to identical bytes, order and labels (checked
# 2026-12-07). load_cifar100 refuses data that does not match.
EXPECTED_DIGEST = {"train": "3f04bb596c34a28a", "test": "9f0797cda23af323"}

HF_URL = "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100/{split}-00000-of-00001.parquet"


def content_digest(x: torch.Tensor, y: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(x.contiguous().numpy().tobytes())
    h.update(y.numpy().astype("int64").tobytes())
    return h.hexdigest()[:16]


def _from_parquet(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    import io

    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(path, columns=["img", "fine_label"])
    imgs = t.column("img").to_pylist()
    x = np.stack([np.asarray(Image.open(io.BytesIO(r["bytes"])).convert("RGB")) for r in imgs])
    y = torch.tensor(t.column("fine_label").to_pylist(), dtype=torch.long)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), y


def load_cifar100(root: str, train: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (images uint8 [N,3,32,32], labels int64 [N]) on CPU, in the official order.

    Sources, first that works: a cache root/cifar100-<split>.pt written by an earlier call; the
    official python archive already extracted in root (torchvision layout, no download); the
    Hugging Face parquet mirror (uoft-cs/cifar100), which is ~600x faster to fetch than the
    Toronto server (90 kB/s on 2026-12-07, so a download took ~30 min and stalled a Colab run).
    Whatever the source, the decoded content must match EXPECTED_DIGEST.
    """
    import os
    import urllib.request
    split = "train" if train else "test"
    cache = os.path.join(root, f"cifar100-{split}.pt")
    if os.path.exists(cache):
        d = torch.load(cache)
        if d.get("digest") != EXPECTED_DIGEST[split]:
            raise RuntimeError(f"{cache}: digest {d.get('digest')} != {EXPECTED_DIGEST[split]}; delete it")
        return d["x"], d["y"]
    os.makedirs(root, exist_ok=True)
    if os.path.isdir(os.path.join(root, "cifar-100-python")):
        from torchvision.datasets import CIFAR100
        ds = CIFAR100(root, train=train, download=False)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets, dtype=torch.long)
    else:
        pq_path = os.path.join(root, f"hf-{split}.parquet")
        if not os.path.exists(pq_path):
            tmp = pq_path + ".part"
            with urllib.request.urlopen(HF_URL.format(split=split), timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, pq_path)
        x, y = _from_parquet(pq_path)
    dg = content_digest(x, y)
    if dg != EXPECTED_DIGEST[split]:
        raise RuntimeError(f"CIFAR-100 {split}: content digest {dg} != expected {EXPECTED_DIGEST[split]}")
    torch.save({"x": x, "y": y, "digest": dg}, cache)
    return x, y


def fake_cifar(n: int, classes: int = 100, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic stand-in for local smoke runs (no download): class-dependent colour blobs, so
    a working model can learn something."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % classes
    base = torch.rand(classes, 3, 1, 1, generator=g)
    x = (base[y] * 0.6 + torch.rand(n, 3, 32, 32, generator=g) * 0.4) * 255
    return x.to(torch.uint8), y


def make_splits(labels: torch.Tensor, split_seed: int = 0, val_per_class: int = 50,
                fractions=FRACTIONS) -> dict:
    g = torch.Generator().manual_seed(split_seed)
    classes = int(labels.max()) + 1
    val, per_class_train = [], []
    for c in range(classes):
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        val.append(idx[:val_per_class])
        per_class_train.append(idx[val_per_class:])
    subsets = {}
    for f in fractions:
        parts = [t[:round(len(t) * f)] for t in per_class_train]
        subsets[f"{f:.2f}"] = torch.cat(parts).sort().values.tolist()
    return {"split_seed": split_seed, "val_per_class": val_per_class,
            "val": torch.cat(val).sort().values.tolist(), "train": subsets}


def manifest_digest(m: dict) -> str:
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]


def augment(x: torch.Tensor, gen: torch.Generator | None = None, pad: int = 4,
            pad_mode: str = "reflect") -> torch.Tensor:
    """Random crop with padding + horizontal flip, batched on x's device.
    x float [B,3,H,W] in [0,1]. The same augmented image feeds RGB and filter branches, because
    the tokenizer computes responses from it (§6: identical geometric augmentation).
    pad_mode "reflect" (default since 2026-12-07) or "zero" (torchvision's default, used by the
    Stage 1a seed-variance runs): zero padding puts an artificial black edge into the filter
    channels during training only (SHITViT.md §19.4)."""
    b, _, h, w = x.shape
    dev = x.device
    if pad_mode == "reflect":
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    elif pad_mode == "zero":
        xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    else:
        raise ValueError(pad_mode)
    oy = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=dev)
    ox = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=dev)
    flip = torch.rand(b, generator=gen, device=dev) < 0.5
    rows = oy[:, None] + torch.arange(h, device=dev)                      # [B,H]
    cols = ox[:, None] + torch.arange(w, device=dev)                      # [B,W]
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    bi = torch.arange(b, device=dev)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[bi, rows[:, :, None], cols[:, None, :]]  # [B,H,W,C]
    return out.permute(0, 3, 1, 2).contiguous()


def augment_strong(x: torch.Tensor, gen: torch.Generator | None = None, jitter: float = 0.4,
                   resample: bool = False, scale=(0.6, 1.0), max_rot: float = 15.0,
                   max_shift: float = 0.125) -> torch.Tensor:
    """A stronger recipe that adds no artificial edges (SHITViT.md §19.7, item 3).

    Default (resample=False): the weak recipe's reflect-padded integer crop + flip, then
    brightness, contrast and saturation jitter by factors in [1-jitter, 1+jitter]. Mixup, if
    used, is applied in the training loop (a linear blend: no edges).

    resample=True replaces the crop with one bilinear affine resampling per image (reflection
    fill; zoom-in to an area fraction in `scale`, rotation up to ±max_rot degrees, shift up to
    ±max_shift of the side, flip). Measured 2026-12-08, it shrinks the standardised SD of the
    high-frequency filter channels by 15-34% (Laplacian x0.66) while leaving RGB unchanged: a
    train/eval shift that hits filter tokens only. So it is off by default
    (scripts/archive/strong_sd_shift.py). x float [B,3,H,W] in [0,1].
    """
    b, dev = x.shape[0], x.device
    u = lambda: torch.rand(b, generator=gen, device=dev)                       # noqa: E731
    if resample:
        s = (scale[0] + (scale[1] - scale[0]) * u()).sqrt()                    # side fraction
        ang = (u() * 2 - 1) * max_rot * torch.pi / 180
        tx, ty = (u() * 2 - 1) * max_shift * 2, (u() * 2 - 1) * max_shift * 2  # grid units: side 2
        fx = torch.where(u() < 0.5, -1.0, 1.0)
        cos, sin = ang.cos() * s, ang.sin() * s
        theta = torch.stack([torch.stack([cos * fx, -sin, tx], 1),
                             torch.stack([sin * fx, cos, ty], 1)], 1)          # [B,2,3]
        grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
        out = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                                              align_corners=False)
    else:
        out = augment(x, gen, pad_mode="reflect")
    f = lambda: (1 + (u() * 2 - 1) * jitter)[:, None, None, None]             # noqa: E731
    w = torch.tensor([0.299, 0.587, 0.114], device=dev)[None, :, None, None]
    out = out * f()                                                            # brightness
    m = (out * w).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    out = (out - m) * f() + m                                                  # contrast
    g = (out * w).sum(1, keepdim=True)
    out = (out - g) * f() + g                                                  # saturation
    return out.clamp_(0, 1)
