"""Frozen analytical kernel bank (SHITViT.md §6) and its matched random control.

All kernels are embedded centred in a common 7x7 support so one conv2d computes the whole bank;
a 3x3 kernel zero-embedded in 7x7 with padding 3 gives exactly the same response as the 3x3
kernel with padding 1. Responses are computed on luminance over the whole image with reflect
padding, before any patchification.

Normalisation conventions (documented as §6 asks):
  - derivative, Laplacian, Gabor and LoG kernels are zero-centred over their own support
    (removes discrete DC leakage);
  - the Gaussian keeps its DC response;
  - every kernel, the Gaussian included, is scaled to unit L2 norm. Absolute scale is irrelevant
    downstream anyway, because responses are standardised per channel with training-split
    statistics (see ResponseBank.fit_stats).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

SUPPORT = 7
LUMA = (0.299, 0.587, 0.114)

# name, group, native size
KERNEL_SPECS = [
    ("sobel_x", "gradient", 3),
    ("sobel_y", "gradient", 3),
    ("laplacian", "gradient", 3),
    ("gabor_0", "texture", 7),
    ("gabor_45", "texture", 7),
    ("gabor_90", "texture", 7),
    ("gabor_135", "texture", 7),
    ("gaussian", "structure", 5),
    ("log", "structure", 7),
]
GROUPS = ["gradient", "texture", "structure"]
ZERO_DC = {"sobel_x", "sobel_y", "laplacian", "gabor_0", "gabor_45", "gabor_90", "gabor_135", "log"}


def _grid(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    return x, y


def _raw_kernel(name: str, size: int, sigma: float = 1.0) -> torch.Tensor:
    if name == "sobel_x":
        return torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float64)
    if name == "sobel_y":
        return torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float64)
    if name == "laplacian":
        return torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float64)
    x, y = _grid(size)
    if name.startswith("gabor_"):
        th = math.radians(float(name.split("_")[1]))
        return torch.exp(-(x**2 + y**2) / 7) * torch.cos(1.8 * (x * math.cos(th) + y * math.sin(th)))
    if name == "gaussian":
        return torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    if name == "log":
        r2 = x**2 + y**2
        return (r2 - 2 * sigma**2) * torch.exp(-r2 / (2 * sigma**2))
    raise ValueError(name)


def _embed(k: torch.Tensor, support: int = SUPPORT) -> torch.Tensor:
    out = torch.zeros(support, support, dtype=k.dtype)
    o = (support - k.shape[0]) // 2
    out[o:o + k.shape[0], o:o + k.shape[1]] = k
    return out


def analytical_bank() -> tuple[torch.Tensor, list[str], list[str]]:
    """Return (kernels [9,1,7,7] float32, names, groups) with §6 normalisation applied."""
    ks, names, groups = [], [], []
    for name, group, size in KERNEL_SPECS:
        k = _raw_kernel(name, size)
        if name in ZERO_DC:
            k = k - k.mean()
        k = k / k.norm()
        ks.append(_embed(k))
        names.append(name)
        groups.append(group)
    return torch.stack(ks)[:, None].float(), names, groups


def random_bank(seed: int) -> tuple[torch.Tensor, list[str], list[str]]:
    """Frozen random control matched to the analytical bank, kernel by kernel: same native support
    (zeros outside it), same L2 norm (1) and same DC response (sum). Gaussian noise is projected
    onto {sum = s, norm = 1} within the support. Record `seed` with the results."""
    ref, names, groups = analytical_bank()
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(ref, dtype=torch.float64)
    for i, (_, _, size) in enumerate(KERNEL_SPECS):
        o = (SUPPORT - size) // 2
        target = ref[i, 0, o:o + size, o:o + size].double()
        n = size * size
        s = target.sum().item()
        r = torch.randn(size, size, generator=g, dtype=torch.float64)
        r = r - r.mean()
        resid = max(1.0 - s * s / n, 0.0)             # squared norm left after the DC part
        r = r / r.norm() * math.sqrt(resid) + s / n
        out[i, 0, o:o + size, o:o + size] = r
    return out.float(), [f"rand_{x}" for x in names], groups


def luminance(images: torch.Tensor) -> torch.Tensor:
    """images [B,3,H,W] in [0,1] -> [B,1,H,W]."""
    w = images.new_tensor(LUMA).view(1, 3, 1, 1)
    return (images * w).sum(1, keepdim=True)


class ResponseBank(nn.Module):
    """Fixed (or, for E07, trainable) kernel bank applied to luminance with reflect padding.

    forward(images [B,3,H,W] in [0,1]) -> responses [B,K,H,W], standardised per channel with
    statistics frozen from the training split by fit_stats (identity until then).
    Kernels are buffers when frozen, so they never appear in parameters()."""

    def __init__(self, kernels: torch.Tensor, names: list[str], groups: list[str],
                 trainable: bool = False):
        super().__init__()
        self.names, self.groups = list(names), list(groups)
        if trainable:
            self.kernels = nn.Parameter(kernels.clone())
        else:
            self.register_buffer("kernels", kernels.clone())
        k = kernels.shape[0]
        self.register_buffer("mean", torch.zeros(1, k, 1, 1))
        self.register_buffer("std", torch.ones(1, k, 1, 1))
        self.trainable = trainable

    @property
    def num_kernels(self) -> int:
        return self.kernels.shape[0]

    def raw(self, images: torch.Tensor) -> torch.Tensor:
        y = luminance(images.float())
        pad = self.kernels.shape[-1] // 2
        y = F.pad(y, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(y, self.kernels.float())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        r = self.raw(images)
        if self.trainable:          # learned stem: no frozen statistics to apply
            return r
        return (r - self.mean) / self.std

    @torch.no_grad()
    def fit_stats(self, images: torch.Tensor, batch: int = 1000) -> None:
        """Per-channel mean/std over `images` (the training subset only, never val/test)."""
        s = s2 = n = 0
        for i in range(0, images.shape[0], batch):
            r = self.raw(images[i:i + batch].to(self.kernels.device)).double()
            s = s + r.sum((0, 2, 3))
            s2 = s2 + (r * r).sum((0, 2, 3))
            n += r.shape[0] * r.shape[2] * r.shape[3]
        mean = s / n
        std = (s2 / n - mean * mean).clamp_min(1e-12).sqrt()
        self.mean.copy_(mean.view(1, -1, 1, 1).float())
        self.std.copy_(std.view(1, -1, 1, 1).float())

    def group_index(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, g in enumerate(self.groups):
            out.setdefault(g, []).append(i)
        return out
