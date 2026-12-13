"""Visual tokenizers (SHITViT.md §4, §5, §9). Every tokenizer has the same interface:

    forward(images [B,3,H,W] float in [0,1]) -> tokens [B,N,D]

with positional and type embeddings already added, plus fixed metadata buffers
    positions [N,2] (patch-grid row, col) and type_ids [N], and attribute type_names.

CLS is added by the backbone. There is no sequence-index embedding anywhere: position comes
only from the shared spatial embedding P_r and provenance only from the type embedding K_k
(which can be switched off for the E06 identity ablation).

Token order is type-major: all tokens of type 0 (row-major over the grid), then type 1, ...
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .kernels import ResponseBank

CIFAR_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR_STD = (0.2673, 0.2564, 0.2762)


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """[B,C,H,W] -> [B,S,C*p*p], S row-major over the (H/p, W/p) grid; each row is one patch
    flattened channel-major (C, then p*p)."""
    return F.unfold(x, kernel_size=p, stride=p).transpose(1, 2)


class TokenizerBase(nn.Module):
    def __init__(self, dim: int, img_size: int, patch: int, type_names: list[str],
                 use_type_embed: bool = True):
        super().__init__()
        assert img_size % patch == 0
        self.dim, self.patch, self.grid = dim, patch, img_size // patch
        self.type_names = list(type_names)
        s = self.grid * self.grid
        self.pos = nn.Parameter(torch.zeros(1, s, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.use_type_embed = use_type_embed and len(type_names) > 1
        if self.use_type_embed:
            self.type_embed = nn.Parameter(torch.zeros(len(type_names), dim))
            nn.init.trunc_normal_(self.type_embed, std=0.02)
        rc = torch.stack(torch.meshgrid(torch.arange(self.grid), torch.arange(self.grid),
                                        indexing="ij"), -1).view(-1, 2)
        t = len(type_names)
        self.register_buffer("positions", rc.repeat(t, 1), persistent=False)
        self.register_buffer("type_ids", torch.arange(t).repeat_interleave(s), persistent=False)
        self.register_buffer("rgb_mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1), persistent=False)

    @property
    def num_tokens(self) -> int:
        return len(self.type_names) * self.grid * self.grid

    def norm_rgb(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.rgb_mean) / self.rgb_std

    def finish(self, per_type: list[torch.Tensor]) -> torch.Tensor:
        out = []
        for k, t in enumerate(per_type):
            t = t + self.pos
            if self.use_type_embed:
                t = t + self.type_embed[k]
            out.append(t)
        return torch.cat(out, 1)

    def fit(self, train_images: torch.Tensor) -> None:
        """Fit frozen statistics on the training subset (no-op unless there is a kernel bank)."""


class RGBTokenizer(TokenizerBase):
    """E00 / E09: conventional patch tokens."""

    def __init__(self, dim=192, img_size=32, patch=4):
        super().__init__(dim, img_size, patch, ["rgb"])
        self.proj = nn.Linear(3 * patch * patch, dim)

    def forward(self, images):
        return self.finish([self.proj(patchify(self.norm_rgb(images), self.patch))])


class OverlapRGBTokenizer(TokenizerBase):
    """E00o: RGB-only tokens whose window overlaps the neighbouring patches by `halo` pixels on
    each side (reflect padding at the image border), so each token sees the same receptive
    field as a fused filter token (patch + the 7x7 kernels' radius of 3). Receptive-field
    control for E02 (§9 "RGB-only overlapping patch embeddings")."""

    def __init__(self, dim=192, img_size=32, patch=4, halo=3):
        super().__init__(dim, img_size, patch, ["rgb"])
        self.halo, self.win = halo, patch + 2 * halo
        self.proj = nn.Linear(3 * self.win * self.win, dim)

    def forward(self, images):
        x = F.pad(self.norm_rgb(images), (self.halo,) * 4, mode="reflect")
        t = F.unfold(x, kernel_size=self.win, stride=self.patch).transpose(1, 2)
        return self.finish([self.proj(t)])


class ExtraRGBTokenizer(TokenizerBase):
    """E05: RGB plus `extra` additional RGB token sets, each with its own projection (not repeated
    vectors), so the sequence length matches the grouped heterogeneous tokenizer."""

    def __init__(self, dim=192, img_size=32, patch=4, extra=3, use_type_embed=True):
        super().__init__(dim, img_size, patch, ["rgb"] + [f"rgb{i + 1}" for i in range(extra)],
                         use_type_embed)
        self.projs = nn.ModuleList(nn.Linear(3 * patch * patch, dim) for _ in range(extra + 1))

    def forward(self, images):
        x = patchify(self.norm_rgb(images), self.patch)
        return self.finish([p(x) for p in self.projs])


class _BankMixin:
    bank: ResponseBank

    def fit(self, train_images):
        if not self.bank.trainable:
            self.bank.fit_stats(train_images)


class FusedTokenizer(_BankMixin, TokenizerBase):
    """E02: one token per patch from [RGB ; all filter responses] concatenated before projection.
    E01 (filters only) is include_rgb=False."""

    def __init__(self, bank: ResponseBank, dim=192, img_size=32, patch=4, include_rgb=True,
                 form="pixels"):
        super().__init__(dim, img_size, patch, ["fused" if include_rgb else "filters"])
        self.bank, self.include_rgb, self.form = bank, include_rgb, form
        k = bank.num_kernels
        if form == "pixels":
            d_in = (k + (3 if include_rgb else 0)) * patch * patch
        elif form in ("stats", "relstats"):   # E02e (§19.18) / E02en (§19.20)
            assert include_rgb
            d_in = 3 * patch * patch + 2 * k
        else:
            raise ValueError(form)
        self.proj = nn.Linear(d_in, dim)
        # E02et (§19.20): a trainable bank has no frozen statistics; normalise it with BatchNorm
        self.bn = nn.BatchNorm2d(k) if (bank.trainable and form != "pixels") else None

    def patch_stats(self, r):
        """[B,K,H,W] -> [B,S,2K]: per patch, the K means then the K mean |r| (E14's cell stats)."""
        p = self.patch
        m = F.avg_pool2d(r, p).flatten(2)
        e = F.avg_pool2d(r.abs(), p).flatten(2)
        return torch.cat([m, e], 1).transpose(1, 2)

    def evidence(self, images):
        """Stats forms only: per-patch evidence [B,S,2K] (K means, then K energies)."""
        r = self.bank(images)
        if self.bn is not None:
            r = self.bn(r)
        return self.patch_stats(r)

    def embed_from(self, rgb_images, ev):
        k = self.bank.num_kernels
        if self.form == "relstats":   # energy relative to this image's mean energy, per kernel
            e = ev[..., k:]
            ev = torch.cat([ev[..., :k], e / (e.mean(1, keepdim=True) + 1e-3)], 2)
        x = torch.cat([patchify(self.norm_rgb(rgb_images), self.patch), ev], 2)
        return self.finish([self.proj(x)])

    def embed(self, rgb_images, filter_images):
        """Tokens with RGB taken from one image batch and filter evidence from another (the
        §19.18 channel-swap test; forward() passes the same batch twice)."""
        if self.form != "pixels":
            return self.embed_from(rgb_images, self.evidence(filter_images))
        r = self.bank(filter_images)
        x = torch.cat([self.norm_rgb(rgb_images), r], 1) if self.include_rgb else r
        return self.finish([self.proj(patchify(x, self.patch))])

    def forward(self, images):
        return self.embed(images, images)


class HeteroTokenizer(_BankMixin, TokenizerBase):
    """E03 / E04 / E06 / E07 / E08: RGB tokens plus one token set per evidence group.

    grouping="group": one token set per kernel group (gradient, texture, structure).
    grouping="kernel": one token set per individual kernel (E08, ChannelViT-style).
    shared_proj: one projection for all evidence groups, inputs zero-padded to the largest group,
      so provenance is carried only by the type embedding (plus which input slots are occupied).
      Otherwise each group has its own projection.
    use_type_embed=False is the E06 explicit-identity ablation.
    """

    def __init__(self, bank: ResponseBank, dim=192, img_size=32, patch=4, grouping="group",
                 shared_proj=False, use_type_embed=True, include_rgb=True):
        if grouping == "group":
            gi = bank.group_index()
            names, idx = list(gi), list(gi.values())
        elif grouping == "kernel":
            names, idx = list(bank.names), [[i] for i in range(bank.num_kernels)]
        else:
            raise ValueError(grouping)
        super().__init__(dim, img_size, patch, (["rgb"] if include_rgb else []) + names,
                         use_type_embed)
        self.bank, self.include_rgb, self.shared_proj = bank, include_rgb, shared_proj
        self.group_idx = idx
        pp = patch * patch
        if include_rgb:
            self.rgb_proj = nn.Linear(3 * pp, dim)
        self.max_c = max(len(i) for i in idx)
        if shared_proj:
            self.feat_proj = nn.Linear(self.max_c * pp, dim)
        else:
            self.feat_projs = nn.ModuleList(nn.Linear(len(i) * pp, dim) for i in idx)

    def forward(self, images):
        r = self.bank(images)
        out = []
        if self.include_rgb:
            out.append(self.rgb_proj(patchify(self.norm_rgb(images), self.patch)))
        for g, idx in enumerate(self.group_idx):
            x = r[:, idx]
            if self.shared_proj:
                if x.shape[1] < self.max_c:
                    x = F.pad(x, (0, 0, 0, 0, 0, self.max_c - x.shape[1]))
                out.append(self.feat_proj(patchify(x, self.patch)))
            else:
                out.append(self.feat_projs[g](patchify(x, self.patch)))
        return self.finish(out)


class GlobalFeatureTokenizer(_BankMixin, TokenizerBase):
    """E14 / E14r / E14g: RGB patch tokens plus one GLOBAL token per feature map (§16, the
    orthogonal feature-axis tokenization; added 2026-12-08, SHITViT.md §19.16).

    source="filters": each of the bank's K maps is pooled to a pool x pool grid with two statistics
      per cell, mean and mean |response| (a plain mean cancels signed edge and texture responses),
      flattened (2*pool*pool values) and projected by its own Linear to D. One token per kernel.
    source="rgb" (E14g, matched-length control): `n_global` tokens, each its own Linear projection
      of the pool x pool mean-pooled normalised RGB image (3*pool*pool values). No filter evidence.

    Global tokens get one shared learned global position embedding (P_global in §16) plus their
    type embedding K_k. Metadata: global tokens have position (-1, -1) and type id 1..K, after the
    64 RGB tokens (type 0). Sequence length 64 + K.
    """

    def __init__(self, bank: ResponseBank | None, dim=192, img_size=32, patch=4, pool=8,
                 source="filters", n_global=9, stats="both", patch_stats=False):
        if source == "filters":
            names = list(bank.names)
        else:
            names = [f"rgbglobal{i + 1}" for i in range(n_global)]
        super().__init__(dim, img_size, patch, ["rgb"] + names)
        self.source, self.pool, self.n_global, self.stats = source, pool, len(names), stats
        assert stats in ("both", "mean")         # "mean": E14m (§19.18), no mean |response|
        if source == "filters":
            self.bank = bank
        s = self.grid * self.grid
        k = self.n_global
        self.patch_stats = patch_stats        # E02e14 (§19.20): E02e patch tokens + E14 globals
        assert not patch_stats or (source == "filters" and stats == "both" and pool == self.grid)
        self.rgb_proj = nn.Linear(3 * patch * patch + (2 * k if patch_stats else 0), dim)
        d_in = ((2 if stats == "both" else 1) * pool * pool if source == "filters"
                else 3 * pool * pool)
        self.g_weight = nn.Parameter(torch.empty(k, d_in, dim))
        self.g_bias = nn.Parameter(torch.zeros(k, dim))
        for i in range(k):                       # nn.Linear's default init, per projection
            nn.init.kaiming_uniform_(self.g_weight.data[i].T, a=5 ** 0.5)
            bound = 1 / d_in ** 0.5
            nn.init.uniform_(self.g_bias.data[i], -bound, bound)
        self.global_pos = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.global_pos, std=0.02)
        rc = self.positions[:s]
        self.register_buffer("positions", torch.cat([rc, torch.full((k, 2), -1, dtype=rc.dtype)]),
                             persistent=False)
        self.register_buffer("type_ids", torch.cat([torch.zeros(s, dtype=torch.long),
                                                    torch.arange(1, k + 1)]), persistent=False)

    @property
    def num_tokens(self) -> int:
        return self.grid * self.grid + self.n_global

    def fit(self, train_images):
        if self.source == "filters":
            super().fit(train_images)

    def evidence(self, images):
        """Global evidence before projection: [B,K,pp] (mean) or [B,K,2pp] (means, then energies)."""
        if self.source == "filters":
            r = self.bank(images)                                   # [B,K,H,W], standardised
            g = F.adaptive_avg_pool2d(r, self.pool).flatten(2)                     # [B,K,pp]
            if self.stats == "both":
                g = torch.cat([g, F.adaptive_avg_pool2d(r.abs(), self.pool).flatten(2)], 2)
            return g
        g = F.adaptive_avg_pool2d(self.norm_rgb(images), self.pool).flatten(1)       # [B,3pp]
        return g[:, None].expand(-1, self.n_global, -1)

    def forward(self, images):
        return self.embed_from(images, self.evidence(images))

    def embed(self, rgb_images, filter_images):
        return self.embed_from(rgb_images, self.evidence(filter_images))

    def embed_from(self, rgb_images, g, patch_ev=None):
        """RGB patch tokens from rgb_images; global tokens from evidence g. With patch_stats, the
        patch tokens' filter stats come from patch_ev (default: g rearranged, same source)."""
        xr = patchify(self.norm_rgb(rgb_images), self.patch)
        if self.patch_stats:
            pp = self.pool * self.pool
            if patch_ev is None:
                patch_ev = torch.cat([g[..., :pp], g[..., pp:]], 1).transpose(1, 2)   # [B,S,2K]
            xr = torch.cat([xr, patch_ev], 2)
        rgb = self.rgb_proj(xr) + self.pos + self.type_embed[0]
        g = torch.einsum("bki,kid->bkd", g, self.g_weight) + self.g_bias
        g = g + self.global_pos + self.type_embed[1:]
        return torch.cat([rgb, g], 1)


class DivNorm(nn.Module):
    """Each channel divided by its own per-image spatial mean (inputs are non-negative, post-ReLU)."""

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        # Always in float32 (2026-12-13 fix): under fp16 autocast the backward of x / (m + eps)
        # carries 1 / (m + eps)^2, up to 1e6 for a near-dead channel, which overflows fp16 on
        # every step; GradScaler then skipped every optimizer step and E07cn never trained.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            return x / (x.mean((2, 3), keepdim=True) + self.eps)


class ConvStemTokenizer(TokenizerBase):
    """E07c (§19.20): a learned nonlinear convolutional stem in the style of "Early Convolutions
    Help Transformers See Better" (Xiao et al., 2021), scaled to CIFAR: 3x3 convs with BatchNorm
    and ReLU, 3->48 (stride 1), 48->96 (stride 2), 96->192 (stride 2), then a 1x1 conv to D.
    Output grid 8x8 = 64 tokens, like E00. The comparator for E02e's fixed nonlinear stem."""

    def __init__(self, dim=192, img_size=32, patch=4, widths=(48, 96, 192), norm="bn"):
        """norm (§19.22): "bn" BatchNorm (E07c); "none" no normalisation (E07c0); "in" InstanceNorm
        with affine (E07ci); "div" no BatchNorm, and after every ReLU each channel is divided by
        its own per-image spatial mean (divisive normalisation, E07cn; the E02en idea)."""
        super().__init__(dim, img_size, patch, ["rgb"])
        assert patch == 4 and norm in ("bn", "none", "in", "div")
        self.norm = norm
        layers, c = [], 3
        for w, st in zip(widths, (1, 2, 2)):
            if norm == "bn":
                layers += [nn.Conv2d(c, w, 3, st, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
            elif norm == "in":
                layers += [nn.Conv2d(c, w, 3, st, 1, bias=False), nn.InstanceNorm2d(w, affine=True),
                           nn.ReLU(inplace=True)]
            else:
                layers += [nn.Conv2d(c, w, 3, st, 1), nn.ReLU(inplace=True)]
                if norm == "div":
                    layers.append(DivNorm())
            c = w
        layers.append(nn.Conv2d(c, dim, 1))
        self.stem = nn.Sequential(*layers)

    def forward(self, images):
        return self.finish([self.stem(self.norm_rgb(images)).flatten(2).transpose(1, 2)])
