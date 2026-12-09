"""The experiment matrix of SHITViT.md §9 as named model builders.

build(variant, seed, ...) constructs the backbone from `seed` FIRST and the tokenizer from
seed + 1_000_003 afterwards, so every variant with the same seed starts from an identical
backbone (§13). The random-filter bank (E04) uses its own `filter_seed`, recorded in the config.
"""

from __future__ import annotations

import torch

from .kernels import ResponseBank, analytical_bank, random_bank
from .model import Backbone, ViT
from .tokenizers import (ConvStemTokenizer, ExtraRGBTokenizer, FusedTokenizer, GlobalFeatureTokenizer, HeteroTokenizer,
                         OverlapRGBTokenizer, RGBTokenizer)

VARIANTS = {
    "E00": "vanilla ViT, RGB patches",
    "E01": "fixed filters only, fused per patch (no RGB)",
    "E02": "RGB + fixed filters fused by location",
    "E03": "RGB + fixed filters, separate group tokens",
    "E04": "RGB + frozen random filters, separate group tokens",
    "E05": "RGB + 3 extra independently projected RGB token sets",
    "E06": "E03 without type embeddings (separate projections kept), as defined in §9",
    "E06s": "shared zero-padded projection, no type embeddings (cleaner identity ablation)",
    "E06t": "shared zero-padded projection with type embeddings (partner for E06s)",
    "E07": "RGB + learned (trainable) conv bank, separate group tokens",
    "E08": "RGB + individual kernel tokens, shared projection (ChannelViT-style)",
    "E09": "RGB-only ViT with 2x2 patches (sequence length of E03)",
    # added 2026-12-08 after the seed-0 screen (SHITViT.md §19.8); 64 tokens each
    "E00o": "RGB-only, overlapping 10x10 windows at stride 4 (receptive field of a fused token)",
    "E02r": "RGB + frozen random filters fused by location (E02 with E04's bank)",
    "E02t": "RGB + trainable filter bank fused by location (init from the random bank)",
    # added 2026-12-08 (SHITViT.md §19.16): §16's feature-axis tokens; 73 tokens each
    "E14": "RGB patches + one global token per fixed filter map (8x8 pooled mean and |mean|)",
    "E14r": "E14 with E04's frozen random bank",
    "E14g": "RGB patches + 9 global tokens of pooled RGB (matched-length control, no filters)",
    # added 2026-12-09 (SHITViT.md §19.18): controls separating E14's statistic from its token form
    "E02e": "RGB patch + that patch's 9 filter means and 9 mean |response| fused into one token",
    "E14m": "E14 with the mean only (no mean |response|) in each global token",
    # added 2026-12-09 (SHITViT.md §19.20)
    "E02er": "E02e with E04's frozen random bank",
    "E02et": "E02e with a trainable bank (init from the random bank) and BatchNorm",
    "E02en": "E02e with each patch's energy divided by the image's mean energy, per kernel",
    "E02e14": "E02e patch tokens plus E14's 9 global tokens",
    "E07c": "RGB through a learned 3-layer conv stem (Early Convolutions style), 64 tokens",
    # added 2026-12-09 (SHITViT.md §19.22): normalisation inside the learned stem
    "E07c0": "E07c without BatchNorm (conv + bias + ReLU)",
    "E07ci": "E07c with InstanceNorm (affine) in place of BatchNorm",
    "E07cn": "E07c without BatchNorm, each post-ReLU channel divided by its per-image mean",
}


def make_tokenizer(variant: str, dim: int, img_size: int, patch: int, filter_seed: int):
    fixed = lambda: ResponseBank(*analytical_bank())  # noqa: E731
    if variant == "E00":
        return RGBTokenizer(dim, img_size, patch)
    if variant == "E01":
        return FusedTokenizer(fixed(), dim, img_size, patch, include_rgb=False)
    if variant == "E02":
        return FusedTokenizer(fixed(), dim, img_size, patch)
    if variant == "E03":
        return HeteroTokenizer(fixed(), dim, img_size, patch)
    if variant == "E04":
        return HeteroTokenizer(ResponseBank(*random_bank(filter_seed)), dim, img_size, patch)
    if variant == "E05":
        return ExtraRGBTokenizer(dim, img_size, patch, extra=3)
    if variant == "E06":
        return HeteroTokenizer(fixed(), dim, img_size, patch, use_type_embed=False)
    if variant == "E06s":
        return HeteroTokenizer(fixed(), dim, img_size, patch, shared_proj=True, use_type_embed=False)
    if variant == "E06t":
        return HeteroTokenizer(fixed(), dim, img_size, patch, shared_proj=True)
    if variant == "E07":
        k, n, g = random_bank(filter_seed)
        return HeteroTokenizer(ResponseBank(k, n, g, trainable=True), dim, img_size, patch)
    if variant == "E08":
        return HeteroTokenizer(fixed(), dim, img_size, patch, grouping="kernel", shared_proj=True)
    if variant == "E09":
        return RGBTokenizer(dim, img_size, 2)
    if variant == "E00o":
        return OverlapRGBTokenizer(dim, img_size, patch)
    if variant == "E02r":
        return FusedTokenizer(ResponseBank(*random_bank(filter_seed)), dim, img_size, patch)
    if variant == "E02t":
        k, n, g = random_bank(filter_seed)
        return FusedTokenizer(ResponseBank(k, n, g, trainable=True), dim, img_size, patch)
    if variant == "E14":
        return GlobalFeatureTokenizer(fixed(), dim, img_size, patch)
    if variant == "E14r":
        return GlobalFeatureTokenizer(ResponseBank(*random_bank(filter_seed)), dim, img_size, patch)
    if variant == "E14g":
        return GlobalFeatureTokenizer(None, dim, img_size, patch, source="rgb")
    if variant == "E02e":
        return FusedTokenizer(fixed(), dim, img_size, patch, form="stats")
    if variant == "E14m":
        return GlobalFeatureTokenizer(fixed(), dim, img_size, patch, stats="mean")
    if variant == "E02er":
        return FusedTokenizer(ResponseBank(*random_bank(filter_seed)), dim, img_size, patch, form="stats")
    if variant == "E02et":
        k, n, g = random_bank(filter_seed)
        return FusedTokenizer(ResponseBank(k, n, g, trainable=True), dim, img_size, patch, form="stats")
    if variant == "E02en":
        return FusedTokenizer(fixed(), dim, img_size, patch, form="relstats")
    if variant == "E02e14":
        return GlobalFeatureTokenizer(fixed(), dim, img_size, patch, patch_stats=True)
    if variant == "E07c":
        return ConvStemTokenizer(dim, img_size, patch)
    if variant in ("E07c0", "E07ci", "E07cn"):
        return ConvStemTokenizer(dim, img_size, patch, norm={"E07c0": "none", "E07ci": "in",
                                                            "E07cn": "div"}[variant])
    raise KeyError(f"unknown variant {variant}; known: {', '.join(VARIANTS)}")


def build(variant: str, seed: int, dim=192, depth=6, heads=6, mlp_ratio=4.0, num_classes=100,
          img_size=32, patch=4, filter_seed=1234, drop_path=0.0) -> ViT:
    torch.manual_seed(seed)
    backbone = Backbone(dim, depth, heads, mlp_ratio, num_classes, drop_path)
    torch.manual_seed(seed + 1_000_003)
    tok = make_tokenizer(variant, dim, img_size, patch, filter_seed)
    return ViT(tok, backbone)
