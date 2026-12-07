"""ViT backbone that does not care where its tokens came from (SHITViT.md §13).

Pre-norm blocks, scaled-dot-product attention, CLS pooling. Identical for every variant; only the
tokenizer differs. Matched-seed experiments: the backbone is built first from `seed`, the
tokenizer afterwards from a derived seed, so tokenizer size never shifts backbone init.

Attention capture (for §12 diagnostics) and an optional additive/boolean attention mask (for the
H7 cross-type restriction) are supported; capture uses an explicit softmax path, so leave it off
when timing.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.capture = False
        self.last_attn: torch.Tensor | None = None

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        if self.capture:
            a = (q @ k.transpose(-2, -1)) * self.hd ** -0.5
            if mask is not None:
                a = a.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else a + mask
            a = a.softmax(-1)
            self.last_attn = a.detach().float()
            y = a @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x, mask=None):
        x = x + self._dp(self.attn(self.n1(x), mask))
        return x + self._dp(self.mlp(self.n2(x)))


class Backbone(nn.Module):
    def __init__(self, dim=192, depth=6, heads=6, mlp_ratio=4.0, num_classes=100, drop_path=0.0):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        dp = [drop_path * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio, dp[i]) for i in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.apply(_init)

    def forward(self, tokens, mask=None):
        x = torch.cat([self.cls.expand(tokens.shape[0], -1, -1), tokens], 1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x)[:, 0])


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class ViT(nn.Module):
    def __init__(self, tokenizer: nn.Module, backbone: Backbone):
        super().__init__()
        self.tokenizer, self.backbone = tokenizer, backbone
        self.mask: torch.Tensor | None = None   # optional [N+1,N+1] mask incl. CLS (H7)

    def forward(self, images):
        return self.backbone(self.tokenizer(images), self.mask)

    def set_capture(self, on: bool):
        for b in self.backbone.blocks:
            b.attn.capture = on
            b.attn.last_attn = None

    def attention_maps(self) -> list[torch.Tensor]:
        return [b.attn.last_attn for b in self.backbone.blocks]


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def flops_per_image(n_tokens: int, dim: int, depth: int, mlp_ratio: float = 4.0) -> int:
    """§7 rough multiply-accumulates per image for the blocks: depth * (12 N D^2 + 2 N^2 D),
    with N including CLS (12 assumes mlp_ratio 4: 4 for qkv+proj, 8 for the MLP)."""
    n = n_tokens + 1
    return int(depth * ((4 + 2 * mlp_ratio) * n * dim * dim + 2 * n * n * dim))
