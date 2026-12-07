"""Attention diagnostics and evidence interventions (SHITViT.md §12).

type_attention(model, images) -> per layer, a [heads, Q, K] tensor of M_ab: the mean attention
mass that query type a assigns to key type b. Index 0 of both axes is CLS; types 1.. follow
tokenizer.type_names. Rows sum to 1 over all key types including CLS. enrichment() turns these
into mass relative to uniform attention, M_ab / (|K_b| / N), which allows comparing groups of
unequal size.

Interventions act on the tokenizer's inputs at inference, keeping position/type metadata:
  group_intervention(model, type_name, mode) with mode
    "mean"    replace that group's standardised responses by the training mean (zeros), or the
              RGB input by the dataset mean for "rgb";
    "shuffle" permute that group's responses across the batch (keeps marginal statistics,
              breaks the image correspondence).
Compare each with the matched RGB-token intervention, as §12 asks.
Attention weights alone are not causal explanations; the interventions are the causal test.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .tokenizers import HeteroTokenizer


@torch.no_grad()
def type_attention(model, images: torch.Tensor) -> list[torch.Tensor]:
    tok = model.tokenizer
    t = len(tok.type_names)
    tid = torch.cat([torch.zeros(1, dtype=torch.long, device=tok.type_ids.device), tok.type_ids + 1])
    onehot = torch.nn.functional.one_hot(tid, t + 1).float()          # [N+1, T+1]
    counts = onehot.sum(0)                                            # tokens per type
    was = model.training
    model.eval()
    model.set_capture(True)
    try:
        model(images)
        maps = model.attention_maps()
    finally:
        model.set_capture(False)
        model.train(was)
    out = []
    for a in maps:                                                    # [B,H,N+1,N+1]
        a = a.mean(0)                                                 # [H,N+1,N+1]
        mass = a @ onehot.to(a.device)                                # [H,N+1,T+1]: per query
        m = onehot.t().to(a.device) @ mass / counts.to(a.device)[:, None]  # mean over query type
        out.append(m.cpu())
    return out


def enrichment(m: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """M_ab / (|K_b| / N) for one layer's [H,T+1,T+1] matrix; counts include CLS."""
    return m / (counts / counts.sum())


def type_counts(tokenizer) -> torch.Tensor:
    t = len(tokenizer.type_names)
    return torch.cat([torch.ones(1), torch.bincount(tokenizer.type_ids.cpu(), minlength=t).float()])


@contextmanager
def group_intervention(model, type_name: str, mode: str = "mean", seed: int = 0):
    """Context manager: inside it, model(images) sees the named evidence group replaced."""
    tok = model.tokenizer
    if type_name not in tok.type_names:
        raise KeyError(type_name)
    g = torch.Generator().manual_seed(seed)

    def scramble(x: torch.Tensor, fill: torch.Tensor | float) -> torch.Tensor:
        if mode == "mean":
            return torch.zeros_like(x) + fill
        if mode == "shuffle":
            return x[torch.randperm(x.shape[0], generator=g).to(x.device)]
        raise ValueError(mode)

    if type_name == "rgb":
        orig = tok.norm_rgb
        tok.norm_rgb = lambda im: scramble(orig(im), 0.0)            # normalised mean is 0
        try:
            yield
        finally:
            del tok.norm_rgb                                          # restore class method
        return
    if not isinstance(tok, HeteroTokenizer):
        raise TypeError("group interventions on evidence need a HeteroTokenizer")
    k = tok.type_names.index(type_name) - (1 if tok.include_rgb else 0)
    idx = tok.group_idx[k]
    orig_bank = tok.bank.forward

    def patched(images):
        r = orig_bank(images)
        r = r.clone()
        r[:, idx] = scramble(r[:, idx], 0.0)                        # standardised mean is 0
        return r

    tok.bank.forward = patched
    try:
        yield
    finally:
        del tok.bank.forward                                          # restore class method
