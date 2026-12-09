"""Evidence-swap test for models whose filter evidence is pooled statistics: E14, E02e and
relatives (SHITViT.md §19.20). Generalises shitvit/swap.py (E02 only).

Every such tokenizer exposes evidence(images) (the pooled filter statistics, before projection)
and embed_from(rgb_images, evidence). CIFAR-100-C image i is a corrupted copy of test image i, so
RGB and evidence can come from different copies. Per corruption and severity (c = corrupted,
0 = clean):

  A     RGB c, evidence c          ordinary corrupted input
  B     RGB c, evidence 0          evidence protected
  C     RGB 0, evidence c          only the evidence damaged
  Crel  RGB 0, evidence c with each kernel's energy rescaled, per image, so that its mean over
        the image equals the clean image's: keeps the corrupted energy *pattern*, removes the
        overall energy *level* shift (candidate explanation 3 of §19.19)

On clean images: "clean", and "X" (RGB 0, evidence from a different test image: how much the
model relies on its evidence at all). Mixed inputs never occur in training: they locate where
damage enters; magnitudes are approximate.

  python -m shitvit.swap2 --models '/content/models/**/model.pt' --c-dir /content/CIFAR-100-C \
      --data /content/data --out results/swap2
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .corrupt import EXTRA, STANDARD, load_model, nhwc_to_nchw
from .tokenizers import FusedTokenizer, GlobalFeatureTokenizer


def energy_axes(tok):
    """(slice of the energy part, axis to average over for the per-image level), or None."""
    if isinstance(tok, FusedTokenizer):
        return slice(tok.bank.num_kernels, None), 1          # ev [B,S,2K]
    if isinstance(tok, GlobalFeatureTokenizer) and tok.stats == "both":
        return slice(tok.pool * tok.pool, None), 2           # ev [B,K,2pp]
    return None


def relevel(tok, ev_c, ev_0):
    sl, ax = energy_axes(tok)
    e_c, e_0 = ev_c[..., sl], ev_0[..., sl]
    f = e_0.mean(ax, keepdim=True) / e_c.mean(ax, keepdim=True).clamp_min(1e-6)
    out = ev_c.clone()
    out[..., sl] = e_c * f
    return out


@torch.no_grad()
def top1(model, rgb_u8, ev_u8, labels, dev, mode, batch=1000):
    tok = model.tokenizer
    use_amp = dev.type == "cuda"
    hits = []
    for i in range(0, len(labels), batch):
        a = rgb_u8[i:i + batch].to(dev).float().div_(255)
        b = ev_u8[i:i + batch].to(dev).float().div_(255)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            ev = tok.evidence(b).float()
            if mode == "rel":
                ev = relevel(tok, ev, tok.evidence(a).float())
            out = model.backbone(tok.embed_from(a, ev), model.mask)
        hits.append(out.float().argmax(1).cpu() == labels[i:i + batch])
    return torch.cat(hits).float().mean().item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--c-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .data import load_cifar100
    xt, yt = load_cifar100(a.data, train=False)
    xt, yt = xt.cpu(), yt.cpu()
    cdir = Path(a.c_dir)
    labels = torch.from_numpy(np.load(cdir / "labels.npy").astype(np.int64))
    n = len(yt)
    assert bool((labels[:n] == yt).all())
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    paths = sorted(glob.glob(a.models, recursive=True))
    models = [load_model(p, dev) for p in paths]
    keep = [(p, m, ar) for p, (m, ar) in zip(paths, models) if hasattr(m.tokenizer, "evidence")
            and hasattr(m.tokenizer, "embed_from") and getattr(m.tokenizer, "form", "stats") != "pixels"]
    assert keep, "no evidence-swappable models"
    res = []
    for p, m, ar in keep:
        r = {"model": p, "variant": ar["variant"], "seed": ar["seed"], "top1": {}}
        r["clean"] = top1(m, xt, xt, yt, dev, "r")
        r["X"] = top1(m, xt, xt[perm], yt, dev, "r")
        r["has_energy"] = energy_axes(m.tokenizer) is not None
        print(f"{r['variant']} s{r['seed']}: clean {r['clean']:.4f} X {r['X']:.4f}", flush=True)
        res.append(r)
    for name in [x for x in STANDARD + EXTRA if (cdir / f"{x}.npy").exists()]:
        xc = nhwc_to_nchw(np.load(cdir / f"{name}.npy"))
        for r in res:
            r["top1"][name] = {"A": [], "B": [], "C": [], "Crel": []}
        for s in range(5):
            cs = xc[s * n:(s + 1) * n]
            for r, (p, m, ar) in zip(res, keep):
                t = r["top1"][name]
                t["A"].append(top1(m, cs, cs, yt, dev, "r"))
                t["B"].append(top1(m, cs, xt, yt, dev, "r"))
                t["C"].append(top1(m, xt, cs, yt, dev, "r"))
                t["Crel"].append(top1(m, xt, cs, yt, dev, "rel") if r["has_energy"] else None)
        print(name, " ".join(f"{r['variant']}s{r['seed']}:A{np.mean(r['top1'][name]['A']):.3f}"
                             f",B{np.mean(r['top1'][name]['B']):.3f},C{np.mean(r['top1'][name]['C']):.3f}"
                             for r in res), flush=True)
        del xc
    for r in res:
        od = Path(a.out) / Path(r["model"]).parent.name
        od.mkdir(parents=True, exist_ok=True)
        (od / "swap2.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
