"""Channel-swap test of E02's corruption fragility (SHITViT.md §19.18).

CIFAR-100-C image i of severity s is a corrupted copy of official test image i, so a fused model
(E02) can be fed RGB from one copy and filter responses from the other. Where the accuracy loss
enters tells whether E02's fragility comes through its filter evidence, and whether through the
fine within-patch structure of that evidence or its patch-level averages.

Filter responses r (standardised, [B,9,32,32]) split exactly into r = m + d, where m is each 4x4
patch's mean broadcast over the patch and d the within-patch deviation. Conditions, per
corruption and severity (c = corrupted copy, 0 = clean image):

  A   RGB c, filters c              ordinary corrupted input (must reproduce corrupt.json)
  B   RGB c, filters 0              filter path protected
  C   RGB 0, filters c              only the filter path damaged
  Cm  RGB 0, filters m(c) + d(0)    only the patch means of the filter evidence damaged
  Cd  RGB 0, filters m(0) + d(c)    only the within-patch detail damaged

and on clean images: "clean" (must reproduce the clean top-1) and "clean_d0" (d set to 0,
how much the model uses within-patch filter detail at all).

Mixed inputs never occur in training, so read the results as where damage enters, not as exact
magnitudes. Usage:
  python -m shitvit.swap --models '/content/models/**/E02_*/model.pt' --c-dir /content/CIFAR-100-C \
      --data /content/data --out results/swap
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .corrupt import EXTRA, STANDARD, load_model, nhwc_to_nchw
from .tokenizers import patchify


def split_md(r, p):
    m = F.interpolate(F.avg_pool2d(r, p), scale_factor=p, mode="nearest")
    return m, r - m


@torch.no_grad()
def top1(model, rgb_u8, filt_u8, labels, dev, mode, batch=1000):
    """mode: 'r' (filters from filt_u8), 'm' (means from filt, detail from rgb image),
    'd' (means from rgb image, detail from filt), 'd0' (means only, from filt)."""
    tok, p = model.tokenizer, model.tokenizer.patch
    use_amp = dev.type == "cuda"
    hits = []
    for i in range(0, len(labels), batch):
        a = rgb_u8[i:i + batch].to(dev).float().div_(255)
        b = filt_u8[i:i + batch].to(dev).float().div_(255)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            rb = tok.bank(b)
            if mode == "r":
                r = rb
            else:
                mb, db = split_md(rb, p)
                if mode == "d0":
                    r = mb
                else:
                    ma, da = split_md(tok.bank(a), p)
                    r = mb + da if mode == "m" else ma + db
            x = torch.cat([tok.norm_rgb(a), r], 1)
            out = model.backbone(tok.finish([tok.proj(patchify(x, p))]), model.mask)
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

    # image-level alignment: corrupted copy i must look like clean image i, not like a random one
    br = nhwc_to_nchw(np.load(cdir / "brightness.npy")[:n]).float().flatten(1)
    cl = xt.float().flatten(1)
    corr = lambda u, v: (((u - u.mean(1, keepdim=True)) * (v - v.mean(1, keepdim=True))).sum(1)  # noqa: E731
                         / (u.std(1) * v.std(1) * (u.shape[1] - 1))).mean().item()
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    align = {"aligned": corr(br, cl), "shuffled": corr(br, cl[perm])}
    print("alignment (brightness s1 vs clean, mean per-image pixel corr):", align, flush=True)
    assert align["aligned"] > 0.9 and align["aligned"] - align["shuffled"] > 0.5
    del br, cl

    paths = sorted(glob.glob(a.models, recursive=True))
    assert paths
    models = [load_model(pth, dev) for pth in paths]
    for m, args in models:
        assert args["variant"] == "E02", args["variant"]
    res = [{"model": pth, "seed": args["seed"], "alignment": align, "top1": {}}
           for pth, (m, args) in zip(paths, models)]
    for r, (m, _) in zip(res, models):
        r["clean"] = top1(m, xt, xt, yt, dev, "r")
        r["clean_d0"] = top1(m, xt, xt, yt, dev, "d0")
        print(f"s{r['seed']} clean {r['clean']:.4f} clean_d0 {r['clean_d0']:.4f}", flush=True)
    conds = {"A": ("c", "c", "r"), "B": ("c", "0", "r"), "C": ("0", "c", "r"),
             "Cm": ("0", "c", "m"), "Cd": ("0", "c", "d")}
    for name in [x for x in STANDARD + EXTRA if (cdir / f"{x}.npy").exists()]:
        xc = nhwc_to_nchw(np.load(cdir / f"{name}.npy"))
        for r in res:
            r["top1"][name] = {k: [] for k in conds}
        for s in range(5):
            cs = xc[s * n:(s + 1) * n]
            pick = {"c": cs, "0": xt}
            for r, (m, _) in zip(res, models):
                for k, (src_rgb, src_f, mode) in conds.items():
                    r["top1"][name][k].append(top1(m, pick[src_rgb], pick[src_f], yt, dev, mode))
        print(name, " ".join(f"s{r['seed']}:" + ",".join(f"{k}{np.mean(v):.3f}" for k, v in
                                                         r["top1"][name].items()) for r in res), flush=True)
        del xc
    for r, pth in zip(res, paths):
        od = Path(a.out) / Path(pth).parent.name
        od.mkdir(parents=True, exist_ok=True)
        (od / "swap.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
