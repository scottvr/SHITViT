"""Level-shift check for learned conv stems (SHITViT.md §19.22), no training.

For a ConvStemTokenizer model: on each CIFAR-100-C image, rescale every channel of the stem's
last feature map before the final 1x1 conv (post-ReLU, or post-DivNorm) so its per-image spatial
mean equals that of the clean image's map, then finish the forward pass ("Arel"). Compared with
the plain corrupted input ("A"), the recovered fraction of the drop from clean says how much of
the stem's corruption damage is a shift in overall channel level (the §19.20 Crel idea).

  python -m shitvit.stemrel --models '/content/models/**/E07c*/model.pt' --c-dir ... --data ... --out ...
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .corrupt import EXTRA, STANDARD, load_model, nhwc_to_nchw


@torch.no_grad()
def top1(model, x_u8, clean_u8, labels, dev, rel, batch=1000):
    tok = model.tokenizer
    body, last = tok.stem[:-1], tok.stem[-1]
    use_amp = dev.type == "cuda"
    hits = []
    for i in range(0, len(labels), batch):
        a = x_u8[i:i + batch].to(dev).float().div_(255)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            f = body(tok.norm_rgb(a)).float()
            if rel:
                f0 = body(tok.norm_rgb(clean_u8[i:i + batch].to(dev).float().div_(255))).float()
                f = f * (f0.mean((2, 3), keepdim=True) / f.mean((2, 3), keepdim=True).clamp_min(1e-6))
            t = tok.finish([last(f).flatten(2).transpose(1, 2)])
            out = model.backbone(t, model.mask)
        hits.append(out.float().argmax(1).cpu() == labels[i:i + batch])
    return torch.cat(hits).float().mean().item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, nargs="+")
    ap.add_argument("--c-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .data import load_cifar100
    xt, yt = load_cifar100(a.data, train=False)
    xt, yt = xt.cpu(), yt.cpu()
    cdir = Path(a.c_dir)
    n = len(yt)
    paths = sorted(p for g in a.models for p in glob.glob(g, recursive=True))
    assert paths
    models = [load_model(p, dev) for p in paths]
    res = [{"model": p, "variant": ar["variant"], "seed": ar["seed"], "top1": {}} for p, (m, ar) in zip(paths, models)]
    for r, (m, _) in zip(res, models):
        r["clean"] = top1(m, xt, xt, yt, dev, False)
        print(f"{r['variant']} s{r['seed']} clean {r['clean']:.4f}", flush=True)
    for name in [x for x in STANDARD + EXTRA if (cdir / f"{x}.npy").exists()]:
        xc = nhwc_to_nchw(np.load(cdir / f"{name}.npy"))
        for r, (m, _) in zip(res, models):
            r["top1"][name] = {"A": [], "Arel": []}
            for s in range(5):
                cs = xc[s * n:(s + 1) * n]
                r["top1"][name]["A"].append(top1(m, cs, xt, yt, dev, False))
                r["top1"][name]["Arel"].append(top1(m, cs, xt, yt, dev, True))
        print(name, " ".join(f"{r['variant']}s{r['seed']}:A{np.mean(r['top1'][name]['A']):.3f},"
                             f"rel{np.mean(r['top1'][name]['Arel']):.3f}" for r in res), flush=True)
        del xc
    for r in res:
        od = Path(a.out) / Path(r["model"]).parent.name
        od.mkdir(parents=True, exist_ok=True)
        (od / "stemrel.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
