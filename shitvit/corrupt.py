"""Corruption robustness evaluation (H2/H8, SHITViT.md §19.13).

Loads saved models (`train.py --save-weights` -> model.pt), evaluates each on the official clean
test set and on every CIFAR-100-C corruption at severities 1-5, and writes per model:
  OUT/<run>/corrupt.json   top-1 per corruption and severity, clean top-1, means
  OUT/<run>/corrupt_hits.npz  per-example top-1 correctness (packed bits), for paired analysis

CIFAR-100-C (Hendrycks & Dietterich, 2019; zenodo.org/records/3555552) stores each corruption
as <name>.npy of shape [5*N, 32, 32, 3] uint8, severity 1 first, plus labels.npy. Nothing is
tuned on these images: the models and the comparison are fixed before this runs.

Usage:
  python -m shitvit.corrupt --models 'results/**/model.pt' --c-dir /content/CIFAR-100-C \
      --data /content/data --out results/corrupt
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .variants import build

# The 15 corruptions of the standard benchmark (mean corruption accuracy is taken over these);
# the 4 extra "held-out" ones are reported separately.
STANDARD = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
            "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
            "elastic_transform", "pixelate", "jpeg_compression"]
EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


@torch.no_grad()
def predict(model, x_u8_nchw, dev, batch=2000):
    """Top-1 predictions for uint8 NCHW images (the model takes float [0,1], as in training)."""
    out = []
    use_amp = dev.type == "cuda"
    for i in range(0, len(x_u8_nchw), batch):
        xb = x_u8_nchw[i:i + batch].to(dev, non_blocking=True).float().div_(255)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            out.append(model(xb).float().argmax(1).cpu())
    return torch.cat(out)


def load_model(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    a = s["args"]
    model = build(a["variant"], a["seed"], dim=a["dim"], depth=a["depth"], heads=a["heads"],
                  filter_seed=a.get("filter_seed", 1234))
    model.load_state_dict(s["model"], strict=True)
    return model.to(dev).eval(), a


class EvalBN(nn.Module):
    """A trained BatchNorm2d evaluated with other statistics (§19.25), keeping its learned affine:
    "image": each image's own per-channel spatial mean and variance (instance-norm statistics);
    "batch": the statistics of the evaluation batch (test-time BN adaptation; running stats are
    not updated). With "running" the BatchNorm is left as trained."""

    def __init__(self, bn: nn.BatchNorm2d, mode: str):
        super().__init__()
        assert mode in ("image", "batch")
        self.bn, self.mode = bn, mode

    def forward(self, x):
        b = self.bn
        if self.mode == "image":
            return F.instance_norm(x, weight=b.weight, bias=b.bias, eps=b.eps)
        return F.batch_norm(x, None, None, b.weight, b.bias, training=True, eps=b.eps)


def set_bn_eval(model: nn.Module, mode: str) -> int:
    """Replace every BatchNorm2d in model with EvalBN(mode); returns how many were replaced."""
    if mode == "running":
        return 0
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(parent, name, EvalBN(child, mode)); n += 1
    return n


def nhwc_to_nchw(x):
    return torch.from_numpy(np.array(x)).permute(0, 3, 1, 2).contiguous()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="glob for model.pt files (recursive ** allowed)")
    p.add_argument("--c-dir", required=True)
    p.add_argument("--data", default="", help="CIFAR-100 dir for the clean official test set")
    p.add_argument("--out", required=True)
    p.add_argument("--bn-eval", default="running", choices=("running", "image", "batch"),
                   help="BatchNorm statistics at evaluation (§19.25); the reload check always uses running")
    p.add_argument("--fake", type=int, default=0, help="tests only: the C dir holds tiny fake files")
    a = p.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(glob.glob(a.models, recursive=True))
    assert paths, f"no models match {a.models}"
    cdir = Path(a.c_dir)
    names = [n for n in STANDARD + EXTRA if (cdir / f"{n}.npy").exists()]
    labels = torch.from_numpy(np.load(cdir / "labels.npy").astype(np.int64))
    n_img = len(labels) // 5
    assert len(labels) == 5 * n_img and (labels[:n_img] == labels[n_img:2 * n_img]).all()

    clean = None
    if a.data and not a.fake:
        from .data import load_cifar100
        xt, yt = load_cifar100(a.data, train=False)
        same_order = len(yt) == n_img and bool((yt.cpu() == labels[:n_img]).all())
        clean = (xt, yt.cpu(), same_order)
        print(f"clean test set: {len(yt)} images; same label order as CIFAR-100-C: {same_order}", flush=True)

    models = [load_model(pth, dev) for pth in paths]
    res = [{"model": pth, "variant": m[1]["variant"], "seed": m[1]["seed"], "frac": m[1]["frac"],
            "top1": {}} for pth, m in zip(paths, models)]
    hits = [{} for _ in paths]
    if a.data and not a.fake:                 # the reloaded weights must reproduce the run's val top-1
        from .data import load_cifar100, make_splits
        xa, ya = load_cifar100(a.data, train=True)
        for r, pth, (m, args) in zip(res, paths, models):
            va = torch.tensor(make_splits(ya, args["split_seed"], 50)["val"])
            got = (predict(m, xa[va], dev) == ya[va].cpu()).float().mean().item()
            rec = json.loads((Path(pth).parent / "summary.json").read_text())["final"]["val_top1"]
            r["val_top1_reloaded"], r["val_top1_recorded"] = got, rec
            print(f"{r['variant']} s{r['seed']}: val top-1 reloaded {got:.4f}, recorded {rec:.4f}", flush=True)
            assert abs(got - rec) < 0.003, "reloaded weights do not reproduce the recorded accuracy"
    for r, (m, _) in zip(res, models):
        r["bn_eval"] = a.bn_eval
        r["bn_replaced"] = set_bn_eval(m, a.bn_eval)
        assert a.bn_eval == "running" or r["bn_replaced"] > 0, f"{r['variant']} has no BatchNorm"
        print(f"{r['variant']} s{r['seed']}: BatchNorm eval '{a.bn_eval}', {r['bn_replaced']} layers", flush=True)
    if clean is not None:
        xt, yt, same = clean
        for r, h, (m, _) in zip(res, hits, models):
            c = predict(m, xt, dev) == yt
            r["clean_top1"] = c.float().mean().item()
            r["clean_same_order_as_c"] = same
            h["clean"] = np.packbits(c.numpy())
    for name in names:                       # load each corruption once, score every model on it
        x = nhwc_to_nchw(np.load(cdir / f"{name}.npy"))
        assert len(x) == len(labels), (name, len(x))
        if dev.type == "cuda":
            x = x.pin_memory()
        for r, h, (m, _) in zip(res, hits, models):
            c = predict(m, x, dev) == labels
            r["top1"][name] = [c[s * n_img:(s + 1) * n_img].float().mean().item() for s in range(5)]
            h[name] = np.packbits(c.numpy())
        print(name, " ".join(f"{r['variant']}s{r['seed']}:{np.mean(r['top1'][name]):.3f}" for r in res), flush=True)
        del x
    for r, h, pth in zip(res, hits, paths):
        std = [n for n in STANDARD if n in r["top1"]]
        r["mean_corruption_top1"] = float(np.mean([np.mean(r["top1"][n]) for n in std])) if std else None
        r["mean_extra_top1"] = float(np.mean([np.mean(r["top1"][n]) for n in EXTRA if n in r["top1"]])) \
            if any(n in r["top1"] for n in EXTRA) else None
        r["n_standard"] = len(std)
        run = Path(pth).parent.name
        od = Path(a.out) / run
        od.mkdir(parents=True, exist_ok=True)
        (od / "corrupt.json").write_text(json.dumps(r, indent=1))
        np.savez_compressed(od / "corrupt_hits.npz", n=n_img, **h)
        print("RESULT " + json.dumps({k: r.get(k) for k in ("variant", "seed", "clean_top1",
                                                             "mean_corruption_top1")}), flush=True)


if __name__ == "__main__":
    main()
