"""How far each CIFAR-100-C corruption moves the filter channels, against the RGB channels
(SHITViT.md §19.15: tests the explanation offered in §19.14).

The analytical bank's standardisation is fitted exactly as in training: on the 10% training
subset (split seed 0). For a fixed sample of test images (the same indices in every corruption
and severity) it reports, per channel, the SD of the standardised responses relative to the
clean test images, and the fraction of responses beyond 6 SD. RGB channels are standardised
with the CIFAR mean and SD the tokenizers use.

Writes one JSON: {corruption: {severity: {"sd_ratio": {channel: r}, "beyond6": {channel: f}}}}
plus the clean reference under "clean".

Usage: python -u scripts/filter_shift.py --data /content/data --c-dir /content/CIFAR-100-C \
           --out results/shift/filter_shift.json [--n 2000]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from shitvit.corrupt import EXTRA, STANDARD                          # noqa: E402
from shitvit.data import load_cifar100, make_splits                  # noqa: E402
from shitvit.kernels import ResponseBank, analytical_bank            # noqa: E402
from shitvit.tokenizers import CIFAR_MEAN, CIFAR_STD                 # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--c-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xa, ya = load_cifar100(a.data, train=True)
    tr = torch.tensor(make_splits(ya, 0, 50)["train"]["0.10"])
    bank = ResponseBank(*analytical_bank()).to(dev)
    bank.fit_stats(xa[tr].to(dev).float().div(255))
    names = list(bank.names) + ["R", "G", "B"]
    m = torch.tensor(CIFAR_MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(CIFAR_STD, device=dev).view(1, 3, 1, 1)
    idx = np.random.default_rng(0).choice(10000, a.n, replace=False)
    idx.sort()

    @torch.no_grad()
    def channels(x_u8_nhwc):
        x = torch.from_numpy(np.array(x_u8_nhwc)).to(dev).permute(0, 3, 1, 2).float().div(255)
        return torch.cat([bank(x), (x - m) / s], 1)                  # [n, 9+3, H, W]

    def stats(z, ref_sd):
        flat = z.transpose(0, 1).flatten(1)
        sd = flat.std(1)
        b6 = (flat.abs() > 6).float().mean(1)
        return ({n: float(v) for n, v in zip(names, sd / ref_sd)}, {n: float(v) for n, v in zip(names, b6)})

    xt, _ = load_cifar100(a.data, train=False)
    clean = channels(xt[idx].permute(0, 2, 3, 1).numpy())
    ref_sd = clean.transpose(0, 1).flatten(1).std(1)
    r, b = stats(clean, ref_sd)
    out = {"n": a.n, "names": names, "clean": {"sd": {n: float(v) for n, v in zip(names, ref_sd)}, "beyond6": b}}
    cdir = Path(a.c_dir)
    for c in [c for c in STANDARD + EXTRA if (cdir / f"{c}.npy").exists()]:
        x = np.load(cdir / f"{c}.npy", mmap_mode="r")
        out[c] = {}
        for sev in range(5):
            r, b = stats(channels(x[sev * 10000 + idx]), ref_sd)
            out[c][sev + 1] = {"sd_ratio": r, "beyond6": b}
        f = np.mean([abs(np.log(out[c][k]["sd_ratio"][n])) for k in out[c] for n in names[:9]])
        g = np.mean([abs(np.log(out[c][k]["sd_ratio"][n])) for k in out[c] for n in names[9:]])
        print(f"{c:18s} mean |log SD ratio| filters {f:.3f}  RGB {g:.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
