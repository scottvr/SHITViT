"""Stage 1 add-on controls (SHITViT.md §19.8), weak recipe, same three protocols as the screen:
E00o (overlapping RGB windows), E02r (fused random filters), E02t (fused trainable filters).
All 64 tokens, so one session runs all three seeds (~1.2 h on a T4)."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

D = "results/stage1/controls"
T = "python -u -m shitvit.train --data /content/data --pad-mode reflect"
lines = []
for s in (0, 1, 2):
    for v in ("E00o", "E02r", "E02t"):
        lines.append(f"run 900 {T} --variant {v} --seed {s} --frac 0.1 --steps 2500 --eval-every 250 "
                     f"--out {D}/{v}_f0.10_st2500_s{s} --ckpt /content/ckpt/{v}a{s}")
        lines.append(f"run 1500 {T} --variant {v} --seed {s} --frac 1.0 --epochs 30 "
                     f"--out {D}/{v}_f1.00_ep30_s{s} --ckpt /content/ckpt/{v}b{s}")
        lines.append(f"run 600 {T} --variant {v} --seed {s} --frac 0.1 --epochs 30 "
                     f"--out {D}/{v}_f0.10_ep30_s{s} --ckpt /content/ckpt/{v}c{s}")
launch("controls", "\n".join([
    "environment controls",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    *lines]) + "\n")
