"""Strong-recipe arm (SHITViT.md §19.10): E00, E02, E02r, E03 at 10% data, 10,530 steps (owner's
choice 2026-12-08), seeds 0-2, strong augmentation + mixup 0.8 + stochastic depth 0.1.
E00 seed 0 is not rerun: the pilot (results/colab/2026-12-08-strongpilot-t4) is the identical
configuration. One session (~1.8 h on a T4)."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

D = "results/strong/f010"
T = ("python -u -m shitvit.train --data /content/data --pad-mode reflect --aug strong --mixup 0.8 "
     "--drop-path 0.1 --frac 0.1 --steps 10530 --eval-every 250")
lines = []
for s in (0, 1, 2):
    for v, cap in (("E00", 1200), ("E02", 1200), ("E02r", 1200), ("E03", 2700)):
        if v == "E00" and s == 0:
            continue
        lines.append(f"run {cap} {T} --variant {v} --seed {s} --out {D}/{v}_f0.10_st10530_s{s} "
                     f"--ckpt /content/ckpt/{v}{s}")
launch("strong", "\n".join([
    "environment strong",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    *lines]) + "\n")
