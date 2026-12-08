"""Strong-recipe arm, extra seeds 3-5 of E00 and E02 only (SHITViT.md §19.11), same configuration
as jobs/launch_strong.py plus --save-weights (final model.pt per run, for the corruption check).
One session (~45 min on a T4)."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

D = "results/strong/f010"
T = ("python -u -m shitvit.train --data /content/data --pad-mode reflect --aug strong --mixup 0.8 "
     "--drop-path 0.1 --frac 0.1 --steps 10530 --eval-every 250 --save-weights")
lines = []
for s in (3, 4, 5):
    for v in ("E00", "E02"):
        lines.append(f"run 1200 {T} --variant {v} --seed {s} --out {D}/{v}_f0.10_st10530_s{s} "
                     f"--ckpt /content/ckpt/{v}{s}")
launch("strong_more", "\n".join([
    "environment strong_more",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    *lines]) + "\n")
