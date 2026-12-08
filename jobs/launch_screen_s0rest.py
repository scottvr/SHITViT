"""Completes the Stage 1 screen for seed 0. The first seed-0 session (2026-12-07 22:00) was
reclaimed by Colab after the local Mac slept and the driver stopped polling; the runs below had
not finished (results/colab/2026-12-07-screen-t4-s0 holds the nine that did). Identical commands
to jobs/launch_screen.py for seed 0. The bundle is a later commit, whose weak-recipe training path
is unchanged (the --aug/--mixup options default to the old behaviour)."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

D = "results/stage1/screen"
T = "python -u -m shitvit.train --data /content/data --pad-mode reflect --seed 0"
lines = [f"run 2700 {T} --variant {v} --frac 1.0 --epochs 30 --out {D}/{v}_f1.00_ep30_s0 --ckpt /content/ckpt/{v}b"
         for v in ("E03", "E04", "E05", "E09")]
lines += [f"run 600 {T} --variant {v} --frac 0.1 --epochs 30 --out {D}/{v}_f0.10_ep30_s0 --ckpt /content/ckpt/{v}c"
          for v in ("E00", "E02", "E03", "E04", "E05", "E09")]
launch("screen-s0rest", "\n".join([
    "environment screen-s0rest",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    *lines]) + "\n")
