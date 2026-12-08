"""Stage 1 screen, weak recipe (crop with REFLECT padding + flip), one seed per Colab session.

The seed comes from this file's name: jobs/launch_screen_s<N>.py are symlinks to this file, so
`ssh_run.sh shv-screen-s0 T4 launch_screen_s0.py ...` runs seed 0. One session per seed keeps a
seed's paired comparisons on one machine and limits what a lost VM costs.

Protocols (decided 2026-12-07, SHITViT.md §19.2.2 and §19.7):
  10% data, 2,500 steps (fixed from E00's Stage 1a curve before any other variant ran), eval
      every 250 steps so the curve shows whether 2,500 suits the 256-token variants too;
  100% data, 30 epochs (10,530 steps);
  10% data, 30 epochs (1,050 steps), secondary protocol, run last.
Order: cheap 64-token variants first, then the 10% runs of the 256-token variants, then their
100% runs, so a truncated session still yields complete low-data comparisons.
"""

import os
import re
import sys

sys.path.insert(0, "/content")
from launch_common import launch

SEED = int(re.search(r"_s(\d+)\.py$", os.path.basename(__file__)).group(1))
D = "results/stage1/screen"

lines = []
T = "python -u -m shitvit.train --data /content/data --pad-mode reflect"


def run10(v, cap=900):
    lines.append(f"run {cap} {T} --variant {v} --seed {SEED} --frac 0.1 --steps 2500 --eval-every 250 "
                 f"--out {D}/{v}_f0.10_st2500_s{SEED} --ckpt /content/ckpt/{v}a")


def run100(v, cap):
    lines.append(f"run {cap} {T} --variant {v} --seed {SEED} --frac 1.0 --epochs 30 "
                 f"--out {D}/{v}_f1.00_ep30_s{SEED} --ckpt /content/ckpt/{v}b")


def run10ep(v, cap=600):
    lines.append(f"run {cap} {T} --variant {v} --seed {SEED} --frac 0.1 --epochs 30 "
                 f"--out {D}/{v}_f0.10_ep30_s{SEED} --ckpt /content/ckpt/{v}c")


for v in ("E00", "E02"):
    run10(v)
    run100(v, 1200)
for v in ("E03", "E04", "E05", "E09"):
    run10(v)
for v in ("E03", "E04", "E05", "E09"):
    run100(v, 2700)
for v in ("E00", "E02", "E03", "E04", "E05", "E09"):
    run10ep(v)

launch(f"screen-s{SEED}", "\n".join([
    f"environment screen-s{SEED}",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    *lines,
]) + "\n")
