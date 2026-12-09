"""E14 screen (§16 feature-axis tokens; SHITViT.md §19.16) and the filter-shift measurement
(§19.15), one session. Needs EXTRA=work/models_strong_more.tar (E00/E02 seeds 3-5 weights).

1. CIFAR-100-C downloads in the background while training runs (network, not GPU).
2. Weak recipe, seeds 0-2: E14, E14r, E14g at 10% data / 2,500 steps and 100% / 30 epochs
   (pairs with the Stage 1 screen's E00/E02 runs, same seeds and protocol).
3. Strong recipe, seeds 3-5: E14 and E14g at 10% / 10,530 steps with saved weights
   (pairs with E00/E02 seeds 3-5 from 2026-12-08-strong-more).
4. scripts/filter_shift.py on CIFAR-100-C, then shitvit.corrupt on E00/E02/E14/E14g seeds 3-5.
"""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
D = "results/e14"
W = "python -u -m shitvit.train --data /content/data --pad-mode reflect"
S = (W + " --aug strong --mixup 0.8 --drop-path 0.1 --frac 0.1 --steps 10530 --eval-every 250 "
     "--save-weights")
lines = []
for s in (0, 1, 2):
    for v in ("E14", "E14r", "E14g"):
        lines.append(f"run 600 {W} --variant {v} --seed {s} --frac 0.1 --steps 2500 --eval-every 250 "
                     f"--out {D}/weak/{v}_f0.10_st2500_s{s} --ckpt /content/ckpt/{v}a{s}")
for s in (3, 4, 5):
    for v in ("E14", "E14g"):
        lines.append(f"run 1200 {S} --variant {v} --seed {s} --out {D}/strong/{v}_f0.10_st10530_s{s} "
                     f"--ckpt /content/ckpt/{v}s{s}")
for s in (0, 1, 2):
    for v in ("E14", "E14r", "E14g"):
        lines.append(f"run 1200 {W} --variant {v} --seed {s} --frac 1.0 --epochs 30 "
                     f"--out {D}/weak/{v}_f1.00_ep30_s{s} --ckpt /content/ckpt/{v}b{s}")

launch("e14", "\n".join([
    "environment e14",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    "mkdir -p /content/models && tar xf /content/models_strong_more.tar -C /content/models || exit 1",
    # background download: its own log; c_ready marks success
    f"(curl -sSL --fail -o /content/c100c.tar '{URL}' && echo '{MD5}  /content/c100c.tar' | md5sum -c - "
    "&& tar xf /content/c100c.tar -C /content && rm -f /content/c100c.tar && touch /content/c_ready) "
    "> results/download_c.log 2>&1 &",
    *lines,
    "for i in $(seq 1 120); do [ -e /content/c_ready ] && break; sleep 15; done",
    "[ -e /content/c_ready ] || { echo 'CIFAR-100-C not ready' >> $LOG; exit 1; }",
    "run 900 python -u scripts/filter_shift.py --data /content/data --c-dir /content/CIFAR-100-C "
    "--out results/shift/filter_shift.json",
    "cp -r results/e14/strong/E14_* results/e14/strong/E14g_* /content/models/strong/f010/",
    "run 1800 python -u -m shitvit.corrupt --models '/content/models/**/model.pt' "
    "--c-dir /content/CIFAR-100-C --data /content/data --out results/corrupt_e14",
]) + "\n")
