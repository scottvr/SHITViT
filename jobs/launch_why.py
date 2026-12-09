"""§19.20: why placement decides robustness, and what E02e's gain is. One session.
Needs EXTRA="work/models_strong_more.tar work/models_ctrl.tar" (E00/E02, E14 and E02e seeds 3-5).
Order: weak runs while CIFAR-100-C downloads; evidence swap on E14/E02e; strong runs; E02e at
100%; corruption eval of the new strong models; evidence swap on E02en/E02e14.
"""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
D = "results/why"
W = "python -u -m shitvit.train --data /content/data --pad-mode reflect"
S = (W + " --aug strong --mixup 0.8 --drop-path 0.1 --frac 0.1 --steps 10530 --eval-every 250 "
     "--save-weights")
NEW = ("E02en", "E02e14", "E07c", "E02er", "E02et")
weak = [f"run 900 {W} --variant {v} --seed {s} --frac 0.1 --steps 2500 --eval-every 250 "
        f"--out {D}/weak/{v}_f0.10_st2500_s{s} --ckpt /content/ckpt/{v}a{s}"
        for s in (0, 1, 2) for v in NEW]
strong = [f"run 1800 {S} --variant {v} --seed {s} --out {D}/strong/{v}_f0.10_st10530_s{s} "
          f"--ckpt /content/ckpt/{v}s{s}" for s in (3, 4, 5) for v in NEW]
full = [f"run 1200 {W} --variant E02e --seed {s} --frac 1.0 --epochs 30 "
        f"--out {D}/weak/E02e_f1.00_ep30_s{s} --ckpt /content/ckpt/E02eb{s}" for s in (0, 1, 2)]
C = "--c-dir /content/CIFAR-100-C --data /content/data"

launch("why", "\n".join([
    "environment why",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    "mkdir -p /content/models && tar xf /content/models_strong_more.tar -C /content/models "
    "&& tar xf /content/models_ctrl.tar -C /content/models || exit 1",
    f"(curl -sSL --fail -o /content/c100c.tar '{URL}' && echo '{MD5}  /content/c100c.tar' | md5sum -c - "
    "&& tar xf /content/c100c.tar -C /content && rm -f /content/c100c.tar && touch /content/c_ready) "
    "> results/download_c.log 2>&1 &",
    *weak,
    "for i in $(seq 1 120); do [ -e /content/c_ready ] && break; sleep 15; done",
    "[ -e /content/c_ready ] || { echo 'CIFAR-100-C not ready' >> $LOG; exit 1; }",
    f"run 2400 python -u -m shitvit.swap2 --models '/content/models/**/model.pt' {C} --out results/swap2",
    *strong,
    *full,
    f"run 2400 python -u -m shitvit.corrupt --models '{D}/strong/**/model.pt' {C} --out results/corrupt_why",
    f"run 2400 python -u -m shitvit.swap2 --models '{D}/strong/E02e[n1]*/model.pt' {C} --out results/swap2_new",
]) + "\n")
