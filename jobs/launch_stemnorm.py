"""§19.22: normalisation inside the learned conv stem (E07c0, E07ci, E07cn) and the stem
level-shift check. Needs EXTRA=work/models_e07c.tar (E07c seeds 3-5)."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
D = "results/stemnorm"
W = "python -u -m shitvit.train --data /content/data --pad-mode reflect"
S = (W + " --aug strong --mixup 0.8 --drop-path 0.1 --frac 0.1 --steps 10530 --eval-every 250 "
     "--save-weights")
NEW = ("E07cn", "E07ci", "E07c0")
weak = [f"run 900 {W} --variant {v} --seed {s} --frac 0.1 --steps 2500 --eval-every 250 "
        f"--out {D}/weak/{v}_f0.10_st2500_s{s} --ckpt /content/ckpt/{v}a{s}" for s in (0, 1, 2) for v in NEW]
strong = [f"run 1800 {S} --variant {v} --seed {s} --out {D}/strong/{v}_f0.10_st10530_s{s} "
          f"--ckpt /content/ckpt/{v}s{s}" for s in (3, 4, 5) for v in NEW]
C = "--c-dir /content/CIFAR-100-C --data /content/data"
launch("stemnorm", "\n".join([
    "environment stemnorm",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    "mkdir -p /content/models && tar xf /content/models_e07c.tar -C /content/models || exit 1",
    f"(curl -sSL --fail -o /content/c100c.tar '{URL}' && echo '{MD5}  /content/c100c.tar' | md5sum -c - "
    "&& tar xf /content/c100c.tar -C /content && rm -f /content/c100c.tar && touch /content/c_ready) "
    "> results/download_c.log 2>&1 &",
    *weak,
    *strong,
    "for i in $(seq 1 120); do [ -e /content/c_ready ] && break; sleep 15; done",
    "[ -e /content/c_ready ] || { echo 'CIFAR-100-C not ready' >> $LOG; exit 1; }",
    f"run 2400 python -u -m shitvit.corrupt --models '{D}/strong/**/model.pt' {C} --out results/corrupt_stemnorm",
    f"run 2400 python -u -m shitvit.stemrel --models '/content/models/**/E07c_*/model.pt' "
    f"'{D}/strong/E07c0_*/model.pt' {C} --out results/stemrel",
]) + "\n")
