"""§19.25: the trained BatchNorm models (E07c, E02et; strong recipe, seeds 3-5) evaluated on
the clean test set and CIFAR-100-C with per-image ("image") and per-batch ("batch") statistics
in place of BatchNorm's running statistics. No training. Needs EXTRA=work/models_bnstat.tar."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
C = "--c-dir /content/CIFAR-100-C --data /content/data"
M = "'/content/models/**/model.pt'"
launch("bnstat", "\n".join([
    "environment bnstat",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    "mkdir -p /content/models && tar xf /content/models_bnstat.tar -C /content/models || exit 1",
    # In the background with a wait loop, as in earlier jobs: a silent curl as a run step trips the
    # 900 s stall watchdog (the first attempt, 2026-12-19, was killed that way).
    f"(curl -sSL --fail -o /content/c100c.tar '{URL}' && echo '{MD5}  /content/c100c.tar' | md5sum -c - "
    "&& tar xf /content/c100c.tar -C /content && rm -f /content/c100c.tar && touch /content/c_ready) "
    "> results/download_c.log 2>&1 &",
    "for i in $(seq 1 160); do [ -e /content/c_ready ] && break; sleep 15; done",
    "[ -e /content/c_ready ] || { echo 'CIFAR-100-C not ready' >> $LOG; exit 1; }",
    f"run 2400 python -u -m shitvit.corrupt --models {M} {C} --bn-eval image --out results/corrupt_bn_image",
    f"run 2400 python -u -m shitvit.corrupt --models {M} {C} --bn-eval batch --out results/corrupt_bn_batch",
]) + "\n")
