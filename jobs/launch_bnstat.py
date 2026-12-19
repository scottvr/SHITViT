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
    f"run 1500 sh -c \"curl -sSL --fail -o /content/c100c.tar '{URL}' && echo '{MD5}  /content/c100c.tar' "
    "| md5sum -c - && tar xf /content/c100c.tar -C /content && rm -f /content/c100c.tar\" || exit 1",
    f"run 2400 python -u -m shitvit.corrupt --models {M} {C} --bn-eval image --out results/corrupt_bn_image",
    f"run 2400 python -u -m shitvit.corrupt --models {M} {C} --bn-eval batch --out results/corrupt_bn_batch",
]) + "\n")
