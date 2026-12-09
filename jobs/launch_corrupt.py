"""Corruption robustness check (SHITViT.md §19.13): the six saved strong-recipe models (E00/E02,
seeds 3-5) on the official clean test set and all CIFAR-100-C corruptions, severities 1-5.
Needs EXTRA=work/models_strong_more.tar (built from results/colab/2026-12-08-strong-more-t4).
CIFAR-100-C is downloaded on the VM from Zenodo and checked against Zenodo's md5."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

URL = "https://zenodo.org/api/records/3555552/files/CIFAR-100-C.tar/content"
MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
launch("corrupt", "\n".join([
    "environment corrupt",
    "run 600 python -u -c \"from shitvit.data import load_cifar100 as L, content_digest as D; "
    "[print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]\" || exit 1",
    "mkdir -p /content/models && tar xf /content/models_strong_more.tar -C /content/models || exit 1",
    "STALL=2700   # the download writes nothing to the log until it ends",
    f"run 2400 curl -sSL --fail -o /content/c100c.tar '{URL}' || exit 1",
    f"run 300 sh -c \"echo '{MD5}  /content/c100c.tar' | md5sum -c -\" || exit 1",
    "run 600 tar xf /content/c100c.tar -C /content || exit 1",
    "rm -f /content/c100c.tar; ls /content/CIFAR-100-C",
    "run 1800 python -u -m shitvit.corrupt --models '/content/models/**/model.pt' "
    "--c-dir /content/CIFAR-100-C --data /content/data --out results/corrupt",
]) + "\n")
