# ARCHIVED 2026-12-08 (scratch). Measures how often each filter channel gives a response beyond
# 6 SD (stats fitted on unaugmented images) under: no augmentation, zero-pad crop, reflect-pad crop,
# and the strong recipe. Produced the tables in SHITViT.md §19.4 and §19.7. Needs the local CIFAR
# cache in work/cdata. Run: PYTHONPATH=. .venv/bin/python scripts/archive/edge_outliers.py

import torch
from shitvit.data import load_cifar100, augment, augment_strong
from shitvit.kernels import ResponseBank, analytical_bank
torch.manual_seed(0)
x, _ = load_cifar100("work/cdata", True)
x = x[:5000].float() / 255
bank = ResponseBank(*analytical_bank()); bank.fit_stats(x)
g = lambda: torch.Generator().manual_seed(0)
sets = {"none": x, "zero": augment(x, g(), pad_mode="zero"), "reflect": augment(x, g()),
        "resample": augment_strong(x, g(), resample=True), "strong": augment_strong(x, g())}
with torch.no_grad():
    fr = {k: (bank(v).abs() > 6).float().mean((0, 2, 3)) for k, v in sets.items()}
print("| Kernel | " + " | ".join(sets) + " |")
for i, n in enumerate(bank.names):
    print(f"| {n} | " + " | ".join(f"{1e4*fr[k][i]:.1f}e-4" for k in sets) + " |")
