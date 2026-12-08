# ARCHIVED 2026-12-08 (scratch). Does the strong recipe shift training inputs away from evaluation
# inputs more for filter channels than for RGB? Ratio of per-channel SD (augmented / unaugmented)
# on 5,000 CIFAR-100 training images, for RGB pixels and for the standardised filter responses.
# Result recorded in SHITViT.md §19.7. Needs the local cache in work/cdata.
import torch
from shitvit.data import load_cifar100, augment, augment_strong
from shitvit.kernels import ResponseBank, analytical_bank
torch.set_num_threads(4)
x, _ = load_cifar100("work/cdata", True)
x = x[:5000].float() / 255
bank = ResponseBank(*analytical_bank()); bank.fit_stats(x)
g = lambda: torch.Generator().manual_seed(0)
sets = {"reflect": augment(x, g()), "resample": augment_strong(x, g(), resample=True),
        "strong": augment_strong(x, g())}
sd = lambda t: t.transpose(0, 1).flatten(1).std(1)
with torch.no_grad():
    base_rgb, base_f = sd(x), sd(bank(x))
    for k, v in sets.items():
        r = sd(v) / base_rgb
        f = sd(bank(v)) / base_f
        print(f"{k:8s} RGB " + " ".join(f"{t:.2f}" for t in r) + " | " +
              " ".join(f"{n}={t:.2f}" for n, t in zip(bank.names, f)))
