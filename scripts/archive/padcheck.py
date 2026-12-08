# ARCHIVED 2026-12-08 (scratch, 2026-12-07). First measurement of the zero-padding artefact:
# 99.9th-percentile |response| and fraction beyond 6 SD per kernel, zero-pad vs reflect-pad crops.
# Superseded by edge_outliers.py (augment() now has pad_mode, so its local aug_reflect is redundant).
# Note: written when augment() zero-padded by default; today augment() reflects, so the "zero-pad"
# column would now show reflect unless you pass pad_mode="zero".

import torch
from shitvit.data import load_cifar100, augment
from shitvit.kernels import ResponseBank, analytical_bank
torch.manual_seed(0); torch.set_num_threads(4)
x, _ = load_cifar100('work/cdata2', True)
x = x[:5000].float() / 255
bank = ResponseBank(*analytical_bank()); bank.fit_stats(x)
def aug_reflect(x, g, pad=4):
    b = x.shape[0]; xp = torch.nn.functional.pad(x, (pad,)*4, mode='reflect')
    oy = torch.randint(0, 9, (b,), generator=g); ox = torch.randint(0, 9, (b,), generator=g)
    return torch.stack([xp[i, :, oy[i]:oy[i]+32, ox[i]:ox[i]+32] for i in range(b)])
with torch.no_grad():
    r0 = bank(x); rz = bank(augment(x, torch.Generator().manual_seed(1))); rr = bank(aug_reflect(x, torch.Generator().manual_seed(1)))
q = lambda r: r.abs().flatten(1).transpose(0,1).reshape(9,-1) if False else r.abs().transpose(0,1).reshape(9,-1)
print(f"{'kernel':10s} {'p99.9 orig':>10s} {'zero-pad':>9s} {'reflect':>8s} | {'frac|r|>6 orig':>14s} {'zero':>8s} {'refl':>8s}")
for i, n in enumerate(bank.names):
    a, b, c = q(r0)[i], q(rz)[i], q(rr)[i]
    p = lambda t: torch.quantile(t[torch.randperm(len(t))[:2_000_000]], 0.999).item()
    f = lambda t: (t > 6).float().mean().item() * 1e4
    print(f"{n:10s} {p(a):10.2f} {p(b):9.2f} {p(c):8.2f} | {f(a):11.1f}e-4 {f(b):6.1f}e-4 {f(c):6.1f}e-4")
