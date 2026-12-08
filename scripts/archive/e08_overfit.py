# ARCHIVED 2026-12-08 (scratch, 2026-12-07). Why E08 overfits a 16-image batch slowly: compares
# E08 (shared projection, provenance only from a small-init type embedding) with the same per-kernel
# tokens through separate projections, and with E03, at two learning rates. Basis of §19.2.8.

import torch, sys
from torch.nn import functional as F
from shitvit.variants import build
from shitvit.tokenizers import HeteroTokenizer
from shitvit.kernels import ResponseBank, analytical_bank
torch.set_num_threads(4)
def run(name, m, lr, steps=100):
    torch.manual_seed(0); x, y = torch.rand(16,3,32,32), torch.arange(16)
    m.tokenizer.fit(x); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0); L=[]
    for i in range(steps):
        loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
    tn = m.tokenizer(x); print(f"{name:28s} lr={lr:g} loss@25/50/100 {L[24]:.2f} {L[49]:.2f} {L[-1]:.3f} | tok std {tn.std():.3f}", flush=True)
run("E08 shared", build("E08",0,dim=64,depth=2,heads=4), 2e-3)
run("E08 shared", build("E08",0,dim=64,depth=2,heads=4), 5e-4)
m = build("E08",0,dim=64,depth=2,heads=4)
m.tokenizer = HeteroTokenizer(ResponseBank(*analytical_bank()), 64, 32, 4, grouping="kernel", shared_proj=False)
run("E08 separate projs", m, 2e-3)
run("E03", build("E03",0,dim=64,depth=2,heads=4), 2e-3)
