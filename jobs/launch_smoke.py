"""Tooling smoke test: unpack the bundle, record the environment, run a tiny torch step on the
available device, write results/smoke.json. Proves the create/copy/launch/poll/collect/stop path."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

launch("smoke", r'''
environment smoke
run 300 python -u -c "
import json, time, torch, shitvit
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
t = time.time(); x = torch.randn(512, 512, device=dev)
for _ in range(20): x = torch.tanh(x @ x / 512)
if dev == 'cuda': torch.cuda.synchronize()
out = dict(device=dev, torch=torch.__version__, shitvit=shitvit.__version__, secs=round(time.time() - t, 3), finite=bool(torch.isfinite(x).all()))
print(out); json.dump(out, open('results/smoke.json', 'w'))
"
''')
