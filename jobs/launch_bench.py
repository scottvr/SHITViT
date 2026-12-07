"""Stage 0b: throughput / peak memory per variant (300 steps at 100% data, batch 128, default
precision for the GPU) and a short real-data learning check for E00 (5 epochs). CIFAR-100 comes
from the Hugging Face mirror into /content/data."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

launch("bench", r'''
environment bench
# Data first; abort the whole job if it fails (2026-12-07: a slow download otherwise made
# every later step re-try it and run into its own cap).
run 600 python -u -c "from shitvit.data import load_cifar100 as L, content_digest as D; [print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]" || exit 1
for v in E00 E02 E03 E04 E05 E08 E09; do
  run 900 python -u -m shitvit.train --variant $v --steps 300 --eval-every 300 --data /content/data --out results/bench/$v
done
run 1800 python -u -m shitvit.train --variant E00 --epochs 5 --data /content/data --out results/learn/E00_5ep
''')
