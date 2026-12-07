"""Stage 1a: seed-to-seed spread of the E00 baseline (SHITViT.md §19.2.1), 3 seeds, at
  100% data, 30 epochs (10,530 steps)
  10% data, matched steps (10,530 steps; evaluated every 351 steps = one 100%-data pass)
  10% data, fixed 30 epochs (1,050 steps)
so both low-data protocols are on record."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

launch("seedvar", r'''
environment seedvar
run 600 python -u -c "from shitvit.data import load_cifar100 as L, content_digest as D; [print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]" || exit 1
T="python -u -m shitvit.train --variant E00 --data /content/data"
for s in 0 1 2; do
  run 1500 $T --seed $s --frac 1.0 --epochs 30 --out results/stage1/seedvar/E00_f1.00_ep30_s$s --ckpt /content/ckpt/a$s
  run 1500 $T --seed $s --frac 0.1 --steps 10530 --eval-every 351 --out results/stage1/seedvar/E00_f0.10_st10530_s$s --ckpt /content/ckpt/b$s
  run 600  $T --seed $s --frac 0.1 --epochs 30 --out results/stage1/seedvar/E00_f0.10_ep30_s$s --ckpt /content/ckpt/c$s
done
''')
