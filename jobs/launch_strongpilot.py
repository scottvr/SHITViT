"""Strong-recipe pilot (SHITViT.md §19.7 item 3): E00 only, seed 0, with the edge-free strong
augmentation (data.augment_strong), mixup 0.8 and stochastic depth 0.1.
  10% data, 10,530 steps, eval every 250: the curve from which the strong arm's 10% budget is
            chosen (stronger augmentation should move the plateau later than 2,500 steps);
  100% data, 30 epochs: does the recipe help or hurt E00 at this schedule length.
No other variant runs under this recipe until the budget is fixed."""

import sys

sys.path.insert(0, "/content")
from launch_common import launch

launch("strongpilot", r'''
environment strongpilot
run 600 python -u -c "from shitvit.data import load_cifar100 as L, content_digest as D; [print('cifar', s, D(*L('/content/data', s == 'train'))) for s in ('train', 'test')]" || exit 1
T="python -u -m shitvit.train --variant E00 --seed 0 --data /content/data --aug strong --mixup 0.8 --drop-path 0.1"
run 1500 $T --frac 0.1 --steps 10530 --eval-every 250 --out results/strong/pilot/E00_f0.10_st10530_s0 --ckpt /content/ckpt/p1
run 1200 $T --frac 1.0 --epochs 30 --out results/strong/pilot/E00_f1.00_ep30_s0 --ckpt /content/ckpt/p2
''')
