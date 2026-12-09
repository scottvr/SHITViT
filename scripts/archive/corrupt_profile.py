# ARCHIVED 2026-12-08: per-corruption profile behind SHITViT.md §19.14 (H2/H8).
# Paired E02 - E00 differences (seeds 3-5) in clean test top-1, mean corruption top-1 (15 standard),
# per corruption (mean over severities), per group and per severity.
# Usage: .venv/bin/python scripts/archive/corrupt_profile.py [results/colab/2026-12-08-corrupt-t4/corrupt]
import json, sys, glob, os
sys.path.insert(0, os.getcwd())
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/colab/2026-12-08-corrupt-t4/corrupt'
R = {}
for f in glob.glob(D + '/*/corrupt.json'):
    r = json.load(open(f)); R[(r['variant'], r['seed'])] = r
seeds = sorted({s for _, s in R})
def diff(fn): return np.array([100 * (fn(R[('E02', s)]) - fn(R[('E00', s)])) for s in seeds])
def show(name, d, base=None):
    b = '' if base is None else '  E00 %.1f' % base
    print('%-18s %+6.2f  (%s)%s' % (name, d.mean(), ' '.join('%+.2f' % x for x in d), b))
show('clean', diff(lambda r: r['clean_top1']), 100 * np.mean([R[('E00', s)]['clean_top1'] for s in seeds]))
show('mean corruption', diff(lambda r: r['mean_corruption_top1']), 100 * np.mean([R[('E00', s)]['mean_corruption_top1'] for s in seeds]))
show('extra 4', diff(lambda r: r['mean_extra_top1']))
g = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
     'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
     'weather': ['snow', 'frost', 'fog', 'spatter'],
     'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
for grp, names in g.items():
    print('--', grp)
    for n in names:
        show(n, diff(lambda r: np.mean(r['top1'][n])), 100 * np.mean([np.mean(R[('E00', s)]['top1'][n]) for s in seeds]))
print('-- by severity (15 standard)')
from shitvit.corrupt import STANDARD
for sev in range(5):
    show('severity %d' % (sev + 1), diff(lambda r: np.mean([r['top1'][n][sev] for n in STANDARD])))
