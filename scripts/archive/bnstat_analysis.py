# ARCHIVED 2026-12-19: analysis behind SHITViT.md §19.25 results (BatchNorm models evaluated with
# per-image and per-batch statistics; results/colab/2026-12-19-bnstat-t4).
# Usage: .venv/bin/python scripts/archive/bnstat_analysis.py
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from shitvit.corrupt import STANDARD
RC = 'results/colab'
C = {}
for f in glob.glob(RC + '/**/corrupt.json', recursive=True):
    r = json.load(open(f)); C.setdefault((r['variant'], r.get('bn_eval', 'running'), r['seed']), r)
S = (3, 4, 5)
groups = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
          'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
          'weather': ['snow', 'frost', 'fog', 'spatter'],
          'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
def mc(k, s, names=STANDARD): return 100 * np.mean([np.mean(C[k + (s,)]['top1'][n]) for n in names])
def cl(k, s): return 100 * C[k + (s,)]['clean_top1']
E0 = ('E00', 'running')
for v in ('E07c', 'E02et'):
    for mode in ('running', 'image', 'batch'):
        k = (v, mode)
        cg = np.array([cl(k, s) - cl(E0, s) for s in S]); kg = np.array([mc(k, s) - mc(E0, s) for s in S])
        gb = {g: round(np.mean([(mc(k, s, n) - mc(E0, s, n)) - (cl(k, s) - cl(E0, s)) for s in S]), 1) for g, n in groups.items()}
        print('%-6s %-8s clean %6.2f (%s) mCorr %6.2f cleanG %+6.2f corrG %+6.2f beyond %+6.2f (%s) %s' % (
            v, mode, np.mean([cl(k, s) for s in S]), ' '.join(f'{cl(k, s):.2f}' for s in S), np.mean([mc(k, s) for s in S]),
            cg.mean(), kg.mean(), (kg - cg).mean(), ' '.join(f'{x:+.2f}' for x in kg - cg), gb))
for k in (('E02en', 'running'), ('E07ci', 'running')):
    print(k[0], 'clean %.2f mCorr %.2f' % (np.mean([cl(k, s) for s in S]), np.mean([mc(k, s) for s in S])))
