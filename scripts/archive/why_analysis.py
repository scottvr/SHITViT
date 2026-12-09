# ARCHIVED 2026-12-09: analysis behind SHITViT.md §19.21 (the §19.20 session: E02er/E02et/E02en/
# E02e14/E07c, E02e at 100%, evidence swap on E14/E02e/E02en/E02e14).
# Usage: .venv/bin/python scripts/archive/why_analysis.py
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from shitvit.corrupt import STANDARD
RC = 'results/colab'
V = {}
for cfg in glob.glob(RC + '/**/config.json', recursive=True):
    c = json.load(open(cfg))['args']; d = os.path.dirname(cfg)
    if not os.path.exists(d + '/summary.json') or c.get('pad_mode') != 'reflect':
        continue
    key = (c.get('aug', 'weak'), c['frac'], c.get('steps'), c.get('epochs'))
    proto = {('weak', 0.1, 2500, None): 'weak', ('strong', 0.1, 10530, None): 'strong',
             ('weak', 1.0, None, 30): 'full'}.get(key)
    if proto is None:
        continue
    k = (c['variant'], proto, c['seed']); v = json.load(open(d + '/summary.json'))['final']['val_top1'] * 100
    assert k not in V or abs(V[k] - v) < 1e-9, ('conflicting duplicate', k)
    V[k] = v
SEEDS = {'weak': (0, 1, 2), 'strong': (3, 4, 5), 'full': (0, 1, 2)}
ALL = ('E00', 'E02', 'E02e', 'E02er', 'E02et', 'E02en', 'E02e14', 'E07c', 'E14', 'E14m')
print('== validation top-1 (mean over 3 seeds)')
for p, ss in SEEDS.items():
    print(p, {v: round(np.mean([V[(v, p, s)] for s in ss]), 2) for v in ALL if all((v, p, s) in V for s in ss)})
def pair(a, b, p):
    d = np.array([V[(a, p, s)] - V[(b, p, s)] for s in SEEDS[p]]); return f'{d.mean():+.2f} ({" ".join(f"{x:+.2f}" for x in d)})'
for p in ('weak', 'strong'):
    print(p)
    for a, b in (('E02er', 'E02e'), ('E07c', 'E02e'), ('E02et', 'E02e'), ('E02en', 'E02e'), ('E02e14', 'E02e'),
                 ('E07c', 'E00'), ('E02en', 'E00'), ('E07c', 'E02en')):
        print(f'  {a}-{b}: {pair(a, b, p)}')
print('full: E02e-E00', pair('E02e', 'E00', 'full'), ' E02e-E02', pair('E02e', 'E02', 'full'))
C = {}
for f in (glob.glob(RC + '/2026-12-08-corrupt-t4/**/corrupt.json', recursive=True) +
          glob.glob(RC + '/2026-12-08-e14-t4/corrupt_e14/*/corrupt.json') +
          glob.glob(RC + '/2026-12-09-ctrl14-t4/corrupt_ctrl14/*/corrupt.json') +
          glob.glob(RC + '/2026-12-09-why-t4/corrupt_why/*/corrupt.json')):
    r = json.load(open(f)); C.setdefault((r['variant'], r['seed']), r)
S = (3, 4, 5)
def mc(v, s, names=STANDARD): return 100 * np.mean([np.mean(C[(v, s)]['top1'][n]) for n in names])
def cl(v, s): return 100 * C[(v, s)]['clean_top1']
groups = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
          'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
          'weather': ['snow', 'frost', 'fog', 'spatter'],
          'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
print('\n== test / CIFAR-100-C, strong, seeds 3-5')
print('%-7s %6s %6s %8s %8s %8s  %s' % ('', 'clean', 'mCorr', 'cleanG', 'corrG', 'beyond', 'groups beyond clean'))
for v in ('E00', 'E02', 'E02e', 'E02er', 'E02et', 'E02en', 'E02e14', 'E07c', 'E14', 'E14m'):
    cg = np.array([cl(v, s) - cl('E00', s) for s in S]); kg = np.array([mc(v, s) - mc('E00', s) for s in S])
    gb = {g: round(np.mean([(mc(v, s, n) - mc('E00', s, n)) - (cl(v, s) - cl('E00', s)) for s in S]), 1) for g, n in groups.items()}
    print('%-7s %6.2f %6.2f %+8.2f %+8.2f %+8.2f  %s  per-seed beyond %s' % (v, np.mean([cl(v, s) for s in S]), np.mean([mc(v, s) for s in S]),
          cg.mean(), kg.mean(), (kg - cg).mean(), gb, ' '.join(f'{x:+.2f}' for x in kg - cg)))
print('\n== evidence swap (noise+blur, mean over severities); R = clean - X, D = clean - C')
W = {}
for f in glob.glob(RC + '/2026-12-09-why-t4/swap2*/*/swap2.json'):
    r = json.load(open(f)); W[(r['variant'], r['seed'])] = r
NB = groups['noise'] + groups['blur']
for v in ('E14', 'E02e', 'E02en', 'E02e14'):
    rows = []
    for s in S:
        r = W[(v, s)]; c = 100 * r['clean']
        g = lambda k: 100 * np.mean([np.mean(r['top1'][n][k]) for n in NB])
        rows.append((c, cl(v, s), c - 100 * r['X'], c - g('C'), c - g('A'), c - g('B'),
                     c - g('Crel') if r['has_energy'] else np.nan))
    a = np.array(rows).mean(0)
    print(f'{v:7s} clean {a[0]:.2f} (corrupt.json {a[1]:.2f}) R {a[2]:.1f}  drops: A {a[4]:.1f} B {a[5]:.1f} C {a[3]:.1f} Crel {a[6]:.1f}'
          f' | D/R {a[3]/a[2]:.2f}  Crel recovers {(a[3]-a[6])/a[3]:.0%} of C')
