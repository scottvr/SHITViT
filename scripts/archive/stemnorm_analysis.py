# ARCHIVED 2026-12-13: analysis behind SHITViT.md §19.24 (the §19.22 stem-normalisation readings,
# from the lost 2026-12-09 session's E07c0/E07ci weak runs plus the 2026-12-13 rerun).
# The 2026-12-09 E07cn runs never trained (§19.23) and are excluded.
# Usage: .venv/bin/python scripts/archive/stemnorm_analysis.py
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from shitvit.corrupt import STANDARD
RC = 'results/colab'
V = {}
for cfg in glob.glob(RC + '/**/config.json', recursive=True):
    c = json.load(open(cfg))['args']; d = os.path.dirname(cfg)
    if not os.path.exists(d + '/summary.json') or c.get('pad_mode') != 'reflect' or '/smoke/' in d:
        continue
    if '2026-12-09-stemnorm-t4' in d and c['variant'] == 'E07cn':
        continue
    key = (c.get('aug', 'weak'), c['frac'], c.get('steps'), c.get('epochs'))
    proto = {('weak', 0.1, 2500, None): 'weak', ('strong', 0.1, 10530, None): 'strong'}.get(key)
    if proto is None:
        continue
    k = (c['variant'], proto, c['seed']); v = json.load(open(d + '/summary.json'))['final']['val_top1'] * 100
    assert k not in V or abs(V[k] - v) < 1e-9, ('conflicting duplicate', k, d)
    V[k] = v
SEEDS = {'weak': (0, 1, 2), 'strong': (3, 4, 5)}
ALL = ('E00', 'E02e', 'E02en', 'E07c', 'E07c0', 'E07ci', 'E07cn')
print('== validation top-1, 10% data (mean over 3 seeds)')
for p, ss in SEEDS.items():
    print(p, {v: round(np.mean([V[(v, p, s)] for s in ss]), 2) for v in ALL if all((v, p, s) in V for s in ss)})
def pair(a, b, p):
    d = np.array([V[(a, p, s)] - V[(b, p, s)] for s in SEEDS[p]]); return f'{d.mean():+.2f} ({" ".join(f"{x:+.2f}" for x in d)})'
for p in SEEDS:
    print(p)
    for a, b in (('E07c0', 'E07c'), ('E07ci', 'E07c'), ('E07cn', 'E07c'), ('E07cn', 'E07ci'), ('E07cn', 'E00'),
                 ('E07c0', 'E00'), ('E07ci', 'E00'), ('E07cn', 'E02en')):
        print(f'  {a}-{b}: {pair(a, b, p)}')
C = {}
for f in glob.glob(RC + '/**/corrupt.json', recursive=True):
    if '2026-12-09-stemnorm-t4' in f:
        continue
    r = json.load(open(f)); C.setdefault((r['variant'], r['seed']), r)
S = (3, 4, 5)
def mc(v, s, names=STANDARD): return 100 * np.mean([np.mean(C[(v, s)]['top1'][n]) for n in names])
def cl(v, s): return 100 * C[(v, s)]['clean_top1']
groups = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
          'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
          'weather': ['snow', 'frost', 'fog', 'spatter'],
          'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
print('\n== test / CIFAR-100-C, strong, seeds 3-5 (vs E00)')
for v in ('E00', 'E02en', 'E07c', 'E07c0', 'E07ci', 'E07cn'):
    cg = np.array([cl(v, s) - cl('E00', s) for s in S]); kg = np.array([mc(v, s) - mc('E00', s) for s in S])
    gb = {g: round(np.mean([(mc(v, s, n) - mc('E00', s, n)) - (cl(v, s) - cl('E00', s)) for s in S]), 1) for g, n in groups.items()}
    print('%-6s clean %6.2f mCorr %6.2f cleanG %+6.2f corrG %+6.2f beyond %+6.2f (%s) %s' % (
        v, np.mean([cl(v, s) for s in S]), np.mean([mc(v, s) for s in S]), cg.mean(), kg.mean(), (kg - cg).mean(),
        ' '.join(f'{x:+.2f}' for x in kg - cg), gb))
    if v != 'E00':
        print('       reload check max |val reloaded - recorded|:',
              max(abs(C[(v, s)]['val_top1_reloaded'] - C[(v, s)]['val_top1_recorded']) for s in S))
print('\n== stemrel: noise+blur drop from clean, A vs Arel (mean over severities)')
NB = groups['noise'] + groups['blur']
for v in ('E07c', 'E07c0'):
    rows = []
    for s in S:
        r = json.load(open(glob.glob(f'{RC}/2026-12-13-stemnorm2-t4/stemrel/{v}_f0.10_st10530_s{s}/stemrel.json')[0]))
        c = 100 * r['clean']; g = lambda k: 100 * np.mean([np.mean(r['top1'][n][k]) for n in NB])
        rows.append((c, cl(v, s), c - g('A'), c - g('Arel')))
    a = np.array(rows)
    rec = (a[:, 2] - a[:, 3]) / a[:, 2]
    print(f'{v:6s} clean {a[:,0].mean():.2f} (corrupt.json {a[:,1].mean():.2f}) drop A {a[:,2].mean():.1f} '
          f'Arel {a[:,3].mean():.1f}  recovers {(a[:,2].mean()-a[:,3].mean())/a[:,2].mean():.1%} (per seed {" ".join(f"{x:.0%}" for x in rec)})')
