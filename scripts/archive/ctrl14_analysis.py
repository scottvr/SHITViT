# ARCHIVED 2026-12-09: analysis behind SHITViT.md §19.19 (E02e, E14m, E14r strong, E02 swap test).
# Reads the 2026-12-08-{strong-t4,strong-more-t4,corrupt-t4,e14-t4} and 2026-12-09-ctrl14-t4 sets.
# Usage: .venv/bin/python scripts/archive/ctrl14_analysis.py
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from shitvit.corrupt import STANDARD, EXTRA
RC = 'results/colab'

def final(path):
    return json.load(open(path))['final']['val_top1'] * 100

# validation top-1 by (variant, recipe, seed); configs read from each run's config.json
V = {}
for cfg in glob.glob(RC + '/**/config.json', recursive=True):
    c = json.load(open(cfg))['args']; d = os.path.dirname(cfg)
    if not os.path.exists(d + '/summary.json') or c.get('frac') != 0.1:
        continue
    if c.get('pad_mode') != 'reflect':
        continue
    rec = c.get('aug', 'weak'); st = c.get('steps')
    if (rec, st) not in (('weak', 2500), ('strong', 10530)):
        continue
    k = (c['variant'], rec, c['seed']); v = final(d + '/summary.json')
    assert k not in V or abs(V[k] - v) < 1e-9, ('conflicting duplicate run', k, V[k], v)
    V[k] = v

def pair(a, b, rec, seeds):
    d = np.array([V[(a, rec, s)] - V[(b, rec, s)] for s in seeds])
    return d.mean(), d
print('== validation top-1, 10% data')
for rec, seeds in (('weak', (0, 1, 2)), ('strong', (3, 4, 5))):
    print(rec, {v: round(np.mean([V[(v, rec, s)] for s in seeds]), 2) for v in
                ('E00', 'E02', 'E02e', 'E14', 'E14m', 'E14r', 'E14g') if all((v, rec, s) in V for s in seeds)})
    for a, b in (('E02e', 'E00'), ('E02e', 'E02'), ('E14', 'E02e'), ('E14m', 'E00'), ('E14', 'E14m'),
                 ('E14m', 'E02'), ('E14', 'E14r'), ('E14r', 'E00')):
        if all((x, rec, s) in V for x in (a, b) for s in seeds):
            m, d = pair(a, b, rec, seeds)
            print(f'  {a}-{b}: {m:+.2f}  ({" ".join(f"{x:+.2f}" for x in d)})')

# corruption: E00/E02 (corrupt-t4), E14/E14g (e14), new (ctrl14)
C = {}
for f in (glob.glob(RC + '/2026-12-08-corrupt-t4/**/corrupt.json', recursive=True) +
          glob.glob(RC + '/2026-12-08-e14-t4/corrupt_e14/*/corrupt.json') +
          glob.glob(RC + '/2026-12-09-ctrl14-t4/corrupt_ctrl14/*/corrupt.json')):
    r = json.load(open(f)); C.setdefault((r['variant'], r['seed']), r)
S = (3, 4, 5)
def mc(v, s, names=STANDARD): return 100 * np.mean([np.mean(C[(v, s)]['top1'][n]) for n in names])
def cl(v, s): return 100 * C[(v, s)]['clean_top1']
print('\n== test set and CIFAR-100-C (strong, seeds 3-5), vs E00')
print('%-5s %7s %10s %10s %12s' % ('', 'clean', 'clean gain', 'corr gain', 'beyond clean'))
for v in ('E00', 'E02', 'E02e', 'E14', 'E14m', 'E14r', 'E14g'):
    cg = np.array([cl(v, s) - cl('E00', s) for s in S]); kg = np.array([mc(v, s) - mc('E00', s) for s in S])
    print('%-5s %7.2f %+10.2f %+10.2f %+12.2f  per seed %s' % (v, np.mean([cl(v, s) for s in S]), cg.mean(),
          kg.mean(), (kg - cg).mean(), ' '.join(f'{x:+.2f}' for x in kg - cg)))
groups = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
          'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
          'weather': ['snow', 'frost', 'fog', 'spatter'],
          'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
print('beyond clean by group, vs E00')
for v in ('E02', 'E02e', 'E14', 'E14m', 'E14r'):
    print(' ', v, {g: round(np.mean([(mc(v, s, n) - mc('E00', s, n)) - (cl(v, s) - cl('E00', s)) for s in S]), 2)
                   for g, n in groups.items()})

# swap test
print('\n== E02 channel swap (seeds 3-5); accuracies in %, mean over severities and group')
W = {json.load(open(f))['seed']: json.load(open(f)) for f in glob.glob(RC + '/2026-12-09-ctrl14-t4/swap/*/swap.json')}
for s in S:
    print(f'  s{s} clean {100*W[s]["clean"]:.2f} (corrupt.json {cl("E02", s):.2f})  clean_d0 {100*W[s]["clean_d0"]:.2f}'
          f'  A-vs-corrupt.json max |diff| over corruptions '
          f'{max(abs(100*np.mean(W[s]["top1"][n]["A"]) - 100*np.mean(C[("E02", s)]["top1"][n])) for n in W[s]["top1"]):.2f}')
for g, names in groups.items():
    row = {}
    for k in ('A', 'B', 'C', 'Cm', 'Cd'):
        row[k] = np.mean([100 * np.mean(W[s]['top1'][n][k]) for s in S for n in names])
    e00 = np.mean([mc('E00', s, names) for s in S]); e02c = np.mean([100 * W[s]['clean'] for s in S])
    e00c = np.mean([cl('E00', s) for s in S]); gain = e02c - e00c
    bA = row['A'] - e00 - gain; bB = row['B'] - e00 - gain
    dA, dC, dCm, dCd = (e02c - row[k] for k in ('A', 'C', 'Cm', 'Cd'))
    print(f'  {g:8s} E02 clean {e02c:.1f} | A {row["A"]:.1f} B {row["B"]:.1f} C {row["C"]:.1f} Cm {row["Cm"]:.1f} '
          f'Cd {row["Cd"]:.1f} | E00 corr {e00:.1f} | beyond-clean A {bA:+.2f} B {bB:+.2f} | '
          f'drops A {dA:.1f} C {dC:.1f} Cm {dCm:.1f} Cd {dCd:.1f}  C/A {dC/dA:.2f} Cd/C {dCd/dC:.2f} Cm/C {dCm/dC:.2f}')
