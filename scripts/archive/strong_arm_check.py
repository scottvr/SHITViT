# ARCHIVED 2026-12-08: one-off check of the strong-recipe arm (SHITViT.md §19.11).
# Prints mean validation curves per variant, paired differences on the mean of the
# last 5 evals (to see whether one seed's final point drives the mean), and a
# per-example McNemar-style count (E02 right/E00 wrong vs the reverse) from val_preds.npz.
# Usage: .venv/bin/python scripts/archive/strong_arm_check.py
import glob, json, os, collections
import numpy as np
ARM = 'results/colab/2026-12-08-strong-t4/strong/f010'
PILOT = 'results/colab/2026-12-08-strongpilot-t4/strong/pilot/E00_f0.10_st10530_s0'
runs = {}
for r in sorted(glob.glob(ARM + '/*')) + [PILOT]:
    v, _, _, s = os.path.basename(r).split('_'); runs[(v, int(s[1:]))] = r
def curve(r):
    out = {}
    for l in open(glob.glob(r + '/metrics*.jsonl')[0]):
        x = json.loads(l)
        if 'val_top1' in x: out[x['step']] = 100 * x['val_top1']
    return out
C = {k: curve(r) for k, r in runs.items()}
V = sorted({v for v, _ in runs}); S = (1000, 2500, 5000, 7500, 9000, 10530)
print('mean curves'); print('step', *S)
for v in V:
    print(v, *('%.1f' % np.mean([C[(v, s)][t] for s in range(3)]) for t in S))
def last5(c): return np.mean([c[t] for t in sorted(c)[-5:]])
print('\npaired diffs, final point vs mean of last 5 evals')
for a, b in (('E02', 'E00'), ('E02r', 'E00'), ('E03', 'E00'), ('E03', 'E02'), ('E02r', 'E02')):
    f = [C[(a, s)][10530] - C[(b, s)][10530] for s in range(3)]
    l = [last5(C[(a, s)]) - last5(C[(b, s)]) for s in range(3)]
    print('%s-%s final %+.2f (%s)  last5 %+.2f (%s)' % (a, b, np.mean(f), ' '.join('%+.2f' % x for x in f),
          np.mean(l), ' '.join('%+.2f' % x for x in l)))
print('\nper-example, E02 vs E00 (top-1 correct)')
for s in range(3):
    p = [np.load(runs[(v, s)] + '/val_preds.npz') for v in ('E02', 'E00')]
    assert (p[0]['label'] == p[1]['label']).all()
    c = [q['top5'][:, 0] == q['label'] for q in p]
    print('seed %d: E02 only %d, E00 only %d, net %+d of %d' % (s, (c[0] & ~c[1]).sum(), (~c[0] & c[1]).sum(),
          (c[0] & ~c[1]).sum() - (~c[0] & c[1]).sum(), len(c[0])))
