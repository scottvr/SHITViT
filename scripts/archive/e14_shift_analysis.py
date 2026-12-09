# ARCHIVED 2026-12-08: analysis behind SHITViT.md §19.15 (filter-shift vs robustness) and the
# corruption part of §19.16 (E14). Reads the 2026-12-08-e14-t4 result set.
# Usage: .venv/bin/python scripts/archive/e14_shift_analysis.py
import glob, json, sys, os
import numpy as np
sys.path.insert(0, os.getcwd())
from shitvit.corrupt import STANDARD, EXTRA
R = 'results/colab/2026-12-08-e14-t4'
sh = json.load(open(R + '/shift/filter_shift.json'))
F, G = sh['names'][:9], sh['names'][9:]
C = {}
for f in glob.glob(R + '/corrupt_e14/*/corrupt.json'):
    r = json.load(open(f)); C[(r['variant'], r['seed'])] = r
seeds = (3, 4, 5)
def beyond(v, ref, n):
    return np.array([100 * ((np.mean(C[(v, s)]['top1'][n]) - np.mean(C[(ref, s)]['top1'][n]))
                     - (C[(v, s)]['clean_top1'] - C[(ref, s)]['clean_top1'])) for s in seeds])
def shift(n, chans, key='sd_ratio'):
    return np.mean([abs(np.log(sh[n][k][key][c])) for k in sh[n] for c in chans])
def b6(n, chans):
    return np.mean([sh[n][k]['beyond6'][c] for k in sh[n] for c in chans])
names = STANDARD + EXTRA
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spearman(a, b): return np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1]
ex = [shift(n, F) - shift(n, G) for n in names]
ex_b6 = [b6(n, F) - b6(n, G) for n in names]
gain = [beyond('E02', 'E00', n).mean() for n in names]
print('§19.15  Spearman(excess |log SD| shift, E02 beyond-clean gain) over %d corruptions: %+.2f' % (len(names), spearman(ex, gain)))
print('        Spearman(excess beyond-6SD fraction, same):                          %+.2f' % spearman(ex_b6, gain))
print('%-18s %8s %8s %8s  %s' % ('corruption', 'exSD', 'exB6', 'E02gain', 'E14gain(E14-E00 beyond clean)'))
for n, a, b, g in zip(names, ex, ex_b6, gain):
    print('%-18s %+8.3f %+8.4f %+8.2f  %+6.2f' % (n, a, b, g, beyond('E14', 'E00', n).mean()))
print('\n§19.16 corruption, paired over seeds 3-5')
for v, ref in (('E02', 'E00'), ('E14', 'E00'), ('E14g', 'E00'), ('E14', 'E02'), ('E14', 'E14g')):
    cl = np.array([100 * (C[(v, s)]['clean_top1'] - C[(ref, s)]['clean_top1']) for s in seeds])
    mc = np.array([100 * (C[(v, s)]['mean_corruption_top1'] - C[(ref, s)]['mean_corruption_top1']) for s in seeds])
    print('%-5s-%-5s clean %+5.2f (%s)  mCorr %+5.2f (%s)  beyond %+5.2f' % (v, ref, cl.mean(), ' '.join('%+.2f' % x for x in cl),
          mc.mean(), ' '.join('%+.2f' % x for x in mc), (mc - cl).mean()))
groups = {'noise': ['gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise'],
          'blur': ['defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur'],
          'weather': ['snow', 'frost', 'fog', 'spatter'],
          'digital': ['brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression', 'saturate']}
print('\nbeyond-clean gain vs E00 by group (mean over corruptions and seeds)')
for g, ns in groups.items():
    print('%-8s E02 %+5.2f  E14 %+5.2f  E14g %+5.2f' % (g, *[np.mean([beyond(v, 'E00', n).mean() for n in ns]) for v in ('E02', 'E14', 'E14g')]))
