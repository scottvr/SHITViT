# ARCHIVED 2026-12-08. BUGGY, kept as a lesson. A quick inline paired-difference check run after
# the Stage 1 screen. Its glob also matched the zero-padded Stage 1a runs
# (results/colab/2026-12-07-seedvar-t4/stage1/seedvar/E00_f0.10_ep30_s*, E00_f1.00_ep30_s*),
# whose directory names are identical to the screen's, so dict assignment silently replaced
# some reflect-padded E00 results with zero-padded ones (e.g. it reported E02-E00 at 10%/30
# epochs as +3.80; the correct figure is +2.68). Keyed on directory names instead of the
# run's config. Replaced by scripts/paired.py, which keys on config (pad mode, augmentation).
import json,glob,collections,statistics as st
R=collections.defaultdict(dict)
for f in glob.glob('results/colab/2026-12-0[78]-*/stage1/*/*/summary.json'):
    s=json.load(open(f)); n=f.split('/')[-2]
    v,fr,pr,sd=n.split('_'); R[(fr,pr)].setdefault(v,{})[sd]=100*s['final']['val_top1']
for key in [('f0.10','st2500'),('f1.00','ep30'),('f0.10','ep30')]:
    d=R[key]; print('\n== paired diffs',key)
    for ref in ('E00','E02'):
        for v in sorted(d):
            if v==ref: continue
            diffs=[d[v][s]-d[ref][s] for s in d[v] if s in d[ref]]
            if len(diffs)==3: print(f"{v}-{ref}: {st.mean(diffs):+.2f} (per seed {' '.join(f'{x:+.2f}' for x in diffs)})")
