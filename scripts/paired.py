"""Paired differences between variants over matched seeds:
    python scripts/paired.py RESULTS_ROOT [--ref E00,E02] [--aug weak]

Every run is keyed by (variant, frac, protocol, augmentation, seed) from its config. For each
(frac, protocol, augmentation) group and each reference variant, prints the mean difference in
final validation top-1 (points) of every other variant against the reference over the seeds
both have, with the per-seed differences. Same seed means same split, backbone initialisation,
batch order and augmentation stream, so these are paired comparisons (SHITViT.md §11).
"""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--ref", default="E00,E02")
    p.add_argument("--aug", default="", help="only this augmentation label, e.g. weak")
    a = p.parse_args()
    runs = defaultdict(lambda: defaultdict(dict))
    for f in sorted(Path(a.root).rglob("summary.json")):
        s = json.loads(f.read_text())
        c = json.loads((f.parent / "config.json").read_text())["args"]
        if not s.get("final") or not s.get("complete"):
            continue
        proto = f"ep{c['epochs']}" if c.get("epochs") else f"st{c['steps']}"
        aug = c.get("aug", "weak") + (f"+mix{c['mixup']}" if c.get("mixup") else "")
        if c.get("pad_mode", "zero") == "zero":
            aug += "/zeropad"
        if a.aug and aug != a.aug:
            continue
        runs[(s["frac"], proto, aug)][s["variant"]][s["seed"]] = 100 * s["final"]["val_top1"]
    for key in sorted(runs):
        g = runs[key]
        print(f"\n## frac {key[0]}, {key[1]}, {key[2]}")
        print("| variant | vs | n | mean diff | per seed |\n|---|---|---:|---:|---|")
        for ref in a.ref.split(","):
            if ref not in g:
                continue
            for v in sorted(g):
                if v == ref:
                    continue
                common = sorted(set(g[v]) & set(g[ref]))
                if not common:
                    continue
                d = [g[v][s] - g[ref][s] for s in common]
                print(f"| {v} | {ref} | {len(d)} | {st.mean(d):+.2f} | {' '.join(f'{x:+.2f}' for x in d)} |")


if __name__ == "__main__":
    main()
