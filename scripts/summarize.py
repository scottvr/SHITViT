"""Summarise training runs: python scripts/summarize.py RESULTS_DIR [--by variant,frac,proto]

Finds every summary.json under RESULTS_DIR, prints one row per run (final and best validation
top-1, steps, time) and then mean, standard deviation and range over seeds for each group. The
protocol label is "ep<E>" for fixed-epoch runs and "st<S>" for fixed-step runs.

Report the FINAL validation accuracy as the outcome. "Best" is shown only as a diagnostic:
choosing the best checkpoint by validation accuracy and then reporting that same accuracy is
optimistically biased.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(root: Path):
    runs = []
    for f in sorted(root.rglob("summary.json")):
        s = json.loads(f.read_text())
        c = json.loads((f.parent / "config.json").read_text())
        a = c["args"]
        proto = f"ep{a['epochs']}" if a.get("epochs") else f"st{a['steps']}"
        runs.append({"run": f.parent.name, "variant": s["variant"], "frac": s["frac"], "proto": proto,
                     "seed": s["seed"], "final": s["final"]["val_top1"] if s.get("final") else None,
                     "best": s["best"]["val_top1"] if s.get("best") else None,
                     "steps": s["steps_done"], "complete": s["complete"],
                     "mins": round(s["train_secs"] / 60, 1), "precision": s["precision"],
                     "pad": a.get("pad_mode", "zero"),
                     "aug": a.get("aug", "weak") + (f"+mix{a['mixup']}" if a.get("mixup") else "")})
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--by", default="variant,frac,proto,aug,pad")
    a = p.parse_args()
    runs = load(Path(a.root))
    keys = a.by.split(",")
    print("| run | seed | steps | final top-1 | best top-1 | train min | complete |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for r in runs:
        print(f"| {r['run']} | {r['seed']} | {r['steps']} | {100 * r['final']:.2f} | {100 * r['best']:.2f} "
              f"| {r['mins']} | {r['complete']} |")
    groups = defaultdict(list)
    for r in runs:
        groups[tuple(r[k] for k in keys)].append(r)
    print()
    print("| " + " | ".join(keys) + " | n | mean final | sd | min | max |")
    print("|" + "---|" * (len(keys) + 5))
    for g, rs in sorted(groups.items()):
        v = [100 * r["final"] for r in rs if r["final"] is not None]
        sd = st.stdev(v) if len(v) > 1 else float("nan")
        print("| " + " | ".join(map(str, g)) + f" | {len(v)} | {st.mean(v):.2f} | {sd:.2f} | {min(v):.2f} | {max(v):.2f} |")


if __name__ == "__main__":
    main()
