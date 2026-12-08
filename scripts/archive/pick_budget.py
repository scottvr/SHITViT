# ARCHIVED 2026-12-08. NEGATIVE RESULT, kept on purpose: a mechanical rule for the low-data step
# budget ("first eval step where the seed-averaged val top-1 is within --tol points of its max,
# rounded up"). On the weak-recipe E00 curve it gives 1,500 steps, not the 2,500 chosen by eye,
# because that curve keeps creeping up slowly after its early plateau. So the budget stays a
# judgment from the curve (SHITViT.md §19.7). The docstring below claims it reproduces 2,500: it does not.

"""Pick a low-data step budget from a long pilot run (SHITViT.md §19.7):
    python scripts/pick_budget.py RUN_DIR [RUN_DIR ...] [--tol 1.0] [--round 500]

Rule, fixed before the strong-recipe pilot ran: average the pilot runs' validation top-1 curves,
take the first evaluated step at which the average comes within --tol points of its maximum,
and round up to a multiple of --round. On the weak-recipe E00 pilot (Stage 1a, 3 seeds) this
reproduces the 2,500 steps chosen by eye.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--tol", type=float, default=1.0)
    p.add_argument("--round", type=int, default=500)
    a = p.parse_args()
    curve = defaultdict(list)
    for r in a.runs:
        for line in open(Path(r) / "metrics.jsonl"):
            d = json.loads(line)
            curve[d["step"]].append(100 * d["val_top1"])
    steps = sorted(s for s, v in curve.items() if len(v) == len(a.runs))
    avg = {s: sum(curve[s]) / len(curve[s]) for s in steps}
    top = max(avg.values())
    first = next(s for s in steps if avg[s] >= top - a.tol)
    print(json.dumps({"max": round(top, 2), "first_within_tol": first,
                      "budget": math.ceil(first / a.round) * a.round}))


if __name__ == "__main__":
    main()
