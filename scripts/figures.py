"""Figures for SHITViT.md §19, from the saved results under results/colab.

Writes PNGs to figures/:
  fig1_curves.png         validation top-1 vs step at 10% data, weak and strong recipe (mean of seeds)
  fig2_paired.png         paired per-seed differences against E00 at 10% data, both recipes
  fig3_clean_vs_corrupt.png  clean test top-1 vs mean CIFAR-100-C top-1 (strong recipe, seeds 3-5)
  fig4_profile.png        per-corruption gain beyond the clean gain, against E00 (strong, seeds 3-5)

Usage: .venv/bin/python scripts/figures.py
Colours follow the model, never its rank, and are the same in every figure; E00 is neutral grey.
"""

import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.getcwd())
from shitvit.corrupt import EXTRA, STANDARD  # noqa: E402

RC = "results/colab"
OUT = "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"E00": "#666666", "E02": "#257de0", "E03": "#f47230", "E02e": "#00b894", "E14": "#f2a600",
         "E07c": "#ee7fac", "E02en": "#008a17", "E07ci": "#6a4ce2"}
OTHER = "#9c9c9c"
LABEL = {"E00": "E00 baseline", "E02": "E02 fused filters", "E03": "E03 separate filter tokens",
         "E02e": "E02e fused filter energy", "E14": "E14 global filter-map tokens",
         "E07c": "E07c learned conv stem", "E02en": "E02en relative energy", "E07ci": "E07ci conv stem, InstanceNorm",
         "E07c|image": "E07c, per-image BN statistics at eval",
         "E07c|batch": "E07c, test-batch BN statistics at eval*"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK,
    "lines.linewidth": 1.5, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})

PROTO = {("weak", 0.1, 2500, None): "weak", ("strong", 0.1, 10530, None): "strong"}


def load_runs():
    """Final val top-1 (%) and curves per (variant, protocol, seed), reflect padding only."""
    final, curve = {}, {}
    for cfg in glob.glob(RC + "/**/config.json", recursive=True):
        d = os.path.dirname(cfg); c = json.load(open(cfg))["args"]
        if not os.path.exists(d + "/summary.json") or c.get("pad_mode") != "reflect" or "/smoke/" in d:
            continue
        if "2026-12-09-stemnorm-t4" in d and c["variant"] == "E07cn":    # never trained (§19.23)
            continue
        p = PROTO.get((c.get("aug", "weak"), c["frac"], c.get("steps"), c.get("epochs")))
        if p is None:
            continue
        k = (c["variant"], p, c["seed"])
        final[k] = json.load(open(d + "/summary.json"))["final"]["val_top1"] * 100
        rows = [json.loads(line) for line in open(d + "/metrics.jsonl")]
        curve[k] = {r["step"]: r["val_top1"] * 100 for r in rows}
    return final, curve


def load_corrupt():
    C = {}
    for f in glob.glob(RC + "/**/corrupt.json", recursive=True):
        r = json.load(open(f))
        name = r["variant"] + ("" if r.get("bn_eval", "running") == "running" else "|" + r["bn_eval"])
        C.setdefault((name, r["seed"]), r)
    return C


def fig1(final, curve):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    show = ["E00", "E02", "E03", "E02e", "E14", "E07c"]
    for ax, p, title in zip(axes, ("weak", "strong"), ("Weak recipe (crop + flip), 2,500 steps",
                                                       "Strong recipe (+ jitter, mixup, drop-path), 10,530 steps")):
        ends = []
        for v in show:
            seeds = sorted(s for (vv, pp, s) in curve if vv == v and pp == p)
            if not seeds:
                continue
            steps = sorted(set.intersection(*(set(curve[(v, p, s)]) for s in seeds)))
            y = [np.mean([curve[(v, p, s)][t] for s in seeds]) for t in steps]
            ax.plot(steps, y, color=COLOR[v], lw=1.5 if v != "E00" else 1.2, ls="-" if v != "E00" else "--",
                    label=f"{LABEL[v]} (n={len(seeds)})")
            ends.append((y[-1], v))
        h, lab = ax.get_legend_handles_labels()
        order = np.argsort([-e for e, _ in ends])
        ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower right", fontsize=7.5)
        ax.set_title(title, loc="left"); ax.set_xlabel("training step"); ax.set_ylabel("validation top-1 (%)")
    fig.suptitle("Validation accuracy at 10% of CIFAR-100 (4,500 images), mean over seeds", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.savefig(f"{OUT}/fig1_curves.png"); plt.close(fig)


def fig2(final):
    rows = ["E02", "E03", "E04", "E05", "E09", "E02r", "E02e", "E02en", "E14", "E07c", "E07ci", "E07c0", "E07cn"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, p, title in zip(axes, ("weak", "strong"), ("Weak recipe", "Strong recipe")):
        for i, v in enumerate(rows):
            d = [final[(v, p, s)] - final[("E00", p, s)] for (vv, pp, s) in final
                 if vv == v and pp == p and ("E00", p, s) in final]
            if not d:
                continue
            y = len(rows) - i
            col = COLOR.get(v, OTHER)
            ax.scatter(d, [y] * len(d), s=22, color=col, edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([np.mean(d)] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.6, zorder=4)
            ax.text(max(max(d), np.mean(d)) + 0.25, y, f"{np.mean(d):+.1f}  (n={len(d)})", va="center",
                    fontsize=7.5, color=INK2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.axvline(2, color=INK2, lw=0.8, ls=":")
        ax.text(2.05, len(rows) + 0.6, "+2 reference (§15's bar is vs the strongest control)", fontsize=7, color=INK2)
        ax.set_yticks([len(rows) - i for i in range(len(rows))]); ax.set_yticklabels(rows)
        ax.set_ylim(0.3, len(rows) + 1)
        ax.set_title(title, loc="left"); ax.set_xlabel("validation top-1 minus E00, same seed (points)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Paired differences against the E00 baseline at 10% data: dots are seeds, bars are means"
                 " (blank: not run)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(f"{OUT}/fig2_paired.png"); plt.close(fig)


def corr_stats(C, v, seeds=(3, 4, 5), names=STANDARD):
    clean = np.mean([C[(v, s)]["clean_top1"] for s in seeds]) * 100
    mc = np.mean([np.mean([np.mean(C[(v, s)]["top1"][n]) for n in names]) for s in seeds]) * 100
    return clean, mc


NUDGE = {"E14": (-6, 4, "right"), "E07c0": (6, -9, "left"), "E02et": (-6, -9, "right"), "E14r": (-6, 2, "right"),
         "E14m": (6, 4, "left"), "E00": (6, -10, "left"), "E14g": (-6, -3, "right"), "E07cn": (6, 0, "left"),
         "E02e": (6, -10, "left"), "E07c|image": (6, -4, "left"), "E07c|batch": (-6, 4, "right"),
         "E02et|batch": (-6, 2, "right"), "E02et|image": (-6, -9, "right"), "E02en": (-6, 3, "right"),
         "E07ci": (6, -5, "left"), "E02et": (-4, 6, "right")}


def fig3(C):
    models = sorted({v for (v, s) in C if all((v, t) in C for t in (3, 4, 5))})
    c0, m0 = corr_stats(C, "E00")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    X0, Y0 = 30, 23.5
    xs = np.array([X0, 42])
    ax.plot(xs, m0 + (xs - c0), color=INK2, lw=0.8, ls=":", zorder=1)
    ax.text(40.3, m0 + (40.3 - c0) - 0.5, "same gain as on clean images\n(no loss beyond the clean gain)",
            fontsize=7, color=INK2, ha="left", va="top")
    off = []
    for v in models:
        c, m = corr_stats(C, v)
        if c < X0 or m < Y0:
            off.append(f"{LABEL.get(v, v)}: clean {c:.1f}, corrupted {m:.1f}")
            continue
        hl = v in COLOR or v in LABEL
        col = COLOR.get(v.split("|")[0], OTHER) if hl else OTHER
        ax.scatter([c], [m], s=46 if hl else 26, color=col, edgecolor="white", linewidth=1.2,
                   zorder=3, marker="D" if "|" in v else "o")
        dx, dy, ha = NUDGE.get(v, (5, 3, "left"))
        ax.annotate(LABEL.get(v, v) if hl else v, (c, m), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=7.5 if hl else 6.5, color=INK if hl else INK2)
    ax.set_xlim(X0, 44.5); ax.set_ylim(Y0, 36.5)
    ax.text(0.01, 0.01, "Diamonds: the same trained BatchNorm weights evaluated with other statistics (§19.25).\n"
            "* needs a batch of images that share one corruption (test-time adaptation), not one image at a time.\n"
            "Off scale: " + "; ".join(off), transform=ax.transAxes, fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlabel("clean test top-1 (%)"); ax.set_ylabel("mean top-1 over 15 CIFAR-100-C corruptions (%)")
    ax.set_title("Clean vs corrupted accuracy, strong recipe, 10% data, mean of seeds 3-5", loc="left")
    fig.savefig(f"{OUT}/fig3_clean_vs_corrupt.png"); plt.close(fig)


SHORT = {"E02": "E02\nfused filters", "E02e": "E02e\nfused energy", "E14": "E14\nglobal tokens",
         "E02en": "E02en\nrel. energy", "E07c": "E07c\nconv stem, BN", "E07c|image": "E07c\nper-image\nBN stats",
         "E07c|batch": "E07c\ntest-batch\nBN stats*",
         "E07ci": "E07ci\nconv stem, IN"}


def fig4(C):
    cols = [v for v in ("E02", "E02e", "E14", "E02en", "E07c", "E07ci", "E07c|image", "E07c|batch")
            if all((v, s) in C for s in (3, 4, 5))]
    groups = [("noise", ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"]),
              ("blur", ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"]),
              ("weather", ["snow", "frost", "fog", "spatter"]),
              ("digital", ["brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression", "saturate"])]
    names = [n for _, ns in groups for n in ns]
    assert set(names) == set(STANDARD + EXTRA)
    M = np.zeros((len(names), len(cols)))
    for j, v in enumerate(cols):
        for i, n in enumerate(names):
            M[i, j] = np.mean([(np.mean(C[(v, s)]["top1"][n]) - np.mean(C[("E00", s)]["top1"][n])
                                - (C[(v, s)]["clean_top1"] - C[("E00", s)]["clean_top1"])) * 100 for s in (3, 4, 5)])
    lim = np.ceil(np.abs(M).max())
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.6, 7.2))
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j]) > 0.6 * lim else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([SHORT.get(v, v) for v in cols], fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=7.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    k = 0
    for g, ns in groups[:-1]:
        k += len(ns); ax.axhline(k - 0.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("points, against E00: corruption gain minus clean gain", color=INK2, fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Per-corruption robustness beyond the clean gain\n(strong recipe, 10% data, seeds 3-5, mean over"
                 " severities;\nblue: loses less than its clean gain predicts, red: loses more;\n* needs a batch of same-corruption images)", loc="left", fontsize=9)
    fig.savefig(f"{OUT}/fig4_profile.png"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    final, curve = load_runs()
    C = load_corrupt()
    fig1(final, curve); fig2(final); fig3(C); fig4(C)
    print("wrote", sorted(glob.glob(OUT + "/*.png")))


if __name__ == "__main__":
    main()
