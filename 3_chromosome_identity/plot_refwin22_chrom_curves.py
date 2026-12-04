"""Chromosome-naming curves under random forest and XGBoost (Supp. Fig. 3); --resid adds composition removed."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

import numpy as np

from chromrep import paths as CP

G = CP.RESULTS
FAM = G / "refwin22_repeat_families.npz"
OUT = CP.tagged(G / "summary/refwin22_chrom_curves")
# colours and markers as plot_refwin22_chrom_figure.py
MODELS = [
    ("zeroshot", "HyenaDNA mean pooling", "(256-d)", "#4a3aa7", "s"),
    ("caduceus", "Caduceus", "(512-d)", "#1baf7a", "D"),
    ("ntv3", "NTv3", "(768-d)", "#eda100", "v"),
    ("genos", "Genos mean pooling", "(1,024-d)", "#e87ba4", "o"),
    ("jepa131k", "HyenaDNA-JEPA", "(256-d)", "#2a78d6", "^"),
    # last-token read-outs of the two causal models: same colour as the model, dash-dot line
    ("zeroshot_last", "HyenaDNA last token", "(256-d)", "#4a3aa7", "s"),
    ("genos_eod", "Genos last token", "(1,024-d)", "#e87ba4", "o"),
]
INK, GRID, MUTE = "#1b1b1f", "#d9d6cf", "#8a8578"
SHARED = [("gc_only", "GC only", "(1)", MUTE, "o", "-"), ("kmer4", "4-mer", "(256)", INK, "o", (0, (5, 3)))]
TITLES = {"rf": "Random forest", "xgb": "XGBoost", "lr": "Logistic regression"}


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument(
        "--clfs",
        nargs="+",
        choices=["rf", "xgb", "lr"],
        default=["rf", "xgb"],
        help="one panel per classifier, in this order",
    )
    a.add_argument(
        "--resid",
        action="store_true",
        help="add a second row: each classifier's curves for the embeddings with composition removed "
        "(emb_resid_comp; 01_classifiers rf_inc / xgb_inc / lr_inc, merged by 02_classifier_merge). Same axes",
    )
    a.add_argument("--dir", type=Path, default=G, help="folder with the refwin22_chrom_resolution_*.json files")
    a.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=[m[0] for m in MODELS],
        metavar="CONFIG",
        help="leave these configurations out (e.g. genos_eod): curves, legend and confusion strips; the "
        "output then gets a _<n>cfg suffix, so the full figure is never overwritten. One of "
        f"{[m[0] for m in MODELS]}",
    )
    a = a.parse_args()
    if "zeroshot" in a.drop:  # its run carries the shared GC / 4-mer arms and the window-count axis
        raise SystemExit("--drop zeroshot is not supported: the shared arms are read from the zeroshot run")
    return a


def load(d, clf, models=MODELS):
    sfx = "" if clf == "rf" else f"_{clf}"
    R = {}
    for m, *_ in models:
        f = next(
            (
                f
                for f in (
                    d / f"refwin22_chrom_resolution_{m}{sfx}.json",
                    d / f"refwin22_chrom_resolution_{m}{sfx}_cm.json",
                )
                if f.exists()
            ),
            None,
        )
        if f is None:
            raise SystemExit(f"no {clf} results for {m} in {d}")
        R[m] = json.load(open(f))["by_k"]
    return R


def family_width():
    if not FAM.exists():
        return None
    f = np.load(FAM, allow_pickle=True)
    return 256 + 2 * 4 + f["frac"].shape[1] + f["age"].shape[1]


def panel(ax, R, title, width, models=MODELS, resid=False):
    base = R["zeroshot"]
    keys = [k for k in base if k != "all"] + ["all"]
    mb = np.array([base[k]["approx_mb"] for k in keys])
    if abs(mb[-2] - mb[-1]) / mb[-1] < 0.10:
        keys = keys[:-2] + [keys[-1]]
        mb = np.array([base[k]["approx_mb"] for k in keys])

    def curve(r, arm, col, lab, ls, marker):
        y = np.array([r[k][arm]["mean"] for k in keys])
        e = np.array([r[k][arm]["ci95_halfwidth"] for k in keys])
        ax.errorbar(
            mb,
            y,
            yerr=e,
            fmt=marker,
            ls=ls,
            color=col,
            lw=2.0,
            ms=6.5,
            capsize=3.5,
            elinewidth=1.4,
            label=lab,
            zorder=3,
            mec="white",
            mew=0.6,
        )

    arm = "emb_resid_comp" if resid else "embedding"
    missing = [m for m, *_ in models if any(arm not in R[m][k] for k in keys)]
    if missing:
        raise SystemExit(f"{title}: no {arm} arm for {missing}; run 01_classifiers, then the merge")
    for m, lab, dim, col, marker in models:
        curve(R[m], arm, col, f"{lab} {dim}", "-." if m.endswith("_last") else "-", marker)
    if not resid:  # with composition removed, the composition curves would be zero by construction
        for arm_, lab, dim, col, marker, ls in SHARED[::-1]:
            curve(base, arm_, col, f"{lab} {dim}", ls, marker)
        if all("kmer4_plus_fam" in base[k] for k in keys):
            lab = f"4-mer + repeat families ({width})" if width else "4-mer + repeat families"
            curve(base, "kmer4_plus_fam", INK, lab, (0, (1, 1.5)), "s")
        else:
            print(f"{title}: no kmer4_plus_fam arm at every window count, curve not drawn")

    ax.axhline(0, color=INK, lw=1.0, zorder=1)
    ax.set_xscale("log")
    w1 = float(mb.min())
    decades = [t for t in (1.0, 10.0, 100.0) if t <= mb.max() * 1.5]
    ax.set_xticks([w1] + decades)
    ax.set_xticklabels([f"{w1:.2f}"] + [f"{t:g}" for t in decades])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_xlabel("windows averaged  (total Mb)", fontsize=16)
    ax.set_title(title, fontsize=17, color=INK)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=14)


def main():
    a = parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    width = family_width()
    models = [m for m in MODELS if m[0] not in a.drop]  # colours stay with the configuration
    rows = 2 if a.resid else 1
    fig, grid = plt.subplots(
        rows, len(a.clfs), figsize=(6.2 * len(a.clfs), 5.4 * rows), sharex=True, sharey=True, squeeze=False
    )
    for r in range(rows):
        for i, (ax, clf) in enumerate(zip(grid[r], a.clfs)):
            title = TITLES[clf] + (", composition removed" if r else "")
            panel(ax, load(a.dir, clf, models), title, width, models, resid=bool(r))
            ax.text(
                -0.10 if i == 0 else -0.04,
                1.06,
                chr(97 + r * len(a.clfs) + i),
                transform=ax.transAxes,
                fontsize=18,
                fontweight="bold",
                va="bottom",
            )
            ax.tick_params(axis="x", labelbottom=True)
            if r < rows - 1:
                ax.set_xlabel("")
        grid[r][0].set_ylabel("MCC (chr prediction)" if r == 0 else "MCC, composition removed", fontsize=16)
        grid[r][0].tick_params(axis="y", labelleft=True)
    axes = grid[0]
    # one legend for all panels, from the panel with the most curves
    h, labels = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))
    # four columns; with --drop, three when that fills every row (6 models + GC, 4-mer, families = 9)
    ncol = 3 if a.drop and len(labels) % 3 == 0 else 4
    fig.legend(
        h,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.97 + 0.015 * (rows - 1)),
        ncol=ncol,
        frameon=False,
        fontsize=14,
        columnspacing=1.6,
        handlelength=2.6,
    )
    fig.tight_layout()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.with_name(
        f"{OUT.name}_{'-'.join(a.clfs)}" + ("_resid" if a.resid else "") + (f"_{len(models)}cfg" if a.drop else "")
    )
    fig.savefig(out.with_suffix(".png"), dpi=170, facecolor="white", bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    print(f"Saved -> {out.with_suffix('.png')}  and .pdf")


if __name__ == "__main__":
    main()
