"""Chromosome-naming curves and confusion matrices, logistic regression (Fig. 2); --resid adds c."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP

G = CP.RESULTS
COMP = G / "refwin22_composition.npz"
FAM = G / "refwin22_repeat_families.npz"
OUT = CP.tagged(G / "summary/refwin22_chrom_figure")
# colours and markers shared with plot_refwin22_chrom_curves.py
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


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument(
        "--ks",
        nargs="+",
        default=["1", "all"],
        help="the window counts shown as strips, one row each (8 windows = 1.05 Mb)",
    )
    a.add_argument("--order", choices=["gc", "number"], default="number")
    a.add_argument("--clf", choices=["rf", "xgb", "lr"], default="rf", help="xgb/lr: read and write the _xgb/_lr files")
    a.add_argument(
        "--families",
        action="store_true",
        help="add the kmer4_plus_fam arm (4-mers + repeat tracks + RepeatMasker families) as a curve in (a) "
        "and a matrix in (b), framed dotted like its curve; needs the merged finer-composition parts "
        "(merge_refwin22_parts.py)",
    )
    a.add_argument(
        "--resid",
        action="store_true",
        help="add panel (c): panel (a)'s curves for each embedding with composition removed (emb_resid_comp: the "
        "embedding minus its ridge prediction from the 292 composition features, fitted on the training rows; "
        "01_classifiers lr_inc, merged by 02_classifier_merge). Same axes as (a)",
    )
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


def mcc_from_cm(C):
    """Multiclass MCC (Gorodkin), as sklearn's matthews_corrcoef computes it."""
    C = C.astype(np.float64)
    t, p, c, s = C.sum(1), C.sum(0), np.trace(C), C.sum()
    den = np.sqrt((s * s - p @ p) * (s * s - t @ t))
    return 0.0 if den == 0 else float((c * s - t @ p) / den)


def check(Z, REF, ks, clf):
    """Check each matrix reproduces its run's fold MCCs and GC/4-mer match across runs (LR 4-mer: warn only)."""
    first = next(iter(Z))
    worst, drift = 0.0, 0.0
    for m in Z:
        for k in ks:
            for arm in ("embedding", "gc_only", "kmer4"):
                got = np.array([mcc_from_cm(C) for C in Z[m][f"{arm}__{k}"]])
                worst = max(worst, float(np.max(np.abs(got - np.array(REF[m][k][arm]["folds"])))))
            for arm in ("gc_only", "kmer4"):
                if not np.array_equal(Z[m][f"{arm}__{k}"], Z[first][f"{arm}__{k}"]):
                    if clf != "lr":
                        raise SystemExit(f"{arm} matrices differ between {first} and {m} at k={k}")
                    d = np.abs(np.array(REF[m][k][arm]["folds"]) - np.array(REF[first][k][arm]["folds"]))
                    drift = max(drift, float(d.max()))
    if worst > 1e-9:
        raise SystemExit(f"confusion matrices do not reproduce the saved fold MCCs (max diff {worst:.2e})")
    print(
        f"fold MCCs reproduce the saved runs (max diff {worst:.1e}); GC and 4-mer "
        + (
            f"differ across LR runs by at most {drift:.4f} MCC per fold, drawn from {first}"
            if drift
            else "identical across models"
        )
    )


def main():
    a = parse_args()
    MODELS_ = [m for m in MODELS if m[0] not in a.drop]  # colours stay with the configuration
    models = [m for m, *_ in MODELS_]
    sfx = "" if a.clf == "rf" else f"_{a.clf}"
    missing = [m for m in models if not (G / f"refwin22_chrom_confusion_{m}{sfx}.npz").exists()]
    if missing:
        raise SystemExit("no confusion matrices yet for: " + ", ".join(missing))
    # a run made with --confusion only has the _cm json; the first runs' json, where there is one, is the reference
    REF = {
        m: json.load(
            open(
                next(
                    f
                    for f in (
                        G / f"refwin22_chrom_resolution_{m}{sfx}.json",
                        G / f"refwin22_chrom_resolution_{m}{sfx}_cm.json",
                    )
                    if f.exists()
                )
            )
        )["by_k"]
        for m in models
    }
    Z = {m: np.load(G / f"refwin22_chrom_confusion_{m}{sfx}.npz", allow_pickle=True) for m in models}
    check(Z, REF, a.ks, a.clf)

    base = REF["zeroshot"]
    keys = [k for k in base if k != "all"] + ["all"]
    mb = np.array([base[k]["approx_mb"] for k in keys])
    if abs(mb[-2] - mb[-1]) / mb[-1] < 0.10:  # a capped fixed-k point sitting on "all"
        keys = keys[:-2] + [keys[-1]]
        mb = np.array([base[k]["approx_mb"] for k in keys])

    classes = Z["zeroshot"]["classes"].astype(int)
    order = np.arange(len(classes))
    if a.order == "gc":
        comp = np.load(COMP, allow_pickle=True)
        chrom, gc = comp["chrom"].astype(int), comp["gc"].astype(np.float64)
        order = np.argsort([gc[chrom == c].mean() for c in classes])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # strip columns, in legend order: (label, file, arm, colour, frame style); the two black arms differ by frame
    cols = [(lab, "zeroshot", arm, col, "dashed" if arm == "kmer4" else "solid") for arm, lab, _, col, _, _ in SHARED]
    if a.families:
        missing = [k for k in a.ks if f"kmer4_plus_fam__{k}" not in Z["zeroshot"]]
        if missing:
            raise SystemExit(
                f"no kmer4_plus_fam matrices in the {a.clf} zeroshot npz at k {missing}; merge the parts first"
            )
        cols.append(("4-mer + repeat families", "zeroshot", "kmer4_plus_fam", INK, "dotted"))
    cols += [(lab, m, "embedding", col, "dashdot" if m.endswith("_last") else "solid") for m, lab, _, col, _ in MODELS_]
    mats = {}
    for i, k in enumerate(a.ks):
        for j, (_, m, arm, _, _) in enumerate(cols):
            C = Z[m][f"{arm}__{k}"].sum(0)[np.ix_(order, order)].astype(np.float64)  # pooled over folds
            mats[i, j] = 100 * C / C.sum(1, keepdims=True)
    vmax = max(float(C.max()) for C in mats.values())
    cmap = LinearSegmentedColormap.from_list("ink", ["#ffffff", "#2e62b5", INK])

    nc = len(cols)
    ns = len(a.ks)
    if a.resid:
        missing = [m for m in models if any("emb_resid_comp" not in REF[m][k] for k in keys)]
        if missing:
            raise SystemExit(f"no emb_resid_comp arm for {missing}; run 01_classifiers lr_inc, then the merge")
    fig = plt.figure(
        figsize=(9.6 * (nc + 0.07) / 7.07, 7.9 + 1.35 * ns + (6.05 if a.resid else 0))
    )  # matrices keep their size with an extra column
    gs = fig.add_gridspec(
        2 + ns + (2 if a.resid else 0),
        nc + 1,
        height_ratios=[5.2, 0.85] + [1.35] * ns + ([0.85, 5.2] if a.resid else []),  # spacers for the axis labels
        width_ratios=[1] * nc + [0.07],
        hspace=0.12,
        wspace=0.08,
    )  # row 1 is a spacer for (a)'s axis label

    # (a) curves
    ax = fig.add_subplot(gs[0, :nc])

    def curve(r, arm, col, lab, ls, marker, ax=ax):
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

    for m, lab, dim, col, marker in MODELS_:
        curve(REF[m], "embedding", col, f"{lab} {dim}", "-." if m.endswith("_last") else "-", marker)
    for arm, lab, dim, col, marker, ls in SHARED[::-1]:
        curve(base, arm, col, f"{lab} {dim}", ls, marker)
    if a.families:
        missing = [k for k in keys if "kmer4_plus_fam" not in base[k]]
        if missing:
            raise SystemExit(f"no kmer4_plus_fam arm in the {a.clf} zeroshot run at k {missing}; merge the parts first")
        f = np.load(FAM, allow_pickle=True)
        width = (
            256 + 2 * 4 + f["frac"].shape[1] + f["age"].shape[1]
        )  # 4-mers, repeat tracks and their squares, families
        curve(base, "kmer4_plus_fam", INK, f"4-mer + repeat families ({width})", (0, (1, 1.5)), "s")

    def axes_style(ax, ylabel):
        ax.axhline(0, color=INK, lw=1.0, zorder=1)
        ax.set_xscale("log")
        w1 = float(mb.min())
        decades = [t for t in (1.0, 10.0, 100.0) if t <= mb.max() * 1.5]
        ax.set_xticks([w1] + decades)
        ax.set_xticklabels([f"{w1:.2f}"] + [f"{t:g}" for t in decades])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.set_xlabel("windows averaged  (total Mb)", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.grid(True, color=GRID, lw=0.7, alpha=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK, labelsize=14)

    axes_style(ax, "MCC (chr prediction)")
    # one legend for both panels, above the figure: the matrix frames carry the same colours
    h, labels = ax.get_legend_handles_labels()
    fig.legend(
        h,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=3,
        frameon=False,
        fontsize=13,
        columnspacing=1.6,
        handlelength=2.6,
    )
    ax.text(-0.07, 1.0, "a", transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")

    # (b) one strip per window count; frames in curve colours
    for i, k in enumerate(a.ks):
        for j, (lab, m, arm, col, frame) in enumerate(cols):
            axm = fig.add_subplot(gs[2 + i, j])
            im = axm.imshow(mats[i, j], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            axm.set_xticks([])
            axm.set_yticks([])
            for s in axm.spines.values():
                s.set_color(col)
                s.set_linewidth(2.2)
                s.set_linestyle(frame)
            if j == 0:
                w = "1 window" if k == "1" else ("all windows" if k == "all" else f"{k} windows")
                axm.set_ylabel(f"{w}\n{base[k]['approx_mb']:.2f} Mb", fontsize=11, color=INK)
            if i == 0 and j == 0:
                axm.text(-0.55, 1.12, "b", transform=axm.transAxes, fontsize=16, fontweight="bold", va="bottom")
                # the order and the row/column meaning are stated in the caption
    cax = fig.add_subplot(gs[2 : 2 + ns, nc])  # beside the matrices only
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("% of a chromosome's rows", fontsize=11)
    cb.ax.tick_params(labelsize=10)
    cb.outline.set_edgecolor(GRID)

    # (c) panel (a)'s embedding curves with composition removed; same axes, so the drop reads directly
    if a.resid:
        axc = fig.add_subplot(gs[3 + ns, :nc], sharex=ax, sharey=ax)
        for m, lab, dim, col, marker in MODELS_:
            curve(REF[m], "emb_resid_comp", col, lab, "-." if m.endswith("_last") else "-", marker, ax=axc)
        axes_style(axc, "MCC, composition removed")
        axc.text(-0.07, 1.0, "c", transform=axc.transAxes, fontsize=16, fontweight="bold", va="top")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.with_name(
        f"{OUT.name}{sfx}{'_fam' if a.families else ''}{'_resid' if a.resid else ''}_{a.order}_{'-'.join(a.ks)}"
        + (f"_{len(MODELS_)}cfg" if a.drop else "")
    )
    fig.savefig(out.with_suffix(".png"), dpi=170, facecolor="white", bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    print(f"Saved -> {out.with_suffix('.png')}  and .pdf")


if __name__ == "__main__":
    main()
