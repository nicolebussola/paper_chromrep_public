"""Confusion matrices of Fig. 2c: each configuration's embedding and the same embedding with composition removed."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse

import numpy as np
from plot_refwin22_chrom_figure import COMP, GRID, INK, MODELS, mcc_from_cm  # noqa: E402

from chromrep import paths as CP  # noqa: E402

G = CP.RESULTS
OUT = CP.tagged(G / "summary/refwin22_chrom_resid_confusion")
ARMS = (("embedding", "embedding"), ("emb_resid_comp", "composition removed"))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--clf", choices=["lr", "rf", "xgb"], default="lr")
    a.add_argument("--ks", nargs="+", default=["1", "8", "all"], help="window counts, one pair of rows each")
    a.add_argument("--order", choices=["gc", "number"], default="gc")
    a = a.parse_args()
    sfx = "" if a.clf == "rf" else f"_{a.clf}"
    Z = {}
    for m, *_ in MODELS:
        f = G / f"refwin22_chrom_confusion_{m}{sfx}.npz"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        Z[m] = np.load(f, allow_pickle=True)
        missing = [k for k in a.ks if f"emb_resid_comp__{k}" not in Z[m]]
        if missing:
            raise SystemExit(f"{f.name}: no emb_resid_comp matrices at k {missing}; run the lr_inc tasks and the merge")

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

    cmap = LinearSegmentedColormap.from_list("ink", ["#ffffff", "#2e62b5", INK])
    rows = [(k, arm, lab) for k in a.ks for arm, lab in ARMS]
    mats, mccs = {}, {}
    for i, (k, arm, _) in enumerate(rows):
        for j, (m, *_) in enumerate(MODELS):
            C = Z[m][f"{arm}__{k}"]
            mccs[i, j] = float(np.mean([mcc_from_cm(c) for c in C]))
            C = C.sum(0)[np.ix_(order, order)].astype(np.float64)  # pooled over folds
            mats[i, j] = 100 * C / C.sum(1, keepdims=True)
    vmax = max(float(M.max()) for M in mats.values())

    nc, nr = len(MODELS), len(rows)
    fig = plt.figure(figsize=(1.45 * nc + 1.6, 1.55 * nr + 0.9))
    gs = fig.add_gridspec(nr, nc + 1, width_ratios=[1] * nc + [0.07], hspace=0.35, wspace=0.08)
    for i, (k, arm, lab) in enumerate(rows):
        for j, (m, name, _, col, _) in enumerate(MODELS):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(mats[i, j], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(col)
                s.set_linewidth(2.0)
                s.set_linestyle("dashdot" if m.endswith("_last") else ("solid" if arm == "embedding" else "dotted"))
            ax.set_title(f"MCC {mccs[i, j]:.2f}", fontsize=8, color=INK, pad=2)
            if i == 0:
                ax.text(0.5, 1.32, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=INK)
            if j == 0:
                w = "1 window" if k == "1" else ("all windows" if k == "all" else f"{k} windows")
                ax.set_ylabel(f"{w}\n{lab}", fontsize=8.5, color=INK)
    cax = fig.add_subplot(gs[:, nc])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("% of a chromosome's rows", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_edgecolor(GRID)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.with_name(f"{OUT.name}{sfx}_{a.order}_{'-'.join(a.ks)}")
    fig.savefig(out.with_suffix(".png"), dpi=170, facecolor="white", bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    print(f"Saved -> {out.with_suffix('.png')}  and .pdf")


if __name__ == "__main__":
    main()
