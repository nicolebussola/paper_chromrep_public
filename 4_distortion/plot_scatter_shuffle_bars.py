"""Wrong top matches under scattered shuffles, and their share on the right chromosome"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
OUT = CP.tagged(CP.FIGURES / "fig_scatter_shuffle_bars")
# palette and order as plot_scatter_shuffle.py
MODELS = [
    ("zeroshot", "HyenaDNA mean pooling", "#4a3aa7"),
    ("zeroshot_last", "HyenaDNA last-token", "#9085e9"),
    ("jepa131k", "HyenaDNA-JEPA", "#2a78d6"),
    ("caduceus", "Caduceus", "#1baf7a"),
    ("ntv3", "NTv3", "#eda100"),
    ("genos", "Genos mean pooling", "#e87ba4"),
    ("genoseod_last", "Genos last-token", "#f2a0c4"),
]  # at <EOD>
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def main():
    ap = argparse.ArgumentParser(
        description="Scattered-shuffle misses per configuration as bars, MEGABLAST beside them."
    )
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=[m[0] for m in MODELS],
        metavar="CONFIG",
        help="leave these configurations out (e.g. genos_eod); the output then gets a _<n>cfg suffix, "
        f"so the full figure is never overwritten. One of {[m[0] for m in MODELS]}",
    )
    args = ap.parse_args()
    models = [m for m in MODELS if m[0] not in args.drop]  # colours stay with the configuration
    out_path = OUT.with_name(OUT.name + (f"_{len(models)}cfg" if args.drop else ""))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )

    runs = {}
    for m, _, _ in models:
        p = G / f"shuffle_scatter_probe_{m}.json"
        if not p.exists():
            continue
        r = json.load(open(p))
        runs[m] = {d["fraction_destroyed"]: d for d in r["arms"]["scatter"].values()}
    if not runs:
        raise SystemExit("no scatter results")
    # the full shuffle adds nothing the other columns do not: every model is at 100% wrong there
    fracs = [f for f in sorted({f for r in runs.values() for f in r}) if f < 0.999]
    # start at 1%: below it every model is near zero wrong
    fracs = [f for f in fracs if 100 * f > 0.9]
    x = np.arange(len(fracs))
    # MEGABLAST on the identical queries (scatter_blast.py summarize), one slot after the models
    bp = G / "shuffle_scatter_blast.json"
    blast = None
    if bp.exists():
        blast = {round(d["fraction_destroyed"], 6): d for d in json.load(open(bp))["by_fraction"].values()}
    nslot = len(models) + (blast is not None)
    w = 0.84 / nslot

    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for k, (m, lab, col) in enumerate(models):
        if m not in runs:
            continue
        off = (k - (nslot - 1) / 2) * w
        wrong, wsame = [], []
        for f in fracs:
            d = runs[m].get(f)
            if d is None:
                raise SystemExit(f"{m}: no scatter result at {100 * f:g}% destroyed")
            # best_on_same_chromosome counts the correct window too, so subtract it off
            wrong.append(100 * (1 - d["best_is_original"]))
            wsame.append(100 * (d["best_on_same_chromosome"] - d["best_is_original"]))
        ax.bar(x + off, wrong, w * 0.92, color=col, lw=0, zorder=2, label=lab)
        ax.bar(x + off, wsame, w * 0.92, facecolor="none", edgecolor=INK, lw=0.9, ls=(0, (2.2, 1.2)), zorder=3)
        share = [f"{100 * s / v:.0f}%" if v > 0 else "-" for s, v in zip(wsame, wrong)]
        print(f"{lab:32s} wrong " + " ".join(f"{v:6.1f}" for v in wrong))
        print(f"{'  of those, right chromosome':32s}       " + " ".join(f"{s:>6}" for s in share))

    if blast is not None:
        off = (nslot - 1 - (nslot - 1) / 2) * w
        bwrong = []
        for f in fracs:
            d = blast.get(round(f, 6))
            if d is None:
                raise SystemExit(f"no MEGABLAST row for fraction {f}")
            bwrong.append(100 * (1 - d["best_is_original"]))
        ax.bar(x + off, bwrong, w * 0.92, color=INK, lw=0, zorder=2)
        # a zero-height bar draws nothing: mark the slot and print the value
        for xi, v in zip(x + off, bwrong):
            ax.plot(
                [xi - w * 0.46, xi + w * 0.46],
                [v, v],
                color=INK,
                lw=1.6,
                solid_capstyle="butt",
                clip_on=False,
                zorder=5,
            )
            if v < 1:
                ax.text(xi, v + 1.2, f"{v:.0f}", fontsize=6.5, color=INK, ha="center", va="bottom")
        print(f"{'MEGABLAST':32s} wrong " + " ".join(f"{v:6.1f}" for v in bwrong))

    # the stored fractions are N/131,072, so 0.03% reads as 0.0297546; label the nominal value asked for
    NOMINAL = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{min(NOMINAL, key=lambda t: abs(t - 100 * f)):g}" for f in fracs])
    ax.set_xlabel("bases shuffled (%)", fontsize=9, color=INK2)
    ax.set_ylabel("missed windows (%)", fontsize=9, color=INK2)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    handles = [Patch(facecolor=c, edgecolor="none", label=l) for _, l, c in models if _ in runs]
    if blast is not None:
        handles.append(Patch(facecolor=INK, edgecolor="none", label="MEGABLAST"))
    handles += [Patch(facecolor="white", edgecolor=INK, lw=0.9, ls="--", label="of those, on the correct chromosome")]
    # legend outside the axes: the bars reach the top of the panel at 10% and 30%
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), facecolor="white")
    print(f"Saved -> {out_path.with_suffix('.png')} and .pdf")


if __name__ == "__main__":
    main()
