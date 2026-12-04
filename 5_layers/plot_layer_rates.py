"""Same-chromosome rate at every layer, one panel per configuration (Supp. Fig. 2)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import numpy as np

from chromrep import paths as CP  # noqa: E402

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parent))
from plot_final_layer_rate import AXIS, BAND, GRID, INK, INK2, ROWS, load  # noqa: E402

OUT = CP.tagged(CP.FIGURES / "fig_layer_rates")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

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
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.4), sharey=True)
    ref = None
    for ax, (models, pool, lab, col) in zip(axes.flat, ROWS):
        d = load(models, pool)
        ref, chance = d["reference"], 100 * d["chance"]
        r = np.array(d["raw"], float)
        x = np.arange(len(r))  # 0 = the input embedding layer, as the text numbers layers ("layer 11 of 20")
        for name, ls in (("4-mer counts", (0, (4, 2))), ("GC alone", (0, (1, 1.5)))):
            ax.axhline(100 * ref[name][0], color=INK2, lw=0.9, ls=ls, zorder=1)
        ax.axhspan(
            100 * ref["4-mer counts"][1],
            100 * ref["4-mer counts"][2],
            color=BAND["4-mer counts"],
            alpha=0.18,
            lw=0,
            zorder=0,
        )
        ax.axhline(chance, color=INK, lw=0.7, zorder=1)
        ok = np.isfinite(r[:, 0])  # a hidden state without a rate (e.g. an embedding layer) is skipped
        ax.fill_between(x[ok], r[ok, 1], r[ok, 2], color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(x[ok], r[ok, 0], color=col, lw=1.6, marker="o", ms=2.6, zorder=3)
        best = int(np.nanargmax(r[:, 0]))
        print(
            f"{lab:24s} {len(r)} hidden states | best layer {best} of {len(r) - 1}: {r[best, 0]:.2f}% "
            f"({r[best, 1]:.1f}-{r[best, 2]:.1f}) | final {r[-1, 0]:.2f}%"
        )
        ax.set_title(lab, fontsize=8, color=INK)
        ax.set_xlim(-0.5, len(r) - 0.5)
        ax.set_xticks([0, (len(r) - 1) // 2, len(r) - 1])
        ax.set_ylim(3, 12)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    leg = axes.flat[-1]
    leg.axis("off")
    handles = [
        Line2D([], [], color=INK2, lw=1.6, marker="o", ms=2.6),
        Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 2))),
        Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 1.5))),
        Line2D([], [], color=INK, lw=0.7),
    ]
    leg.legend(
        handles,
        ["embedding", "4-mer", "GC fraction", "chance"],
        loc="center",
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
    )
    fig.supxlabel("Layer", fontsize=8.5, color=INK2, y=0.02)
    fig.supylabel("Same-chromosome rate (%)", fontsize=8.5, color=INK2, x=0.01)
    fig.tight_layout(rect=(0.02, 0.03, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"Saved -> {OUT.with_suffix('.png')} and .pdf")


if __name__ == "__main__":
    main()
