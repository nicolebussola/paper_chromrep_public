"""Final-layer same-chromosome rate per configuration against GC, 4-mer controls and chance (Fig. 1c)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json

from chromrep import paths as CP  # noqa: E402

G = CP.RESULTS
OUT = CP.tagged(CP.FIGURES / "fig_final_layer_rate")
# (cache model names, pooling, label, colour): colours as the distortion figures
ROWS = [
    (("hyena",), "mean", "HyenaDNA, mean pooling", "#4a3aa7"),
    (("hyena",), "last", "HyenaDNA, last token", "#9085e9"),
    (("jepa131k", "jepa"), "mean", "HyenaDNA-JEPA", "#2a78d6"),
    (("caduceus",), "mean", "Caduceus", "#1baf7a"),
    (("ntv3",), "mean", "NTv3", "#eda100"),
    (("genos",), "mean", "Genos, mean pooling", "#e87ba4"),
    (("genoseod",), "last", "Genos, last token", "#f2a0c4"),
]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BAND = {"4-mer counts": "#8a8679", "GC alone": "#b9b6aa"}


def load(models, pool):
    for m in models:
        f = CP.tagged(G / f"layer_chrom_{m}_{pool}_boot.json")
        if f.exists():
            return json.load(open(f))
    raise SystemExit(f"no bootstrap cache for {models} {pool} under {G} (run 5_layers/03_figure.sh first)")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "xtick.color": AXIS,
            "xtick.labelcolor": INK2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
        }
    )
    data = [(lab, col, load(models, pool)) for models, pool, lab, col in ROWS]
    ref, chance = data[0][2]["reference"], 100 * data[0][2]["chance"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ys = list(range(len(data)))[::-1]
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = []
    for name, lab, ls in (("4-mer counts", "4-mer", (0, (4, 2))), ("GC alone", "GC fraction", (0, (1, 1.5)))):
        m, lo, hi = (100 * v for v in ref[name])
        ax.axvspan(lo, hi, color=BAND[name], alpha=0.22, zorder=0, lw=0)
        ax.axvline(m, color=INK2, lw=1, ls=ls, zorder=1)
        handles += [(Line2D([], [], color=INK2, lw=1, ls=ls), Patch(color=BAND[name], alpha=0.22, lw=0))]
        handles[-1] = (handles[-1], lab)  # values and intervals go in the caption
    ax.axvline(chance, color=INK, lw=0.8, zorder=1)
    handles.append((Line2D([], [], color=INK, lw=0.8), "chance"))
    print(
        f"chance {chance:.2f}% | "
        + " | ".join(f"{k} {100 * v[0]:.2f}% ({100 * v[1]:.1f}-{100 * v[2]:.1f})" for k, v in ref.items())
    )
    for y, (lab, col, d) in zip(ys, data):
        m, lo, hi = d["raw"][-1]
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([m], [y], "o", color=col, ms=6, mec="white", mew=0.8, zorder=3)
        print(f"{lab:24s} final layer ({len(d['raw'])} read) {m:.2f}% ({lo:.1f}-{hi:.1f})")
    ax.set_yticks(ys, [lab for lab, _, _ in data])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(3.5, 12)
    ax.set_ylim(-0.7, len(data) - 0.1)
    ax.set_xlabel("Same-chromosome rate (%)", fontsize=8.5, color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(
        [h for h, _ in handles],
        [t for _, t in handles],
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.35, -0.2),
        ncol=1,
        handlelength=2.4,
        labelcolor=INK2,
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"Saved -> {OUT.with_suffix('.png')} and .pdf")


if __name__ == "__main__":
    main()
