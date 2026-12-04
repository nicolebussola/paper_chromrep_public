"""Half-loss thresholds of the scattered shuffle per configuration."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import csv
import json

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
OUT = CP.tagged(CP.FIGURES / "fig_scatter_shuffle")
CSV = CP.tagged(G / "shuffle_scatter_thresholds.csv")
# same labels, colours and markers as plot_manipulations_reference.py
MODELS = [
    ("zeroshot", "HyenaDNA zero-shot", "mean", "#4a3aa7", "s"),
    ("zeroshot_last", "HyenaDNA zero-shot", "last token", "#4a3aa7", "s"),
    ("jepa131k", "HyenaDNA-JEPA", "mean", "#e34948", "^"),
    ("caduceus", "Caduceus", "mean", "#1baf7a", "D"),
    ("ntv3", "NTv3", "mean", "#eda100", "v"),
    ("genos", "Genos", "mean", "#4477aa", "o"),
    ("genoseod_last", "Genos", "last token", "#4477aa", "o"),
]
POOL_LS = {"mean": "-", "last token": (0, (3.5, 2))}
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
COS_FLOOR = 1e-7  # float32 cosines cannot resolve closer to 1, so anything nearer sits on the axis floor


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def crossing(f, y, level):
    """Share scrambled at which y first drops below level, interpolated on log share; None if it never does."""
    for k in range(1, len(f)):
        if y[k - 1] >= level > y[k]:
            t = (y[k - 1] - level) / (y[k - 1] - y[k])
            return float(np.exp(np.log(f[k - 1]) + t * (np.log(f[k]) - np.log(f[k - 1]))))
    return None if y[0] >= level else float(f[0])


def load(model):
    path = G / f"shuffle_scatter_probe_{model}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing scatter results for {model}: {path}")
    r = json.load(open(path))
    rows = sorted(r["arms"].get("scatter", {}).values(), key=lambda d: d["fraction_destroyed"])
    return r, rows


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
            "ytick.major.size": 0,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharex=True)
    table, chance, ndb = [], None, None
    for model, label, pool, color, marker in MODELS:
        got = load(model)
        if not got or not got[1]:
            raise ValueError(f"No scatter conditions for {model}")
        r, rows = got
        chance, ndb = r["same_chromosome_chance"], r["database_windows"]
        f = np.array([d["fraction_destroyed"] for d in rows])
        top1 = np.array([d["best_is_original"] for d in rows])
        same = np.array([d["best_on_same_chromosome"] for d in rows])
        rank = np.array([d["rank_of_original_median"] for d in rows])
        # summaries copied from a sharded run (jepa131k, genos) carry no cosine or bases-changed fields
        cos = np.array(
            [d["cos_to_original_window"]["median"] if "cos_to_original_window" in d else np.nan for d in rows]
        )
        n = np.array([d["n"] for d in rows])
        # chromosome no longer read once the same-chromosome rate matches chance
        lo = np.array([wilson(round(s * m), m)[0] for s, m in zip(same, n)])
        f_chrom = next((float(x) for x, l in zip(f, lo) if l <= chance), None)
        f50 = crossing(f, top1, 0.5)
        changed = {d["fraction_destroyed"]: d["bases_changed"]["median"] for d in rows if "bases_changed" in d}
        # the cosine still standing where retrieval is already half lost
        cos_at_f50 = None if f50 is None or np.isnan(cos).all() else float(np.interp(np.log(f50), np.log(f), cos))
        table.append(
            {
                "model": label,
                "pooling": pool,
                "fractions_done": len(rows),
                "top1_below_50pct_at_share": f50,
                "top1_below_50pct_at_bases_permuted": None if f50 is None else round(f50 * r["chunk_bp"]),
                "cos_to_original_at_that_point": cos_at_f50,
                "chromosome_at_chance_from_share": f_chrom,
                "chromosome_at_chance_bases_changed_median": changed.get(f_chrom),
                "same_chromosome_chance": chance,
            }
        )
        kw = dict(
            color=color, ls=POOL_LS[pool], lw=1.3, marker=marker, ms=3.8, mec="white", mew=0.6, clip_on=False, zorder=3
        )
        axes[0].plot(100 * f, 100 * top1, **kw)
        axes[1].plot(100 * f, rank + 1, **kw)  # the probe counts ranks from 0, so a found window is position 1
        axes[2].plot(100 * f, np.maximum(1 - cos, COS_FLOOR), **kw)

    titles = ["Top match is the original window", "How deep the original window falls", "Cosine to the original window"]
    for ax, title, lab in zip(axes, titles, "abc"):
        ax.set_xscale("log")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.text(0.0, 1.07, lab, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
        ax.text(0.09, 1.07, title, transform=ax.transAxes, fontsize=7.5, color=INK)

    axes[0].set_ylim(0, 100)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Queries (%)", fontsize=7.5, color=INK2, labelpad=2)

    axes[1].set_yscale("log")
    axes[1].set_ylim(0.8, 2 * (ndb or 18074))
    axes[1].set_yticks([1, 10, 100, 1000, 10000])
    axes[1].set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    axes[1].set_ylabel("Median rank (1 = found)", fontsize=7.5, color=INK2, labelpad=2)
    if ndb:  # a query that retains nothing of its window sits at the middle of the database
        axes[1].axhline(ndb / 2, color=INK2, lw=0.8, ls=":", zorder=2)
        axes[1].text(axes[1].get_xlim()[1], ndb / 2 * 1.25, "no information left", fontsize=6.5, color=INK2, ha="right")

    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-7, 0.5)
    axes[2].set_yticks([1e-6, 1e-4, 1e-2])
    axes[2].set_yticklabels(["0.999999", "0.9999", "0.99"])
    axes[2].set_ylabel("Cosine (log distance from 1)", fontsize=7.5, color=INK2, labelpad=2)

    fig.supxlabel("Bases scrambled, scattered across the window (%, log scale)", fontsize=7.5, color=INK2, y=0.19)
    handles = [
        Line2D([], [], color=c, marker=m, ls="-", lw=1.3, ms=3.8, mec="white", mew=0.6, label=lab)
        for i, (_, lab, _, c, m) in enumerate(MODELS)
        if MODELS[i][2] == "mean"
    ]
    handles += [
        Line2D([], [], color=INK2, ls="-", lw=1.3, label="mean pooling"),
        Line2D([], [], color=INK2, ls=POOL_LS["last token"], lw=1.3, label="last-token pooling"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.35, wspace=0.45)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")

    if table:
        with open(CSV, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        for row in table:
            print(row)
    print(f"Saved -> {OUT.with_suffix('.png')}, {CSV}")


if __name__ == "__main__":
    main()
