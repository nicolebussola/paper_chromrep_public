"""Helpers for the layer figure: bootstrap, per-window rate, GC removal."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP
from chromrep.configs import GC_CMAP  # noqa: E402

G = CP.RESULTS
FIG = CP.FIGURES
CHUNK = 131072
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
HIGHLIGHT = {4: S2, 19: S3, 1: S1}
NAMES = {"ntv3": "NTv3", "hyena": "HyenaDNA", "caduceus": "Caduceus", "genos": "Genos"}


def per_window_rate(X, chrom, start, k=10, excl=10, metric="cos"):
    if metric == "cos":
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = U @ U.T
    else:
        S = -np.abs(X[:, None, 0] - X[None, :, 0])
    same = chrom[:, None] == chrom[None, :]
    S = np.where(same & (np.abs(start[:, None] - start[None, :]) <= excl * CHUNK), -np.inf, S)
    nb = np.argpartition(-S, k, axis=1)[:, :k]
    return (chrom[nb] == chrom[:, None]).mean(1)


def residualise(X, gc):
    D = np.column_stack([np.ones_like(gc), gc, gc**2])
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    return X - D @ beta


def boot(r, chrom, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    cs = np.unique(chrom)
    by = {c: r[chrom == c] for c in cs}
    draws = [np.concatenate([by[c] for c in rng.choice(cs, len(cs))]).mean() for _ in range(n)]
    return r.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="ntv3")
    a.add_argument("--pool", default="mean")
    a = a.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    z = np.load(G / f"layer_chrom_{a.model}.npz")
    A, chrom, start = z[a.pool].astype(np.float64), z["chrom"], z["start"]
    gc, k4 = z["gc"], z["k4"].astype(np.float64)
    nL = A.shape[1]
    k4z = (k4 - k4.mean(0)) / (k4.std(0) + 1e-12)
    ref = {
        "4-mer counts": boot(per_window_rate(k4z, chrom, start), chrom),
        "GC alone": boot(per_window_rate(gc[:, None], chrom, start, metric="abs"), chrom),
    }
    chance = (np.bincount(chrom).max() - 1) / (len(chrom) - 1)  # 100 per chromosome: 99 / 2,199

    raw, nogc = [], []
    for j in range(nL):
        U = A[:, j] / np.linalg.norm(A[:, j], axis=1, keepdims=True)
        raw.append(boot(per_window_rate(U, chrom, start), chrom))
        nogc.append(boot(per_window_rate(residualise(U, gc), chrom, start), chrom))
    raw, nogc = np.array(raw) * 100, np.array(nogc) * 100
    best = int(np.argmax(raw[:, 0]))
    show = [0, best, nL - 1]
    stats = {
        "model": a.model,
        "pool": a.pool,
        "chance": chance,
        "reference": {k: v for k, v in ref.items()},
        "raw": raw.tolist(),
        "gc_removed": nogc.tolist(),
        "best_layer": best,
    }
    json.dump(stats, open(G / f"layer_chrom_{a.model}_{a.pool}_boot.json", "w"), indent=1)

    plt.rcParams.update(
        {"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}
    )
    fig = plt.figure(figsize=(10, 8.6))
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.15, 1, 1], hspace=0.28, wspace=0.08, left=0.07, right=0.87, top=0.97, bottom=0.06
    )
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(nL)
    for arr, col, lab in ((raw, S1, "embedding"), (nogc, S2, "embedding, GC removed")):
        ax.fill_between(x, arr[:, 1], arr[:, 2], color=col, alpha=0.18, linewidth=0)
        ax.plot(x, arr[:, 0], color=col, lw=2, marker="o", ms=4, label=lab)
    for (lab, (m, lo, hi)), ls in zip(ref.items(), ("--", ":")):
        ax.axhline(m * 100, color=MUTED, lw=1.2, ls=ls)
        ax.text(nL - 0.6, m * 100, lab, color=MUTED, va="center", fontsize=8.5)
    ax.axhline(chance * 100, color=MUTED, lw=1, alpha=0.6)
    ax.text(nL - 0.6, chance * 100, "chance", color=MUTED, va="center", fontsize=8.5)
    ax.set_xlim(-0.5, nL - 0.7)
    ax.set_xticks(x)
    ax.set_xlabel("layer (0 = input embedding)")
    ax.set_ylabel("neighbours on the same\nchromosome (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.text(-0.075, 1.02, "a", transform=ax.transAxes, fontsize=13, fontweight="bold")

    for col, j in enumerate(show):
        U = A[:, j] / np.linalg.norm(A[:, j], axis=1, keepdims=True)
        Y = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=0).fit_transform(U)
        a1, a2 = fig.add_subplot(gs[1, col]), fig.add_subplot(gs[2, col])
        sc = a1.scatter(Y[:, 0], Y[:, 1], c=gc * 100, cmap=GC_CMAP, s=3, linewidths=0)
        rest = ~np.isin(chrom, list(HIGHLIGHT))
        a2.scatter(Y[rest, 0], Y[rest, 1], color="#c9c8c3", s=3, linewidths=0)
        for c, colr in HIGHLIGHT.items():
            m = chrom == c
            a2.scatter(Y[m, 0], Y[m, 1], color=colr, s=6, linewidths=0.3, edgecolors="white", label=f"chr{c}")
        tag = {0: "input", best: "best", nL - 1: "last"}[j]
        a1.set_title(f"layer {j} ({tag}): {raw[j, 0]:.1f}%", fontsize=9.5, color=INK)
        for axx in (a1, a2):
            axx.set_xticks([])
            axx.set_yticks([])
            for s in axx.spines.values():
                s.set_color(GRID)
        if col == 0:
            a1.set_ylabel("coloured by GC", fontsize=9)
            a2.set_ylabel("three chromosomes", fontsize=9)
            a1.text(-0.12, 1.06, "b", transform=a1.transAxes, fontsize=13, fontweight="bold")
    cax = fig.add_axes([0.885, 0.38, 0.012, 0.22])
    fig.colorbar(sc, cax=cax, label="window GC (%)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6) for c in HIGHLIGHT.values()]
    fig.legend(
        h,
        ["chr4 (lowest GC)", "chr19 (highest GC)", "chr1 (largest)"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.47, 0.0),
        frameon=False,
        fontsize=8.5,
    )
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_layer_chrom_{a.model}_{a.pool}.{ext}", dpi=200)
    print(
        f"best layer {best}: {raw[best, 0]:.2f}% [{raw[best, 1]:.2f}, {raw[best, 2]:.2f}] | last "
        f"{raw[-1, 0]:.2f}% [{raw[-1, 1]:.2f}, {raw[-1, 2]:.2f}] | 4-mers "
        f"{ref['4-mer counts'][0] * 100:.2f}% [{ref['4-mer counts'][1] * 100:.2f}, "
        f"{ref['4-mer counts'][2] * 100:.2f}] | GC alone {ref['GC alone'][0] * 100:.2f}% | "
        f"chance {chance * 100:.2f}%"
    )
    print(f"-> figures/fig_layer_chrom_{a.model}_{a.pool}.png")


if __name__ == "__main__":
    main()
