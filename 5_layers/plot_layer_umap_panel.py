"""UMAP at the first, best and last layer of every model, and the neighbour rate by layer"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json
import sys
from pathlib import Path

import numpy as np

from chromrep import paths as CP
from chromrep.configs import GC_CMAP  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_layer_chrom import boot, per_window_rate, residualise  # noqa: E402

G = CP.RESULTS
FIG = CP.FIGURES
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
HIGHLIGHT = {4: S2, 19: S3, 1: S1}
# (model, pooling, row label, block): block 0 = the HyenaDNA flavours, block 1 = the rest
ROWS = [
    ("hyena", "mean", "HyenaDNA, mean", 0),
    ("hyena", "last", "HyenaDNA, last token", 0),
    ("jepa131k", "mean", "HyenaDNA-JEPA", 0),
    ("caduceus", "mean", "Caduceus", 1),
    ("ntv3", "mean", "NTv3", 1),
    ("genos", "mean", "Genos, mean", 1),
    ("genoseod", "last", "Genos, last token", 1),
]  # at <EOD>: layer_chrom_genoseod (5_layers/02_layers_sharded)


def config_id(model, pool):
    """The configuration name --drop takes, the same in every figure script."""
    if model == "genoseod":
        return "genos_eod"
    return {"hyena": "zeroshot"}.get(model, model) + ("_last" if pool == "last" else "")


# the cached json keys, shortened for the figure
REF_LABEL = {"4-mer counts": "4-mer", "GC alone": "GC"}


def rate_curves(model, pool, z):
    """Per layer: same-chromosome rate with 95% interval, raw and GC-removed, plus 4-mer and GC references."""
    cache = CP.tagged(G / f"layer_chrom_{model}_{pool}_boot.json")
    if cache.exists():
        d = json.load(open(cache))
        return np.array(d["raw"]), np.array(d["gc_removed"]), d["reference"], d["chance"]
    A, chrom, start, gc = z[pool].astype(np.float64), z["chrom"], z["start"], z["gc"]
    k4 = z["k4"].astype(np.float64)
    k4z = (k4 - k4.mean(0)) / (k4.std(0) + 1e-12)
    ref = {
        "4-mer counts": boot(per_window_rate(k4z, chrom, start), chrom),
        "GC alone": boot(per_window_rate(gc[:, None], chrom, start, metric="abs"), chrom),
    }
    chance = (np.bincount(chrom).max() - 1) / (len(chrom) - 1)
    raw, nogc = [], []
    for j in range(A.shape[1]):
        X = A[:, j]
        if np.allclose(X, X[0]):  # HyenaDNA last token at layer 0: one vector for all windows
            raw.append((np.nan,) * 3)
            nogc.append((np.nan,) * 3)
            continue
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        raw.append(boot(per_window_rate(U, chrom, start), chrom))
        nogc.append(boot(per_window_rate(residualise(U, gc), chrom, start), chrom))
    raw, nogc = np.array(raw) * 100, np.array(nogc) * 100
    json.dump(
        {
            "model": model,
            "pool": pool,
            "chance": chance,
            "reference": ref,
            "raw": raw.tolist(),
            "gc_removed": nogc.tolist(),
        },
        open(cache, "w"),
        indent=1,
    )
    return raw, nogc, ref, chance


def draw_single(model, pool, label):
    """One model, for a slide: UMAPs at first, best and last layer, and its per-layer same-chromosome rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    z = np.load(G / f"layer_chrom_{model}.npz")
    js = json.load(open(G / f"layer_chrom_{model}.json"))
    A, chrom, gc = z[pool], z["chrom"], z["gc"]
    rates = [np.nan if x["same_chrom_rate"] is None else x["same_chrom_rate"] for x in js["pools"][pool]]
    nL, best = A.shape[1], int(np.nanargmax(rates))
    cache_f = CP.tagged(G / "layer_umap_coords.npz")
    cache = dict(np.load(cache_f)) if cache_f.exists() else {}
    n_cached = len(cache)

    W, H = 16.0, 6.5
    fig = plt.figure(figsize=(W, H))

    def box(x_in, y_top_in, w_in, h_in):
        return fig.add_axes([x_in / W, 1 - (y_top_in + h_in) / H, w_in / W, h_in / H])

    U_, GAP, X0, TOP = 1.9, 0.08, 0.75, 0.75
    sc = None
    for col, (j, tag) in enumerate(
        ((1, "first layer"), (best, f"best layer ({best})"), (nL - 1, f"last layer ({nL - 1})"))
    ):
        ck = f"{model}|{pool}|{j}"
        if ck in cache:
            Y = cache[ck]
        else:
            Uv = A[:, j] / np.linalg.norm(A[:, j], axis=1, keepdims=True)
            Y = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=0).fit_transform(Uv)
            cache[ck] = Y
        x_in = X0 + col * (U_ + GAP)
        a1, a2 = box(x_in, TOP, U_, U_), box(x_in, TOP + U_ + GAP, U_, U_)
        sc = a1.scatter(Y[:, 0], Y[:, 1], c=gc * 100, cmap=GC_CMAP, s=2.5, linewidths=0, vmin=33, vmax=60)
        rest = ~np.isin(chrom, list(HIGHLIGHT))
        a2.scatter(Y[rest, 0], Y[rest, 1], color="#c9c8c3", s=2.5, linewidths=0)
        for c, colr in HIGHLIGHT.items():
            m = chrom == c
            a2.scatter(Y[m, 0], Y[m, 1], color=colr, s=7, linewidths=0.3, edgecolors="white")
        a1.set_title(tag, fontsize=17, color=INK, pad=5)
        for axx in (a1, a2):
            axx.set_xticks([])
            axx.set_yticks([])
            for sp in axx.spines.values():
                sp.set_color(GRID)
        if col == 0:
            a1.set_ylabel("GC", fontsize=16, color=MUTED)
            a2.set_ylabel("chromosomes", fontsize=16, color=MUTED)
            a1.text(-0.32, 1.17, "a", transform=a1.transAxes, fontsize=24, fontweight="bold", va="bottom")
    # (a)'s own keys, below it: the highlighted chromosomes, then the GC scale
    a_w = 3 * U_ + 2 * GAP
    a_bottom = TOP + 2 * U_ + GAP
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=11) for c in HIGHLIGHT.values()]
    fig.legend(
        h,
        ["chr4 (lowest GC)", "chr19 (highest GC)", "chr1 (largest)"],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=((X0 + a_w / 2) / W, 1 - (a_bottom + 0.08) / H),
        frameon=False,
        fontsize=15,
        handletextpad=0.2,
        columnspacing=1.0,
    )
    cax = box(X0 + 0.15 * a_w, a_bottom + 0.62, 0.7 * a_w, 0.15)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("window GC (%)", fontsize=15, labelpad=3)
    cb.ax.tick_params(labelsize=13)
    if len(cache) != n_cached:
        np.savez(cache_f, **cache)

    # (b) per-layer neighbour rate
    raw, nogc, ref, chance = rate_curves(model, pool, z)
    XB = 8.0
    ax = box(XB, TOP, W - XB - 0.4, 2 * U_ + GAP)
    x = np.arange(len(raw))
    for arr, colr, lab in ((raw, S1, "embedding"), (nogc, S2, "embedding, GC removed")):
        ax.fill_between(x, arr[:, 1], arr[:, 2], color=colr, alpha=0.18, linewidth=0)
        ax.plot(x, arr[:, 0], color=colr, lw=2.2, marker="o", ms=4, label=lab)
    for (lab, (m, lo, hi)), ls in zip(ref.items(), ("--", ":")):
        ax.axhline(m * 100, color=MUTED, lw=1.4, ls=ls, label=f"{REF_LABEL.get(lab, lab)} ({100 * m:.1f}%)")
    ax.set_xlim(-0.5, len(raw) - 0.5)
    ax.set_xticks(x[::2] if len(raw) > 12 else x)
    ax.tick_params(labelsize=14)
    ax.set_xlabel("layer", fontsize=17)
    ax.set_ylabel("% neighbours on the same chr", fontsize=17)
    ax.set_ylim(3.5, np.ceil(max(np.nanmax(raw[:, 2]), np.nanmax(nogc[:, 2])) + 0.5))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), fontsize=15, frameon=False, ncol=2, columnspacing=1.5)
    ax.text(-0.17, 1.02, "b", transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom")
    fig.suptitle(label, fontsize=22, x=0.5, y=0.99, va="top")

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_layer_umap_{model}_{pool}{CP.SUFFIX}.{ext}", dpi=200, facecolor="white")
    print(f"-> figures/fig_layer_umap_{model}_{pool}.png")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        default="",
        help="one model on its own as two panels, e.g. ntv3 or hyena:last; " "writes fig_layer_umap_<model>_<pool>.png",
    )
    ids = [config_id(r[0], r[1]) for r in ROWS]
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=ids,
        metavar="CONFIG",
        help="leave these rows out of the panel figure (e.g. genos_eod); it is then written as "
        f"fig_layer_umap_panel_<n>cfg.png, so the full figure is never overwritten. One of {ids}. "
        "Ignored with --only",
    )
    a = ap.parse_args()
    if a.only:
        m, _, pool = a.only.partition(":")
        row = [r for r in ROWS if r[0] == m and r[1] == (pool or "mean")]
        if not row:
            raise SystemExit(f"unknown model {a.only}; one of {[f'{r[0]}:{r[1]}' for r in ROWS]}")
        draw_single(*row[0][:3])
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    kept = [r for r in ROWS if config_id(r[0], r[1]) not in a.drop]
    sfx = CP.SUFFIX + (f"_{len(kept)}cfg" if a.drop else "")
    rows = [r for r in kept if (G / f"layer_chrom_{r[0]}.npz").exists() and (G / f"layer_chrom_{r[0]}.json").exists()]
    blocks = [[r for r in rows if r[3] == b] for b in (0, 1)]
    nrow = max(len(b) for b in blocks)

    # fixed layout (inches): two blocks side by side, each a row label, three UMAPs, a spacer, the rate panel
    U_, GAP_IN, GAP_MODEL = 1.30, 0.06, 0.42
    LBL, SPACER, RATE_W = 0.88, 0.68, 2.70
    BLOCK_W = LBL + 3 * U_ + 2 * 0.05 + SPACER + RATE_W
    BLOCK_GAP, RIGHT, TOP, BOT = 0.75, 1.40, 0.30, 0.88
    block = 2 * U_ + GAP_IN
    W = 2 * BLOCK_W + BLOCK_GAP + RIGHT
    H = TOP + nrow * block + (nrow - 1) * GAP_MODEL + BOT
    fig = plt.figure(figsize=(W, H))

    def box(x_in, y_top_in, w_in, h_in):
        return fig.add_axes([x_in / W, 1 - (y_top_in + h_in) / H, w_in / W, h_in / H])

    cache_f = CP.tagged(G / "layer_umap_coords.npz")
    cache = dict(np.load(cache_f)) if cache_f.exists() else {}
    n_cached = len(cache)

    ymax = 0
    sc, rate_axes = None, []
    for bi, brows in enumerate(blocks):
        x_base = bi * (BLOCK_W + BLOCK_GAP)
        for r, (model, pool, label, _) in enumerate(brows):
            y0 = TOP + r * (block + GAP_MODEL)
            z = np.load(G / f"layer_chrom_{model}.npz")
            js = json.load(open(G / f"layer_chrom_{model}.json"))
            A, chrom, gc = z[pool], z["chrom"], z["gc"]
            # None = a layer where every window has the same vector (a last token at layer 0)
            rates = [np.nan if x["same_chrom_rate"] is None else x["same_chrom_rate"] for x in js["pools"][pool]]
            nL = A.shape[1]
            best = int(np.nanargmax(rates))
            # first column is layer 1: HyenaDNA last token at layer 0 is identical in every window
            for col, (j, tag) in enumerate(((1, "first"), (best, "best"), (nL - 1, "last"))):
                ck = f"{model}|{pool}|{j}"
                if ck in cache:
                    Y = cache[ck]
                else:
                    U = A[:, j] / np.linalg.norm(A[:, j], axis=1, keepdims=True)
                    Y = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=0).fit_transform(U)
                    cache[ck] = Y
                x_in = x_base + LBL + col * (U_ + 0.05)
                a1, a2 = box(x_in, y0, U_, U_), box(x_in, y0 + U_ + GAP_IN, U_, U_)
                sc = a1.scatter(Y[:, 0], Y[:, 1], c=gc * 100, cmap=GC_CMAP, s=1.2, linewidths=0, vmin=33, vmax=60)
                rest = ~np.isin(chrom, list(HIGHLIGHT))
                a2.scatter(Y[rest, 0], Y[rest, 1], color="#c9c8c3", s=1.2, linewidths=0)
                for c, colr in HIGHLIGHT.items():
                    m = chrom == c
                    a2.scatter(Y[m, 0], Y[m, 1], color=colr, s=3.5, linewidths=0.2, edgecolors="white")
                if r == 0:
                    a1.set_title(tag, fontsize=11, color=INK, pad=3)
                for axx in (a1, a2):
                    axx.set_xticks([])
                    axx.set_yticks([])
                    for sp in axx.spines.values():
                        sp.set_color(GRID)
                if col == 0:
                    a1.set_ylabel("GC", fontsize=9.5, color=MUTED)
                    a2.set_ylabel("chromosomes", fontsize=9.5, color=MUTED)
                    a1.text(
                        -0.46,
                        -GAP_IN / (2 * U_),
                        label,
                        transform=a1.transAxes,
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=11,
                        fontweight="bold",
                        color=INK,
                    )
            raw, nogc, ref, chance = rate_curves(model, pool, z)
            ax = box(x_base + LBL + 3 * U_ + 0.1 + SPACER, y0, RATE_W, block)
            x = np.arange(len(raw))
            for arr, colr, lab in ((raw, S1, "embedding"), (nogc, S2, "embedding, GC removed")):
                ax.fill_between(x, arr[:, 1], arr[:, 2], color=colr, alpha=0.18, linewidth=0)
                ax.plot(x, arr[:, 0], color=colr, lw=1.6, marker="o", ms=2.6, label=lab)
            for (lab, (m, lo, hi)), ls in zip(ref.items(), ("--", ":")):
                ax.axhline(m * 100, color=MUTED, lw=1.0, ls=ls)
                ax.text(len(raw) - 0.3, m * 100, REF_LABEL.get(lab, lab), color=MUTED, va="center", fontsize=9)
            ax.set_xlim(-0.5, len(raw) - 0.5)
            ax.set_xticks(x[::2] if len(raw) > 12 else x)
            ax.tick_params(labelsize=9)
            ax.set_xlabel("layer", fontsize=10, labelpad=1)
            ax.set_ylabel("% neighbours on the same chr", fontsize=9)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            rate_axes.append(ax)
            ymax = max(ymax, np.nanmax(raw[:, 2]), np.nanmax(nogc[:, 2]))
    for ax in rate_axes:
        ax.set_ylim(3.5, np.ceil(ymax + 0.5))
    if len(cache) != n_cached:
        np.savez(cache_f, **cache)
        print(f"cached {len(cache) - n_cached} new UMAP layouts -> {cache_f.name}")

    cax = fig.add_axes([(W - 0.75) / W, 0.5 - 1.3 / H, 0.13 / W, 2.6 / H])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("window GC (%)", fontsize=11)
    cb.ax.tick_params(labelsize=9.5)
    # one legend for the whole figure: the curves and the highlighted chromosomes
    h = [plt.Line2D([], [], color=S1, lw=1.8, marker="o", ms=4), plt.Line2D([], [], color=S2, lw=1.8, marker="o", ms=4)]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, ms=6) for c in HIGHLIGHT.values()]
    fig.legend(
        h,
        ["embedding", "embedding, GC removed", "chr4 (lowest GC)", "chr19 (highest GC)", "chr1 (largest)"],
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.10 / H),
        frameon=False,
        fontsize=10.5,
        columnspacing=2.2,
        handletextpad=0.6,
    )
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_layer_umap_panel{sfx}.{ext}", dpi=200)
    print(
        f"{len(rows)} rows in 2 blocks: "
        f"{[r[2] for r in blocks[0]]} | {[r[2] for r in blocks[1]]} "
        f"-> figures/fig_layer_umap_panel{sfx}.png  ({W:.1f} x {H:.1f} in)"
    )


if __name__ == "__main__":
    main()
