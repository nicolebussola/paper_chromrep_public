"""Is the chromosome-GC correlation robust? Supplementary"""

import pathlib as _cr_pl
import sys as _cr_sys

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from chromrep import paths as CP  # noqa: E402

G = CP.RESULTS
OUT_JSON = CP.tagged(G / "chrom_centroid_robustness.json")
OUT_FIG = CP.tagged(CP.FIGURES / "fig_chrom_centroid_robustness.pdf")
CONFIGS = [  # key, file, label, colour, mean pooling
    ("zeroshot", "refwin_hyena_zeroshot_full.npz", "HyenaDNA mean pooling", "#4a3aa7", True),
    ("zeroshot_last", "refwin_hyena_zeroshot_lasttoken_full.npz", "HyenaDNA last token", "#8f7ee6", False),
    ("caduceus", "refwin_caduceus_full.npz", "Caduceus", "#1baf7a", True),
    ("ntv3", "refwin_ntv3_full.npz", "NTv3", "#eda100", True),
    ("genos", "refwin_genos_full.npz", "Genos mean pooling", "#e87ba4", True),
    ("genos_eod", "refwin_genoseod_lasttoken_full.npz", "Genos last token", "#f2a8c6", False),
    ("jepa131k", f"refwin_{CP.JEPA_RETRAIN_TAG}_full.npz", "HyenaDNA-JEPA", "#2a78d6", True),
]
NORMS = (
    ("none", "none"),
    ("unit", "unit length (Fig. 1b)"),
    ("standardised", "standardised"),
    ("whitened", "whitened"),
)
NS = (10, 25, 50, 100, 250)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def transform(emb, norm):
    """Sequence embeddings after the normalisation, and whether chromosome means are re-normalised before distances."""
    if norm == "none":
        return emb, False
    if norm == "standardised":
        sd = emb.std(0)
        return (emb - emb.mean(0)) / np.where(sd > 0, sd, 1.0), False
    if norm == "whitened":
        Xc = emb - emb.mean(0)
        w, V = np.linalg.eigh(Xc.T @ Xc / (len(Xc) - 1))
        keep = w > 1e-8 * w.max()
        return Xc @ (V[:, keep] / np.sqrt(w[keep])), False
    return emb / np.linalg.norm(emb, axis=1, keepdims=True), True


def means(X, rows):
    return np.stack([X[r].mean(0) for r in rows])


def pair_dist(C, renorm):
    if renorm:
        C = C / np.linalg.norm(C, axis=1, keepdims=True)
    sq = (C * C).sum(1)
    return np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * C @ C.T, 0, None))


def perm_p(obs, null):
    return float((np.abs(null) >= abs(obs)).sum() + 1) / (len(null) + 1)


def compute(cfgs, chrom, gc, n_perm, n_draw, seed):
    chroms = np.unique(chrom)
    rows = [np.flatnonzero(chrom == c) for c in chroms]
    gc_c = np.array([gc[r].mean() for r in rows])
    anchor = int(np.argmin(gc_c))
    iu = np.triu_indices(len(chroms), 1)
    dgc = np.abs(gc_c[:, None] - gc_c[None, :])
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(chroms)) for _ in range(n_perm)]
    res = {
        "chromosomes": chroms.tolist(),
        "anchor_chromosome": int(chroms[anchor]),
        "sequences_per_chromosome": [len(r) for r in rows],
        "configs": {},
    }
    draws = {n: [[rng.choice(r, n, replace=False) for r in rows] for _ in range(n_draw)] for n in NS}
    for key, emb in cfgs.items():
        out = {"normalisation": {}, "subsample": {}, "pairs": {}}
        for norm, _ in NORMS:
            X, renorm = transform(emb, norm)
            D = pair_dist(means(X, rows), renorm)
            d = D[anchor]
            rho = float(spearmanr(d, gc_c).statistic)
            null = np.array([spearmanr(d, gc_c[o]).statistic for o in perms])
            pr = float(spearmanr(D[iu], dgc[iu]).statistic)
            pnull = np.array([spearmanr(D[iu], dgc[o][:, o][iu]).statistic for o in perms[:2000]])
            out["normalisation"][norm] = {
                "spearman_vs_gc": rho,
                "p": perm_p(rho, null),
                "pairs_spearman_vs_delta_gc": pr,
                "pairs_p": perm_p(pr, pnull),
                "distance_from_anchor": (d / d.max()).tolist(),
            }
            if norm == "unit":
                out["pairs"] = {"distance": D.tolist(), "spearman_vs_delta_gc": pr, "p": perm_p(pr, pnull)}
        X, _ = transform(emb, "unit")
        for n in NS:
            r = []
            for dr in draws[n]:
                C = means(X, dr)
                g = np.array([gc[i].mean() for i in dr])
                r.append(spearmanr(pair_dist(C, True)[anchor], g).statistic)
            r = np.array(r)
            out["subsample"][str(n)] = {
                "median": float(np.median(r)),
                "q2.5": float(np.percentile(r, 2.5)),
                "q97.5": float(np.percentile(r, 97.5)),
                "min": float(r.min()),
            }
        res["configs"][key] = out
        nn = out["normalisation"]
        print(
            f"  {key:14s} "
            + "  ".join(f"{k} {v['spearman_vs_gc']:+.3f}/{v['pairs_spearman_vs_delta_gc']:+.3f}" for k, v in nn.items())
            + "  | n=10 median "
            + f"{out['subsample']['10']['median']:+.3f}",
            flush=True,
        )
    res["chromosome_mean_gc"] = gc_c.tolist()
    return res


def plot(res, labels, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "axes.edgecolor": "#8a8983",
        }
    )
    keys = list(res["configs"])
    fig = plt.figure(figsize=(7.2, 7.4))
    top = fig.add_gridspec(1, 2, width_ratios=(1, 1), wspace=0.3, left=0.09, right=0.98, top=0.93, bottom=0.63)
    bot = fig.add_gridspec(2, 4, hspace=0.28, wspace=0.3, left=0.05, right=0.99, top=0.53, bottom=0.03)

    def tidy(ax):
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    allr = [v["q2.5"] for c in res["configs"].values() for v in c["subsample"].values()]
    lo = min(0.0, np.floor(min(allr) * 10) / 10)
    gcc = np.array(res["chromosome_mean_gc"]) * 100
    order = np.argsort(gcc)
    anchor = res["anchor_chromosome"]

    # a: Fig. 1b without normalisation, distance scaled to each configuration's maximum
    ax = fig.add_subplot(top[0, 0])
    for k in keys:
        lab, col, mean_pool = labels[k]
        v = np.array(res["configs"][k]["normalisation"]["none"]["distance_from_anchor"])
        ax.plot(v[order], gcc[order], "-", color=col, lw=1.0, alpha=0.9, zorder=2)
        ax.plot(v[order], gcc[order], "o", ms=3.2, mfc=col if mean_pool else "white", mec=col, mew=0.9, zorder=3)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(f"Euclidean distance from chr{anchor}\n(scaled to each configuration's maximum)", fontsize=7)
    ax.set_ylabel("Chromosome mean GC (%)", fontsize=7)
    tidy(ax)
    ax.grid(axis="x", color=GRID, lw=0.5)

    # b: sequences per chromosome
    ax = fig.add_subplot(top[0, 1])
    for k in keys:
        s = res["configs"][k]["subsample"]
        lab, col, mean_pool = labels[k]
        ax.fill_between(
            NS, [s[str(n)]["q2.5"] for n in NS], [s[str(n)]["q97.5"] for n in NS], color=col, alpha=0.12, lw=0
        )
        ax.plot(
            NS,
            [s[str(n)]["median"] for n in NS],
            color=col,
            lw=1.1,
            marker="o",
            ms=2.6,
            ls="-" if mean_pool else (0, (3, 1.5)),
        )
    ax.set_xscale("log")
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.minorticks_off()
    ax.set_ylim(lo, 1.02)
    ax.set_xlabel("Sequences per chromosome", fontsize=7)
    ax.legend(
        [
            Line2D(
                [],
                [],
                color=labels[k][1],
                lw=1.1,
                ls="-" if labels[k][2] else (0, (3, 1.5)),
                marker="o",
                ms=3,
                mfc=labels[k][1] if labels[k][2] else "white",
                mec=labels[k][1],
            )
            for k in keys
        ],
        [labels[k][0] for k in keys],
        fontsize=5.5,
        frameon=False,
        loc="lower right",
        handlelength=2.2,
    )
    ax.set_ylabel("Spearman's correlation", fontsize=7)
    tidy(ax)

    # c: every pair, unit length, each configuration scaled to its own maximum
    names = [str(res["chromosomes"][i]) for i in order]
    cmap, norm = plt.get_cmap("magma_r"), colors.Normalize(0, 1)
    for i, k in enumerate(keys):
        ax = fig.add_subplot(bot[i // 4, i % 4])
        D = np.array(res["configs"][k]["pairs"]["distance"])[np.ix_(order, order)]
        D = D / D.max()
        D[np.triu_indices(len(D))] = np.nan
        ax.imshow(D, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=4)
        ax.set_yticks(range(len(names)), names, fontsize=4)
        ax.tick_params(length=1, pad=1)
        ax.set_title(labels[k][0], fontsize=7, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cax = fig.add_subplot(bot[1, 3])
    cax.set_axis_off()
    bar = cax.inset_axes([0.05, 0.55, 0.9, 0.09])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, orientation="horizontal")
    cb.set_label(
        "Euclidean distance between\nchromosome embeddings\n(scaled to each configuration's\nmaximum)", fontsize=6
    )
    cb.ax.tick_params(labelsize=6, length=2)

    for t, x, y in (("a", 0.01, 0.975), ("b", 0.53, 0.975), ("c", 0.01, 0.565)):
        fig.text(x, y, t, fontsize=11, fontweight="bold", va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved -> {out.with_suffix('.png')} and .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-perm", type=int, default=10000, help="permutations for the p-values")
    ap.add_argument("--n-draw", type=int, default=200, help="random draws per number of sequences (panel b)")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--replot", action="store_true", help="redraw from the json only")
    ap.add_argument("--out", default=str(OUT_FIG))
    a = ap.parse_args()
    labels = {k: (lab, col, mp) for k, _, lab, col, mp in CONFIGS}
    if a.replot:
        res = json.load(open(OUT_JSON))
    else:
        comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
        chrom, gc = comp["chrom"].astype(int), comp["gc"].astype(float)
        cfgs = {}
        for key, fn, lab, _, _ in CONFIGS:
            f = G / fn
            if not f.exists():
                print(f"  missing {fn}, skipping {lab}")
                continue
            d = np.load(f, allow_pickle=True)
            if not np.array_equal(d["chrom"].astype(int), chrom):
                print(f"  {fn} is a different sequence set, skipping {lab}")
                continue
            cfgs[key] = d["emb"].astype(np.float64)
        res = compute(cfgs, chrom, gc, a.n_perm, a.n_draw, a.seed)
        OUT_JSON.write_text(json.dumps(res, indent=1))
        print(f"-> {OUT_JSON}")
    plot(res, labels, Path(a.out))


if __name__ == "__main__":
    main()
