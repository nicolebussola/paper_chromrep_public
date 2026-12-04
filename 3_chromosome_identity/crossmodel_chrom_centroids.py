"""Distances between chromosome centroids in each model, against GC"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP

G = CP.RESULTS
OUT = G / "crossmodel_chrom_centroids.json"
FIG = CP.FIGURES / "fig_crossmodel_chrom_centroids"
COMP = G / "refwin22_composition.npz"
MODELS = [
    ("zeroshot", "refwin_hyena_zeroshot_full.npz", "HyenaDNA mean pooling"),
    ("zeroshot_last", "refwin_hyena_zeroshot_lasttoken_full.npz", "HyenaDNA last token"),
    ("jepa131k", f"refwin_{CP.JEPA_RETRAIN_TAG}_full.npz", "HyenaDNA-JEPA"),
    ("genos", "refwin_genos_full.npz", "Genos mean pooling"),
    ("genos_eod", "refwin_genoseod_lasttoken_full.npz", "Genos last token"),  # at <EOD>
    ("caduceus", "refwin_caduceus_full.npz", "Caduceus"),
    ("ntv3", "refwin_ntv3_full.npz", "NTv3"),
]
PLOT_SKIP = set()  # configurations kept in the json but left out of the figure
GEOMS = ("raw", "centred")
N_PERM = 10000
SEED = 7
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def unit(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def rank(v):
    """Ranks with ties averaged, so Pearson on ranks is Spearman (avoids a scipy import here)."""
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), float)
    r[o] = np.arange(len(v), dtype=float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def pear(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spear(a, b):
    return pear(rank(a), rank(b))


def partial(a, b, c):
    """Correlation of a and b with c regressed out of both."""
    A = np.c_[np.ones(len(c)), c]
    ra = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    rb = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    return pear(ra, rb)


def classical_mds(D):
    """gcresid_centroid_check.classical_mds: exact 2-D embedding of a distance matrix, no fitting."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D**2) @ J
    w, V = np.linalg.eigh(B)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    return V[:, :2] * np.sqrt(np.clip(w[:2], 0, None)), w


def draw(geom, D, have, chroms, gc_c, res, labels, path, metric="euclidean"):
    """One heat map per model: chromosome centroid distances, chromosomes ordered by GC."""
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
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
        }
    )
    keys = [k for k in have if k not in PLOT_SKIP]
    o = np.argsort(gc_c)  # chromosomes low GC -> high GC
    names = [str(int(chroms[i])) for i in o]
    ncol = 4 if len(keys) > 6 else 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 4.9 * nrow), squeeze=False)
    axes = axes.ravel()
    for i, (ax, k) in enumerate(zip(axes, keys)):
        M = D[geom][k][np.ix_(o, o)].copy()
        M[np.triu_indices(len(names), 0)] = np.nan
        im = ax.imshow(M, cmap="magma_r", interpolation="nearest")
        ax.set_xticks(range(len(names)), names, fontsize=12, rotation=90)
        ax.set_yticks(range(len(names)), names, fontsize=12)
        ax.set_title(labels[k], fontsize=22, color=INK, pad=6)
        if i >= len(keys) - ncol:
            ax.set_xlabel("chromosome, ordered by GC", fontsize=17, color=INK2, labelpad=5)
        if i % ncol == 0:
            ax.set_ylabel("chromosome, ordered by GC", fontsize=17, color=INK2, labelpad=5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=13)
        cb.set_label(("cosine" if metric == "cosine" else "Euclidean") + " distance", fontsize=15, color=INK2)
    for ax in axes[len(keys) :]:  # the spare cell when the panels do not fill the grid
        ax.axis("off")
    fig.tight_layout(h_pad=0.2)
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {path.with_suffix('.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--figure-only", action="store_true", help="redraw from the embeddings, skipping the 10,000-permutation tests"
    )
    ap.add_argument(
        "--cosine",
        action="store_true",
        help="use cosine distance (1-cos) instead of the default Euclidean; "
        "the two give identical orderings, see the note in main()",
    )
    plotted = [m[0] for m in MODELS if m[0] not in PLOT_SKIP]
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=plotted,
        metavar="CONFIG",
        help="leave these configurations out (e.g. genos_eod); the figures and the json then get a "
        f"_<n>cfg suffix, so the full figure is never overwritten. One of {plotted}",
    )
    args = ap.parse_args()
    metric = "cosine" if args.cosine else "euclidean"
    models = [m for m in MODELS if m[0] not in args.drop]
    sfx = CP.SUFFIX + (f"_{len([m for m in models if m[0] not in PLOT_SKIP])}cfg" if args.drop else "")
    msfx = "_cosine" if metric == "cosine" else ""  # the Euclidean JSON, the default, keeps the plain name
    fsfx = "_cosine" if metric == "cosine" else "_euclid"  # Supp. Fig. 1 is fig_crossmodel_chrom_centroids_euclid
    fig_base = FIG.with_name(FIG.name + fsfx + sfx)
    out_json = OUT.with_name(OUT.stem + msfx + sfx + OUT.suffix)

    comp = np.load(COMP, allow_pickle=True)
    chrom = comp["chrom"].astype(int)
    gc = comp["gc"].astype(float)
    chroms = np.unique(chrom)
    n_c = len(chroms)
    iu = np.triu_indices(n_c, 1)
    gc_c = np.array([gc[chrom == c].mean() for c in chroms])
    n_win = np.array([(chrom == c).sum() for c in chroms], float)
    dgc = np.abs(gc_c[:, None] - gc_c[None, :])[iu]
    dsize = np.abs(np.log(n_win)[:, None] - np.log(n_win)[None, :])[iu]
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(n_c) for _ in range(N_PERM)]

    D, dim, shared, have = {g: {} for g in GEOMS}, {}, {}, []
    for key, fname, _ in models:
        p = G / fname
        if not p.exists():
            print(f"{key}: {fname} missing, skipped")
            continue
        z = np.load(p, allow_pickle=True)
        if not np.array_equal(z["chrom"].astype(int), chrom):
            raise SystemExit(f"{fname}: window order differs from the reference set")
        U = unit(z["emb"].astype(np.float64))
        mu = U.mean(0)
        # the shared component: how much of a unit embedding's length lies along the mean window vector
        shared[key] = float(np.linalg.norm(mu) ** 2)
        dim[key] = int(U.shape[1])
        for g, X in (("raw", U), ("centred", U - mu)):
            C = unit(np.stack([X[chrom == c].mean(0) for c in chroms]))
            d_cos = 1.0 - C @ C.T
            D[g][key] = d_cos if metric == "cosine" else np.sqrt(np.clip(2.0 * d_cos, 0.0, None))
        have.append(key)
    if len(have) < 2:
        raise SystemExit("need at least two models")

    # the panels carry no permutation statistic, so a redraw needs only the centroid distances
    if args.figure_only:
        FIG.parent.mkdir(parents=True, exist_ok=True)
        for g in GEOMS:
            path = fig_base if g == "raw" else fig_base.with_name(FIG.name + "_centred" + fsfx + sfx)
            draw(g, D, have, chroms, gc_c, {}, {m[0]: m[2] for m in MODELS}, path, metric)
        return

    res = {
        "windows": int(len(chrom)),
        "chromosomes": int(n_c),
        "dimensions": dim,
        "shared_component_share_of_squared_length": shared,
        "n_perm": N_PERM,
        "geometries": {
            "raw": "chromosome mean embeddings of unit window vectors (not centroids in the genomic sense)",
            "centred": "mean window vector removed before averaging",
        },
        "chromosome_mean_gc": {int(c): float(g) for c, g in zip(chroms, gc_c)},
    }

    for g in GEOMS:
        vs_gc, pairs = {}, {}
        for k in have:
            v = D[g][k][iu]
            obs = pear(v, dgc)
            null = np.array([pear(D[g][k][np.ix_(o, o)][iu], dgc) for o in perms])
            vs_gc[k] = {
                "pearson": obs,
                "spearman": spear(v, dgc),
                "partial_pearson_given_chrom_size": partial(v, dgc, dsize),
                "null_mean": float(null.mean()),
                "null_q95": float(np.quantile(null, 0.95)),
                "p": float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + N_PERM)),
            }
        for i, a in enumerate(have):
            for b in have[i + 1 :]:
                obs = pear(D[g][a][iu], D[g][b][iu])
                null = np.array([pear(D[g][a][np.ix_(o, o)][iu], D[g][b][iu]) for o in perms])
                pairs[f"{a}|{b}"] = {
                    "pearson": obs,
                    "spearman": spear(D[g][a][iu], D[g][b][iu]),
                    "null_mean": float(null.mean()),
                    "p": float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + N_PERM)),
                }
        flat = {}
        for k in have:
            _, w = classical_mds(D[g][k])
            pos = np.clip(w, 0, None)
            flat[k] = {"dim1_share": float(pos[0] / pos.sum()), "dim2_share": float(pos[1] / pos.sum())}
        res[g] = {"centroid_distance_vs_delta_gc": vs_gc, "model_pairs": pairs, "centroid_cloud_flatness": flat}

    json.dump(res, open(out_json, "w"), indent=2)

    lab = {m[0]: m[2] for m in MODELS}
    print(f"{'model':32s} {'dim':>5s} {'shared':>7s} |" + "".join(f"  {g:>8s} r   rho   partial" for g in GEOMS))
    for k in have:
        row = f"{lab[k]:32s} {dim[k]:5d} {100*shared[k]:6.1f}% |"
        for g in GEOMS:
            s = res[g]["centroid_distance_vs_delta_gc"][k]
            row += f"  {s['pearson']:+9.3f} {s['spearman']:+5.2f} " f"{s['partial_pearson_given_chrom_size']:+8.2f}"
        print(row)
    for g in GEOMS:
        rs = [v["pearson"] for v in res[g]["model_pairs"].values()]
        ps = [v["p"] for v in res[g]["model_pairs"].values()]
        print(
            f"\n{g}: agreement between models r {min(rs):+.3f} to {max(rs):+.3f} "
            f"over {len(rs)} pairs, max p {max(ps):.4f}"
        )

    FIG.parent.mkdir(parents=True, exist_ok=True)
    for g in GEOMS:
        draw(
            g,
            D,
            have,
            chroms,
            gc_c,
            res,
            lab,
            fig_base if g == "raw" else fig_base.with_name(FIG.name + "_centred" + fsfx + sfx),
            metric,
        )
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
