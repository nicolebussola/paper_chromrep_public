"""Chromosome and GC structure of the reference windows with pretrained vs random weights (Supp. Fig. 4)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np
from plot_patient_chrom_umap import r2  # noqa: E402

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py
from chromrep.configs import GC_CMAP  # noqa: E402

G = CP.RESULTS
FIG = CP.FIGURES
COMP = G / "refwin22_composition.npz"
CHUNK = 131072
EXCLUDE = 5  # same-chromosome windows this many windows away or closer are not neighbour candidates
# (arm, file, label, model row, pretrained?)
ARMS = [
    ("hyena_mean", "refwin_hyena_zeroshot_full.npz", "HyenaDNA mean, pretrained", "HyenaDNA mean pooling", True),
    (
        "hyena_mean_rand1",
        "refwin_hyena_randinit1_full.npz",
        "HyenaDNA mean, random seed 1",
        "HyenaDNA mean pooling",
        False,
    ),
    (
        "hyena_last",
        "refwin_hyena_zeroshot_lasttoken_full.npz",
        "HyenaDNA last, pretrained",
        "HyenaDNA last token",
        True,
    ),
    (
        "hyena_last_rand1",
        "refwin_hyena_randinit1_lasttoken_full.npz",
        "HyenaDNA last, random seed 1",
        "HyenaDNA last token",
        False,
    ),
    ("caduceus", "refwin_caduceus_full.npz", "Caduceus, pretrained", "Caduceus", True),
    ("caduceus_rand1", "refwin_caduceus_randinit1_full.npz", "Caduceus, random seed 1", "Caduceus", False),
    ("ntv3", "refwin_ntv3_full.npz", "NTv3, pretrained", "NTv3", True),
    ("ntv3_rand1", "refwin_ntv3_randinit1_full.npz", "NTv3, random seed 1", "NTv3", False),
    # Genos: both random files come from one <EOD> pass; HyenaDNA-JEPA has no random arm.
    ("genos_mean", "refwin_genos_full.npz", "Genos mean, pretrained", "Genos mean pooling", True),
    ("genos_mean_rand1", "refwin_genos_randinit1_full.npz", "Genos mean, random seed 1", "Genos mean pooling", False),
    ("genos_eod", "refwin_genoseod_lasttoken_full.npz", "Genos last, pretrained", "Genos last token", True),
    (
        "genos_eod_rand1",
        "refwin_genoseod_randinit1_lasttoken_full.npz",
        "Genos last, random seed 1",
        "Genos last token",
        False,
    ),
]


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def nn_same_chrom(U, chrom, start, block=2048):
    """Share of windows whose nearest neighbour (beyond EXCLUDE) is on the same chromosome, and chance."""
    hit = np.zeros(len(U), bool)
    for i in range(0, len(U), block):
        S = U[i : i + block] @ U.T
        near = (chrom[i : i + block, None] == chrom[None, :]) & (
            np.abs(start[i : i + block, None] - start[None, :]) <= EXCLUDE * CHUNK
        )
        S[near] = -np.inf
        hit[i : i + block] = chrom[S.argmax(1)] == chrom[i : i + block]
    n_c = np.bincount(chrom)
    n_c = n_c[n_c > 0]
    return float(hit.mean()), float((n_c * (n_c - 1)).sum() / (len(U) * (len(U) - 1)))


def gc_r2(U, gc, chrom):
    """GC predicted from the embedding (ridge on 128 principal components), one chromosome group held out at a time."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    k = min(128, U.shape[1])
    m = make_pipeline(PCA(k, random_state=0), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    p = cross_val_predict(m, U, gc, groups=chrom, cv=GroupKFold(11))
    return float(1 - ((gc - p) ** 2).sum() / ((gc - gc.mean()) ** 2).sum())


def chrom_clf(U, chrom, start):
    """One window -> chromosome: logistic regression on 64 principal components, 5 folds of 10-window blocks."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    blocks = chrom * 100000 + start // (10 * CHUNK)
    m = make_pipeline(PCA(min(64, U.shape[1]), random_state=0), StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(m, U, chrom, groups=blocks, cv=GroupKFold(5))
    return float(balanced_accuracy_score(chrom, p)), float(matthews_corrcoef(chrom, p))


def layout(U, gc, chrom, seed, n_perm, rng):
    """2-D UMAP, GC R² of the chromosome-centroid layout (permutation null), and 15-NN same-chromosome share."""
    from sklearn.neighbors import NearestNeighbors
    from umap import UMAP

    E = UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(U)
    chroms = np.unique(chrom)
    cen = np.stack([E[chrom == c].mean(0) for c in chroms])
    g = np.array([gc[chrom == c].mean() for c in chroms])
    obs = r2(g, cen)
    null = np.array([r2(rng.permutation(g), cen) for _ in range(n_perm)])
    nb = NearestNeighbors(n_neighbors=16).fit(E).kneighbors(E, return_distance=False)[:, 1:]
    return E, {
        "gc_explains_chrom_layout_r2": obs,
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "p": float((1 + (null >= obs).sum()) / (1 + n_perm)),
        "knn15_same_chrom": float((chrom[nb] == chrom[:, None]).mean()),
    }


def figure(panels, gc, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [p for p in panels if p[0] != "4-mer counts"]  # the figure shows the models only
    rows = [r for r in dict.fromkeys(p[0] for p in panels)]
    lo, hi = np.percentile(gc, [5, 95])
    # two models per figure row, each as (pretrained | random weights)
    per = 2 if len(rows) > 3 else 1
    n_r = -(-len(rows) // per)
    fig, ax = plt.subplots(n_r, 2 * per, figsize=(7 * per, 3.2 * n_r), squeeze=False)
    for a in ax.flat:
        a.set_axis_off()
    for row, col, title, E in panels:
        k = rows.index(row)
        a = ax[k // per, 2 * (k % per) + col]
        sc = a.scatter(E[:, 0], E[:, 1], c=gc, cmap=GC_CMAP, vmin=lo, vmax=hi, s=0.6, linewidths=0, rasterized=True)
        a.set_title(title, fontsize=9)
    fig.subplots_adjust(right=0.86)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.9, 0.35, 0.02, 0.3]))
    cb.set_label("window GC")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--no-umap", action="store_true", help="skip the UMAP layouts and the figure")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the saved layouts only")
    a = ap.parse_args()
    lay = CP.tagged(G / "random_init_chrom_umap.npz")
    fig_path = CP.tagged(FIG / "random_init_chrom_umap").with_suffix("")
    if a.replot:
        z = np.load(lay, allow_pickle=True)
        # titles are stored with the layouts; older files say "Genos <EOD>", the paper's name is "Genos last"
        panels = [(r, c, str(t).replace("Genos <EOD>", "Genos last")) for r, c, t in z["panels"]]
        figure([p + (z[f"E{i}"],) for i, p in enumerate(panels)], z["gc"], fig_path)
        print(f"-> {fig_path}.png")
        return
    rng = np.random.default_rng(a.seed)
    comp = np.load(COMP, allow_pickle=True)
    chrom, start = comp["chrom"].astype(int), comp["chunk_start"].astype(np.int64)
    gc = comp["gc"].astype(float)
    arms = [("kmer4", None, "4-mer counts", "4-mer counts", None)] + ARMS
    res, panels = {}, []
    for arm, fn, label, row, pretrained in arms:
        if fn is None:
            U = unit(comp["k4"].astype(np.float64))
        else:
            if not (G / fn).exists():
                print(f"{label}: {fn} missing, skipped", flush=True)
                continue
            z = np.load(G / fn, allow_pickle=True)
            if not (np.array_equal(z["chrom"].astype(int), chrom) and np.array_equal(z["chunk_start"], start)):
                raise SystemExit(f"{fn} does not list the windows of refwin22_composition.npz in the same order")
            U = unit(z["emb"].astype(np.float64))
        pairs = rng.integers(0, len(U), (20000, 2))
        r = {"file": fn, "label": label, "pretrained": pretrained}
        r["mean_cosine_random_pairs"] = float((U[pairs[:, 0]] * U[pairs[:, 1]]).sum(1).mean())
        r["nn_same_chrom"], r["nn_same_chrom_chance"] = nn_same_chrom(U, chrom, start)
        r["gc_r2_chrom_held_out"] = gc_r2(U, gc, chrom)
        r["chrom_balanced_acc"], r["chrom_mcc"] = chrom_clf(U, chrom, start)
        if not a.no_umap:
            E, r["umap"] = layout(U, gc, chrom, a.seed, a.n_perm, rng)
            if row is not None:
                panels.append((row, 0 if pretrained in (True, None) else 1, label, E))
        res[arm] = r
        u = r.get("umap", {})
        print(
            f"{label:32s} mean cos {r['mean_cosine_random_pairs']:.4f} | NN same chrom {r['nn_same_chrom']:.3f} "
            f"(chance {r['nn_same_chrom_chance']:.3f}) | GC R2 {r['gc_r2_chrom_held_out']:.3f} | chrom bal. acc "
            f"{r['chrom_balanced_acc']:.3f} MCC {r['chrom_mcc']:.3f}"
            + (f" | UMAP: GC explains layout {u['gc_explains_chrom_layout_r2']:.2f} (p {u['p']:.4f})" if u else ""),
            flush=True,
        )
    out = CP.tagged(G / "random_init_chrom.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")
    if panels:
        np.savez(
            lay,
            gc=gc,
            panels=np.array([p[:3] for p in panels], dtype=object),
            **{f"E{i}": p[3] for i, p in enumerate(panels)},
        )
        figure(panels, gc, fig_path)


if __name__ == "__main__":
    main()
