"""UMAP of the five people's per-chromosome means, per configuration (Fig. 1a)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

import numpy as np

from chromrep import paths as CP
from chromrep.configs import GC_CMAP  # noqa: E402

G = CP.RESULTS
FIG = CP.FIGURES
WINDOWS = G / "refwin_hyena_zeroshot_full.npz"
COMP = G / "refwin22_composition.npz"  # per-window GC
PATIENTS = (1490, 1550, 5787, 6840, 9238)  # sharded_embed.patients()

# (label, run dir holding patient_<id>.npz, pool, reference embeddings)
CONFIGS = [
    ("HyenaDNA, mean pooling", "hyena_zeroshot_patient", "mean", "refwin_hyena_zeroshot_full.npz"),
    ("HyenaDNA, last token", "hyena_zeroshot_patient", "last", "refwin_hyena_zeroshot_lasttoken_full.npz"),
    ("HyenaDNA-JEPA", CP.JEPA_RETRAIN_TAG, "mean", f"refwin_{CP.JEPA_RETRAIN_TAG}_full.npz"),
    ("Caduceus", "caduceus_patient", "mean", "refwin_caduceus_full.npz"),
    ("NTv3", "ntv3_patient", "mean", "refwin_ntv3_full.npz"),
    ("Genos, mean pooling", "genos", "mean", "refwin_genos_full.npz"),
    ("Genos, last token", "genoseod", "last", "refwin_genoseod_lasttoken_full.npz"),  # at <EOD>
]
# the configuration names --drop takes, the same in every figure script
CONFIG_ID = {
    "HyenaDNA, mean pooling": "zeroshot",
    "HyenaDNA, last token": "zeroshot_last",
    "HyenaDNA-JEPA": "jepa131k",
    "Caduceus": "caduceus",
    "NTv3": "ntv3",
    "Genos, mean pooling": "genos",
    "Genos, last token": "genos_eod",
}


def unit(X):
    X = X.astype(np.float64)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def chrom_means(tag, pool, ref_fn, wchrom, wstart, halves=0, seed=0, subset=0.5):
    """(person, chrom) means, the reference mean over the same windows, and half-window display points."""
    rng = np.random.default_rng(seed)
    Hx, Hc = [], []
    ref = np.load(G / ref_fn, allow_pickle=True)
    at = {
        (int(c), int(s)): k
        for k, (c, s) in enumerate(zip(ref["chrom"].astype(int), ref["chunk_start"].astype(np.int64)))
    }
    X, chrom, pat, R = [], [], [], {}
    for p in PATIENTS:
        z = np.load(G / tag / f"patient_{p}.npz")
        ok, win = z["ok"], z["window"]
        V = unit(z[pool][:, -1])
        for c in np.unique(wchrom[win]):
            m = ok & (wchrom[win] == c)
            X.append(unit(V[m].mean(0)))
            chrom.append(int(c))
            pat.append(p)
            rows_c = np.flatnonzero(m)
            for _ in range(halves):
                pick = rng.choice(rows_c, int(round(subset * len(rows_c))), replace=False)
                Hx.append(unit(V[pick].mean(0)))
                Hc.append(int(c))
            if c not in R:  # the same windows on GRCh38
                rows = [at[(int(c), int(wstart[i]))] for i in win[wchrom[win] == c]]
                R[int(c)] = unit(unit(ref["emb"][rows]).mean(0))
    chroms = sorted(R)
    H = np.array(Hx).reshape(-1, len(X[0]))
    return (
        np.array(X),
        np.array(chrom),
        np.array(pat),
        np.array([R[c] for c in chroms]),
        np.array(chroms),
        H,
        np.array(Hc, int),
    )


def r2(y, X):
    A = np.c_[np.ones(len(y)), X]
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def neighbours(X, chrom, pat):
    """Nearest other person-chromosome point, full dimension, cosine."""
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    nb = S.argmax(1)
    n, n_c = len(X), len(np.unique(chrom))
    return {
        "n": int(n),
        "same_chromosome": float((chrom[nb] == chrom).mean()),
        "same_chromosome_chance": float((n / n_c - 1) / (n - 1)),
        "same_person": float((pat[nb] == pat).mean()),
        "same_person_chance": float((n_c - 1) / (n - 1)),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n-neighbors", type=int, default=15)
    a.add_argument("--min-dist", type=float, default=0.3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--halves",
        type=int,
        default=10,
        help="display points per person and chromosome from random halves of its windows; 0 = none",
    )
    a.add_argument("--subset", type=float, default=0.5, help="share of a person's windows each display point averages")
    a.add_argument("--size", type=float, default=1.0, help="marker size multiplier")
    a.add_argument("--n-perm", type=int, default=10000, help="permutations for the GC-layout null")
    a.add_argument("--out", default=str(FIG / "patient_chrom_umap_6configs"))
    a.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=list(CONFIG_ID.values()),
        metavar="CONFIG",
        help="leave these configurations out (e.g. genos_eod); the outputs then get a _<n>cfg "
        f"suffix, so the full figure is never overwritten. One of {list(CONFIG_ID.values())}",
    )
    a = a.parse_args()
    configs = [c for c in CONFIGS if CONFIG_ID[c[0]] not in a.drop]
    sfx = CP.SUFFIX + (f"_{len(configs)}cfg" if a.drop else "")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from umap import UMAP

    w = np.load(WINDOWS, allow_pickle=True)
    wchrom, wstart = w["chrom"].astype(int), w["chunk_start"].astype(np.int64)
    # chromosome mean GC over all its reference windows, as in the dotplot
    comp = np.load(COMP, allow_pickle=True)
    cc, cg = comp["chrom"].astype(int), comp["gc"].astype(float)
    gc_of = {int(c): float(cg[cc == c].mean()) for c in np.unique(cc)}
    rng = np.random.default_rng(a.seed)

    # one embedding per configuration, drawn twice: by chromosome and by GC
    res, panels = {}, []
    for label, tag, pool, ref_fn in configs:
        X, chrom, pat, R, chroms, H, hc = chrom_means(tag, pool, ref_fn, wchrom, wstart, a.halves, a.seed, a.subset)
        res[label] = {"run": tag, "pool": pool, "reference": ref_fn, "nn": neighbours(X, chrom, pat)}
        E = UMAP(n_neighbors=a.n_neighbors, min_dist=a.min_dist, metric="cosine", random_state=a.seed).fit_transform(
            np.vstack([X, H, R])
        )
        Ep, Eh, Er = E[: len(X)], E[len(X) : len(X) + len(H)], E[len(X) + len(H) :]
        # how much of the 2-D cluster layout chromosome GC explains
        cen = np.stack([Ep[chrom == c].mean(0) for c in chroms])
        g = np.array([gc_of[int(c)] for c in chroms])
        obs = r2(g, cen)
        null = np.array([r2(rng.permutation(g), cen) for _ in range(a.n_perm)])
        res[label]["gc_explains_cluster_layout_r2"] = obs
        res[label]["gc_explains_cluster_layout_null"] = {
            "n_perm": a.n_perm,
            "mean": float(null.mean()),
            "q95": float(np.quantile(null, 0.95)),
            "p": float((1 + (null >= obs).sum()) / (1 + a.n_perm)),
        }
        panels.append((label, chrom, hc, Ep, Eh, Er, chroms))
        nn = res[label]["nn"]
        print(
            f"{label:<24} same chrom {nn['same_chromosome']:.3f} (chance {nn['same_chromosome_chance']:.3f})  "
            f"GC explains {100 * obs:.1f}% of the layout (null mean {100 * null.mean():.1f}%, "
            f"p {res[label]['gc_explains_cluster_layout_null']['p']:.4f})",
            flush=True,
        )

    cols = [plt.get_cmap("tab20")(i) for i in range(20)] + [plt.get_cmap("tab20b")(i) for i in (0, 8)]
    col = {c: cols[c - 1] for c in range(1, 23)}
    lo, hi = min(gc_of.values()), max(gc_of.values())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    W, ms = 16.0, (16.0 / 24.0) ** 2
    for mode in ("chrom", "gc"):
        if len(panels) == 7:
            # seven panels on a 2 x 4 grid; the eighth cell holds the legend or the colour bar
            fig, axes = plt.subplots(2, 4, figsize=(W, 9.0))
            key_ax = axes.flat[-1]
            panel_axes = list(axes.flat)
        else:
            # any other count (--drop): panels on two rows, the key in a last column spanning both
            npc = -(-len(panels) // 2)
            fig = plt.figure(figsize=(W, 9.0))
            gs = fig.add_gridspec(2, npc + 1)
            panel_axes = [fig.add_subplot(gs[i // npc, i % npc]) for i in range(len(panels))]
            key_ax = fig.add_subplot(gs[:, npc])
        key_ax.axis("off")
        for ax, (label, chrom, hc, Ep, Eh, Er, chroms) in zip(panel_axes, panels):
            if mode == "chrom":
                cp, ch, kw = [col[c] for c in chrom], [col[c] for c in hc], {}
            else:  # no alpha: on a continuous scale transparency turns density into value
                cp, ch = [gc_of[c] for c in chrom], [gc_of[c] for c in hc]
                kw = {"cmap": GC_CMAP, "vmin": lo, "vmax": hi}
            if len(Eh):
                ax.scatter(Eh[:, 0], Eh[:, 1], s=22 * a.size * ms, c=ch, lw=0, zorder=2, **kw)
            sc = ax.scatter(Ep[:, 0], Ep[:, 1], s=70 * a.size * ms, c=cp, lw=0, zorder=3, **kw)
            # GRCh38 as a hollow ring, so the participants' points under it stay visible
            ax.scatter(
                Er[:, 0], Er[:, 1], s=110 * a.size * ms, facecolors="none", edgecolors="black", linewidths=1.6, zorder=5
            )
            title = label
            if mode == "gc":
                title += f"\nR² = {res[label]['gc_explains_cluster_layout_r2']:.2f}"
            ax.set_title(title, fontsize=20)
            ax.set_xticks([])
            ax.set_yticks([])
        if mode == "chrom":
            handles = [
                plt.Line2D([], [], marker="o", ls="", ms=15, color=col[c], label=f"chr{c}") for c in range(1, 23)
            ]
            handles.append(
                plt.Line2D([], [], marker="o", ls="", ms=15, mfc="none", mec="black", mew=1.6, label="GRCh38")
            )
            key_ax.legend(
                handles=handles,
                loc="center",
                fontsize=17,
                frameon=False,
                ncol=2,
                columnspacing=0.6,
                handletextpad=0.1,
                labelspacing=0.35,
            )
        else:
            cax = key_ax.inset_axes([0.25, 0.12, 0.1, 0.76])
            cb = fig.colorbar(sc, cax=cax)
            cb.set_label("chromosome\nmean GC fraction", fontsize=19)  # two lines: one line overran the cell
            cb.ax.tick_params(labelsize=17)
        right = 0.995
        fig.subplots_adjust(
            left=0.005,
            right=right,
            top=0.93 if mode == "chrom" else 0.89,
            bottom=0.01,
            wspace=0.04,
            hspace=0.17 if mode == "chrom" else 0.3,
        )
        dest = out if mode == "chrom" else out.with_name(out.name + "_gc")
        dest = dest.with_name(dest.name + sfx)
        fig.savefig(dest.with_suffix(".png"), dpi=140, facecolor="white")
        fig.savefig(dest.with_suffix(".pdf"), dpi=300, facecolor="white")
        plt.close(fig)
        print(f"-> {dest.with_suffix('.png')}")
    res["_settings"] = {
        "people": list(PATIENTS),
        "windows_per_chromosome": 100,
        "n_neighbors": a.n_neighbors,
        "halves": a.halves,
        "subset": a.subset,
        "min_dist": a.min_dist,
        "seed": a.seed,
        "point": "mean of unit window embeddings, rescaled to unit length",
        "gc": "chromosome mean over all its reference windows (refwin22_composition.npz)",
        "gc_r2": "GC regressed on the 2-D UMAP centres of the 22 person clusters",
    }
    if a.drop:
        res["_settings"]["dropped"] = list(a.drop)
    json.dump(res, open(G / f"{out.name}{sfx}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
