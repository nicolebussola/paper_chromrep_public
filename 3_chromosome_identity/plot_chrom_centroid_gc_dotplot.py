"""Chromosome centroid distance from chr4 against chromosome GC, per model (Fig. 1b)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import matplotlib
import numpy as np
from scipy.stats import spearmanr

from chromrep import paths as CP

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = CP.PROJECT
GEOM = CP.RESULTS

# Colour = model, fill = pooling.
JEPA_TAG = CP.JEPA_RETRAIN_TAG  # final checkpoint of the 131 kb JEPA retrain
MODELS = [
    ("zeroshot", "refwin_hyena_zeroshot_full.npz", "HyenaDNA mean-pooling", "#4a3aa7", True),
    ("zeroshot_last", "refwin_hyena_zeroshot_lasttoken_full.npz", "HyenaDNA last token", "#4a3aa7", False),
    ("caduceus", "refwin_caduceus_full.npz", "Caduceus", "#1baf7a", True),
    ("ntv3", "refwin_ntv3_full.npz", "NTv3", "#eda100", True),
    # configurations whose merged database is missing are skipped
    ("genos", "refwin_genos_full.npz", "Genos mean-pooling", "#e87ba4", True),
    # Genos last token is read at an appended <EOD>
    ("genos_eod", "refwin_genoseod_lasttoken_full.npz", "Genos last token", "#e87ba4", False),
    ("jepa131k", f"refwin_{JEPA_TAG}_full.npz", "HyenaDNA-JEPA", "#2a78d6", True),
]

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8983"
SURFACE = "#ffffff"


def centroid_distances(emb, chrom, chroms, centred, anchor, metric="euclidean"):
    """Euclidean or cosine distance of each chromosome's mean embedding from the anchor chromosome."""
    U = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    if centred:
        U = U - U.mean(0, keepdims=True)
    C = np.stack([U[chrom == c].mean(0) for c in chroms])
    return mean_distances(C, anchor, metric)


def mean_distances(C, anchor, metric):
    """Distance of each chromosome's mean embedding (rows of C, re-normalised here) from the anchor's."""
    Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
    d_cos = 1.0 - Cn @ Cn[anchor]
    if metric == "cosine":
        return d_cos
    return np.sqrt(np.clip(2.0 * d_cos, 0.0, None))


def bootstrap_rho(units, gc, chrom, chroms, anchor, metric, n_boot, seed=29):
    """95% interval of Spearman(distance from anchor, chromosome GC), resampling windows within chromosomes."""
    from scipy.sparse import csr_matrix

    rows = [np.flatnonzero(chrom == c) for c in chroms]
    rid = np.concatenate([np.full(len(r), j) for j, r in enumerate(rows)])
    wts = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in rows])
    rng = np.random.default_rng(seed)
    rhos = {k: np.empty(n_boot) for k in units}
    for b in range(n_boot):
        cols = np.concatenate([rng.choice(r, len(r)) for r in rows])
        M = csr_matrix((wts, (rid, cols)), shape=(len(chroms), len(chrom)))  # repeats sum, so each row is a mean
        g = M @ gc
        for k, U in units.items():
            rhos[k][b] = spearmanr(mean_distances(M @ U, anchor, metric), g).statistic
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in rhos.items()}


def parse_args():
    ap = argparse.ArgumentParser(
        description="Chromosome mean-embedding distance against chromosome GC, one line "
        "per configuration (default Euclidean)."
    )
    ap.add_argument("--cosine", action="store_true", help="cosine distance; writes the un-suffixed files")
    ap.add_argument("--no-stats", action="store_true", help="re-render only; the json is not rewritten")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the Spearman intervals")
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=[m[0] for m in MODELS],
        metavar="CONFIG",
        help="leave these configurations out (e.g. genos_eod); the figure and json then get "
        f"a _<n>cfg suffix, so the full figure is never overwritten. One of {[m[0] for m in MODELS]}",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    metric = "cosine" if args.cosine else "euclidean"
    models = [m for m in MODELS if m[0] not in args.drop]
    sfx = CP.SUFFIX + (f"_{len(models)}cfg" if args.drop else "")
    comp = np.load(GEOM / "refwin22_composition.npz", allow_pickle=True)
    chrom = comp["chrom"].astype(int)
    gc = comp["gc"].astype(float)
    chroms = np.unique(chrom)
    gc_c = np.array([gc[chrom == c].mean() for c in chroms])

    anchor = int(np.argmin(gc_c))
    print(f"anchor: chr{chroms[anchor]} at {100 * gc_c[anchor]:.1f}% GC")

    series, units = [], {}
    for key, fn, label, colour, filled in models:
        f = GEOM / fn
        if not f.exists():
            print(f"  missing {fn}, skipping {label}")
            continue
        d = np.load(f, allow_pickle=True)
        if not np.array_equal(d["chrom"].astype(int), chrom):
            print(f"  {fn} is a different window set, skipping")
            continue
        emb = d["emb"].astype(np.float64)
        v = centroid_distances(emb, chrom, chroms, False, anchor, metric)
        series.append((key, label, colour, filled, v / v.max()))
        units[key] = emb / np.linalg.norm(emb, axis=1, keepdims=True)  # kept for the bootstrap
        print(f"  {label}: loaded", flush=True)

    order = np.argsort(gc_c)
    # linear GC axis on purpose: a tall figure separates the points without distorting GC spacing
    fig, ax = plt.subplots(figsize=(9.0, 11.0), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e6e5e0", linewidth=0.8, zorder=0)
    ax.grid(True, which="minor", axis="y", color="#f2f1ee", linewidth=0.6, zorder=0)
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK3)
        ax.spines[sp].set_linewidth(0.9)

    for key, label, colour, filled, v in series:
        ax.plot(v[order], gc_c[order] * 100, "-", color=colour, linewidth=2.0, alpha=0.9, zorder=2)
        # filled = mean pooling, open = last-token pooling, as in the bar figure
        ax.plot(
            v[order],
            gc_c[order] * 100,
            "o",
            markersize=9,
            markerfacecolor=colour if filled else "none",
            markeredgecolor=colour,
            markeredgewidth=1.4 if filled else 2.0,
            zorder=3,
            label=label,
        )

    if metric == "cosine":
        ax.set_xscale("symlog", linthresh=0.01, linscale=0.35)
        ax.set_xticks([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(-0.0015, 1.32)
    else:
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.set_xlim(-0.03, 1.30)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    lo, hi = gc_c.min() * 100, gc_c.max() * 100
    ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))

    mname = "cosine" if metric == "cosine" else "Euclidean"
    ax.set_xlabel(f"{mname} distance from chr{chroms[anchor]}", color=INK2, fontsize=19, labelpad=12)
    ax.set_ylabel("chromosome mean GC (%)", color=INK2, fontsize=19, labelpad=12)
    ax.tick_params(colors=INK2, labelsize=16)

    x_line, x_tick, x_text = 1.10, 0.035, 1.175
    gcs = gc_c[order] * 100
    names = [f"chr{c}" for c in chroms[order]]
    ax.plot([x_line, x_line], [gcs.min(), gcs.max()], "-", color=INK, linewidth=1.6, zorder=4, clip_on=False)
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    min_sep = 0.0265 * span * 15 / 11.5  # ~1 label height in data units, at the label font size

    def spread(y, sep, lo, hi):
        """Push overlapping labels apart, centring each crowded run so labels stay near their ticks."""
        y = y.astype(float).copy()
        n = len(y)
        for _ in range(200):
            moved, i = False, 0
            while i < n - 1:
                j = i
                while j < n - 1 and y[j + 1] - y[j] < sep - 1e-9:
                    j += 1
                if j > i:
                    k = j - i + 1
                    start = y[i : j + 1].mean() - (k - 1) * sep / 2
                    start = min(max(start, lo), hi - (k - 1) * sep)
                    block = start + np.arange(k) * sep
                    if not np.allclose(block, y[i : j + 1]):
                        y[i : j + 1], moved = block, True
                    i = j + 1
                else:
                    i += 1
            if not moved:
                break
        return y

    lab_y = spread(gcs, min_sep, y0 + 0.3, y1 - 0.3)
    for nm, y_true, y_lab in zip(names, gcs, lab_y):
        ax.plot(
            [x_line - x_tick, x_line + x_tick], [y_true, y_true], "-", color=INK, linewidth=1.6, zorder=4, clip_on=False
        )
        if abs(y_lab - y_true) > 0.01:  # leader only where displaced
            ax.plot(
                [x_line + x_tick, x_text - 0.012],
                [y_true, y_lab],
                "-",
                color=INK3,
                linewidth=0.7,
                zorder=4,
                clip_on=False,
            )
        ax.text(x_text, y_lab, nm, color=INK, fontsize=15, va="center", ha="left", zorder=5, clip_on=False)
    # four columns for seven entries; with --drop, two rows of equal length
    leg = fig.legend(
        loc="lower center",
        ncol=-(-len(series) // 2) if args.drop else 4,
        frameon=False,
        fontsize=17,
        labelcolor=INK2,
        bbox_to_anchor=(0.5, -0.015),
        handletextpad=0.6,
        columnspacing=1.8,
    )
    for h in leg.legend_handles:
        h.set_markersize(12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    out = GEOM / (
        ("fig_chrom_centroid_gc_dotplot" if metric == "cosine" else "fig_chrom_centroid_gc_dotplot_euclid") + sfx
    )
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    print(f"\nwrote {out}.png and .pdf")

    if args.no_stats:  # re-render only; the json is unchanged
        print("--no-stats: permutation statistics not recomputed")
        return

    from scipy.stats import pearsonr, spearmanr

    n_win = np.array([(chrom == c).sum() for c in chroms], dtype=float)

    def partial(a, b, ctl):
        """Pearson of a and b with ctl regressed out of both."""
        A = np.stack([np.ones_like(ctl), ctl], 1)
        ra = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
        rb = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
        return float(pearsonr(ra, rb).statistic)

    n_boot = args.n_boot
    print(f"bootstrap: {n_boot} resamples of the windows within each chromosome", flush=True)
    ci = bootstrap_rho(units, gc, chrom, chroms, anchor, metric, n_boot)

    prng = np.random.default_rng(23)
    perms = [prng.permutation(len(chroms)) for _ in range(10000)]
    stats = {}
    for key, label, _, _, v in series:
        obs = float(spearmanr(v, gc_c).statistic)
        null = np.array([spearmanr(v, gc_c[o]).statistic for o in perms])
        stats[key] = {
            "label": label,
            "spearman": obs,
            "spearman_ci95": ci[key],
            "pearson": float(pearsonr(v, gc_c).statistic),
            "partial_pearson_given_chrom_size": partial(v, gc_c, n_win),
            "n_perm": len(perms),
            "p": float((np.abs(null) >= abs(obs)).sum() + 1) / (len(perms) + 1),
        }
        print(
            f"  {label:<32} rho {obs:+.4f} [{ci[key][0]:+.4f}, {ci[key][1]:+.4f}]  partial r "
            f"{stats[key]['partial_pearson_given_chrom_size']:+.4f}  "
            f"p {stats[key]['p']:.2e}",
            flush=True,
        )

    pairs = {}
    ks = [k for k, _, _, _, _ in series]
    vs = {k: v for k, _, _, _, v in series}
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            o = float(spearmanr(vs[ks[a]], vs[ks[b]]).statistic)
            nl = np.array([spearmanr(vs[ks[a]], vs[ks[b]][q]).statistic for q in perms])
            pairs[f"{ks[a]}|{ks[b]}"] = {"spearman": o, "p": float((np.abs(nl) >= abs(o)).sum() + 1) / (len(perms) + 1)}
    pv = [x["spearman"] for x in pairs.values()]
    print(
        f"\n  {len(pairs)} model pairs: rho {min(pv):+.4f} to {max(pv):+.4f}, "
        f"max p {max(x['p'] for x in pairs.values()):.2e}"
    )

    tbl = {
        "chromosomes": chroms.tolist(),
        "windows_per_chromosome": n_win.astype(int).tolist(),
        "vs_gc": stats,
        "model_pairs": pairs,
        "chromosome_mean_gc": gc_c.tolist(),
        "anchor_chromosome": int(chroms[anchor]),
        "normalised_centroid_distance": {k: v.tolist() for k, _, _, _, v in series},
        "metric": metric,
        "spearman_ci95_method": (
            f"percentile interval over {n_boot} bootstrap resamples (seed 29) of the "
            "windows within each chromosome, with replacement; mean embeddings, distances "
            "and chromosome mean GC recomputed from each resample; chromosomes fixed"
        ),
        "note": (
            f"{metric} distance of each chromosome centroid from the most "
            "AT-rich chromosome's centroid, divided by that model's "
            "maximum; magnitudes are not comparable across models, "
            "only shape"
        ),
    }
    js = GEOM / f"chrom_centroid_gc_dotplot{'' if metric == 'cosine' else '_euclid'}{sfx}.json"
    js.write_text(json.dumps(tbl, indent=2))
    print(f"wrote {js}")


if __name__ == "__main__":
    main()
