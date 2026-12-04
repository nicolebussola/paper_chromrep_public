"""Recovery, match ranks and spread of the misses for every shuffle."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from chromrep import paths as CP
from chromrep.configs import GC_CMAP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miss_records import CONFIGS, SCATTER
from shuffle_miss_distance import BLOCKS, OUT

G = CP.RESULTS
FIG = CP.FIGURES / "fig_shuffle_miss_percentile"
CIRCLE_SIZE = 126976  # panel c, right: where the misses land at the 97% block shuffle

GROUPS = (("start", "block at start"), ("end", "block at end"), ("scatter", "scattered"))
KEYS = [(arm, N) for arm in ("start", "end") for N in BLOCKS] + [("scatter", k) for k in SCATTER]
CIRCLE_KEY = ("block", CIRCLE_SIZE)  # both 97% block arms pooled, for the circle only
BLOCK_PCT = {4096: "3%", 16384: "12.5%", 65536: "50%", 126976: "97%"}


def key_str(key):
    return f"{key[0]}_{key[1]}"


def key_label(key):
    return f"{100 * SCATTER[key[1]]:g}" if key[0] == "scatter" else BLOCK_PCT[key[1]].rstrip("%")


def group_names(ax, keys, x):
    """The shuffle type once under each group of ticks."""
    import matplotlib.transforms as mtrans

    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    for g, name in GROUPS:
        xs = [xx for k, xx in zip(keys, x) if k[0] == g]
        if xs:
            ax.text(np.mean(xs), -0.13, name, transform=tr, ha="center", va="top", fontsize=7.5, color=INK2)


def group_edges(keys, x):
    """x positions between groups, for a thin separator."""
    return [(x[i] + x[i + 1]) / 2 for i in range(len(keys) - 1) if keys[i][0] != keys[i + 1][0]]


def key_x(keys):
    """x positions: one block of four per group, with a gap between groups."""
    order = [g for g, _ in GROUPS]
    return np.array([KEYS.index(k) + 0.7 * order.index(k[0]) for k in keys])


def group_plot(ax, keys, x, ys, **kw):
    """One line per shuffle type, so points of different types are never joined."""
    ys = np.asarray(ys, float)
    for g, _ in GROUPS:
        i = [j for j, k in enumerate(keys) if k[0] == g]
        if i:
            ax.plot(x[i], ys[i], **kw)


METRICS = (
    ("hamming", "Nucleotide order\n(Hamming distance)"),
    ("gc", "GC content\n(|GC difference|)"),
    ("kmer", "4-mer profile\n(cosine distance)"),
)
MIN_MISSES = 1
TOP_HUBS = 10
HUB_MIN = 5
COLOR = {
    "hyena_zeroshot_mean": "#4a3aa7",
    "hyena_zeroshot_last": "#9085e9",
    "jepa131k_mean": "#2a78d6",
    "caduceus_mean": "#1baf7a",
    "ntv3_mean": "#eda100",
    "genos_mean": "#e87ba4",
    "genoseod_last": "#f2a0c4",
}
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def from_closer(closer, n):
    """(windows closer, percentile) from step 18's saved counts of strictly closer windows."""
    closer = np.asarray(closer, float)
    return closer, 100.0 * (n - 1 - closer) / (n - 1)


def gc_rank(gc, win, target):
    """(windows closer, percentile) by GC difference from the query (a shuffle keeps its window's GC)."""
    D = np.abs(gc[win][:, None] - gc[None, :])
    d = D[np.arange(len(win)), target][:, None]
    return (D < d).sum(1).astype(float), 100.0 * (D > d).sum(1) / (len(gc) - 1)


def summary(pair):
    """Both scales of one set of queries."""
    return {k: _stats(v) for k, v in zip(("closer", "pct"), pair)}


def _stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return {
        "n": int(len(v)),
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
    }


def compute(arm):
    gc = np.load(G / "refwin22_composition.npz", allow_pickle=True)["gc"].astype(np.float64)
    n = len(gc)
    res, raw = {}, {}
    items = (
        [(f"scatter_{k}", ("scatter", k)) for k in SCATTER]
        if arm == "scatter"
        else [(f"shuf{arm}_{N}", (arm, N)) for N in BLOCKS]
    )
    for cond, N in items:
        f = OUT / f"{cond}.npz"
        if not f.exists():
            print(f"{cond}: {f.name} missing (run step 18)")
            continue
        z = np.load(f)
        win = z["window"]
        if len(z["hamming_own_d"]) != len(win):
            raise SystemExit(f"{f.name}: arrays of different length")
        r = {"queries": int(len(win)), "own": {}, "configs": {}}
        own = {
            "hamming": from_closer(z["hamming_own_rank"], n),
            "gc": gc_rank(gc, win, win),
            "kmer": from_closer(z["kmer_own_rank"], n),
        }
        r["own"] = {m: summary(v) for m, v in own.items()}
        raw[N] = {
            "own": own,
            "pick": {},
            "missed": np.zeros(len(win), bool),
            "best": {},
            "query_gc": {},
            "window": win,
            "orig": {},
        }
        for cfg in CONFIGS:
            if f"{cfg}_hamming_rows" not in z.files:
                continue
            rows, best = z[f"{cfg}_hamming_rows"], z[f"{cfg}_hamming_best"].astype(int)
            miss = win[rows] != best
            raw[N]["missed"][rows[miss]] = True
            row = {"queries": int(len(rows)), "misses": int(miss.sum()), "recovery": float(1 - miss.mean())}
            if miss.sum():
                pick = {
                    "hamming": from_closer(z[f"{cfg}_hamming_best_rank"][miss], n),
                    "gc": gc_rank(gc, win[rows[miss]], best[miss]),
                    "kmer": from_closer(z[f"{cfg}_kmer_best_rank"][miss], n),
                }
                row["pick"] = {m: summary(v) for m, v in pick.items()}
                raw[N]["pick"][cfg] = pick
                raw[N]["best"][cfg] = best[miss]
                raw[N]["query_gc"][cfg] = gc[win[rows[miss]]]
                raw[N]["orig"][cfg] = win[rows[miss]]
                # row 1 on this configuration's misses only, to show the restriction does not move it
                row["own_on_misses"] = {m: summary([a[rows[miss]] for a in v]) for m, v in own.items()}
            r["configs"][cfg] = row
        res[cond] = r
    return res, n, raw


def report(arm, res, stat, n):
    print(
        f"\n=== {'scattered' if arm == 'scatter' else 'block at ' + arm}; {stat} "
        " over queries of: windows closer than the window of interest "
        f"[percentile]  (0 [100] = closest of all {n:,}; random ~{(n - 1) // 2:,} [50])"
    )

    def v(d):
        return f"{d['closer'][stat]:7.0f} [{d['pct'][stat]:6.2f}]"

    for cond, r in res.items():
        o = r["own"]
        print(
            f"{cond}: own window, all {r['queries']:,} queries: Hamming {v(o['hamming'])} | GC {v(o['gc'])} | "
            f"4-mer {v(o['kmer'])}"
        )
        for cfg, row in r["configs"].items():
            if "pick" not in row:
                print(f"  {CONFIGS[cfg][0]:24s} 0 misses")
                continue
            p, om = row["pick"], row["own_on_misses"]
            flag = "  (too few misses, not drawn)" if row["misses"] < MIN_MISSES else ""
            print(
                f"  {CONFIGS[cfg][0]:24s} {row['misses']:5d} misses | top match: Hamming {v(p['hamming'])} "
                f"GC {v(p['gc'])} 4-mer {v(p['kmer'])} | own window on these misses: 4-mer {v(om['kmer'])}{flag}"
            )


# panel c covers every distortion: (group, size) keys, group order as drawn
DIST_GROUPS = (
    ("shift", "shift"),
    ("keepfirst", "truncate, keep first"),
    ("keeplast", "truncate, keep last"),
    ("start", "block shuffle at start"),
    ("end", "block shuffle at end"),
    ("scatter", "scattered shuffle"),
)
SHUFFLE_GROUPS = ("start", "end", "scatter")
REMOVED_PCT = {126976: "3", 114688: "12.5", 65536: "50", 4096: "97"}  # truncation: kept length -> share removed
COND_GROUP = {
    "shift": "shift",
    "keepfirst": "keepfirst",
    "keeplast": "keeplast",
    "shufstart": "start",
    "shufend": "end",
    "scatter": "scatter",
}


def cond_key(cond):
    g, v = cond.rsplit("_", 1)
    return COND_GROUP[g], int(v)


def any_label(key):
    g, v = key
    if g == "scatter":
        return f"{100 * SCATTER[v]:g}"
    if g in ("keepfirst", "keeplast"):
        return REMOVED_PCT[v]
    return BLOCK_PCT[v].rstrip("%")


def gx(keys, order):
    """x positions in key order, with a gap before each new group."""
    out, gap, prev = [], 0.0, None
    for i, k in enumerate(keys):
        if prev is not None and k[0] != prev:
            gap += 0.8
        out.append(i + gap)
        prev = k[0]
    return np.array(out)


def gplot(ax, keys, x, ys, order, **kw):
    ys = np.asarray(ys, float)
    for g in order:
        i = [j for j, k in enumerate(keys) if k[0] == g]
        if i:
            ax.plot(x[i], ys[i], **kw)


def gdecor(ax, keys, x, names, labels=True, sep=True):
    """Tick labels, a thin line between groups and the group name under each."""
    import matplotlib.transforms as mtrans

    ax.set_xticks(x, [any_label(k) for k in keys] if labels else [])
    if sep:
        for i in range(len(keys) - 1):
            if keys[i][0] != keys[i + 1][0]:
                ax.axvline((x[i] + x[i + 1]) / 2, color=GRID, lw=0.8, zorder=1)
    if labels:
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        for g, name in names:
            xs = [xx for k, xx in zip(keys, x) if k[0] == g]
            if xs:
                ax.text(np.mean(xs), -0.2, name, transform=tr, ha="center", va="top", fontsize=7.5, color=INK2)


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot(own, pick, spread_all, hubs, rec, gc, stat, out, scale, n):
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
            "axes.linewidth": 0.5,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        }
    )
    ARMS = (("start", "Block at the start"), ("scatter", "Scattered"), ("end", "Block at the end"))
    XLAB = "Share of the sequence shuffled (%)"
    fig = plt.figure(figsize=(7.2, 9.8))
    outer = fig.add_gridspec(2, 1, height_ratios=(6.6, 2.4), hspace=0.07, left=0.1, right=0.985, top=0.975, bottom=0.02)
    grid = outer[0].subgridspec(6, 3, height_ratios=(1, 0.8, 0.8, 0.8, 0.8, 0.9), hspace=0.42, wspace=0.08)
    bottom = outer[1].subgridspec(1, 2, width_ratios=(1.25, 1), wspace=0.05)
    style = {
        c: dict(color=COLOR[c], lw=1.1, ls=(0, (3, 1.5)) if CONFIGS[c][1] else "-", marker="o", ms=2.6, zorder=3)
        for c in CONFIGS
    }
    key = "pct"
    MLS = {"hamming": "-", "gc": (0, (3, 1.5)), "kmer": (0, (1, 1))}
    MNAME = {"hamming": "base order", "gc": "GC content", "kmer": "4-mer vector"}
    rows = {}

    def row(r, ylabel, ylim, draw, xlabel=False, ticks=True, log=False):
        axs = []
        for j, (arm, title) in enumerate(ARMS):
            ax = fig.add_subplot(grid[r, j], sharey=axs[0] if axs else None)
            ks = [k for k in KEYS if k[0] == arm]
            xa = np.arange(len(ks))
            draw(ax, ks, xa)
            ax.set_xticks(xa, [key_label(k) for k in ks] if ticks else [])
            ax.set_xlim(-0.3, len(ks) - 0.7)
            if log:
                ax.set_yscale("log")
            ax.set_ylim(*ylim)
            if r == 0:
                ax.set_title(title, fontsize=8, color=INK, pad=4)
            if j:
                ax.tick_params(labelleft=False)
            if xlabel and j == 1:
                ax.set_xlabel(XLAB, fontsize=7, color=INK2, labelpad=2)
            tidy(ax)
            axs.append(ax)
        axs[0].set_ylabel(ylabel, fontsize=7, color=INK)
        rows[r] = axs
        return axs

    def chance(ax):
        ax.axhline(50, color=INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)

    # a: recovery, then the true match
    def d_rec(ax, ks, xa):
        arm = ks[0][0]
        for cfg in CONFIGS:
            ax.plot(xa, [100 * rec.get(arm, {}).get(k, {}).get(cfg, np.nan) for k in ks], **style[cfg])

    row(0, "Recovery rate (%)", (-3, 103), d_rec)

    def d_true(ax, ks, xa):
        chance(ax)
        for m, _ in METRICS:
            ax.plot(
                xa,
                [own[k][m][key][stat] if k in own else np.nan for k in ks],
                color=INK,
                lw=1.1,
                ls=MLS[m],
                marker="o",
                ms=2.4,
                zorder=3,
            )

    tax = row(1, "True match,\npercentile", (40, 103), d_true)
    tax[2].legend(
        [Line2D([], [], color=INK, lw=1.1, ls=MLS[m]) for m, _ in METRICS],
        [MNAME[m] for m, _ in METRICS],
        fontsize=6,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.98),
        ncol=3,
        handlelength=2.2,
        columnspacing=1.0,
    )

    # b: the embedding match, one row per measure
    for i, (m, title) in enumerate(METRICS):

        def d_pick(ax, ks, xa, m=m):
            chance(ax)
            for cfg in CONFIGS:
                ys = []
                for k in ks:
                    cnt, p = pick.get(k, {}).get(cfg, (0, None))
                    ys.append(p[m][key][stat] if cnt >= MIN_MISSES else np.nan)
                ax.plot(xa, ys, **style[cfg])

        row(2 + i, title.split("\n")[0] + ",\npercentile", (0, 103), d_pick)

    # c: distinct sequences matched
    def d_spread(ax, ks, xa):
        for cfg in CONFIGS:
            ax.plot(xa, [spread_all.get(k, {}).get(cfg, np.nan) for k in ks], **style[cfg])

    cax = row(5, "Distinct matched\n(% of mismatches)", (0.05, 150), d_spread, xlabel=True, log=True)
    cax[0].set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    for ax in cax:
        ax.minorticks_off()

    # d: where the misses land at the 97% block shuffle; legend beside it
    circle = fig.add_subplot(bottom[0], projection="polar")
    rings = _plot_circle(circle, fig, hubs, gc, CIRCLE_KEY)
    lax = fig.add_subplot(bottom[1])
    lax.set_axis_off()
    # configurations in ring order (1 = outermost), each with what its ring holds
    h = [Line2D([], [], **{**style[c], "ms": 3.5, "lw": 1.4}) for c, _, _ in rings]
    lab = [f"{k + 1}  {CONFIGS[c][0]}" for k, (c, _, _) in enumerate(rings)]  # counts are printed, for the caption
    for k, (c, m, d) in enumerate(rings):
        print(f"Fig. 5d ring {k + 1} {CONFIGS[c][0]}: {m:,} mismatches matched to {d:,} distinct sequences")
    leg = lax.legend(
        h, lab, fontsize=7, frameon=False, loc="center left", ncol=1, handlelength=2.6, title="97% block shuffle"
    )  # the panel's title sits here, clear of the row above
    leg.get_title().set_fontsize(8)
    leg._legend_box.align = "left"

    for ax, t, y in ((rows[0][0], "a", 1.12), (rows[2][0], "b", 1.1), (rows[5][0], "c", 1.1)):
        ax.text(-0.3, y, t, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK, ha="left", va="bottom")
    circle.text(
        -0.12, 1.0, "d", transform=circle.transAxes, fontsize=11, fontweight="bold", color=INK, ha="left", va="top"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved -> {out.with_suffix('.png')} and .pdf")


def concentration(b):
    """Share of the misses that land on the TOP_HUBS most-picked windows, and the number of distinct windows."""
    _, k = np.unique(b, return_counts=True)
    return float(np.sort(k)[::-1][:TOP_HUBS].sum() / len(b)), int(len(k))


def spread_every_distortion(records_dir, hubs):
    """{(group, size): {config: (distinct windows hit, % of misses)}}; shuffles only without miss records."""
    import miss_records as M

    out = {}
    if records_dir is not None and Path(records_dir).is_dir():
        M.REC = Path(records_dir)
        for cfg in CONFIGS:
            for cond, (q, b) in M.records(cfg).items():
                m = q != b
                if m.sum():
                    out.setdefault(cond_key(cond), {})[cfg] = 100 * len(np.unique(b[m])) / m.sum()
        if out:
            return out
        print(f"no records under {records_dir}; panel c shows the shuffles only")
    for k, v in hubs.items():
        if k == CIRCLE_KEY:
            continue
        for cfg, (b, _, _) in v.items():
            if len(b):
                out.setdefault(k, {})[cfg] = 100 * concentration(b)[1] / len(b)
    return out


def _plot_circle(ax, fig, hubs, gc, N):
    """Ring panel: windows in GC order; per configuration, ticks at the misses' origins and landings."""
    from matplotlib import cm, colors

    if N not in hubs:
        ax.set_axis_off()
        return []
    n = len(gc)
    gap_a = 0.14  # radians left open at the top, where the GC order starts (low) and ends (high)
    span = 2 * np.pi - 2 * gap_a
    order = np.argsort(gc, kind="stable")
    pos = np.empty(n)
    pos[order] = gap_a + (np.arange(n) + 0.5) / n * span  # angle = GC rank
    lo, hi = np.percentile(gc * 100, [5, 95])  # colour range as the random-init UMAP
    norm, cmap = colors.Normalize(lo, hi), GC_CMAP  # red = high GC
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    r_out, ring = 1.0, 0.13
    theta = np.linspace(gap_a, 2 * np.pi - gap_a, n + 1)
    ax.pcolormesh(
        theta, [r_out, r_out + 0.07], (gc[order] * 100)[None, :], cmap=cmap, norm=norm, shading="flat", rasterized=True
    )
    cfgs = [c for c in CONFIGS if c in hubs[N]]  # outermost = first in the legend, numbered 1, 2, ... in the gap
    half = 0.48 * ring
    for k, c in enumerate(cfgs):
        base = r_out - 0.02 - (k + 0.5) * ring
        ax.text(0.0, base, str(k + 1), ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK)
        ax.plot(np.linspace(gap_a, 2 * np.pi - gap_a, 300), [base] * 300, color=GRID, lw=0.4, zorder=1)
        orig = np.unique(hubs[N][c][2])
        ax.vlines(pos[orig], base - 0.5 * half, base, color="#e4e2db", lw=0.12, zorder=2)  # originals: faint
        cnt = np.bincount(hubs[N][c][0], minlength=n)
        w = np.flatnonzero(cnt)
        ax.vlines(pos[w], base, base + half, color=COLOR[c], lw=1.4, zorder=3)  # every sequence matched, one height
    ax.set_ylim(0, r_out + 0.08)  # GC order: lowest just clockwise of the gap at the top (stated in the caption)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)
    cax = ax.inset_axes([1.0, 0.25, 0.025, 0.5])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical")
    cb.set_ticks([v for v in range(30, 70, 5) if lo <= v <= hi])
    cb.set_label("GC% of reference window", fontsize=7, color=INK2)
    cb.ax.tick_params(labelsize=6, colors=INK2, length=2)
    # per ring: mismatches and the number of distinct sequences they were matched to, for the legend
    return [(c, len(hubs[N][c][0]), len(np.unique(hubs[N][c][0]))) for c in cfgs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stat", choices=("median", "mean"), default="median", help="aggregate over queries")
    ap.add_argument(
        "--scale",
        choices=("log", "percentile"),
        default="percentile",
        help="y axis: percentile (100 = closest) or log count of closer windows",
    )
    ap.add_argument(
        "--records",
        default=str(G / "miss_records"),
        help="miss_records.py per-query records, for panel c over every distortion (shuffles only without them)",
    )
    a = ap.parse_args()
    allres = {"stat": a.stat, "min_misses_drawn": MIN_MISSES}
    res, raw, n = {}, {}, None
    for arm in ("start", "end", "scatter"):
        res[arm], n, raw[arm] = compute(arm)
        if res[arm]:
            report(arm, res[arm], a.stat, n)
    if not any(res.values()):
        raise SystemExit(f"no step 18 results under {OUT}")
    # row 1: the own window over every query of both arms
    own, pick, hubs = {}, {}, {}
    for N in KEYS:
        arms = [raw[arm][N] for arm in raw if N in raw[arm]]
        if arms:
            # row 1: the own window on the queries missed by at least one configuration, each query counted once
            own[N] = {
                m: summary([np.concatenate([o["own"][m][k][o["missed"]] for o in arms]) for k in (0, 1)])
                for m, _ in METRICS
            }
            for cfg in CONFIGS:
                if any(cfg in o["best"] for o in arms):
                    hubs.setdefault(N, {})[cfg] = tuple(
                        np.concatenate([o[k][cfg] for o in arms if cfg in o[k]]) for k in ("best", "query_gc", "orig")
                    )
                got = [o["pick"][cfg] for o in arms if cfg in o["pick"]]
                if got:
                    k = len(got[0]["hamming"][0]) + sum(len(g["hamming"][0]) for g in got[1:])
                    pick.setdefault(N, {})[cfg] = (
                        k,
                        {m: summary([np.concatenate([g[m][i] for g in got]) for i in (0, 1)]) for m, _ in METRICS},
                    )
    # the circle: both 97% block arms together
    arms97 = [hubs[(arm, CIRCLE_SIZE)] for arm in ("start", "end") if (arm, CIRCLE_SIZE) in hubs]
    if arms97:
        hubs[CIRCLE_KEY] = {
            cfg: tuple(np.concatenate([h[cfg][i] for h in arms97 if cfg in h]) for i in range(3))
            for cfg in CONFIGS
            if any(cfg in h for h in arms97)
        }
    print(
        f"\nown window on the queries missed by at least one configuration, both arms pooled "
        f"({a.stat}: windows closer [percentile])"
    )
    for N, o in own.items():
        print(
            f"  {key_str(N):>14}, {o['hamming']['closer']['n']:,} queries: "
            + " | ".join(f"{m} {o[m]['closer'][a.stat]:.0f} [{o[m]['pct'][a.stat]:.2f}]" for m, _ in METRICS)
        )
    allres.update(res)
    print(f"\ntop match on the misses, both arms pooled ({a.stat}: windows closer [percentile])")
    for N, cfgs in pick.items():
        for cfg, (k, p) in cfgs.items():
            print(
                f"  {key_str(N):>14} {CONFIGS[cfg][0]:24s} {k:5d} misses: "
                + " | ".join(f"{m} {p[m]['closer'][a.stat]:.0f} [{p[m]['pct'][a.stat]:.2f}]" for m, _ in METRICS)
            )
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    gc, chrom = comp["gc"].astype(float), comp["chrom"]
    print(
        f"\nhow concentrated the misses are, both arms pooled: share on the {TOP_HUBS} most-picked windows (distinct)"
    )
    for N, cfgs in hubs.items():
        print(
            f"  {key_str(N):>14} "
            + " | ".join(
                f"{CONFIGS[c][0][:14]} {100 * concentration(b)[0]:3.0f}% ({concentration(b)[1]:,})"
                for c, (b, _, _) in cfgs.items()
            )
        )
    big = CIRCLE_KEY
    print(
        f"\n97% block (start and end): windows picked at least {HUB_MIN} times, with the GC of the queries sent to them"
    )
    for cfg, (b, q, _) in hubs[big].items():
        u, k = np.unique(b, return_counts=True)
        for w, c in sorted(zip(u[k >= HUB_MIN], k[k >= HUB_MIN]), key=lambda t: gc[t[0]]):
            g = q[b == w]
            print(
                f"  {CONFIGS[cfg][0]:24s} window {w:5d} chr{chrom[w]} GC {gc[w]:.3f}: {c:5,} queries, "
                f"GC median {np.median(g):.3f} ({g.min():.3f}-{g.max():.3f})"
            )
    allres["concentration_both_arms"] = {
        key_str(N): {
            c: dict(zip((f"share_top{TOP_HUBS}", "distinct_windows", "misses"), (*concentration(b), int(len(b)))))
            for c, (b, _, _) in v.items()
        }
        for N, v in hubs.items()
    }
    allres["own"] = {key_str(N): v for N, v in own.items()}
    allres["pick"] = {key_str(N): {c: {"misses": k, **p} for c, (k, p) in v.items()} for N, v in pick.items()}
    tag = f"{'_mean' if a.stat == 'mean' else ''}{'_log' if a.scale == 'log' else ''}"
    # a: recovery per arm, from the same step 18 files
    rec = {}
    for arm, conds in res.items():
        for cond, r in conds.items():
            tail = cond.rsplit("_", 1)[1]
            k = (arm, int(tail))
            rec.setdefault(arm, {})[k] = {c: row["recovery"] for c, row in r["configs"].items()}
    print("\nrecovery (% of queries whose top match is the original window)")
    for arm, v in rec.items():
        for k, row in v.items():
            print(f"  {arm:7s} {k!s:>7} " + " | ".join(f"{CONFIGS[c][0][:14]} {100 * x:5.1f}" for c, x in row.items()))
    allres["recovery"] = {arm: {key_str(k): row for k, row in v.items()} for arm, v in rec.items()}
    spread_all = spread_every_distortion(a.records, hubs)
    allres["distinct_matched_pct"] = {key_str(k): v for k, v in spread_all.items()}
    plot(own, pick, spread_all, hubs, rec, gc, a.stat, CP.tagged(FIG.with_name(FIG.name + tag)), a.scale, n)
    out = CP.tagged(G / "shuffle_miss_percentile.json")
    out.write_text(json.dumps(allres, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
