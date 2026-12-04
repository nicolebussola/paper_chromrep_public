"""Every wrong top match drawn as a chord across the genome: Fig. 4b with --pooled 300;"""

import pathlib as _cr_pl
import sys as _cr_sys

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import sys

import matplotlib
import numpy as np
from scipy.stats import pearsonr

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import PathPatch, Wedge
from matplotlib.path import Path as MPath

G = CP.RESULTS
OUT = CP.tagged(CP.FIGURES / "fig_miss_chords")
# one condition per model: top-1 retrieval closest to 85%. (file, query key, best key, label)
CR = G / "chord_records"
MODELS = [
    (
        CR / "truncation_hyena_zeroshot_mean.npz",
        "suffix126976_q",
        "suffix126976_best",
        "HyenaDNA mean pooling",
        "Truncate, keep last · 3% removed",
    ),
    (
        CR / "truncation_hyena_zeroshot_last.npz",
        "suffix114688_q",
        "suffix114688_best",
        "HyenaDNA last-token",
        "Truncate, keep last · 12.5% removed",
    ),
    (
        CR / f"{CP.JEPA_RETRAIN_TAG}_mean.npz",
        "shufstart_4096_q",
        "shufstart_4096_best",
        "HyenaDNA-JEPA",
        "Shuffle first block · 3%",
    ),
    (G / "shift_records_3pct_caduceus_mean.npz", "s4096_q", "s4096_best", "Caduceus", "Shift · 3%"),
    (
        CR / "truncation_ntv3_mean.npz",
        "suffix114688_q",
        "suffix114688_best",
        "NTv3",
        "Truncate, keep last · 12.5% removed",
    ),
    (CR / "genos_mean.npz", "shift_4096_q", "shift_4096_best", "Genos mean pooling", "Shift · 3%"),
    # Genos last: keep last 114,688 bp (89.0%), the same condition as HyenaDNA last token
    (
        CR / "genoseod_last.npz",
        "keeplast_114688_q",
        "keeplast_114688_best",
        "Genos last-token",
        "Truncate, keep last · 12.5% removed",
    ),
]
# the configuration names --drop takes, the same in every figure script, in MODELS order
CONFIG_IDS = ["zeroshot", "zeroshot_last", "jepa131k", "caduceus", "ntv3", "genos", "genos_eod"]
INK, INK2 = "#0b0b0b", "#52514e"
GAP = np.deg2rad(1.6)  # between chromosomes
R_RING_IN, R_RING_OUT, R_CHORD = 1.0, 1.09, 0.985


def layout(chrom, order):
    """Angle of every window: chromosomes 1..22 clockwise from the top."""
    chroms = np.unique(chrom)
    n = np.array([(chrom == c).sum() for c in chroms])
    per = (2 * np.pi - GAP * len(chroms)) / n.sum()
    theta = np.zeros(len(chrom))
    start, mids = 0.0, {}
    for c, k in zip(chroms, n):
        m = chrom == c
        theta[m] = start + (order[m] + 0.5) * per
        mids[int(c)] = start + k * per / 2
        start += k * per + GAP

    def to_xy(t, r):  # clockwise from 12 o'clock
        return r * np.sin(t), r * np.cos(t)

    return theta, per, mids, to_xy


def parse_args():
    ap = argparse.ArgumentParser(
        description="Every retrieval miss as a chord across the genome, one panel per configuration."
    )
    ap.add_argument(
        "--order",
        choices=["gc", "position"],
        default="gc",
        help="ring order within a chromosome: by window GC (default) or genomic position (_posorder)",
    )
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=CONFIG_IDS,
        metavar="CONFIG",
        help="leave these panels out (e.g. genos_eod); the output then gets a _<n>cfg suffix, so the "
        f"full figure is never overwritten. One of {CONFIG_IDS}",
    )
    ap.add_argument(
        "--pooled",
        type=int,
        default=0,
        metavar="N",
        help="instead of one condition per panel, draw N mismatches sampled at random from each configuration's pooled "
        "shift and truncation mismatches (the 97%% shift is not pooled; miss_records.py records); stats are printed on "
        "the whole pool. Output gets a _pooled suffix",
    )
    ap.add_argument("--seed", type=int, default=0, help="--pooled: sampling seed")
    return ap.parse_args()


# --pooled: panel order of MODELS, as miss_records.py configuration keys
POOLED_CFG = {
    "zeroshot": "hyena_zeroshot_mean",
    "zeroshot_last": "hyena_zeroshot_last",
    "jepa131k": "jepa131k_mean",
    "caduceus": "caduceus_mean",
    "ntv3": "ntv3_mean",
    "genos": "genos_mean",
    "genos_eod": "genoseod_last",
}


def pooled_panels(ids):
    """[(label, condition text, q, b)] per configuration: every shift and truncation."""
    sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parent))
    import miss_records as M

    conds = [c for c in M.CONDITIONS if c.startswith(("shift_", "keepfirst_", "keeplast_"))]
    out = []
    for k in ids:
        cfg = POOLED_CFG[k]
        rec = M.records(cfg)
        missing = [c for c in conds if c not in rec]
        if missing:
            raise SystemExit(f"{cfg}: no records for {missing}")
        q = np.concatenate([rec[c][0] for c in conds])
        b = np.concatenate([rec[c][1] for c in conds])
        out.append((M.CONFIGS[cfg][0], f"{len(conds)} shift and truncation conditions pooled", q, b))
    return out


def main():
    args = parse_args()
    ids = [k for k in CONFIG_IDS if k not in args.drop]
    if args.pooled:
        panels = pooled_panels(ids)
    else:
        panels = []
        for fn, qk, bk, label, cond in [m for m, k in zip(MODELS, CONFIG_IDS) if k not in args.drop]:
            z = np.load(fn)
            panels.append((label, cond, z[qk], z[bk]))
    models = panels
    rng = np.random.default_rng(args.seed)
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    gc = comp["gc"].astype(float) * 100
    rec0 = np.load(G / "shift_records_3pct_caduceus_mean.npz")
    chrom = rec0["database_chrom"].astype(int)
    assert np.array_equal(chrom, comp["chrom"].astype(int))
    # ring order: GC within each chromosome (default) or genomic position (--order position)
    if args.order == "position":
        order_used, tag = rec0["database_order"].astype(int), "_posorder"
    else:  # default: GC within each chromosome
        rank = np.zeros(len(chrom), int)
        for c in np.unique(chrom):
            idx = np.flatnonzero(chrom == c)
            rank[idx[np.argsort(gc[idx], kind="stable")]] = np.arange(len(idx))
        order_used, tag = rank, ""
    theta, per, mids, to_xy = layout(chrom, order_used)

    lo, hi = np.percentile(gc, [2, 98])
    mid = float(np.median(gc))
    # diverging around the genome's median window GC: teal = AT-rich, orange-red = GC-rich
    norm = colors.TwoSlopeNorm(vcenter=mid, vmin=lo, vmax=hi)
    cmap = colors.LinearSegmentedColormap.from_list("gc", ["#0b6e6e", "#5fb3ad", "#cfcdc6", "#f0a060", "#c2410c"])

    plt.rcParams.update(
        {"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "pdf.fonttype": 42}
    )
    ncol = 4 if len(models) > 6 else 3
    nrow = -(-len(models) // ncol)
    # no colour-bar strip when a spare cell holds it, so each row needs less height
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(5.0 * ncol, (5.2 if nrow * ncol > len(models) else 5.6) * nrow), squeeze=False
    )
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    for ax, (label, cond, q, b), letter in zip(axes.flat, models, "abcdefgh"):
        if q.max() >= len(chrom):
            raise SystemExit(f"{label}: window index beyond the database")
        miss = q != b
        qm, bm = q[miss], b[miss]
        qa, ba = qm, bm  # every mismatch: the printed stats
        if args.pooled and len(qm) > args.pooled:
            pick = np.sort(rng.choice(len(qm), args.pooled, replace=False))
            qm, bm = qm[pick], bm[pick]  # the drawn sample

        # GC ring, one wedge per window
        for c in np.unique(chrom):
            idx = np.flatnonzero(chrom == c)
            for i in idx:
                t0 = np.rad2deg(theta[i] - per / 2)
                ax.add_patch(
                    Wedge(
                        (0, 0),
                        R_RING_OUT,
                        90 - t0 - np.rad2deg(per),
                        90 - t0,
                        width=R_RING_OUT - R_RING_IN,
                        color=cmap(norm(gc[i])),
                        lw=0,
                        zorder=1,
                    )
                )
            xl, yl = to_xy(mids[int(c)], 1.19)
            ax.text(xl, yl, str(int(c)), ha="center", va="center", fontsize=14, color=INK2)

        # chords, far ones first so the short ones sit on top
        alpha = float(np.clip(18 / np.sqrt(len(qm)), 0.07, 0.6))
        dist = np.abs(np.angle(np.exp(1j * (theta[qm] - theta[bm]))))
        for i, j in zip(qm[np.argsort(-dist)], bm[np.argsort(-dist)]):
            p1 = np.array(to_xy(theta[i], R_CHORD))
            p2 = np.array(to_xy(theta[j], R_CHORD))
            ctrl = 0.18 * (p1 + p2)  # pulled toward the centre
            path = MPath([p1, ctrl, p2], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
            # misses on the true chromosome: black, on top
            if chrom[i] == chrom[j]:
                ax.add_patch(PathPatch(path, fc="none", ec=INK, lw=0.9, alpha=0.9, zorder=3))
            else:
                ax.add_patch(PathPatch(path, fc="none", ec=cmap(norm(gc[i])), lw=0.55, alpha=alpha, zorder=2))
        # dot at the landing end, in the landing window's GC colour
        lx, ly = to_xy(theta[bm], R_CHORD)
        ax.scatter(lx, ly, s=5, c=[cmap(norm(v)) for v in gc[bm]], edgecolor="white", linewidth=0.25, zorder=4)

        on_chrom = chrom[qa] == chrom[ba]
        same = 100 * on_chrom.mean()
        # matched chance: the share of other windows on each query's chromosome, over this panel's misses
        n_c = np.bincount(chrom)
        chance = 100 * ((n_c[chrom[qa]] - 1) / (len(chrom) - 1)).mean()
        pos = rec0["database_order"].astype(int)
        step = np.abs(pos[ba] - pos[qa])
        adjacent, within10 = int((on_chrom & (step == 1)).sum()), int((on_chrom & (step <= 10)).sum())
        r = pearsonr(gc[qa], gc[ba]).statistic
        r_drawn = pearsonr(gc[qm], gc[bm]).statistic
        top1 = 100 * (q == b).mean()
        print(
            f"{letter} {label} | {cond} | top-1 {top1:.1f}% | {len(qa):,} misses of "
            f"{len(q):,} | adjacent {adjacent} | within 10 windows {within10} | "
            f"{same:.1f}% on the true chromosome (chance {chance:.1f}%) | GC r = {r:.2f}"
            + (f" | drawn {len(qm):,}, GC r on them {r_drawn:.2f}" if args.pooled else "")
        )
        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.26, 1.38)
        ax.set_aspect("equal")
        ax.axis("off")
        if not args.pooled:  # pooled: the figure is panel b of Fig. 4, so no sub-letters
            ax.text(-1.24, 1.36, letter, fontsize=22, fontweight="bold", color=INK, va="top")
        ax.text(-1.24 if args.pooled else -1.05, 1.36, label, fontsize=20, color=INK, va="top")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    spare = list(axes.flat)[len(models) :]
    # with a spare grid cell the colour bar goes inside it, so the figure needs no strip at the bottom
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005 if spare else 0.09, wspace=0.0, hspace=0.02)
    if spare:
        bb = spare[0].get_position()
        cax = fig.add_axes([bb.x0 + 0.1 * bb.width, bb.y0 + 0.45 * bb.height, 0.8 * bb.width, 0.05 * bb.height])
    else:
        cax = fig.add_axes([0.32, 0.068, 0.36, 0.018])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=17, colors=INK2, length=0)
    cb.set_label("window GC (%)", fontsize=19, color=INK2, labelpad=5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dest = OUT.with_name(
        OUT.name + tag + ("_pooled" if args.pooled else "") + (f"_{len(models)}cfg" if args.drop else "")
    )
    fig.savefig(dest.with_suffix(".pdf"), facecolor="white")
    fig.savefig(dest.with_suffix(".png"), dpi=300, facecolor="white")
    print(f"Saved -> {dest}.pdf and .png")


if __name__ == "__main__":
    main()
