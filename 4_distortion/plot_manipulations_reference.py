"""Retrieval under shift, truncation and block shuffle, reference windows"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

ROWS = [  # reference arm only;
    (
        [
            CP.tagged(CP.RESULTS / "reference_manipulation_table.csv"),
            CP.tagged(CP.RESULTS / "reference_manipulation_table_sharded.csv"),
        ],
        CP.RESULTS / "manipulation_blast.json",
        "Reference genome",
    ),
]
OUT = CP.tagged(CP.FIGURES / "fig_manipulations_reference")
ARM = "reference"  # which arm of shift_own_next_neither.json the overlay uses
NEXTF = CP.tagged(CP.RESULTS / "shift_own_next_neither.json")
KMERF = (
    CP.RESULTS / "manipulation_kmer.json"
)  # 4-mer retrieval on the MEGABLAST queries (4_distortion/10_kmer_retrieval)
CHUNK = 131072
SIZES = [4096, 16384, 65536, 126976]

PANELS = [  # distortion, table arm, blast section, blast arm, title
    ("shift", "shift", "shifts", None, "Shift"),
    ("truncation", "keep_last", "truncation", "suffix", "Truncate, keep last"),
    ("truncation", "keep_first", "truncation", "prefix", "Truncate, keep first"),
    ("shuffle", "shuffle_first", "shuffle", "start", "Shuffle first block"),
    ("shuffle", "shuffle_last", "shuffle", "end", "Shuffle last block"),
]
SERIES = [  # table model, pooling, label, colour, marker
    ("hyena_zeroshot", "mean", "HyenaDNA mean pooling", "#4a3aa7", "s"),
    ("hyena_zeroshot", "last", "HyenaDNA last-token", "#9b8ce0", "P"),
    ("jepa131k", "mean", "HyenaDNA-JEPA", "#2a78d6", "^"),
    ("caduceus", "mean", "Caduceus", "#1baf7a", "D"),
    ("ntv3", "mean", "NTv3", "#eda100", "v"),
    ("genos", "mean", "Genos mean pooling", "#e87ba4", "o"),
    ("genos_eod", "last", "Genos last-token", "#f2a0c4", "X"),  # at <EOD>
]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
KMER = "#6b6a64"  # 4-mer frequencies: dashed grey, so it never reads as a model


def config_id(model, pool):
    """The configuration name --drop takes, the same in every figure script."""
    if model == "genos_eod":
        return "genos_eod"
    base = {"hyena_zeroshot": "zeroshot"}.get(model, model)
    return base + ("_last" if pool == "last" else "")


def load_table(path):
    data = {}
    for r in csv.DictReader(open(path)):
        if r["distortion"] == "none" or not r["emb_best_is_original"]:
            continue
        size = int(r["size_bp"])
        # truncation sizes are the kept length; the figure plots what was altered
        altered = CHUNK - size if r["distortion"] == "truncation" else size
        data.setdefault((r["model"], r["pooling"], r["distortion"], r["arm"]), []).append(
            (altered, float(r["emb_best_is_original"]))
        )
    return data


def load_blast(path):
    if not path.exists():
        return None
    j = json.load(open(path))
    out = {}
    for dist, arm, sect, barm, _ in PANELS:
        block = j[sect] if barm is None else j[sect][barm]
        pts = []
        for k, v in block.items():
            size = int(k)
            altered = CHUNK - size if dist == "truncation" else size
            if altered in SIZES:
                pts.append((altered, v["best_is_original"]))
        out[(dist, arm)] = sorted(pts)
    return out


def load_kmer(path, arm=ARM):
    """4-mer frequency retrieval, {(dist, arm): [(altered, top-1), ...]} and the shift hand-off;"""
    if not path.exists():
        return None, None
    j = json.load(open(path)).get(arm)
    if not j:
        return None, None
    out = {}
    for dist, tarm, _, barm, _ in PANELS:
        block = j[dist]["shift" if barm is None else barm]
        pts = [
            ((CHUNK - int(k)) if dist == "truncation" else int(k), v["freq"]["best_is_original"])
            for k, v in block.items()
        ]
        out[(dist, tarm)] = sorted(p for p in pts if p[0] in SIZES)
    nxt = sorted((int(k), v["freq"]["best_is_next"]) for k, v in j["shift"]["shift"].items())
    return out, nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ids = [config_id(m, p) for m, p, *_ in SERIES]
    ap.add_argument(
        "--drop",
        nargs="+",
        default=[],
        choices=ids,
        metavar="CONFIG",
        help="leave these series out (e.g. genos_eod); the output then gets a _<n>cfg suffix, so the "
        f"full figure is never overwritten. One of {ids}",
    )
    ap.add_argument(
        "--panels",
        choices=("all", "position"),
        default="all",
        help="position: shift and the two truncations only (Fig. 4a; output gets a _position suffix); the "
        "shuffles are in shuffle_miss_percentile.py",
    )
    a = ap.parse_args()
    panels = PANELS[:3] if a.panels == "position" else PANELS
    series = [s for s in SERIES if config_id(s[0], s[1]) not in a.drop]  # colours stay with the configuration

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.size": 2,
            "ytick.major.size": 0,
            "xtick.major.width": 0.6,
        }
    )

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(7.6 if len(panels) == 5 else 6.4, 3.2 if len(panels) == 5 else 3.6),
        sharey=True,
        squeeze=False,
    )
    xs = np.array(SIZES) / CHUNK
    letters = "abcdefghij"
    blast_drawn = []

    for r, (table, bjson, heading) in enumerate(ROWS):
        data = {}
        for t in table if isinstance(table, list) else [table]:
            if t.exists():
                data.update(load_table(t))
            else:
                print(f"  missing {t.name}")
        blast = load_blast(bjson)
        blast_drawn.append(blast is not None)
        kmer, kmer_next = load_kmer(KMERF)
        for k, (dist, arm, _, _, title) in enumerate(panels):
            ax = axes[r, k]
            for model, pool, _, color, marker in series:
                pts = data.get((model, pool, dist, arm))
                if not pts:
                    continue
                if len(pts) != len(SIZES):  # a model without every size is drawn partial
                    print(f"  {model}/{pool} {dist} {arm}: {len(pts)} of {len(SIZES)} sizes")
                x, y = zip(*sorted(pts))
                ax.plot(
                    np.array(x) / CHUNK,
                    y,
                    color=color,
                    ls="-",
                    lw=1.3,
                    marker=marker,
                    ms=3.8,
                    mec="white",
                    mew=0.6,
                    solid_capstyle="round",
                    clip_on=False,
                    zorder=3,
                )
            # 97% shift: open markers = top match is the next window (correct there)
            if dist == "shift" and NEXTF.exists():
                nxt = json.load(open(NEXTF))[ARM]
                big = SIZES[-1]
                opens = [
                    (nxt[f"{model}|{pool}|{big}"]["next"], color, marker, 3.4)
                    for model, pool, _, color, marker in series
                    if f"{model}|{pool}|{big}" in nxt
                ]
                b = json.load(open(bjson)).get("shifts", {}).get(str(big), {})
                if "best_is_next" in b:
                    opens.append((b["best_is_next"], INK, "o", 2.8))
                if kmer_next:
                    opens += [(v, KMER, "s", 2.8) for sz, v in kmer_next if sz == big]
                for j, (v, color, marker, ms) in enumerate(opens):
                    xj = xs[-1] * 1.04 * 1.032 ** (j - (len(opens) - 1) / 2)
                    ax.plot(
                        [xj],
                        [v],
                        ls="none",
                        color=color,
                        marker=marker,
                        ms=ms,
                        mfc="none",
                        mew=0.9,
                        clip_on=False,
                        zorder=4,
                    )
            if blast and blast.get((dist, arm)):
                x, y = zip(*blast[(dist, arm)])
                ax.plot(
                    np.array(x) / CHUNK,
                    y,
                    color=INK,
                    lw=0.9,
                    marker="o",
                    ms=2.4,
                    mec="white",
                    mew=0.4,
                    clip_on=False,
                    zorder=4,
                )
            if kmer and kmer.get((dist, arm)):
                x, y = zip(*kmer[(dist, arm)])
                ax.plot(
                    np.array(x) / CHUNK,
                    y,
                    color=KMER,
                    ls=(0, (3.5, 1.5)),
                    lw=1.0,
                    marker="s",
                    ms=2.6,
                    mec="white",
                    mew=0.4,
                    clip_on=False,
                    zorder=4.5,
                )

            ax.set_xscale("log", base=2)
            ax.set_xticks(xs)
            ax.set_xticklabels(["3", "12.5", "50", "97"])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(xs[0] / 1.3, xs[-1] * 1.3)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0", "25", "50", "75", "100"])
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.text(
                0.0,
                1.07,
                letters[r * len(panels) + k] if a.panels == "all" else "",  # position: Fig. 4a
                transform=ax.transAxes,
                fontsize=9,
                fontweight="bold",
                color=INK,
                va="bottom",
            )
            ax.text(
                0.11 if a.panels == "all" else 0.0,
                1.07,
                title,
                transform=ax.transAxes,
                fontsize=8,
                color=INK,
                va="bottom",
            )
        # row heading, above the row's first panel title

    fig.supylabel("Recovery rate (%)", fontsize=7.5, color=INK2, x=0.015)
    fig.supxlabel("distortion amount (%, log scale)", fontsize=7.5, color=INK2, y=0.235 if len(panels) == 5 else 0.28)

    handles = [
        Line2D([], [], color=c, marker=m, ls="-", lw=1.3, ms=3.8, mec="white", mew=0.6, label=lab)
        for _, _, lab, c, m in series
    ]
    handles.append(Line2D([], [], color=INK, lw=0.9, marker="o", ms=2.4, mec="white", mew=0.4, label="MEGABLAST"))
    if KMERF.exists():
        handles.append(
            Line2D(
                [],
                [],
                color=KMER,
                lw=1.0,
                ls=(0, (3.5, 1.5)),
                marker="s",
                ms=2.6,
                mec="white",
                mew=0.4,
                label="4-mer frequencies",
            )
        )
    handles.append(
        Line2D([], [], color=INK2, ls="none", marker="o", ms=3.4, mfc="none", mew=0.9, label="top match is next window")
    )
    # legend: five columns (two rows); four with --drop
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=(4 if len(handles) >= 10 else -(-len(handles) // 2)) if len(panels) == 5 else 3,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, -0.005),
        handlelength=2.2,
        columnspacing=1.0,
        labelcolor=INK,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.36 if len(panels) == 5 else 0.40, wspace=0.14)

    out = Path(a.out)
    if a.panels == "position":
        out = out.with_name(out.name + "_position")
    if a.drop:
        out = out.with_name(out.name + f"_{len(series)}cfg")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    for (_, bjson, heading), drawn in zip(ROWS, blast_drawn):
        print(f"{heading}: MEGABLAST {'drawn' if drawn else 'NOT drawn -- ' + bjson.name + ' missing'}")
    print(f"4-mer frequencies {'drawn' if KMERF.exists() else 'NOT drawn -- ' + KMERF.name + ' missing'}")
    print(f"Saved -> {out.with_suffix('.pdf')}  and .png")


if __name__ == "__main__":
    main()
