"""Which part of a window each embedding depends on: one 4 kb block shuffled at a time."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sharded_embed import CHUNK, Source, load, queries  # noqa: E402

G = CP.RESULTS
OUT = G / "position_sensitivity"
RESULT = CP.tagged(G / "position_sensitivity.json")
FIG = CP.tagged(CP.FIGURES / "fig_position_sensitivity")
BLOCK = 4096
N_BLOCKS = CHUNK // BLOCK  # 32
PER_CHROM = 10
SEED = 5

# model -> (sharded_embed.load() arguments, {pool: database file})
MODELS = {
    "hyena_zeroshot": (
        dict(model="hyena_zeroshot"),
        {"mean": "refwin_hyena_zeroshot_full.npz", "last": "refwin_hyena_zeroshot_lasttoken_full.npz"},
    ),
    "jepa131k": (dict(model="jepa", ckpt=str(CP.JEPA_RETRAIN)), {"mean": f"refwin_{CP.JEPA_RETRAIN_TAG}_full.npz"}),
    "caduceus": (dict(model="caduceus"), {"mean": "refwin_caduceus_full.npz"}),
    "ntv3": (dict(model="ntv3"), {"mean": "refwin_ntv3_full.npz"}),
    "genos_eod": (
        dict(model="genos", append_eod=True),
        {"mean": "refwin_genoseod_full.npz", "last": "refwin_genoseod_lasttoken_full.npz"},
    ),
}
# (model, pool, label, colour, line style, marker): the paper's seven, as plot_manipulations_reference.py
SERIES = [
    ("hyena_zeroshot", "mean", "HyenaDNA mean pooling", "#4a3aa7", "-", "s"),
    ("hyena_zeroshot", "last", "HyenaDNA last-token", "#9b8ce0", "--", "P"),
    ("jepa131k", "mean", "HyenaDNA-JEPA", "#2a78d6", "-", "^"),
    ("caduceus", "mean", "Caduceus", "#1baf7a", "-", "D"),
    ("ntv3", "mean", "NTv3", "#eda100", "-", "v"),
    ("genos_eod", "mean", "Genos mean pooling", "#e87ba4", "-", "o"),
    ("genos_eod", "last", "Genos last-token", "#f2a0c4", "--", "X"),
]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def windows():
    rc, rs, sel = queries()
    rng = np.random.default_rng(SEED)
    pick = []
    for c in np.unique(rc[sel]):
        pool = sel[rc[sel] == c]
        pick.extend(rng.choice(pool, min(PER_CHROM, len(pool)), replace=False).tolist())
    return rc, rs, np.array(sorted(pick))


def items():
    rc, rs, w = windows()
    return [(int(i), k, int(rc[i]), int(rs[i]) - 1) for i in w for k in range(-1, N_BLOCKS)]


def shuffled(seq, i, k):
    if k < 0:
        return seq
    u = np.frombuffer(seq.encode(), dtype=np.uint8).copy()
    lo = k * BLOCK
    u[lo : lo + BLOCK] = np.random.default_rng([SEED, i, k]).permutation(u[lo : lo + BLOCK])
    return u.tobytes().decode()


def run(a):
    todo = items()[a.shard :: a.n_shards]
    dest = OUT / a.model / f"shard{a.shard:03d}of{a.n_shards:03d}.npz"
    if dest.exists():
        print(f"{dest} exists, nothing to do", flush=True)
        return
    spec, dbs = MODELS[a.model]
    embed = load(argparse.Namespace(**{"append_eod": False, "ckpt": "", **spec}))
    pools = list(dbs)
    src, cache = Source(), {}
    win, blk, ok, V, t0 = [], [], [], {p: [] for p in pools}, time.time()
    print(f"{a.model} shard {a.shard}/{a.n_shards}: {len(todo):,} sequences", flush=True)
    for n, (i, k, c, s0) in enumerate(todo):
        if i not in cache:
            cache = {i: src.ref(c, s0, CHUNK)}  # items are window-major: keep one window
        s = cache[i]
        win.append(i)
        blk.append(k)
        if len(s) != CHUNK or s.count("N") > 0.02 * len(s):
            ok.append(False)
            for p in pools:
                V[p].append(None)
            continue
        out = embed(shuffled(s, i, k))
        for j, p in enumerate(pools):
            V[p].append(np.asarray(out[j])[-1].astype(np.float32))  # final layer
        ok.append(True)
        if (n + 1) % 33 == 0:
            el = time.time() - t0
            print(
                f"  {n + 1}/{len(todo)} [{el / (n + 1):.2f} s/seq, "
                f"eta {(len(todo) - n - 1) * el / (n + 1) / 60:.0f} min]",
                flush=True,
            )
    width = {p: next(x.shape for x in V[p] if x is not None) for p in pools}
    arrays = {p: np.stack([x if x is not None else np.full(width[p], np.nan, np.float32) for x in V[p]]) for p in pools}
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, window=np.array(win), block=np.array(blk), ok=np.array(ok), **arrays)
    print(f"-> {dest}", flush=True)


def unit(X):
    X = np.asarray(X, np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def analyze(_a):
    rc, rs, _ = windows()
    res = {"block_bp": BLOCK, "n_blocks": N_BLOCKS, "per_chrom": PER_CHROM, "seed": SEED, "configs": {}}
    expected = sorted((i, k) for i, k, _, _ in items())
    for model, (_, dbs) in MODELS.items():
        parts = sorted((OUT / model).glob("shard*.npz"))
        if not parts:
            print(f"{model}: no shards, skipped")
            continue
        z = [np.load(f) for f in parts]
        win = np.concatenate([q["window"] for q in z])
        blk = np.concatenate([q["block"] for q in z])
        ok = np.concatenate([q["ok"] for q in z])
        n_of = {f.stem.split("of")[-1] for f in parts}
        if len(n_of) != 1 or len(parts) != int(n_of.pop()) or sorted(zip(win.tolist(), blk.tolist())) != expected:
            raise SystemExit(f"{model}: shards incomplete, duplicated or of mixed shard counts ({len(parts)} files)")
        for pool, fn in dbs.items():
            db = np.load(G / fn, allow_pickle=True)
            at = {
                (int(c), int(s)): r
                for r, (c, s) in enumerate(zip(db["chrom"].astype(int), db["chunk_start"].astype(np.int64)))
            }
            D = unit(db["emb"])
            Q = unit(np.concatenate([q[pool] for q in z]))
            own = np.array([at.get((int(rc[i]), int(rs[i])), -1) for i in win])
            keep = ok & (own >= 0)
            cos_own = np.full(len(win), np.nan, np.float32)
            top1 = np.zeros(len(win), bool)
            for s in range(0, len(win), 512):
                m = np.flatnonzero(keep[s : s + 512]) + s
                if not len(m):
                    continue
                S = Q[m] @ D.T
                cos_own[m] = S[np.arange(len(m)), own[m]]
                top1[m] = S.argmax(1) == own[m]
            orig = keep & (blk == -1)
            row = {
                "n_windows": int(orig.sum()),
                "undistorted_cos_to_database_min": float(np.nanmin(cos_own[orig])),
                "undistorted_top1": float(top1[orig].mean()),
                "top1": [],
                "dist_median": [],
                "dist_q25": [],
                "dist_q75": [],
            }
            for k in range(N_BLOCKS):
                m = keep & (blk == k)
                d = 1.0 - cos_own[m]
                row["top1"].append(float(top1[m].mean()))
                row["dist_median"].append(float(np.median(d)))
                row["dist_q25"].append(float(np.quantile(d, 0.25)))
                row["dist_q75"].append(float(np.quantile(d, 0.75)))
            res["configs"][f"{model}|{pool}"] = row
            t = row["top1"]
            print(
                f"{model:15s} {pool:5s} n {row['n_windows']:3d}  undistorted cos min "
                f"{row['undistorted_cos_to_database_min']:.5f} top-1 {100 * row['undistorted_top1']:.1f}% | "
                f"top-1 block 0 {100 * t[0]:5.1f}%  block 15 {100 * t[15]:5.1f}%  block 31 {100 * t[-1]:5.1f}%"
            )
            if row["undistorted_cos_to_database_min"] < 0.99:
                print(f"  WARNING: {model}/{pool} does not reproduce {fn}; its numbers are not comparable")
    RESULT.write_text(json.dumps(res, indent=1))
    print(f"-> {RESULT}")
    plot(res)


def plot(res):
    """(a) % retrieved by block position, one panel per configuration; (b) median distance to own window."""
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
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    )
    x = np.arange(N_BLOCKS) * BLOCK / 1000  # block start, kb
    xlim = (-4, CHUNK / 1000 + 2)  # room for the first and last block's markers
    series = [s for s in SERIES if f"{s[0]}|{s[1]}" in res["configs"]]
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, len(series), height_ratios=[1, 1.35], hspace=0.62, wspace=0.28)
    for j, (model, pool, lab, col, ls, mk) in enumerate(series):
        r = res["configs"][f"{model}|{pool}"]
        ax = fig.add_subplot(gs[0, j])
        ax.plot(
            x,
            100 * np.array(r["top1"]),
            color=col,
            ls=ls,
            lw=1.2,
            marker=mk,
            ms=2.6,
            mec="white",
            mew=0.3,
            clip_on=False,
            zorder=3,
        )
        ax.set_ylim(0, 100)
        ax.set_xlim(*xlim)
        ax.set_xticks([0, 60, 120])
        ax.set_yticks([0, 50, 100])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("windows retrieved (%)", fontsize=7, color=INK2, labelpad=2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(
            lab.replace(" pooling", "")
            .replace(" last-token", "\nlast token")
            .replace(" mean", "\nmean")
            .replace("HyenaDNA-JEPA", "HyenaDNA-\nJEPA"),
            fontsize=6.5,
            color=INK,
            pad=3,
        )
    fig.text(
        0.53, 0.575, "start of the shuffled 4,096 bp block (kb from window start)", ha="center", fontsize=7, color=INK2
    )
    a2 = fig.add_subplot(gs[1, :])
    for model, pool, lab, col, ls, mk in series:
        r = res["configs"][f"{model}|{pool}"]
        a2.plot(
            x,
            r["dist_median"],
            color=col,
            ls=ls,
            lw=1.3,
            marker=mk,
            ms=3,
            mec="white",
            mew=0.4,
            label=lab,
            clip_on=False,
            zorder=3,
        )
    a2.set_yscale("log")
    a2.set_xlim(*xlim)
    a2.set_xlabel("start of the shuffled 4,096 bp block (kb from window start)", fontsize=7, color=INK2)
    a2.set_ylabel("median cosine distance\nto the window's own vector", fontsize=7, color=INK2, labelpad=2)
    a2.grid(True, color=GRID, lw=0.5)
    a2.set_axisbelow(True)
    a2.spines[["top", "right"]].set_visible(False)
    a2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        labelcolor=INK2,
        handlelength=2.6,
    )
    fig.text(0.005, 0.965, "a", fontsize=10, fontweight="bold", color=INK)
    fig.text(0.005, 0.53, "b", fontsize=10, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.17)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(FIG.with_suffix(".pdf"), facecolor="white")
    print(f"-> {FIG}.png and .pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("run", "analyze", "count", "plot"))
    ap.add_argument("--model", choices=sorted(MODELS), default="genos_eod")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=10)
    a = ap.parse_args()
    if a.mode == "count":
        print(len(items()), "sequences per model")
    elif a.mode == "plot":  # redraw from the saved json, no shards needed
        plot(json.loads(RESULT.read_text()))
    elif a.mode == "run":
        run(a)
    else:
        analyze(a)
