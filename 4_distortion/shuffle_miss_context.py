"""How close shuffle misses are to the query in GC, repeat fraction and 4-mers."""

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
from manipulation_kmer import kmer4  # noqa: E402
from miss_records import CONFIGS  # noqa: E402
from shuffle_miss_distance import CONDITIONS, OUT, QUERIES, read_queries  # noqa: E402

G = CP.RESULTS
TOP = 0.03  # the closest 3% of the other windows
GC_BAND = 0.0025  # +- 0.25 percentage points
MIN_MISSES = 20
N_RANDOM_PAIRS = 20000


def spread(v):
    v = np.asarray(v, float)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "p5_p95": [float(x) for x in np.percentile(v, [5, 95])],
    }


def against_others(D, src, k):
    """Per row: distance to the k-th closest other window and median distance to the others (own excluded)."""
    D = D.copy()
    D[np.arange(len(src)), src] = np.inf
    n = D.shape[1] - 1
    P = np.partition(D, [k - 1, n // 2], axis=1)
    return P[:, k - 1], P[:, n // 2], D


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    t0 = time.time()
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    gc, rep = comp["gc"].astype(float), comp["repeat_frac"].astype(float)
    K = comp["k4"].astype(np.float64)
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    n = len(gc)
    k = max(1, int(round(TOP * (n - 1))))

    g = np.sort(gc)
    band = np.searchsorted(g, gc + GC_BAND, "right") - np.searchsorted(g, gc - GC_BAND, "left") - 1
    rng = np.random.default_rng(0)
    pr = rng.integers(0, n, (N_RANDOM_PAIRS, 2))
    pr = pr[pr[:, 0] != pr[:, 1]]
    res = {
        "windows": n,
        "top_k": k,
        "gc_band": {
            "half_width": GC_BAND,
            "others_within": {
                "median": float(np.median(band)),
                **{
                    key: [float(x) for x in np.percentile(band, q)]
                    for key, q in (("iqr", [25, 75]), ("p5_p95", [5, 95]))
                },
            },
        },
        "kmer_random_pairs": spread(1.0 - (K[pr[:, 0]] * K[pr[:, 1]]).sum(1)),
    }
    b = res["gc_band"]["others_within"]
    print(
        f"{n:,} windows; 'closest 3%' = the {k:,} closest other windows\n"
        f"other windows within +-{100 * GC_BAND:.2f} pt GC: median {b['median']:.0f}, IQR {b['iqr'][0]:.0f}-"
        f"{b['iqr'][1]:.0f}, 5-95% {b['p5_p95'][0]:.0f}-{b['p5_p95'][1]:.0f}\n"
        f"4-mer cosine distance between random pairs of windows: median {res['kmer_random_pairs']['median']:.5f}, "
        f"mean {res['kmer_random_pairs']['mean']:.5f}\n"
        "\nper condition, medians over a configuration's misses: GC and repeat differences in percentage points, 4-mer "
        "cosine distance; pick = the window retrieved, true = the query's own window, 3% = the closest-3% cut-off, "
        "typical = the median other window; rank = other windows closer to the query than the pick (random ~ "
        f"{(n - 1) // 2:,})",
        flush=True,
    )

    for cond in CONDITIONS:
        f = OUT / f"{cond}.npz"
        if not f.exists():
            print(f"{cond}: {f.name} missing")
            continue
        z = np.load(f)
        win = z["window"]
        path, prefix = QUERIES[cond]
        qd = read_queries(path, prefix)
        Kq = np.stack([kmer4(qd[int(i)].tobytes()) for i in win])
        del qd
        Kq /= np.linalg.norm(Kq, axis=1, keepdims=True)
        D4 = 1.0 - Kq @ K.T
        own4 = D4[np.arange(len(win)), win]
        rs = {"queries": int(len(win)), "kmer_own": spread(own4)}
        cut4, typ4, D4 = against_others(D4, win, k)
        feats = {"gc": gc, "rep": rep}
        ctx = {}
        for name, v in feats.items():  # a shuffle keeps GC exactly; repeat fraction is the source window's
            ctx[name] = against_others(np.abs(v[win][:, None] - v[None, :]), win, k)
        ctx["kmer"] = (cut4, typ4, D4)
        print(
            f"\n{cond}: {len(win):,} queries | 4-mer distance to own window: median {rs['kmer_own']['median']:.5f}, "
            f"mean {rs['kmer_own']['mean']:.5f}, min {rs['kmer_own']['min']:.5f}, max {rs['kmer_own']['max']:.5f}",
            flush=True,
        )
        print(
            f"  {'configuration':22s} {'misses':>6s} | {'GC pick':>7s} {'3%':>5s} {'typ':>5s} {'rank':>6s} | "
            f"{'rep pick':>8s} {'3%':>5s} {'typ':>5s} {'rank':>6s} | {'4-mer pick':>10s} {'true':>8s} {'3%':>8s} "
            f"{'typ':>8s} {'rank':>6s}"
        )
        for cfg, (label, _, _) in CONFIGS.items():
            if f"{cfg}_hamming_rows" not in z.files:
                continue
            rows, best = z[f"{cfg}_hamming_rows"], z[f"{cfg}_hamming_best"].astype(int)
            m = win[rows] != best
            if m.sum() < MIN_MISSES:
                continue
            r, bb = rows[m], best[m]
            row = {"misses": int(m.sum())}
            for name, (cut, typ, D) in ctx.items():
                d = D[r, bb]
                row[name] = {
                    "pick_median": float(np.median(d)),
                    "top3_median": float(np.median(cut[r])),
                    "typical_median": float(np.median(typ[r])),
                    "pick_rank_median": float(np.median((D[r] < d[:, None]).sum(1))),
                }
            row["kmer"]["true_median"] = float(np.median(own4[r]))
            row["pick_repeat_frac_median"] = float(np.median(rep[bb]))
            rs[cfg] = row
            G_, R_, Q_ = row["gc"], row["rep"], row["kmer"]
            print(
                f"  {label:22s} {row['misses']:6d} | {100 * G_['pick_median']:7.2f} {100 * G_['top3_median']:5.2f} "
                f"{100 * G_['typical_median']:5.2f} {G_['pick_rank_median']:6.0f} | {100 * R_['pick_median']:8.2f} "
                f"{100 * R_['top3_median']:5.2f} {100 * R_['typical_median']:5.2f} {R_['pick_rank_median']:6.0f} | "
                f"{Q_['pick_median']:10.5f} {Q_['true_median']:8.5f} {Q_['top3_median']:8.5f} "
                f"{Q_['typical_median']:8.5f} {Q_['pick_rank_median']:6.0f}",
                flush=True,
            )
        res[cond] = rs
        print(f"  [{time.time() - t0:.0f}s]", flush=True)
    out = CP.tagged(G / "shuffle_miss_context.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
