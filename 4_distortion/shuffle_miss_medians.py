"""Where shuffle mismatches rank, as one median per measure."""

import pathlib as _cr_pl
import sys as _cr_sys

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from chromrep import paths as CP  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miss_records import CONFIGS  # noqa: E402
from shuffle_miss_distance import CONDITIONS
from shuffle_miss_distance import OUT as SMD  # noqa: E402
from shuffle_miss_percentile import from_closer, gc_rank  # noqa: E402

G = CP.RESULTS
OUT = CP.tagged(G / "shuffle_miss_medians.json")
MEASURES = ("order", "gc", "kmer")
NULL = 50.0  # a randomly picked window's percentile is uniform on 0-100


def vs_random(pct):
    """Two-sided Wilcoxon signed-rank test of percentiles against the random pick's median of 50."""
    from scipy.stats import wilcoxon

    d = np.asarray(pct, float) - NULL
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) >= 10 else float("nan")


def by_window(misses, keep):
    """One value per source window (its misses' mean percentile), so repeated windows count once; then the test."""
    sub = [x for x in misses if keep(x)]
    if not sub:
        return {}
    w = np.concatenate([x["window"] for x in sub])
    out = {"windows": int(len(np.unique(w))), "misses": int(len(w))}
    for k in MEASURES:
        v = np.concatenate([x[k] for x in sub])
        u, inv = np.unique(w, return_inverse=True)
        per = np.bincount(inv, weights=v) / np.bincount(inv)
        out[k] = {
            "median_of_windows": float(np.median(per)),
            "p_vs_random": vs_random(per),
            # sign test: share of windows whose mismatches sit above the random median, one-sided binomial
            "share_above_50": float((per > NULL).mean()),
            "p_binomial_one_sided": float(
                binomtest(int((per > NULL).sum()), int((per != NULL).sum()), 0.5, alternative="greater").pvalue
            ),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    gc = np.load(G / "refwin22_composition.npz", allow_pickle=True)["gc"].astype(np.float64)
    n = len(gc)
    rows, misses = [], []
    for cond in CONDITIONS:
        f = SMD / f"{cond}.npz"
        if not f.exists():
            print(f"{cond}: {f.name} missing (run step 18)")
            continue
        z = np.load(f)
        win = z["window"]
        for cfg in CONFIGS:
            if f"{cfg}_hamming_rows" not in z.files:
                continue
            r, best = z[f"{cfg}_hamming_rows"], z[f"{cfg}_hamming_best"].astype(int)
            m = win[r] != best
            if not m.any():
                continue
            pct = {
                "order": from_closer(z[f"{cfg}_hamming_best_rank"][m], n)[1],
                "gc": gc_rank(gc, win[r[m]], best[m])[1],
                "kmer": from_closer(z[f"{cfg}_kmer_best_rank"][m], n)[1],
            }
            # within one combination every miss is a different source window
            rows.append(
                {
                    "config": cfg,
                    "condition": cond,
                    "last_token": bool(CONFIGS[cfg][1]),
                    "misses": int(m.sum()),
                    **{k: float(np.median(v)) for k, v in pct.items()},
                    **{f"p_{k}": vs_random(v) for k, v in pct.items()},
                }
            )
            misses.append({"window": win[r[m]], "last_token": bool(CONFIGS[cfg][1]), "condition": cond, **pct})
    print(f"{'config':22s} {'condition':18s} {'misses':>6s} {'order':>6s} {'GC':>6s} {'4-mer':>6s}  p order GC 4-mer")
    for x in rows:
        print(
            f"{x['config']:22s} {x['condition']:18s} {x['misses']:6d} {x['order']:6.1f} {x['gc']:6.1f} {x['kmer']:6.1f}"
            f"  {x['p_order']:.2g} {x['p_gc']:.2g} {x['p_kmer']:.2g}"
        )

    def med(sub):
        return {"combinations": len(sub), **{k: float(np.median([x[k] for x in sub])) for k in MEASURES}} if sub else {}

    res = {
        "all": med(rows),
        "mean_pooling": med([x for x in rows if not x["last_token"]]),
        "last_token": med([x for x in rows if x["last_token"]]),
        "block": med([x for x in rows if x["condition"].startswith("shuf")]),
        "scattered": med([x for x in rows if x["condition"].startswith("scatter")]),
        "rows": rows,
    }
    groups = {
        "all": lambda x: True,
        "mean_pooling": lambda x: not x["last_token"],
        "last_token": lambda x: x["last_token"],
        "block": lambda x: x["condition"].startswith("shuf"),
        "scattered": lambda x: x["condition"].startswith("scatter"),
    }
    res["vs_random_by_window"] = {k: by_window(misses, f) for k, f in groups.items()}
    for k in groups:
        print(f"\n{k}: {res[k]}")
        print(f"  vs random, one value per source window (Wilcoxon, two-sided): {res['vs_random_by_window'][k]}")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
