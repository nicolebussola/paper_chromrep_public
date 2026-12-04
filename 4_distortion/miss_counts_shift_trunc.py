"""Mismatch counts over shifts and truncations, pooled over configurations (Results, genomic position)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, pearsonr, ttest_1samp

from chromrep import paths as CP  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import miss_records as M  # noqa: E402

G = CP.RESULTS
OUT = CP.tagged(G / "miss_counts_shift_trunc.json")
SIZES = {
    "shift": (4096, 16384, 65536, 126976),
    "keepfirst": (126976, 114688, 65536, 4096),
    "keeplast": (126976, 114688, 65536, 4096),
}
CONDS = [f"{t}_{s}" for t, ss in SIZES.items() for s in ss]
SHIFT97 = "shift_126976"
BOOT, SEED = 2000, 0  # window bootstrap draws for the fold-enrichment interval
KS = (10, 100, 1000)  # composition-matched baseline: the K windows nearest in 4-mer composition
TESTS = ("adj", "w10", "same_n")
NEXT_IS_RIGHT = {"shift_65536", SHIFT97}  # half or most of the query is the next window
PROBE_SUFFIX = {  # probe-route configurations: shift_pair_probe<suffix>.json
    "hyena_zeroshot_mean": "_zeroshot",
    "hyena_zeroshot_last": "_zeroshot_lasttoken",
    "caduceus_mean": "_caduceus",
    "ntv3_mean": "_ntv3",
}


def sharded(cfg, cond):
    """(query windows, best windows) for a sharded configuration, recomputed from the run's npz; None if absent."""
    sh = M.CONFIGS[cfg][2]
    if sh is None:
        return None
    tag, pool = sh
    base = G / tag
    if not (base / "db.npz").exists():
        return None
    E = np.load(base / "db.npz")[pool][:, -1].astype(np.float32)
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    for d in [base] + [G / f"{tag}{s}" for s in ("_extra", "_s30", "_blk")]:
        f = d / f"{cond}.npz"
        if f.exists():
            z = np.load(f)
            ok = z["ok"].astype(bool)
            Q = z[pool][ok, -1].astype(np.float32)
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
            best = np.concatenate([(Q[i : i + 2000] @ U.T).argmax(1) for i in range(0, len(Q), 2000)])
            return z["window"][ok].astype(int), best.astype(int)
    return None


def probe_shift97(cfg):
    """{n, misses, adj} for the 97% shift of a probe-route configuration, from its shift probe json; None if absent."""
    if cfg not in PROBE_SUFFIX:
        return None
    f = G / f"shift_pair_probe{PROBE_SUFFIX[cfg]}.json"
    if not f.exists():
        return None
    e = json.load(open(f)).get("shifts", {}).get(str(SHIFT97))
    if e is None:
        return None
    n = int(e["n"])
    hist = e.get("best_offset_windows_hist", {})
    return {
        "n": n,
        "misses": n - int(round(e["best_is_original"] * n)),
        "adj": int(hist.get("-1", 0) + hist.get("1", 0)),
    }


def vs_random(rows, key):
    """Observed count vs the count expected if each mismatch were a random other window; one-sided binomial."""
    rr = [r for r in rows if f"e_{key}" in r]
    if not rr:
        return None
    k, m, e = sum(r[key] for r in rr), sum(r["misses"] for r in rr), sum(r[f"e_{key}"] for r in rr)
    return {
        "observed": int(k),
        "expected": float(e),
        "fold": float(k / e) if e else None,
        "p_one_sided": float(binomtest(int(k), int(m), e / m, alternative="greater").pvalue),
        "pairs": len(rr),
    }


def composition_null(comp, chrom, order):
    """Per window and K: the share of its K nearest windows by 4-mer cosine (itself left out) that are adjacent,
    within ten windows, or on its chromosome. The expected rate if a mismatch were a random window of similar
    composition to the true window, instead of a random window of the 18,074."""
    X = comp["k4"].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    n, kmax = len(X), max(KS)
    out = {K: {x: np.zeros(n) for x in TESTS} for K in KS}
    for i in range(0, n, 1000):
        q = np.arange(i, min(i + 1000, n))
        S = X[q] @ X.T
        S[np.arange(len(q)), q] = -np.inf
        top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1)  # nearest first
        for K in KS:
            nb = top[:, :K]
            same = chrom[nb] == chrom[q][:, None]
            step = np.abs(order[nb] - order[q][:, None])
            out[K]["adj"][q] = (same & (step == 1)).mean(1)
            out[K]["w10"][q] = (same & (step <= 10)).mean(1)
            out[K]["same_n"][q] = same.mean(1)
    return out


def by_window(rows, key, ekey=None):
    """Observed vs random, with the source window as the unit.

    The same window is queried by every configuration and condition, so its mismatches are not independent and
    a binomial over mismatches overstates the evidence. Here each window gets observed - expected over all its
    mismatches; a one-sided one-sample t-test asks whether the mean excess is above 0 (equivalently, total
    observed above total expected), and a bootstrap over windows gives a 95% interval for the fold enrichment.
    """
    rr = [r for r in rows if "_win" in r]  # rows read from a probe json carry counts only
    if not rr:
        return None
    w = np.concatenate([r["_win"] for r in rr])
    o = np.concatenate([r[f"_{key}"] for r in rr]).astype(np.float64)
    e = np.concatenate([r[f"_{ekey or 'e_' + key}"] for r in rr])
    u, inv = np.unique(w, return_inverse=True)
    O, E = np.bincount(inv, o), np.bincount(inv, e)
    d = O - E
    idx = np.random.default_rng(SEED).integers(0, len(u), (BOOT, len(u)))
    fold = O[idx].sum(1) / E[idx].sum(1)
    return {
        "windows": int(len(u)),
        "misses": int(len(w)),
        "observed": int(o.sum()),
        "expected": float(e.sum()),
        "observed_pct": float(100 * o.mean()),
        "expected_pct": float(100 * e.mean()),
        "fold": float(o.sum() / e.sum()),
        "fold_ci95": [float(x) for x in np.percentile(fold, [2.5, 97.5])],
        "p_one_sided": float(ttest_1samp(d, 0, alternative="greater").pvalue),
        "p_two_sided": float(ttest_1samp(d, 0).pvalue),
        "windows_above_expected_share": float((d > 0).mean()),
        "pairs": len(rr),
    }


def summary(rows):
    n, m = sum(r["n"] for r in rows), sum(r["misses"] for r in rows)
    a = sum(r["adj"] for r in rows)
    w = [r["w10"] for r in rows if r.get("w10") is not None]
    out = {"pairs": len(rows), "queries": n, "misses": m, "adjacent": a, "adjacent_pct": 100 * a / m if m else None}
    if len(w) == len(rows):
        out["within10"] = sum(w)
        out["within10_pct"] = 100 * sum(w) / m if m else None
    k = [r for r in rows if r.get("gcr") is not None]
    if k:
        km = sum(r["misses"] for r in k)
        out["same_chrom_pct"] = sum(r["same"] * r["misses"] for r in k) / km
        out["same_chrom_chance_pct"] = sum(r["chance"] * r["misses"] for r in k) / km
        for lab, last in (("mean_pooling", False), ("last_token", True)):
            rr = [r for r in k if r["last"] == last]
            if rr:
                out[f"gc_r_median_{lab}"] = float(np.median([r["gcr"] for r in rr]))
                out[f"gc_p_below_0.05_{lab}"] = f"{sum(r['gcp'] < 0.05 for r in rr)} of {len(rr)}"
                out[f"gc_p_largest_{lab}"] = float(max(r["gcp"] for r in rr))
    tests = {x: vs_random(rows, x) for x in ("adj", "w10", "same_n")}
    out["vs_random"] = {k: v for k, v in tests.items() if v}  # binomial over mismatches: overstates the evidence
    tests = {x: by_window(rows, x) for x in TESTS}
    out["vs_random_by_window"] = {k: v for k, v in tests.items() if v}  # quote these p-values
    # vs a random window of similar composition to the true one: 1 = composition explains the enrichment
    tests = {f"{x}_k{K}": by_window(rows, x, f"e_{x}_c{K}") for x in TESTS for K in KS}
    out["vs_composition_by_window"] = {k: v for k, v in tests.items() if v}
    by_cfg = {}
    for cfg in dict.fromkeys(r["cfg"] for r in rows):
        rc = [r for r in rows if r["cfg"] == cfg]
        by_cfg[cfg] = {x: vs_random(rc, x) for x in ("adj", "w10", "same_n")}
    out["vs_random_by_configuration"] = by_cfg
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    M.CONDITIONS = tuple(CONDS)  # records() keeps only these
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    chrom, order = M.window_order(comp)
    gc = comp["gc"].astype(float)
    n_db, n_c = len(chrom), np.bincount(chrom)
    cnull = composition_null(comp, chrom, order)

    rows, from_json, gaps = [], [], []
    for cfg, (label, last, _) in M.CONFIGS.items():
        rec = M.records(cfg)
        for c in CONDS:
            qb = rec.get(c) or sharded(cfg, c)
            if qb is None:
                j = probe_shift97(cfg) if c == SHIFT97 else None
                if j is None:
                    gaps.append(f"{cfg}:{c}")
                else:
                    rows.append({"cfg": cfg, "cond": c, "last": last, **j})
                    from_json.append(f"{cfg}:{c}")
                continue
            q, b = qb
            m = q != b
            qm, bm = q[m], b[m]
            same = chrom[qm] == chrom[bm]
            step = np.abs(order[bm] - order[qm])
            n_q, o_q = n_c[chrom[qm]], order[qm]

            def near(d):  # windows within d steps on the query's chromosome, the query excluded
                return np.minimum(o_q, d) + np.minimum(n_q - 1 - o_q, d)

            r = {
                "cfg": cfg,
                "cond": c,
                "last": last,
                "n": int(len(q)),
                "misses": int(m.sum()),
                "adj": int((same & (step == 1)).sum()),
                "w10": int((same & (step <= 10)).sum()),
                "same_n": int(same.sum()),
                # expected counts if each mismatch were a random other window of the 18,074
                "e_adj": float((near(1) / (n_db - 1)).sum()),
                "e_w10": float((near(10) / (n_db - 1)).sum()),
                "e_same_n": float(((n_q - 1) / (n_db - 1)).sum()),
                # per mismatch, for the window-level test (not written to the json)
                "_win": qm,
                "_adj": same & (step == 1),
                "_w10": same & (step <= 10),
                "_same_n": same,
                "_e_adj": near(1) / (n_db - 1),
                "_e_w10": near(10) / (n_db - 1),
                "_e_same_n": (n_q - 1) / (n_db - 1),
            }
            for K in KS:  # composition-matched expectation, per mismatch and summed per pair
                for x in TESTS:
                    r[f"_e_{x}_c{K}"] = cnull[K][x][qm]
                    r[f"e_{x}_c{K}"] = float(cnull[K][x][qm].sum())
            if m.sum() > 2:
                pr = pearsonr(gc[qm], gc[bm])
                r.update(
                    same=100 * float(same.mean()),
                    chance=100 * float(((n_c[chrom[qm]] - 1) / (n_db - 1)).mean()),
                    gcr=float(pr.statistic),
                    gcp=float(pr.pvalue),
                )
            rows.append(r)
            print(f"  {cfg:22s} {c:18s} n {r['n']:5d}  misses {r['misses']:5d}  adjacent {r['adj']}", flush=True)
    if from_json:
        print(f"\n97% shift read from the probe json (mismatch and adjacent counts only): {from_json}")
    if gaps:
        print(f"MISSING: {gaps}")

    res = {
        "all_12_conditions": summary(rows),
        "excluding_97pct_shift": summary([r for r in rows if r["cond"] != SHIFT97]),
        "excluding_50_and_97pct_shifts": summary([r for r in rows if r["cond"] not in NEXT_IS_RIGHT]),
        "from_probe_json": from_json,
        "missing": gaps,
        "pairs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
    }
    for k in ("all_12_conditions", "excluding_97pct_shift", "excluding_50_and_97pct_shifts"):
        print(f"\n{k}: " + json.dumps({x: y for x, y in res[k].items()}, default=str))
    out = Path(a.out)
    out.write_text(json.dumps(res, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
