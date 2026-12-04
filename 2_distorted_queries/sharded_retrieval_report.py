"""Retrieval at every layer of a merged sharded run."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py
from chromrep.configs import SHARDED_POOLS  # noqa: E402

G = CP.RESULTS
CONDS = [
    "shift_0",
    "shift_4096",
    "shift_16384",
    "shift_65536",
    "shift_126976",
    "keeplast_126976",
    "keeplast_114688",
    "keeplast_65536",
    "keeplast_4096",
    "keepfirst_126976",
    "keepfirst_114688",
    "keepfirst_65536",
    "keepfirst_4096",
    "scatter_3",
    "scatter_4",
    "scatter_5",
    "scatter_6",
    "shufstart_4096",
    "shufstart_16384",
    "shufstart_65536",
    "shufstart_126976",
    "shufend_4096",
    "shufend_16384",
    "shufend_65536",
    "shufend_126976",
]
LABEL = {
    "shift_0": "identical framing (control)",
    "shift_65536": "shift 50%",
    "shift_126976": "shift 97%",
    "keeplast_65536": "first 50% removed",
    "keeplast_4096": "first 97% removed",
    "keepfirst_114688": "last 12.5% removed",
    "keepfirst_65536": "last 50% removed",
    "keepfirst_4096": "last 97% removed",
    "scatter_6": "scatter shuffle 30%",
    "shift_4096": "shift 3% (4,096 bp)",
    "shift_16384": "shift 12.5% (16,384 bp)",
    "keeplast_126976": "first 3% removed",
    "keeplast_114688": "first 12.5% removed",
    "keepfirst_126976": "last 3% removed",
    "scatter_3": "scatter shuffle 1%",
    "scatter_4": "scatter shuffle 3%",
    "scatter_5": "scatter shuffle 10%",
    **{
        f"shuf{arm}_{N}": f"shuffle {'first' if arm == 'start' else 'last'} {N:,} bp"
        for arm in ("start", "end")
        for N in (4096, 16384, 65536, 126976)
    },
}


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def score(DB, Q, win, chrom, gc):
    S = Q @ DB.T
    best = S.argmax(1)
    true = S[np.arange(len(win)), win]
    rank = (S > true[:, None]).sum(1)
    miss = best != win
    out = {"n": int(len(win)), "top1": float((~miss).mean()), "rank_true_median": float(np.median(rank))}
    if miss.any():
        out["n_miss"] = int(miss.sum())
        out["misses_same_chrom"] = float((chrom[best[miss]] == chrom[win[miss]]).mean())
        out["miss_gc_r"] = float(np.corrcoef(gc[best[miss]], gc[win[miss]])[0, 1]) if miss.sum() > 2 else None
    return out, S, true


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", default="genos")
    a.add_argument("--all-layers", action="store_true")
    a = a.parse_args()
    D = G / a.tag
    comp = np.load(G / "refwin22_composition.npz")
    ref = np.load(G / "refwin_hyena_zeroshot_full.npz", allow_pickle=True)
    assert np.array_equal(comp["chrom"], ref["chrom"]) and np.array_equal(comp["chunk_start"], ref["chunk_start"])
    chrom, gc = comp["chrom"].astype(int), comp["gc"].astype(np.float64)
    db = np.load(D / "db.npz")
    assert db["ok"].all() and np.array_equal(db["window"], np.arange(len(chrom)))
    nL = db["mean"].shape[1]
    layers = range(nL) if a.all_layers else [nL - 1]
    res = {
        "tag": a.tag,
        "database_windows": int(len(chrom)),
        "n_hidden_states": nL,
        "readout_layer": nL - 1,
        "conditions": {},
        "patients": {},
    }
    for pool in SHARDED_POOLS[a.tag]:
        for j in layers:
            DB = unit(db[pool][:, j])
            key = f"{pool}_L{j}"
            for c in CONDS:
                if not (D / f"{c}.npz").exists():  # a model may lack some conditions
                    continue
                z = np.load(D / f"{c}.npz")
                ok = z["ok"]
                r, _, _ = score(DB, unit(z[pool][ok, j]), z["window"][ok], chrom, gc)
                res["conditions"].setdefault(c, {})[key] = r
            pw, pq = [], []
            for f in sorted(D.glob("patient_*.npz")):
                z = np.load(f)
                ok = z["ok"]
                pw.append(z["window"][ok])
                pq.append(unit(z[pool][ok, j]))
            r, S, true = score(DB, np.concatenate(pq), np.concatenate(pw), chrom, gc)
            S[np.arange(len(true)), np.concatenate(pw)] = -np.inf
            r["margin_median"] = float(np.median(true - S.max(1)))
            res["patients"][key] = r
    out = G / f"sharded_retrieval_{a.tag}.json"
    json.dump(res, open(out, "w"), indent=1)

    L = f"L{nL - 1}"
    print(f"{a.tag} -- readout layer {nL - 1}; top-1 | misses on same chromosome | GC r of misses")
    for pool in SHARDED_POOLS[a.tag]:
        print(f"\n  {pool} pooling")
        for c in CONDS:
            if c not in res["conditions"]:
                continue
            r = res["conditions"][c][f"{pool}_{L}"]
            same = f"{r['misses_same_chrom'] * 100:4.0f}%" if "misses_same_chrom" in r else "   -"
            gr = f"{r['miss_gc_r']:.2f}" if r.get("miss_gc_r") is not None else "-"
            print(f"    {LABEL[c]:<26} {r['top1'] * 100:6.1f}% | {same} | {gr}")
        p = res["patients"][f"{pool}_{L}"]
        print(f"    {'patients (5 x 2,200)':<26} {p['top1'] * 100:6.1f}%  margin median {p['margin_median']:.2e}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
