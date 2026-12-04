"""Own-chromosome neighbour rate at every layer of a merged sharded run."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from chromrep import paths as CP
from chromrep.configs import SHARDED_POOLS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_chrom_umap import neighbour_rate, residualise  # noqa: E402

G = CP.RESULTS


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", default="genos", help="directory under results")
    a.add_argument("--name", default="genos", help="name in layer_chrom_<name>.*")
    a = a.parse_args()
    z = np.load(G / "refwin_hyena_zeroshot_full.npz", allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    o = np.lexsort((rs, rc))
    rng = np.random.default_rng(7)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(rc[o] == c), 100, replace=False) for c in np.unique(rc)]))
    idx = o[pick]  # database indices of the sample, in sample order
    ref = np.load(G / "layer_chrom_hyena.npz")
    if not (np.array_equal(ref["chrom"], rc[idx]) and np.array_equal(ref["start"], rs[idx])):
        raise SystemExit("sample does not match layer_chrom_hyena.npz -- stop")
    db = np.load(G / a.tag / "db.npz")
    if not np.array_equal(db["window"], np.arange(len(rc))):
        raise SystemExit(f"{a.tag} db is not in database order -- stop")
    if not db["ok"][idx].all():
        raise SystemExit("some sample windows were not embedded")
    pools = {p: db[p][idx] for p in SHARDED_POOLS[a.tag]}
    chrom, start, gc, k4 = ref["chrom"], ref["start"], ref["gc"], ref["k4"]
    np.savez(G / f"layer_chrom_{a.name}.npz", **pools, chrom=chrom, start=start, gc=gc, k4=k4)

    chance = 99 / (len(idx) - 1)
    k4z = (k4 - k4.mean(0)) / (k4.std(0) + 1e-12)
    res = {
        "model": a.name,
        "n_windows": int(len(idx)),
        "per_chrom": 100,
        "k": 10,
        "exclude_same_chrom_within_windows": 10,
        "chance": chance,
        "baseline_4mer": neighbour_rate(k4z, chrom, start),
        "baseline_gc_only": neighbour_rate(gc[:, None], chrom, start, metric="abs"),
        "layer_0": "token embeddings (mean = base composition)",
        "pools": {},
    }
    for p, A in pools.items():
        rows = []
        for j in range(A.shape[1]):
            U = A[:, j].astype(np.float64)
            if np.allclose(U, U[0]):  # <EOD> at layer 0: the token's own embedding, one vector for all
                rows.append({"layer": j, "same_chrom_rate": None, "same_chrom_rate_gc_removed": None})
                print(f"{a.name} {p} layer {j:2d}: identical in every window, not scored", flush=True)
                continue
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            rows.append(
                {
                    "layer": j,
                    "same_chrom_rate": neighbour_rate(U, chrom, start),
                    "same_chrom_rate_gc_removed": neighbour_rate(residualise(U, gc), chrom, start),
                }
            )
            print(
                f"{a.name} {p} layer {j:2d}: {rows[-1]['same_chrom_rate']:.3f} | GC removed "
                f"{rows[-1]['same_chrom_rate_gc_removed']:.3f}",
                flush=True,
            )
        res["pools"][p] = rows
    json.dump(res, open(G / f"layer_chrom_{a.name}.json", "w"), indent=1)
    print(f"4-mers {res['baseline_4mer']:.3f} | GC alone {res['baseline_gc_only']:.3f} | chance {chance:.3f}")


if __name__ == "__main__":
    main()
