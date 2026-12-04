"""Rows of the reference distortion table from merged sharded runs."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import json

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CHUNK = 131072
COND = {  # condition -> (distortion, arm, size_bp as the figure's table stores it)
    **{f"shift_{n}": ("shift", "shift", n) for n in (4096, 16384, 65536, 126976)},
    **{f"keeplast_{L}": ("truncation", "keep_last", L) for L in (126976, 114688, 65536, 4096)},
    **{f"keepfirst_{L}": ("truncation", "keep_first", L) for L in (126976, 114688, 65536, 4096)},
    **{f"shufstart_{N}": ("shuffle", "shuffle_first", N) for N in (4096, 16384, 65536, 126976)},
    **{f"shufend_{N}": ("shuffle", "shuffle_last", N) for N in (4096, 16384, 65536, 126976)},
}
COLS = [
    "model",
    "pooling",
    "distortion",
    "arm",
    "size_bp",
    "intact_fraction",
    "n",
    "emb_best_is_original",
    "emb_best_on_same_chromosome",
    "emb_rank_original_median",
]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", nargs="+", required=True, help="tag:model_name:pool triples")
    a.add_argument("--out", default=str(CP.tagged(G / "reference_manipulation_table_sharded.csv")))
    a = a.parse_args()
    rows = []
    for spec in a.runs:
        tag, name, pool = spec.split(":")
        src = json.load(open(G / f"sharded_retrieval_{tag}.json"))
        key = f"{pool}_L{src['readout_layer']}"
        for c, (dist, arm, size) in COND.items():
            r = src["conditions"].get(c, {}).get(key)
            if r is None:
                continue
            intact = size / CHUNK if dist == "truncation" else (CHUNK - size) / CHUNK
            rows.append(
                {
                    "model": name,
                    "pooling": pool,
                    "distortion": dist,
                    "arm": arm,
                    "size_bp": size,
                    "intact_fraction": round(intact, 6),
                    "n": r["n"],
                    "emb_best_is_original": r["top1"],
                    "emb_best_on_same_chromosome": r["top1"] + (1 - r["top1"]) * r.get("misses_same_chrom", 0.0),
                    "emb_rank_original_median": r["rank_true_median"],
                }
            )
        print(f"{name}: {sum(1 for x in rows if x['model'] == name)} rows")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
