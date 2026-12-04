"""Score the people's shift and truncation conditions of a merged sharded run."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import fcntl
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CHUNK = 131072
COND = re.compile(r"^patdist_(shift|keeplast|keepfirst)_(\d+)_(\d+)$")
KIND = {"shift": ("shift", "shift"), "keeplast": ("truncation", "keep_last"), "keepfirst": ("truncation", "keep_first")}
COLS = [
    "model",
    "pooling",
    "distortion",
    "arm",
    "size_bp",
    "intact_fraction",
    "status",
    "result_from",
    "job_id",
    "n_patients",
    "n",
    "emb_cos_original_mean",
    "emb_cos_original_sd",
    "emb_cos_next_mean",
    "emb_cos_best_mean",
    "emb_best_is_original",
    "emb_best_is_next",
    "emb_best_on_same_chromosome",
    "emb_rank_original_median",
    "emb_rank_next_median",
]


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def score(DB, Q, win, chrom, block=2048):
    """top-1, median rank of the true window, and where the misses land."""
    top1 = same = 0
    ranks, n_miss = [], 0
    for s0 in range(0, len(win), block):
        S = Q[s0 : s0 + block] @ DB.T
        w = win[s0 : s0 + block]
        best = S.argmax(1)
        true = S[np.arange(len(w)), w]
        ranks.append((S > true[:, None]).sum(1))
        hit = best == w
        top1 += int(hit.sum())
        miss = ~hit
        n_miss += int(miss.sum())
        same += int((chrom[best[miss]] == chrom[w[miss]]).sum())
    rank = np.concatenate(ranks)
    n = len(win)
    return {
        "n": n,
        "top1": top1 / n,
        "rank_true_median": float(np.median(rank)),
        "n_miss": n_miss,
        "misses_same_chrom": (same / n_miss) if n_miss else None,
        "best_on_same_chromosome": (top1 + same) / n,
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", required=True, help="the base run's tag; queries come from <tag>_patdist")
    a.add_argument("--name", required=True, help="model name in the table, e.g. genos or jepa131k")
    a.add_argument("--pool", default="mean")
    a.add_argument("--out", default=str(G / "patient_manipulation_table_sharded.csv"))
    a = a.parse_args()

    ref = np.load(G / "refwin_hyena_zeroshot_full.npz", allow_pickle=True)
    chrom = ref["chrom"].astype(int)
    db = np.load(G / a.tag / "db.npz")
    assert db["ok"].all() and np.array_equal(db["window"], np.arange(len(chrom)))
    DB = unit(db[a.pool][:, -1])
    del db

    src = G / f"{a.tag}_patdist"
    groups = {}
    for f in sorted(src.glob("patdist_*.npz")):
        m = COND.match(f.stem)
        if not m:
            continue
        kind, size = m.group(1), int(m.group(2))
        groups.setdefault((kind, size), []).append(f)

    res, rows = {}, []
    for (kind, size), files in sorted(groups.items()):
        if len(files) != 5:
            print(f"  {kind}_{size}: {len(files)} of 5 people present, skipped")
            continue
        W, Q = [], []
        for f in files:
            z = np.load(f)
            ok = z["ok"]
            W.append(z["window"][ok])
            Q.append(unit(z[a.pool][ok, -1]))
        r = score(DB, np.concatenate(Q), np.concatenate(W), chrom)
        dist, arm = KIND[kind]
        intact = size / CHUNK if dist == "truncation" else (CHUNK - size) / CHUNK
        res[f"{kind}_{size}"] = r
        rows.append(
            {
                **{c: "" for c in COLS},
                "model": a.name,
                "pooling": a.pool,
                "distortion": dist,
                "arm": arm,
                "size_bp": size,
                "intact_fraction": round(intact, 6),
                "status": "done",
                "result_from": f"sharded {a.tag}_patdist",
                "n_patients": 5,
                "n": r["n"],
                "emb_best_is_original": r["top1"],
                "emb_best_on_same_chromosome": r["best_on_same_chromosome"],
                "emb_rank_original_median": r["rank_true_median"],
            }
        )
        same = f"{r['misses_same_chrom'] * 100:4.0f}%" if r["misses_same_chrom"] is not None else "   -"
        print(
            f"  {dist:<11} {arm:<11} {size:>7,}  n={r['n']:>6,}  top-1 {r['top1'] * 100:5.1f}%  "
            f"misses on true chrom {same}",
            flush=True,
        )

    # the undistorted control, already measured by the base run
    base = json.load(open(G / f"sharded_retrieval_{a.tag}.json"))
    ctl = base["patients"][f"{a.pool}_L{base['readout_layer']}"]
    res["control"] = ctl
    rows.insert(
        0,
        {
            **{c: "" for c in COLS},
            "model": a.name,
            "pooling": a.pool,
            "distortion": "none",
            "arm": "control",
            "size_bp": 0,
            "intact_fraction": 1.0,
            "status": "done",
            "result_from": f"sharded {a.tag}",
            "n_patients": 5,
            "n": ctl["n"],
            "emb_best_is_original": ctl["top1"],
        },
    )
    print(f"  {'control':<11} {'identical':<11} {0:>7}  n={ctl['n']:>6,}  top-1 {ctl['top1'] * 100:5.1f}%")

    json.dump(
        {"tag": a.tag, "model": a.name, "pool": a.pool, "conditions": res},
        open(G / f"sharded_patient_{a.tag}_{a.pool}.json", "w"),
        indent=1,
    )

    update_table(Path(a.out), rows, a.name, a.pool)


def update_table(out, rows, model, pool):
    """Replace one model/pooling atomically, serializing concurrent cluster jobs."""
    # Lock a separate stable inode because replacing the CSV changes its inode.
    with open(out.with_suffix(out.suffix + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = []
        if out.exists():
            with open(out, newline="") as source:
                old = list(csv.DictReader(source))
        old = [row for row in old if (row["model"], row["pooling"]) != (model, pool)]
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", newline="", dir=out.parent, delete=False) as target:
                temporary = Path(target.name)
                writer = csv.DictWriter(target, fieldnames=COLS)
                writer.writeheader()
                writer.writerows(old + rows)
            os.replace(temporary, out)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(f"{len(rows)} rows for {model} -> {out} ({len(old)} kept from other models)")


if __name__ == "__main__":
    main()
