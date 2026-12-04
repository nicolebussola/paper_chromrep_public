"""Rank of the true window when a distorted query misses"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import csv
import json

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
OUT = CP.tagged(G / "distortion_rank_table")
# label, csv model, csv pooling, database file, shuffle_scatter_probe_<tag>.json
FROM_CSV = [
    ("HyenaDNA mean pooling", "hyena_zeroshot", "mean", "refwin_hyena_zeroshot_full.npz", "zeroshot"),
    ("HyenaDNA last token", "hyena_zeroshot", "last", "refwin_hyena_zeroshot_lasttoken_full.npz", "zeroshot_last"),
    ("Caduceus", "caduceus", "mean", "refwin_caduceus_full.npz", "caduceus"),
    ("NTv3", "ntv3", "mean", "refwin_ntv3_full.npz", "ntv3"),
]
# scattered shuffle: positions permuted across the whole window -> merged condition file (sharded_embed.py)
SCATTER = [(1311, 0.01, "scatter_3"), (3932, 0.03, "scatter_4"), (13107, 0.10, "scatter_5"), (39322, 0.30, "scatter_6")]
# label, merged directory under results (the --tag of sharded_retrieval_report.py), pooling
FROM_SHARDS = [
    ("Genos", "genos", "mean"),
    ("Genos last token", "genoseod", "last"),  # at <EOD>
    ("HyenaDNA-JEPA", CP.JEPA_RETRAIN_TAG, "mean"),
]
# (distortion, arm, size_bp) as the csv names them -> merged condition file
CONDS = (
    [("shift", "shift", s, f"shift_{s}") for s in (4096, 16384, 65536, 126976)]
    + [("truncation", "keep_first", k, f"keepfirst_{k}") for k in (126976, 114688, 65536, 4096)]
    + [("truncation", "keep_last", k, f"keeplast_{k}") for k in (126976, 114688, 65536, 4096)]
    + [("shuffle", "shuffle_first", s, f"shufstart_{s}") for s in (4096, 16384, 65536, 126976)]
    + [("shuffle", "shuffle_last", s, f"shufend_{s}") for s in (4096, 16384, 65536, 126976)]
)


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def db_margin(DB, chunk=2048):
    """Median over database windows of 1 - cosine to the nearest other window."""
    near = np.empty(len(DB), np.float32)
    for i in range(0, len(DB), chunk):
        S = DB[i : i + chunk] @ DB.T
        S[np.arange(len(S)), np.arange(i, i + len(S))] = -np.inf
        near[i : i + chunk] = S.max(1)
    return float(np.median(1.0 - near))


def condition_label(arm, size):
    pct = {4096: "3%", 16384: "12.5%", 65536: "50%", 126976: "97%", 114688: "87.5%"}
    return {
        "shift": f"shift {pct[size]}",
        "keep_first": f"last {pct[131072 - size]} removed",  # size is what was kept
        "keep_last": f"first {pct[131072 - size]} removed",
        "shuffle_first": f"first {size:,} bp shuffled",
        "shuffle_last": f"last {size:,} bp shuffled",
    }[arm]


def main():
    rows = []
    tab = list(csv.DictReader(open(CP.tagged(G / "reference_manipulation_table.csv"))))
    for label, model, pool, dbf, probe in FROM_CSV:
        m = db_margin(unit(np.load(G / dbf, allow_pickle=True)["emb"]))
        print(f"{label}: database margin {m:.2e}", flush=True)
        for dist, arm, size, _ in CONDS:
            r = [x for x in tab if (x["model"], x["pooling"], x["arm"], int(x["size_bp"])) == (model, pool, arm, size)]
            if len(r) != 1:
                print(f"  no row for {model} {pool} {arm} {size}")
                continue
            r = r[0]
            rows.append(
                {
                    "configuration": label,
                    "condition": condition_label(arm, size),
                    "n": int(r["n"]),
                    "top1": float(r["emb_best_is_original"]),
                    "rank_median": float(r["emb_rank_original_median"]),
                    "cos_true": float(r["emb_cos_original_mean"]),
                    "shortfall": float(r["emb_cos_best_mean"]) - float(r["emb_cos_original_mean"]),
                    "db_margin": m,
                }
            )
        sc = json.load(open(G / f"shuffle_scatter_probe_{probe}.json"))["arms"]["scatter"]
        for n_pos, frac, _ in SCATTER:
            r = sc[str(n_pos)]
            rows.append(
                {
                    "configuration": label,
                    "condition": f"scattered {frac:.0%} shuffled",
                    "n": int(r["n"]),
                    "top1": float(r["best_is_original"]),
                    "rank_median": float(r["rank_of_original_median"]),
                    "cos_true": float(r["cos_to_original_window"]["mean"]),
                    "shortfall": float(r["cos_to_best_match"]["mean"] - r["cos_to_original_window"]["mean"]),
                    "db_margin": m,
                }
            )

    for label, tag, pool in FROM_SHARDS:
        D = G / tag
        db = np.load(D / "db.npz")
        DB = unit(db[pool][:, -1])
        m = db_margin(DB)
        print(f"{label}: database margin {m:.2e}", flush=True)
        conds = [(condition_label(arm, size), cfile) for _, arm, size, cfile in CONDS] + [
            (f"scattered {frac:.0%} shuffled", cfile) for _, frac, cfile in SCATTER
        ]
        for cond, cfile in conds:
            f = D / f"{cfile}.npz"
            if not f.exists():
                print(f"  no {f.name} for {label}")
                continue
            z = np.load(f)
            ok = z["ok"]
            win = z["window"][ok]
            S = unit(z[pool][ok, -1]) @ DB.T
            true = S[np.arange(len(win)), win]
            best = S.max(1)
            rows.append(
                {
                    "configuration": label,
                    "condition": cond,
                    "n": int(len(win)),
                    "top1": float((S.argmax(1) == win).mean()),
                    "rank_median": float(np.median((S > true[:, None]).sum(1))),
                    "cos_true": float(true.mean()),
                    "shortfall": float((best - true).mean()),
                    "db_margin": m,
                }
            )

    with open(OUT.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(OUT.with_suffix(".json"), "w"), indent=1)
    for r in rows:
        print(
            f"  {r['configuration']:<22} {r['condition']:<24} top1 {100 * r['top1']:5.1f}%  "
            f"rank {r['rank_median']:7.1f}"
            f"  cos_true {r['cos_true']:.5f}  shortfall {r['shortfall']:.2e}  (db margin {r['db_margin']:.2e})"
        )
    print(f"wrote {OUT.with_suffix('.csv')} and .json")


if __name__ == "__main__":
    main()
