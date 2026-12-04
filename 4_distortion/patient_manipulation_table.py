"""CSV of the people's retrieval: one row per model, distortion and size."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
import sys
from pathlib import Path

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

sys.path.insert(0, str(Path(__file__).resolve().parent))
# same rows, arm labels and intact fractions as the reference table
from reference_manipulation_table import DB_WINDOWS, N_WINDOWS, TRACKS, conditions, dig  # noqa: E402

G = CP.RESULTS
N_PATIENTS = 5
COLS = [
    "model",
    "pooling",
    "distortion",
    "arm",
    "size_bp",
    "intact_fraction",
    "status",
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


def load(path, pool):
    if not path.exists():
        return None
    d = json.load(open(path))
    if (
        d["database_windows"] != DB_WINDOWS
        or d["n_windows"] != N_WINDOWS
        or d.get("n_patients") != N_PATIENTS
        or d.get("pool") != pool
    ):
        raise SystemExit(f"{path}: not a {pool}-pooled 22-chromosome {N_PATIENTS}-patient run")
    return d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(CP.tagged(G / "patient_manipulation_table.csv")))
    x = a.parse_args()

    rows = []
    for suf, model, pool in TRACKS:
        for dist in ("shift", "truncation", "shuffle"):
            res = load(G / f"{dist}_pair_probe{suf}_patient.json", pool)
            conds = [c for c in conditions() if c[0] == dist]
            if dist == "shift":
                conds = [("none", "control", 0, 1.0, ("shift_0_control",), None)] + conds
            for dname, arm, size, intact, epath, _ in conds:
                e = dig(res, epath)
                r = {
                    "model": model,
                    "pooling": pool,
                    "distortion": dname,
                    "arm": arm,
                    "size_bp": size,
                    "intact_fraction": intact,
                    "n_patients": N_PATIENTS,
                    "status": "done" if e is not None else "not run",
                }
                if e is not None:
                    r["n"] = e["n"]
                    if dname == "none":
                        r["emb_cos_original_mean"] = e["cos_to_own_window"]["mean"]
                        r["emb_cos_original_sd"] = e["cos_to_own_window"]["sd"]
                    else:
                        r.update(
                            {
                                "emb_cos_original_mean": e["cos_to_original_window"]["mean"],
                                "emb_cos_original_sd": e["cos_to_original_window"]["sd"],
                                "emb_cos_next_mean": e["cos_to_next_window"]["mean"],
                                "emb_cos_best_mean": e["cos_to_best_match"]["mean"],
                                "emb_best_is_original": e["best_is_original"],
                                "emb_best_is_next": e["best_is_next"],
                                "emb_best_on_same_chromosome": e["best_on_same_chromosome"],
                                "emb_rank_original_median": e["rank_of_original_median"],
                                "emb_rank_next_median": e["rank_of_next_median"],
                            }
                        )
                rows.append(r)

    with open(x.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    tally = {}
    for r in rows:
        if r["distortion"] != "none":
            tally[r["status"]] = tally.get(r["status"], 0) + 1
    print(f"{len(rows)} rows -> {x.out}")
    print("conditions by status:", tally)


if __name__ == "__main__":
    main()
