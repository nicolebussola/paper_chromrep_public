"""CSV of reference-window retrieval: one row per model, distortion and size, MEGABLAST alongside."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
from pathlib import Path

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CHUNK = 131072
DB_WINDOWS = 18074
N_WINDOWS = 2200
TRACKS = [  # probe-file suffix, model, pooling
    ("_zeroshot", "hyena_zeroshot", "mean"),
    ("_zeroshot_lasttoken", "hyena_zeroshot", "last"),
    ("_caduceus", "caduceus", "mean"),
    ("_ntv3", "ntv3", "mean"),
]
SHIFTS = [4096, 16384, 65536, 126976]
KEEPS = [126976, 114688, 65536, 4096]
BLOCKS = [4096, 16384, 65536, 126976]
COLS = [
    "model",
    "pooling",
    "distortion",
    "arm",
    "size_bp",
    "intact_fraction",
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
    "blast_n",
    "blast_best_is_original",
    "blast_best_is_next",
    "blast_top_is_tie",
    "blast_best_on_same_chromosome",
    "blast_finds_original",
    "blast_rank_original_median",
    "blast_bitscore_original_median",
]


# probe json keys name the kept (truncation) or destroyed (shuffle) part
TRUNC_ARMS = {"prefix": "keep_first", "suffix": "keep_last"}
SHUF_ARMS = {"start": "shuffle_first", "end": "shuffle_last"}


def conditions():
    """(distortion, arm label, size, fraction of the original window left intact, probe path, blast path)"""
    for sh in SHIFTS:
        yield "shift", "shift", sh, (CHUNK - sh) / CHUNK, ("shifts", str(sh)), ("shifts", str(sh))
    for arm, label in TRUNC_ARMS.items():
        for L in KEEPS:
            yield ("truncation", label, L, L / CHUNK, ("arms", arm, str(L)), ("truncation", arm, str(L)))
    for arm, label in SHUF_ARMS.items():
        for b in BLOCKS:
            yield ("shuffle", label, b, (CHUNK - b) / CHUNK, ("arms", arm, str(b)), ("shuffle", arm, str(b)))


def dig(d, path):
    for k in path:
        if d is None:
            return None
        d = d.get(k)
    return d


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--blast", default=str(G / "manipulation_blast.json"))
    a.add_argument("--out", default=str(CP.tagged(G / "reference_manipulation_table.csv")))
    x = a.parse_args()

    blast = json.load(open(x.blast)) if Path(x.blast).exists() else None
    if blast and (blast["database_windows"] != DB_WINDOWS or blast["n_windows"] != N_WINDOWS):
        raise SystemExit(f"{x.blast}: not the 22-chromosome, 2,200-window run")
    print("blast columns:", "filled" if blast else "EMPTY (no manipulation_blast.json yet)")

    rows = []
    for suf, model, pool in TRACKS:
        probes = {}
        for dist in ("shift", "truncation", "shuffle"):
            f = G / f"{dist}_pair_probe{suf}.json"
            d = json.load(open(f))
            # a file whose tag is not this track's was overwritten by another model
            if str(d.get("source", "")).startswith("sharded_retrieval"):
                print(f"  SKIPPING {model}/{pool}: {f.name} now holds {d['source']}", flush=True)
                probes = None
                break
            if (
                d["database_windows"] != DB_WINDOWS
                or d["n_windows"] != N_WINDOWS
                or d.get("n_patients", 0)
                or d.get("pool") != pool
            ):
                raise SystemExit(f"{f.name}: not a {pool}-pooled 22-chromosome reference-arm run")
            probes[dist] = d
        if probes is None:
            continue

        ctl = probes["shift"]["shift_0_control"]
        rows.append(
            {
                "model": model,
                "pooling": pool,
                "distortion": "none",
                "arm": "control",
                "size_bp": 0,
                "intact_fraction": 1.0,
                "n": ctl["n"],
                "emb_cos_original_mean": ctl["cos_to_own_window"]["mean"],
                "emb_cos_original_sd": ctl["cos_to_own_window"]["sd"],
            }
        )

        for dist, arm, size, intact, epath, bpath in conditions():
            e = dig(probes[dist], epath)
            if e is None:
                raise SystemExit(f"{model}/{pool} {dist} {arm} {size}: missing from the probe json")
            r = {
                "model": model,
                "pooling": pool,
                "distortion": dist,
                "arm": arm,
                "size_bp": size,
                "intact_fraction": intact,
                "n": e["n"],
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
            b = dig(blast, bpath) if blast else None
            if b:
                if b["n"] != e["n"]:
                    print(f"WARNING {model}/{pool} {dist} {arm} {size}: " f"embedding n={e['n']} but blast n={b['n']}")
                r.update(
                    {
                        "blast_n": b["n"],
                        "blast_best_is_original": b["best_is_original"],
                        "blast_best_is_next": b["best_is_next"],
                        "blast_top_is_tie": b["top_is_tie"],
                        "blast_best_on_same_chromosome": b["best_on_same_chromosome"],
                        "blast_finds_original": b["finds_original_at_all"],
                        "blast_rank_original_median": b["median_rank_original"],
                        "blast_bitscore_original_median": b["median_bitscore_original"],
                    }
                )
            rows.append(r)

    with open(x.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {x.out}")


if __name__ == "__main__":
    main()
