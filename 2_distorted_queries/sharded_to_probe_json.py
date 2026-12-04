"""A merged sharded run's results in the probes' json layout, for the figure scripts."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CHUNK = 131072
SCATTER = {"scatter_3": 0.01, "scatter_4": 0.03, "scatter_5": 0.1, "scatter_6": 0.3}
SHIFT = {"shift_4096": 4096, "shift_16384": 16384, "shift_65536": 65536, "shift_126976": 126976}
TRUNC = {
    "keeplast_126976": ("suffix", 126976),
    "keeplast_114688": ("suffix", 114688),
    "keeplast_65536": ("suffix", 65536),
    "keeplast_4096": ("suffix", 4096),
    "keepfirst_126976": ("prefix", 126976),
    "keepfirst_114688": ("prefix", 114688),
    "keepfirst_65536": ("prefix", 65536),
    "keepfirst_4096": ("prefix", 4096),
}
BLOCK = {f"shuf{arm}_{N}": (arm, N) for arm in ("start", "end") for N in (4096, 16384, 65536, 126976)}


def writable(path, tag, force):
    """Refuse to write over a file another run wrote (its `source` field names the run)."""
    if force or not path.exists():
        return True
    src = str(json.load(open(path)).get("source", ""))
    if src == f"sharded_retrieval_{tag}.json":
        return True
    what = src or "a probe run (no `source` field)"
    print(f"  REFUSING {path.name}: it holds {what}; pass --force or pick another --name")
    return False


def row(r):
    """best_is_original / best_on_same_chromosome as the probes reported them."""
    top1 = r["top1"]
    same = top1 + (1 - top1) * r.get("misses_same_chrom", 0.0)  # hits are on the true chromosome
    return {
        "n": r["n"],
        "best_is_original": top1,
        "best_on_same_chromosome": same,
        "rank_of_original_median": r["rank_true_median"],
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", required=True, help="sharded_retrieval_<tag>.json")
    a.add_argument("--name", required=True, help="model name in the figure scripts")
    a.add_argument("--pool", default="mean")
    a.add_argument("--force", action="store_true", help="write even over a file this script did not produce")
    a = a.parse_args()
    src = json.load(open(G / f"sharded_retrieval_{a.tag}.json"))
    key = f"{a.pool}_L{src['readout_layer']}"
    C = {c: v[key] for c, v in src["conditions"].items() if key in v}
    base = {
        "database_windows": src["database_windows"],
        "n_windows": 2200,
        "chunk_bp": CHUNK,
        "pool": a.pool,
        "n_patients": 0,
        "query_source": "reference_genome",
        "same_chromosome_chance": 1 / 22,
        "source": f"sharded_retrieval_{a.tag}.json",
    }

    # store the realised fraction round(f * CHUNK) / CHUNK, as the probe does
    scat = {
        str(int(round(f * CHUNK))): {**row(C[c]), "fraction_destroyed": int(round(f * CHUNK)) / CHUNK}
        for c, f in SCATTER.items()
        if c in C
    }
    if scat and writable(G / f"shuffle_scatter_probe_{a.name}.json", a.tag, a.force):
        json.dump({**base, "arms": {"scatter": scat}}, open(G / f"shuffle_scatter_probe_{a.name}.json", "w"), indent=1)
        print(f"scatter: {sorted(float(v['fraction_destroyed']) for v in scat.values())}")

    blk = {}
    for c, (arm, N) in BLOCK.items():
        if c in C:
            blk.setdefault(arm, {})[str(N)] = {**row(C[c]), "block_bp": N, "fraction_destroyed": N / CHUNK}
    if blk and writable(G / f"shuffle_pair_probe_{a.name}.json", a.tag, a.force):
        json.dump(
            {**base, "blocks": [4096, 16384, 65536, 126976], "arms": blk},
            open(G / f"shuffle_pair_probe_{a.name}.json", "w"),
            indent=1,
        )
        print(f"block shuffle arms: { {k: sorted(v) for k, v in blk.items()} }")

    sh = {str(N): {**row(C[c]), "shares_with_original": (CHUNK - N) / CHUNK} for c, N in SHIFT.items() if c in C}
    if sh and writable(G / f"shift_pair_probe_{a.name}.json", a.tag, a.force):
        out = {**base, "shifts": sh}
        if "shift_0" in C:
            out["shift_0_control"] = {"n": C["shift_0"]["n"], "top1": C["shift_0"]["top1"]}
        json.dump(out, open(G / f"shift_pair_probe_{a.name}.json", "w"), indent=1)
        print(f"shifts: {sorted(int(k) for k in sh)}")

    tr = {}
    for c, (arm, L) in TRUNC.items():
        if c in C:
            tr.setdefault(arm, {})[str(L)] = {**row(C[c]), "kept_bp": L}
    if tr and writable(G / f"truncation_pair_probe_{a.name}.json", a.tag, a.force):
        json.dump({**base, "arms": tr}, open(G / f"truncation_pair_probe_{a.name}.json", "w"), indent=1)
        print(f"truncation arms: { {k: sorted(v) for k, v in tr.items()} }")


if __name__ == "__main__":
    main()
