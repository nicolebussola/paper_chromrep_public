"""RepeatMasker family coverage and family ages of every reference window."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import time

import numpy as np
import pandas as pd

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

REF = CP.RESULTS / "refwin22_composition.npz"
RMSK = CP.RMSK
OUT = CP.RESULTS / "refwin22_repeat_families.npz"
CHUNK = 131072
MIN_COVER = 5e-4  # a family must cover this share of the windows' bases to get its own column
AGE_FAMILIES = ("Alu", "L1", "L2", "MIR", "ERVL-MaLR")


def main():
    z = np.load(REF, allow_pickle=True)
    chrom, start = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    n = len(chrom)
    t0 = time.time()
    # rmsk columns: bin swScore milliDiv milliDel milliIns genoName genoStart genoEnd genoLeft strand repName repClass
    # repFamily ...; genoStart is 0-based, genoEnd exclusive
    r = pd.read_csv(
        RMSK, sep="\t", header=None, usecols=[2, 5, 6, 7, 11, 12], names=["div", "chr", "a", "b", "cls", "fam"]
    )
    r = r[r["chr"].isin([f"chr{c}" for c in range(1, 23)])]
    print(f"{len(r):,} autosomal RepeatMasker records  [{time.time() - t0:.0f}s]", flush=True)

    fams = sorted(r["fam"].unique())
    fi = {f: j for j, f in enumerate(fams)}
    cover = np.zeros((n, len(fams)), np.float64)  # bases of each family in each window
    divbp = np.zeros((n, len(fams)), np.float64)  # sum of milliDiv x bases, for the bp-weighted mean
    for c in range(1, 23):
        rows = np.flatnonzero(chrom == c)
        if not len(rows):
            continue
        o = np.argsort(start[rows])
        rows = rows[o]
        s0 = start[rows] - 1
        if np.any(np.diff(s0) < CHUNK):
            raise SystemExit(f"chr{c}: windows overlap")
        rc = r[r["chr"] == f"chr{c}"]
        a, b = rc["a"].to_numpy(np.int64), rc["b"].to_numpy(np.int64)
        f = rc["fam"].map(fi).to_numpy()
        d = rc["div"].to_numpy(np.float64)
        # the windows each record can touch: from the last window starting at or before a to the last before b
        j1 = np.searchsorted(s0, a, "right") - 1
        j2 = np.searchsorted(s0, b - 1, "right") - 1
        # nearly every record sits in one window; step through the few that span more, clipping to each window
        for step in range(int((j2 - j1).max()) + 1 if len(rc) else 0):
            j = j1 + step
            m = (j >= 0) & (j <= j2)
            lo = np.maximum(a[m], s0[j[m]])
            hi = np.minimum(b[m], s0[j[m]] + CHUNK)
            bp = np.clip(hi - lo, 0, None).astype(np.float64)
            np.add.at(cover, (rows[j[m]], f[m]), bp)
            np.add.at(divbp, (rows[j[m]], f[m]), bp * d[m])
        print(f"  chr{c}: {len(rows):,} windows, {len(rc):,} records  [{time.time() - t0:.0f}s]", flush=True)

    share = cover.sum(0) / (n * CHUNK)
    keep = share >= MIN_COVER
    names = [fams[j] for j in np.flatnonzero(keep)] + ["other"]
    frac = np.hstack([cover[:, keep], cover[:, ~keep].sum(1, keepdims=True)]) / CHUNK
    frac = np.minimum(frac, 1.0)  # overlapping annotations can double-count a few bases
    print(
        "families kept (share of window bases): "
        + ", ".join(f"{fams[j]} {100 * share[j]:.2f}%" for j in np.argsort(-share) if keep[j]),
        flush=True,
    )

    # age: bp-weighted mean divergence; a window without the family gets the genome mean
    age = np.zeros((n, len(AGE_FAMILIES)), np.float32)
    for q, fam in enumerate(AGE_FAMILIES):
        j = fi[fam]
        tot = divbp[:, j].sum() / cover[:, j].sum()
        has = cover[:, j] > 0
        age[:, q] = np.where(has, divbp[:, j] / np.where(has, cover[:, j], 1), tot)
        print(f"  {fam}: mean divergence {tot / 10:.1f}%, present in {100 * has.mean():.1f}% of windows")

    np.savez_compressed(
        OUT,
        chrom=chrom,
        chunk_start=start,
        frac=frac.astype(np.float32),
        names=np.array(names),
        age=age,
        age_names=np.array(AGE_FAMILIES),
    )
    print(f"{len(names)} family columns + {len(AGE_FAMILIES)} ages, {n:,} windows -> {OUT}")


if __name__ == "__main__":
    main()
