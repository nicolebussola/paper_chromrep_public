"""Segmental-duplication fraction, and the four repeat fractions of every reference window in one table."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import gzip

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

REF = CP.REFWIN_INDEX
COMP = CP.RESULTS / "refwin22_composition.npz"
TANDEM = CP.TANDEM_TRACK  # build_tandem_repeat_track.py
SD = CP.SEGDUP  # UCSC hg38 genomicSuperDups: chrom, chromStart, chromEnd 0-based half-open (columns 1-3)
OUT = CP.WINDOW_TRACKS
CHUNK = 131072


def load_merged(path):
    """Merged duplication intervals per chromosome, as (start, end) arrays."""
    by = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            c = f[1]
            if not c.startswith("chr") or "_" in c:  # skip alts/randoms
                continue
            try:
                cc = int(c[3:])
            except ValueError:
                continue  # skip chrX / chrY
            by.setdefault(cc, []).append((int(f[2]), int(f[3])))
    out = {}
    for c, iv in by.items():
        iv.sort()
        m = []
        for s, e in iv:
            if m and s <= m[-1][1]:
                m[-1][1] = max(m[-1][1], e)
            else:
                m.append([s, e])
        a = np.array(m, dtype=np.int64)
        out[c] = (a[:, 0], a[:, 1])
    return out


def covered_fraction(merged, chrom, start, size):
    """Fraction of each window covered by the merged (disjoint, sorted) duplication intervals."""
    frac = np.zeros(len(chrom))
    for c in np.unique(chrom):
        if c not in merged:
            continue
        s, e = merged[c]
        idx = np.flatnonzero(chrom == c)
        w0 = start[idx].astype(np.int64) - 1  # tracks are 1-based
        w1 = w0 + size
        lo = np.searchsorted(e, w0, "right")
        hi = np.searchsorted(s, w1, "left")
        for k, (a, b, i, j) in enumerate(zip(w0, w1, lo, hi)):
            if j <= i:
                continue
            ov = np.minimum(e[i:j], b) - np.maximum(s[i:j], a)
            frac[idx[k]] = ov[ov > 0].sum() / size
    return frac


def main():
    z = np.load(REF, allow_pickle=True)
    chrom, start = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    comp = np.load(COMP, allow_pickle=True)
    if not (np.array_equal(comp["chrom"], chrom) and np.array_equal(comp["chunk_start"], start)):
        raise SystemExit("composition table windows differ from the reference set")

    segdup = covered_fraction(load_merged(SD), chrom, start, CHUNK)

    t = np.load(TANDEM)
    key = {(int(c), int(s)): k for k, (c, s) in enumerate(zip(t["chrom"], t["chunk_start"]))}
    k = np.array([key.get((int(c), int(s)), -1) for c, s in zip(chrom, start)])
    if (k < 0).any():
        raise SystemExit(f"{int((k < 0).sum())} windows have no tandem-repeat value in {TANDEM}")

    np.savez(
        OUT,
        chrom=chrom,
        chunk_start=start,
        gc=comp["gc"],
        repeat_frac=comp["repeat_frac"],
        segdup_frac=segdup.astype(np.float32),
        tr_frac=t["tr_frac"][k].astype(np.float32),
        tr_frac_hi=t["tr_frac_hi"][k].astype(np.float32),
    )
    print(f"{len(chrom):,} windows  segdup mean {segdup.mean():.4f}  " f"tr_frac mean {t['tr_frac'][k].mean():.4f}")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
