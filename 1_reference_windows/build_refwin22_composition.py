"""GC, 4-mer frequencies and soft-masked repeat fraction of every reference window."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import time

import numpy as np
import pyfaidx

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

REF = CP.REFWIN_INDEX
OUT = CP.RESULTS / "refwin22_composition.npz"
CHUNK = 131072

LUT = np.full(256, 4, np.uint8)
for ch, code in zip(b"ACGT", range(4)):
    LUT[ch] = code
    LUT[ch + 32] = code


def main():
    z = np.load(REF, allow_pickle=True)
    chrom = z["chrom"].astype(int)
    start = z["chunk_start"].astype(np.int64)
    n = len(chrom)
    gc = np.full(n, np.nan, np.float32)
    rep = np.full(n, np.nan, np.float32)
    k4 = np.zeros((n, 256), np.float32)

    t0 = time.time()
    for c in np.unique(chrom):
        fa = pyfaidx.Fasta(str(CP.FASTA / f"chr{c}.fa"))
        raw = np.frombuffer(str(fa[f"chr{c}" if f"chr{c}" in fa else list(fa.keys())[0]][:]).encode(), np.uint8)
        for i in np.flatnonzero(chrom == c):
            # same slice as embed_reference_windows.py; chunk_start is 1-based
            w = raw[start[i] - 1 : start[i] - 1 + CHUNK]
            code = LUT[w]
            ok = code < 4
            acgt = int(ok.sum())
            if not acgt:
                continue
            # repeat fraction: soft-masked (lowercase, not n) bases over ACGT; GC: (G+C) over ACGT
            low = int(((w >= 97) & (w <= 122) & (w != 110)).sum())
            gc[i] = ((code == 1) | (code == 2)).sum() / acgt
            rep[i] = low / acgt
            valid = ok[:-3] & ok[1:-2] & ok[2:-1] & ok[3:]
            idx = (code[:-3].astype(np.int32) * 64 + code[1:-2] * 16 + code[2:-1] * 4 + code[3:])[valid]
            cnt = np.bincount(idx, minlength=256).astype(np.float32)
            k4[i] = cnt / cnt.sum()
        fa.close()
        print(f"  chr{c}: {int((chrom == c).sum()):,} windows  [{time.time()-t0:.0f}s]", flush=True)

    np.savez_compressed(OUT, chrom=chrom, chunk_start=start, gc=gc, repeat_frac=rep, k4=k4)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
