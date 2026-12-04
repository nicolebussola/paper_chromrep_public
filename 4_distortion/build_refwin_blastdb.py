"""BLAST database of the 18,074 reference windows."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import subprocess

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

MAKEDB = CP.MAKEBLASTDB
REF = CP.REFWIN_INDEX
DB = CP.BLAST_WORK
FA = DB / "refwin.fa"
CHUNK = 131072
WRAP = 70


def headers_match(chrom, start):
    """Does the existing FASTA hold exactly these windows, in this order?"""
    want = (
        f">w{i} chr{c}:{start[i]}-{start[i] + CHUNK - 1}\n"
        for c in np.unique(chrom)
        for i in np.flatnonzero(chrom == c)
    )
    with open(FA) as fh:
        for line in fh:
            if line.startswith(">") and line != next(want, None):
                return False
    return next(want, None) is None


def main():
    z = np.load(REF, allow_pickle=True)
    chrom = z["chrom"].astype(int)
    start = z["chunk_start"].astype(np.int64)
    DB.mkdir(parents=True, exist_ok=True)

    if FA.exists() and not headers_match(chrom, start):
        print(f"{FA} was written for other windows, rebuilt", flush=True)
        FA.unlink()
    if not FA.exists():
        import pyfaidx

        tmp = FA.with_suffix(".fa.part")
        n = 0
        with open(tmp, "w") as out:
            for c in np.unique(chrom):
                fa = pyfaidx.Fasta(str(CP.FASTA / f"chr{c}.fa"))
                rec = fa[f"chr{c}" if f"chr{c}" in fa else list(fa.keys())[0]]
                for i in np.flatnonzero(chrom == c):
                    # same slice as embed_reference_windows.py: chunk_start is 1-based
                    s0 = int(start[i]) - 1
                    s = str(rec[s0 : s0 + CHUNK]).upper()
                    out.write(f">w{i} chr{c}:{s0 + 1}-{s0 + CHUNK}\n")
                    for a in range(0, len(s), WRAP):
                        out.write(s[a : a + WRAP] + "\n")
                    n += 1
                print(f"  chr{c} written, {n:,} windows total", flush=True)
        tmp.rename(FA)
        print(f"FASTA -> {FA}  ({FA.stat().st_size/1e9:.2f} GB)", flush=True)
    else:
        print(f"FASTA already present for these windows ({FA.stat().st_size/1e9:.2f} GB)", flush=True)

    # -parse_seqids returns some ids as gb|w1234| -- parse hits with a regex
    r = subprocess.run(
        [MAKEDB, "-in", str(FA), "-dbtype", "nucl", "-parse_seqids", "-title", "refwin22", "-out", str(DB / "refwin")],
        capture_output=True,
        text=True,
    )
    print(r.stdout)
    if r.returncode:
        print(r.stderr)
        raise SystemExit(f"makeblastdb failed ({r.returncode})")
    np.savez(DB / "refwin_index.npz", chrom=chrom, chunk_start=start)
    print(f"Saved -> {DB/'refwin'}.*  and refwin_index.npz")


if __name__ == "__main__":
    main()
