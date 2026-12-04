"""Tandem-repeat coverage of every reference window, from Tandem Repeats Finder."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyfaidx

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

TRF = CP.TRF
CHUNK = 131072
REF = CP.REFWIN_INDEX  # the window set (chrom, chunk_start)
OUT = CP.TANDEM_TRACK
BATCH = 64


def union_len(iv):
    if not iv:
        return 0
    iv.sort()
    tot, cs, ce = 0, iv[0][0], iv[0][1]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs + 1
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ce - cs + 1


def run_chrom(args):
    c, idx, starts = args
    fa = pyfaidx.Fasta(str(CP.FASTA / f"chr{c}.fa"))
    key = f"chr{c}" if f"chr{c}" in fa else list(fa.keys())[0]
    rec = fa[key]
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for a in range(0, len(idx), BATCH):
            b = min(a + BATCH, len(idx))
            fp = Path(td) / "q.fa"
            with open(fp, "w") as fh:
                for k in range(a, b):
                    fh.write(f">w{idx[k]}\n{str(rec[starts[k] - 1 : starts[k] - 1 + CHUNK])}\n")  # 1-based
            r = subprocess.run(
                [TRF, str(fp), "2", "7", "7", "80", "10", "50", "500", "-h", "-d", "-ngs"],
                capture_output=True,
                text=True,
                cwd=td,
            )
            if r.returncode < 0 or "@" not in r.stdout:  # killed, or no output: never read as zero coverage
                raise RuntimeError(f"chr{c}: TRF failed on windows {idx[a]}-{idx[b - 1]}: {r.stderr[-500:]}")
            cur, iv, ivh = None, [], []
            for line in r.stdout.splitlines():
                if line.startswith("@"):
                    if cur is not None:
                        out[cur] = (union_len(iv), union_len(ivh))
                    cur, iv, ivh = int(line[2:]), [], []
                elif line.strip():
                    f = line.split()
                    s, e, pm = int(f[0]), int(f[1]), float(f[5])
                    iv.append((s, e))
                    if pm >= 95.0:
                        ivh.append((s, e))
            if cur is not None:
                out[cur] = (union_len(iv), union_len(ivh))
    print(f"  chr{c}: {len(idx)} windows done", flush=True)
    return out


def main():
    z = np.load(REF, allow_pickle=True)
    chrom = z["chrom"].astype(int)
    start = z["chunk_start"].astype(np.int64)

    jobs = []
    for c in np.unique(chrom):
        m = np.flatnonzero(chrom == c)
        jobs.append((int(c), m.tolist(), start[m].tolist()))
    tr = np.zeros(len(chrom))
    trh = np.zeros(len(chrom))
    with ProcessPoolExecutor(max_workers=16) as ex:
        for d in ex.map(run_chrom, jobs):
            for i, (a, b) in d.items():
                tr[i], trh[i] = a, b
    L = float(CHUNK)
    np.savez(
        OUT,
        chrom=chrom,
        chunk_start=start,
        tr_frac=(tr / L).astype(np.float32),
        tr_frac_hi=(trh / L).astype(np.float32),
    )
    f = tr / L
    print(f"\nSaved -> {OUT}")
    print(
        f"tr_frac    med {np.median(f):.4f}  >0.10 {(f>.10).sum():5d}  "
        f">0.25 {(f>.25).sum():4d}  >0.50 {(f>.50).sum():4d}"
    )
    h = trh / L
    print(
        f"tr_frac_hi med {np.median(h):.4f}  >0.10 {(h>.10).sum():5d}  "
        f">0.25 {(h>.25).sum():4d}  >0.50 {(h>.50).sum():4d}"
    )


if __name__ == "__main__":
    main()
