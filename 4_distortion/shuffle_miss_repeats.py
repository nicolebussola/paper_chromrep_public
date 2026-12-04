"""Shuffle misses and repeat content: does the top match follow intact repeats or restored CpG?"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miss_records import CONFIGS  # noqa: E402
from shuffle_miss_distance import CHUNK, CODE, CONDITIONS, OUT, QUERIES, read_queries  # noqa: E402

G = CP.RESULTS
NBINS = 10
MIN_MISSES = 20


def cpg_oe_k4(k4):
    """CpG observed/expected per window from its 4-mer frequencies (first two letters of each 4-mer)."""
    di = k4.reshape(-1, 4, 4, 4, 4).sum((3, 4))
    mono = di.sum(2)
    return di[:, 1, 2] / np.maximum(mono[:, 1] * mono[:, 2], 1e-12)


def cpg_oe_seq(S):
    """CpG observed/expected per sequence, over A, C, G, T only."""
    code = CODE[S]
    n = (code < 4).sum(1)
    c, g = (code == 1).sum(1), (code == 2).sum(1)
    cg = ((code[:, :-1] == 1) & (code[:, 1:] == 2)).sum(1)
    return cg * n / np.maximum(c * g, 1)


def soft_mask(chrom, start, windows):
    """{window: bool per position, True where the reference base is lowercase (repeat-masked) and not n}."""
    import pyfaidx

    out = {}
    for c in np.unique(chrom[windows]):
        fa = pyfaidx.Fasta(str(CP.FASTA / f"chr{c}.fa"))
        key = f"chr{c}" if f"chr{c}" in fa else list(fa.keys())[0]
        for i in windows[chrom[windows] == c]:
            s0 = int(start[i]) - 1
            w = np.frombuffer(str(fa[key][s0 : s0 + CHUNK]).encode(), np.uint8)
            out[int(i)] = (w >= 97) & (w <= 122) & (w != 110)
        fa.close()
    return out


def residual(y, x1, x2, ref_y, ref_x1, ref_x2):
    """y minus the median y of reference windows in the same (x1, x2) decile cell."""
    e1 = np.quantile(ref_x1, np.linspace(0, 1, NBINS + 1)[1:-1])
    e2 = np.quantile(ref_x2, np.linspace(0, 1, NBINS + 1)[1:-1])
    cell = np.digitize(ref_x1, e1) * NBINS + np.digitize(ref_x2, e2)
    med = np.array([np.median(ref_y[cell == k]) if (cell == k).any() else np.nan for k in range(NBINS * NBINS)])
    return y - med[np.digitize(x1, e1) * NBINS + np.digitize(x2, e2)]


def spearman(a, b):
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    t0 = time.time()
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    chrom, start = comp["chrom"].astype(int), comp["chunk_start"].astype(np.int64)
    gc, rep = comp["gc"].astype(float), comp["repeat_frac"].astype(float)
    cpg = cpg_oe_k4(comp["k4"].astype(np.float64))
    ok = np.isfinite(gc) & np.isfinite(rep) & np.isfinite(cpg)
    res = {
        "genome": {
            "windows": int(ok.sum()),
            "cpg_oe_median": float(np.median(cpg[ok])),
            "cpg_oe_p5_p95": [float(v) for v in np.percentile(cpg[ok], [5, 95])],
            "repeat_frac_median": float(np.median(rep[ok])),
            "rho_repeat_cpg": spearman(rep[ok], cpg[ok]),
            "rho_gc_cpg": spearman(gc[ok], cpg[ok]),
        }
    }
    gnm = res["genome"]
    print(
        f"genome: {gnm['windows']:,} windows | CpG o/e median {gnm['cpg_oe_median']:.3f} "
        f"(5-95% {gnm['cpg_oe_p5_p95'][0]:.3f}-{gnm['cpg_oe_p5_p95'][1]:.3f}) | repeat fraction median "
        f"{gnm['repeat_frac_median']:.3f} | Spearman repeat~CpG {gnm['rho_repeat_cpg']:+.2f}, GC~CpG "
        f"{gnm['rho_gc_cpg']:+.2f}",
        flush=True,
    )
    print(
        "\ncells (a model's misses): top-match repeat fraction | top-match CpG o/e | CpG o/e above windows of the "
        "same GC and repeat decile | repeat fraction above windows of the same GC and CpG decile "
        "| blocks: Spearman of top-match repeat fraction with the repeat bases left intact / shuffled",
        flush=True,
    )

    win0 = np.load(OUT / f"{CONDITIONS[0]}.npz")["window"]
    mask = soft_mask(chrom, start, win0)
    print(f"\n{len(mask):,} source windows soft-masked [{time.time() - t0:.0f}s]", flush=True)

    for cond in CONDITIONS:
        f = OUT / f"{cond}.npz"
        if not f.exists():
            print(f"{cond}: {f.name} missing")
            continue
        z = np.load(f)
        win = z["window"]
        path, prefix = QUERIES[cond]
        qd = read_queries(path, prefix)
        q_cpg = cpg_oe_seq(np.stack([qd[int(i)] for i in win]))
        del qd
        block = None
        if cond.startswith("shuf"):
            N = int(cond.rsplit("_", 1)[1])
            lo = 0 if cond.startswith("shufstart") else CHUNK - N
            block = slice(lo, lo + N)
        rs = {
            "queries": int(len(win)),
            "source_cpg_oe_median": float(np.median(cpg[win])),
            "query_cpg_oe_median": float(np.median(q_cpg)),
        }
        print(
            f"\n{cond}: CpG o/e source {rs['source_cpg_oe_median']:.3f} -> shuffled query "
            f"{rs['query_cpg_oe_median']:.3f}",
            flush=True,
        )
        for cfg, (label, _, _) in CONFIGS.items():
            if f"{cfg}_hamming_rows" not in z.files:
                continue
            s, b = win[z[f"{cfg}_hamming_rows"]], z[f"{cfg}_hamming_best"].astype(int)
            m = s != b
            if m.sum() < MIN_MISSES:
                continue
            s, b = s[m], b[m]
            row = {
                "misses": int(m.sum()),
                "source_repeat_median": float(np.median(rep[s])),
                "top_repeat_median": float(np.median(rep[b])),
                "top_cpg_oe_median": float(np.median(cpg[b])),
                "top_cpg_resid_median": float(np.nanmedian(residual(cpg[b], gc[b], rep[b], cpg[ok], gc[ok], rep[ok]))),
                "top_repeat_resid_median": float(
                    np.nanmedian(residual(rep[b], gc[b], cpg[b], rep[ok], gc[ok], cpg[ok]))
                ),
            }
            line = (
                f"  {label:22s} {row['misses']:5d} | rep {row['top_repeat_median']:.3f} | CpG "
                f"{row['top_cpg_oe_median']:.3f} | CpG resid {row['top_cpg_resid_median']:+.3f} | rep resid "
                f"{row['top_repeat_resid_median']:+.3f}"
            )
            if block is not None:
                intact = np.array([(mask[int(i)].sum() - mask[int(i)][block].sum()) / CHUNK for i in s])
                shuf = np.array([mask[int(i)][block].sum() / CHUNK for i in s])
                row["rho_top_repeat_intact"] = spearman(rep[b], intact)
                row["rho_top_repeat_shuffled"] = spearman(rep[b], shuf)
                line += (
                    f" | rho intact {row['rho_top_repeat_intact']:+.2f} shuffled {row['rho_top_repeat_shuffled']:+.2f}"
                )
            rs[cfg] = row
            print(line, flush=True)
        res[cond] = rs
    out = CP.tagged(G / "shuffle_miss_repeats.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
