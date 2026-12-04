"""Chromosome order against GC on normalised and raw embeddings"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from chromrep import paths as CP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_chrom_centroid_gc_dotplot import GEOM, MODELS  # noqa: E402

N_PERM, N_BOOT = 10000, 2000


def distances(C, anchor, normalise):
    """Euclidean distance of each chromosome mean (rows of C) from the anchor's; unit length first if `normalise`."""
    if normalise:
        C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return np.linalg.norm(C - C[anchor], axis=1)


def perm_p(x, y, perms):
    obs = spearmanr(x, y).statistic
    null = np.array([spearmanr(x, y[o]).statistic for o in perms])
    return float(obs), float((np.abs(null) >= abs(obs)).sum() + 1) / (len(perms) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", default=[], choices=[m[0] for m in MODELS], metavar="KEY")
    a = ap.parse_args()
    out = CP.tagged(GEOM / f"chrom_order_raw_vs_norm{''.join('_' + k for k in a.only)}.json")

    comp = np.load(GEOM / "refwin22_composition.npz", allow_pickle=True)
    chrom, gc = comp["chrom"].astype(int), comp["gc"].astype(np.float64)
    chroms = np.unique(chrom)
    rows = [np.flatnonzero(chrom == c) for c in chroms]
    gc_c = np.array([gc[r].mean() for r in rows])
    anchor = int(np.argmin(gc_c))
    print(f"anchor chr{chroms[anchor]}; {len(chrom):,} windows", flush=True)

    # one aggregation matrix per chromosome mean, so plain and bootstrap means share one code path
    rid = np.concatenate([np.full(len(r), j) for j, r in enumerate(rows)])
    wts = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in rows])
    M0 = csr_matrix((wts, (rid, np.concatenate(rows))), shape=(len(chroms), len(chrom)))
    prng = np.random.default_rng(23)
    perms = [prng.permutation(len(chroms)) for _ in range(N_PERM)]

    def boots():
        """The same 2,000 resamples for every model and space: the seed restarts on each call."""
        brng = np.random.default_rng(29)
        for _ in range(N_BOOT):
            yield csr_matrix(
                (wts, (rid, np.concatenate([brng.choice(r, len(r)) for r in rows]))), shape=(len(chroms), len(chrom))
            )

    res = {}
    for key, fn, label, *_ in MODELS:
        if a.only and key not in a.only:
            continue
        f = GEOM / fn
        if not f.exists():
            print(f"  missing {fn}, skipping {label}")
            continue
        d = np.load(f, allow_pickle=True)
        if not np.array_equal(d["chrom"].astype(int), chrom):
            print(f"  {fn} is a different window set, skipping")
            continue
        E = d["emb"].astype(np.float64)
        norm = np.linalg.norm(E, axis=1)
        spaces = {"normalised": (E / norm[:, None], True), "raw": (E, False)}
        r = {"label": label, "file": fn}
        D = {}
        for name, (X, renorm) in spaces.items():
            D[name] = distances(M0 @ X, anchor, renorm)
            rho, p = perm_p(D[name], gc_c, perms)
            bs = [spearmanr(distances(B @ X, anchor, renorm), B @ gc).statistic for B in boots()]
            r[name] = {
                "spearman": rho,
                "spearman_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "p": p,
            }
        r["normalised_vs_raw_spearman"] = float(spearmanr(D["normalised"], D["raw"]).statistic)
        # the magnitude on its own: does a window's length, or a chromosome's mean length, track GC?
        nc = M0 @ norm
        rho_n, p_n = perm_p(nc, gc_c, perms)
        r["norm"] = {
            "window_mean": float(norm.mean()),
            "window_cv": float(norm.std() / norm.mean()),
            "window_spearman_with_gc": float(spearmanr(norm, gc).statistic),
            "chrom_mean_spearman_with_gc": rho_n,
            "chrom_mean_p": p_n,
        }
        res[key] = r
        n, w = r["normalised"], r["raw"]
        print(
            f"  {label:<24} normalised rho {n['spearman']:+.3f} [{n['spearman_ci95'][0]:+.3f}, "
            f"{n['spearman_ci95'][1]:+.3f}]  raw rho {w['spearman']:+.3f} [{w['spearman_ci95'][0]:+.3f}, "
            f"{w['spearman_ci95'][1]:+.3f}] p {w['p']:.1e}  agree {r['normalised_vs_raw_spearman']:+.3f}  "
            f"| norm cv {r['norm']['window_cv']:.3f}, rho(norm,GC) window {r['norm']['window_spearman_with_gc']:+.3f}"
            f" chrom {rho_n:+.3f} (p {p_n:.1e})",
            flush=True,
        )
        # the row as Supplementary Table raw_vs_norm prints it
        print(
            f"  LaTeX: {label} & {n['spearman']:.3f} ({n['spearman_ci95'][0]:.3f}--{n['spearman_ci95'][1]:.3f}) & "
            f"{w['spearman']:.3f} ({w['spearman_ci95'][0]:.3f}--{w['spearman_ci95'][1]:.3f}) & "
            f"{r['normalised_vs_raw_spearman']:.3f} & {r['norm']['window_cv']:.3f} & ${abs(rho_n):.3f}$ \\\\",
            flush=True,
        )

    out.write_text(
        json.dumps(
            {
                "anchor_chromosome": int(chroms[anchor]),
                "n_perm": N_PERM,
                "n_boot": N_BOOT,
                "spaces": {
                    "normalised": "unit window vectors averaged per chromosome, re-normalised; Euclidean",
                    "raw": "raw window vectors averaged per chromosome, no normalisation; Euclidean",
                },
                "models": res,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
