"""Undistorted self-retrieval of every reference window, per configuration."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py
from chromrep.configs import EMBEDDING_SETS  # noqa: E402

OUT = CP.tagged(CP.RESULTS / "refwin22_self_retrieval.json")


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--block", type=int, default=1000, help="rows of the cosine matrix per chunk")
    a.add_argument("--out", default=str(OUT))
    return a.parse_args()


def one(path):
    z = np.load(path, allow_pickle=True)
    E = z["emb"].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return E, z["chrom"].astype(int)


def main():
    a = parse_args()
    res = {"database_windows": None, "queries": "each reference window's own sequence"}
    for key, ref, _ckpt, _kind, _pool, label in EMBEDDING_SETS:
        if not Path(ref).exists():
            print(f"  {key}: {ref} missing, skipped", flush=True)
            continue
        E, rc = one(ref)
        n = len(E)
        res["database_windows"] = res["database_windows"] or n
        if n != res["database_windows"]:
            raise SystemExit(f"{ref}: {n} windows, expected {res['database_windows']}")
        top1 = top5 = same = 0
        marg, rank = [], []
        for s0 in range(0, n, a.block):
            S = E[s0 : s0 + a.block] @ E.T
            for j in range(S.shape[0]):
                i = s0 + j
                s = S[j]
                b = int(s.argmax())
                top1 += b == i
                r = int((s > s[i]).sum())
                rank.append(r)
                top5 += r < 5
                same += rc[b] == rc[i]
                si = s[i]
                s[i] = -np.inf
                marg.append(float(si - s.max()))
        m = np.array(marg)
        res[key] = {
            "label": label,
            "reference": str(ref),
            "n": n,
            "top1": top1 / n,
            "n_errors": int(n - top1),
            "top5": top5 / n,
            "same_chromosome": same / n,
            "rank_of_true_median": float(np.median(rank)),
            "margin": {"median": float(np.median(m)), "q01": float(np.quantile(m, 0.01)), "min": float(m.min())},
            "n_margin_zero": int((m == 0).sum()),
            "n_margin_negative": int((m < 0).sum()),
        }
        d = res[key]
        print(
            f"{label:32s} top1 {d['top1']:.6f} ({d['n_errors']} errors)  "
            f"margin med {d['margin']['median']:.3e} min {d['margin']['min']:.3e}  "
            f"ties {d['n_margin_zero']}  negative {d['n_margin_negative']}",
            flush=True,
        )
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
