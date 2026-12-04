"""Undistorted self-retrieval and its margins, from a merged sharded run."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def check(DB, idx, chunk=2048):
    """For each database row in idx: retrieved?, best other cosine, number of exact ties."""
    hit, best_other, ties = [], [], []
    for i in range(0, len(idx), chunk):
        rows = idx[i : i + chunk]
        S = DB[rows] @ DB.T
        own = S[np.arange(len(rows)), rows].copy()
        S[np.arange(len(rows)), rows] = -np.inf
        other = S.max(1)
        hit.append(other < own)
        best_other.append(other)
        ties.append((S == own[:, None]).sum(1))  # other windows with exactly the same cosine
    return np.concatenate(hit), np.concatenate(best_other), np.concatenate(ties)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", default="genos", help="merged directory under results")
    a.add_argument("--pool", default="last", choices=("mean", "last"))
    a = a.parse_args()
    D = G / a.tag
    DB = unit(np.load(D / "db.npz")[a.pool][:, -1])
    # the 2,200 query windows: the windows every distortion condition was built from
    q = np.load(D / "shift_4096.npz")
    queries = np.unique(q["window"][q["ok"]])
    for name, idx in (("2,200 query windows", queries), ("all database windows", np.arange(len(DB)))):
        hit, other, ties = check(DB, idx)
        print(
            f"{a.tag} {a.pool} | {name}: {hit.sum():,} of {len(idx):,} retrieved ({100 * hit.mean():.2f}%) | "
            f"misses that are exact ties {int((ties[~hit] > 0).sum())} | "
            f"median margin {np.median(1 - other):.2e}"
        )


if __name__ == "__main__":
    main()
