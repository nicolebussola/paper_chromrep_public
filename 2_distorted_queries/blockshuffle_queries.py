"""Write the block-shuffled queries the shuffle probe scored as FASTA."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json
import time

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
FASTA = CP.FASTA
OUT = CP.BLAST_WORK
REF = G / "refwin_hyena_zeroshot_full.npz"
CHECK = G / "shuffle_pair_probe_zeroshot.json"  # any model's run: bases_changed is model-free
CHUNK = 131072
BLOCKS = [4096, 16384, 65536, 126976]
ARMS = ["start", "end"]
SEED = 23
WRAP = 70


def stats(v):
    v = np.asarray(v, float)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def main():
    import pyfaidx

    z = np.load(REF, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)
    rng = np.random.default_rng(SEED)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        sel.extend(rng.choice(pool, min(100, len(pool)), replace=False).tolist())
    sel = np.array(sorted(sel))

    handles = {}

    def seq_at(c, s0):
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        return str(handles[c][f"chr{c}"][s0 : s0 + CHUNK]).upper()

    seqs = {}
    for i in sel:
        s = seq_at(int(rc[i]), int(rs[i]) - 1)
        seqs[int(i)] = s if len(s) == CHUNK and s.count("N") <= 0.02 * CHUNK else None
    print(f"{sum(v is not None for v in seqs.values()):,} of {len(sel):,} windows usable", flush=True)

    want = json.load(open(CHECK))["arms"]
    perm_rng = np.random.default_rng(SEED + 1)  # the probe's stream
    for arm in ARMS:
        for N in BLOCKS:
            t0, changed, n = time.time(), [], 0
            with open(OUT / f"blockshuf_{arm}_{N}.fa", "w") as fh:
                for i in sel:
                    s = seqs[int(i)]
                    if s is None:
                        continue
                    u = np.frombuffer(s.encode(), np.uint8).copy()
                    orig = u.copy()
                    lo = 0 if arm == "start" else CHUNK - N
                    u[lo : lo + N] = perm_rng.permutation(u[lo : lo + N])
                    changed.append(int((u != orig).sum()))
                    q = u.tobytes().decode()
                    fh.write(f">{arm}{N}_{int(i)}\n")
                    for b in range(0, len(q), WRAP):
                        fh.write(q[b : b + WRAP] + "\n")
                    n += 1
            got = stats(changed)
            exp_n = want[arm][str(N)]["n"]
            cos = want[arm][str(N)]["cos_to_original_window"]
            print(
                f"{arm} {N}: n={n:,} (probe {exp_n:,}) bases changed {got['mean']:.1f} "
                f"| probe cos to original {cos['mean']:.6f} +- {cos['sd']:.6f} "
                f"(SE {cos['sd'] / np.sqrt(exp_n):.2e}) [{time.time() - t0:.0f}s]",
                flush=True,
            )
            if n != exp_n:
                raise SystemExit(f"{arm} {N}: {n} queries but the probe had {exp_n}")
    print("queries written; verify with blockshuffle_verify before using them", flush=True)


if __name__ == "__main__":
    main()
