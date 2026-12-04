"""Shuffled queries against every reference window: is any window closer than the query's own?"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manipulation_kmer import kmer4  # noqa: E402
from miss_records import CONFIGS, SCATTER, records  # noqa: E402

G = CP.RESULTS
OUT = G / "shuffle_miss_distance"
CHUNK = 131072
BLOCKS = (4096, 16384, 65536, 126976)
# condition -> (query FASTA, header prefix); headers are <prefix>_<window index>
QUERIES = {
    f"shuf{arm}_{N}": (CP.BLAST_WORK / f"blockshuf_{arm}_{N}.fa", f"{arm}{N}")
    for arm in ("start", "end")
    for N in BLOCKS
}
QUERIES.update({f"scatter_{k}": (CP.BLAST_WORK / f"scatter_q{k}.fa", f"s{k}") for k in SCATTER})
CONDITIONS = list(QUERIES)
CODE = np.full(256, 4, np.uint8)
for _ch, _c in zip(b"ACGT", range(4)):
    CODE[_ch] = _c


def read_queries(path, prefix):
    """{window index: query bases} from one query FASTA."""
    out, key, parts = {}, None, []
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if key is not None:
                    out[key] = np.frombuffer(b"".join(parts).upper(), np.uint8)
                head = line[1:].strip().decode()
                if not head.startswith(prefix + "_"):
                    raise SystemExit(f"{path.name}: header {head!r} is not {prefix}_<window>")
                key, parts = int(head[len(prefix) + 1 :]), []
            else:
                parts.append(line.rstrip())
    if key is not None:
        out[key] = np.frombuffer(b"".join(parts).upper(), np.uint8)
    return out


def reference_windows(chrom, start):
    """(n windows, CHUNK) bases, cut as the query FASTA were: [chunk_start - 1, + CHUNK)."""
    import pyfaidx

    W = np.full((len(chrom), CHUNK), ord("N"), np.uint8)
    for c in np.unique(chrom):
        s = np.frombuffer(str(pyfaidx.Fasta(str(CP.FASTA / f"chr{c}.fa"))[f"chr{c}"][:]).upper().encode(), np.uint8)
        for i in np.flatnonzero(chrom == c):
            w = s[start[i] - 1 : start[i] - 1 + CHUNK]
            W[i, : len(w)] = w
    return W


def one_hot(S):
    """(n, 4 * CHUNK) float32 indicators of A, C, G, T; any other base is all zeros."""
    code = CODE[S]
    X = np.zeros((len(S), 4, CHUNK), np.float32)
    for b in range(4):
        X[:, b] = code == b
    return X.reshape(len(S), -1)


def hamming_all(Q, W, block=256):
    """(queries, windows) share of differing positions, over the positions where both bases are A, C, G or T."""
    Xq = one_hot(Q)
    Mq = Xq.reshape(len(Q), 4, CHUNK).sum(1)
    D = np.empty((len(Q), len(W)), np.float32)
    for j in range(0, len(W), block):
        Xw = one_hot(W[j : j + block])
        same = Xq @ Xw.T  # float32 counts are exact below 2**24
        valid = Mq @ Xw.reshape(len(Xw), 4, CHUNK).sum(1).T
        D[:, j : j + block] = 1.0 - same / np.maximum(valid, 1.0)
    return D


def kmer_all(Q, K):
    """(queries, windows) 4-mer cosine distance."""
    Kq = np.stack([kmer4(s.tobytes()) for s in Q])
    Kq /= np.linalg.norm(Kq, axis=1, keepdims=True)
    return (1.0 - Kq @ K.T).astype(np.float32)


def run(a):
    cond = CONDITIONS[a.task - 1]
    path, prefix = QUERIES[cond]
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    chrom, start = comp["chrom"].astype(int), comp["chunk_start"].astype(np.int64)
    idx = np.load(CP.REFWIN_INDEX, allow_pickle=True)
    if not (np.array_equal(idx["chrom"].astype(int), chrom) and np.array_equal(idx["chunk_start"], start)):
        raise SystemExit("refwin22_composition.npz and the window index list the windows in different orders")
    t0 = time.time()
    qd = read_queries(path, prefix)
    win = np.array(sorted(qd))
    Q = np.stack([qd[i] for i in win])
    W = reference_windows(chrom, start)
    K = np.stack([kmer4(w.tobytes()) for w in W])
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    print(f"{cond}: {len(Q):,} queries, {len(W):,} windows loaded [{time.time() - t0:.0f}s]", flush=True)

    recs = {cfg: records(cfg).get(cond) for cfg in CONFIGS}
    pos = {int(w): k for k, w in enumerate(win)}
    out = {"window": win}
    for name, D in (("hamming", hamming_all(Q, W)), ("kmer", kmer_all(Q, K))):
        r = np.arange(len(win))
        own = D[r, win]
        out[f"{name}_nearest"] = D.argmin(1).astype(np.int32)
        out[f"{name}_nearest_d"] = D.min(1)
        out[f"{name}_own_d"] = own
        out[f"{name}_own_rank"] = (D < own[:, None]).sum(1).astype(np.int32)  # windows strictly closer than own
        for cfg, rec in recs.items():
            if rec is None:
                continue
            q, b = rec
            if any(int(i) not in pos for i in q):
                raise SystemExit(f"{cond} {cfg}: a query window is not in {path.name}")
            rows = np.array([pos[int(i)] for i in q])
            out[f"{cfg}_{name}_rows"] = rows
            out[f"{cfg}_{name}_best"] = b.astype(np.int32)
            out[f"{cfg}_{name}_best_d"] = D[rows, b]
            out[f"{cfg}_{name}_best_rank"] = (D[rows] < D[rows, b][:, None]).sum(1).astype(np.int32)
        print(f"  {name} done [{time.time() - t0:.0f}s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{cond}.npz", **out)
    print(f"-> {OUT / cond}.npz")


def summarize(a):
    res = {}
    for cond in CONDITIONS:
        f = OUT / f"{cond}.npz"
        if not f.exists():
            print(f"{cond}: {f.name} missing")
            continue
        z = np.load(f)
        win = z["window"]
        res[cond] = {"queries": int(len(win))}
        for name in ("hamming", "kmer"):
            nearest, own_rank = z[f"{name}_nearest"], z[f"{name}_own_rank"]
            res[cond][name] = {
                "own_is_nearest": float((own_rank == 0).mean()),
                "own_d_median": float(np.median(z[f"{name}_own_d"])),
                "nearest_other_d_median": (
                    float(np.median(z[f"{name}_nearest_d"][nearest != win])) if (nearest != win).any() else None
                ),
            }
        print(
            f"\n{cond}: {len(win):,} queries | own window is the genome-wide nearest: "
            f"Hamming {100 * res[cond]['hamming']['own_is_nearest']:.1f}%, "
            f"4-mer {100 * res[cond]['kmer']['own_is_nearest']:.1f}%"
        )
        for cfg, (label, _, _) in CONFIGS.items():
            if f"{cfg}_hamming_rows" not in z.files:
                continue
            rows = z[f"{cfg}_hamming_rows"]
            m = win[rows] != z[f"{cfg}_hamming_best"]
            row = {"queries": int(len(rows)), "misses": int(m.sum())}
            for name in ("hamming", "kmer"):
                if not m.any():
                    break
                r, best = rows[m], z[f"{cfg}_{name}_best"][m]
                bd, od = z[f"{cfg}_{name}_best_d"][m], z[f"{name}_own_d"][r]
                row[name] = {
                    "closer_window_exists": float((z[f"{name}_own_rank"][r] > 0).mean()),
                    "retrieved_closer_than_own": float((bd < od).mean()),
                    "retrieved_is_nearest": float((best == z[f"{name}_nearest"][r]).mean()),
                    "retrieved_rank_median": float(np.median(z[f"{cfg}_{name}_best_rank"][m])),
                    "own_d_median": float(np.median(od)),
                    "retrieved_d_median": float(np.median(bd)),
                }
            res[cond][cfg] = row
            line = f"  {label:24s} {row['misses']:5d}/{row['queries']:5d} misses"
            for name, lab in (("hamming", "Hamming"), ("kmer", "4-mer")):
                if name in row:
                    s = row[name]
                    line += (
                        f" | {lab}: closer window exists {100 * s['closer_window_exists']:5.1f}%, "
                        f"retrieved closer than own {100 * s['retrieved_closer_than_own']:5.1f}%, "
                        f"retrieved = nearest {100 * s['retrieved_is_nearest']:5.1f}%, "
                        f"retrieved rank {s['retrieved_rank_median']:.0f}"
                    )
            print(line)
    out = CP.tagged(G / "shuffle_miss_distance.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"\n-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("run", "summarize"))
    ap.add_argument("--task", type=int, help=f"run: condition 1-{len(CONDITIONS)}, of {CONDITIONS}")
    a = ap.parse_args()
    if a.mode == "run":
        if not a.task or not 1 <= a.task <= len(CONDITIONS):
            raise SystemExit(f"run needs --task 1-{len(CONDITIONS)}")
        run(a)
    else:
        summarize(a)


if __name__ == "__main__":
    main()
