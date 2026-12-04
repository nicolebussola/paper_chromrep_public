"""MEGABLAST on the reference distortion queries: query FASTA, search, summary."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import re
import subprocess
import time

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

BLASTN = CP.BLASTN
FASTA = CP.FASTA
REF = CP.REFWIN_INDEX  # the window set (chrom, chunk_start)
WORK = CP.BLAST_WORK
DB = WORK / "refwin"
META = WORK / "queries_meta.json"
OUT = CP.RESULTS / "manipulation_blast.json"
CHUNK = 131072
SHIFTS = [4096, 16384, 65536, 126976]
KEEPS = [126976, 114688, 65536, 4096]
BLOCKS = [4096, 16384, 65536, 126976]
SEED = 23  # the probes' --seed; shuffle_pair_probe.py permutes with SEED + 1
PER_CHROM = 100


def windows():
    """The probes' window draw, reproduced exactly."""
    z = np.load(REF, allow_pickle=True)
    rc = z["chrom"].astype(int)
    rs = z["chunk_start"].astype(np.int64)
    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        idx = idx[np.argsort(rs[idx])]
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)
    rng = np.random.default_rng(SEED)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        sel.extend(rng.choice(pool, min(PER_CHROM, len(pool)), replace=False).tolist())
    return rc, rs, nxt, np.array(sorted(sel))


def make_queries():
    import pyfaidx

    rc, rs, nxt, sel = windows()
    handles = {}

    def seq_at(c, start, length):
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        k = f"chr{c}" if f"chr{c}" in handles[c] else list(handles[c].keys())[0]
        return str(handles[c][k][start : start + length]).upper()

    WORK.mkdir(parents=True, exist_ok=True)
    chroms = [int(c) for c in np.unique(rc[sel])]
    fhs = {c: open(WORK / f"queries_chr{c}.fa.part", "w") for c in chroms}
    meta = []

    def put(dist, arm, size, i, s):
        qid = f"q{len(meta)}"
        fh = fhs[int(rc[i])]
        fh.write(f">{qid}\n")
        for b in range(0, len(s), 70):
            fh.write(s[b : b + 70] + "\n")
        meta.append([qid, dist, arm, size, int(i), nxt[int(i)], int(rc[i])])

    t0 = time.time()
    # loop order, slices and N filters mirror the three probes line for line
    for sh in SHIFTS:
        for i in sel:
            s = seq_at(int(rc[i]), int(rs[i]) - 1 + sh, CHUNK)
            if len(s) == CHUNK and s.count("N") <= 0.02 * CHUNK:
                put("shift", "shift", sh, i, s)
    for arm in ("prefix", "suffix"):
        for L in KEEPS:
            for i in sel:
                s0 = int(rs[i]) - 1
                s = seq_at(int(rc[i]), s0 if arm == "prefix" else s0 + CHUNK - L, L)
                if len(s) == L and s.count("N") <= 0.02 * L:
                    put("truncation", arm, L, i, s)
    perm_rng = np.random.default_rng(SEED + 1)
    for arm in ("start", "end"):
        for blk in BLOCKS:
            for i in sel:
                s = seq_at(int(rc[i]), int(rs[i]) - 1, CHUNK)
                if len(s) != CHUNK or s.count("N") > 0.02 * CHUNK:
                    continue
                u = np.frombuffer(s.encode(), dtype=np.uint8).copy()
                lo = 0 if arm == "start" else CHUNK - blk
                u[lo : lo + blk] = perm_rng.permutation(u[lo : lo + blk])
                put("shuffle", arm, blk, i, u.tobytes().decode())

    for c, fh in fhs.items():
        fh.close()
        (WORK / f"queries_chr{c}.fa.part").rename(WORK / f"queries_chr{c}.fa")
    json.dump(meta, open(META, "w"))
    print(
        f"{len(meta):,} queries from {len(sel):,} windows over {len(chroms)} "
        f"chromosomes -> {WORK} [{time.time()-t0:.0f}s]",
        flush=True,
    )


def run_blast(chrom, threads):
    q = WORK / f"queries_chr{chrom}.fa"
    tab = WORK / f"hits_chr{chrom}.tsv"
    tmp = WORK / f"hits_chr{chrom}.tsv.part"
    print(f"chr{chrom}: {q.stat().st_size/1e6:.0f} MB of query", flush=True)
    t0 = time.time()
    r = subprocess.run(
        [
            BLASTN,
            "-task",
            "megablast",
            "-db",
            str(DB),
            "-query",
            str(q),
            "-out",
            str(tmp),
            "-outfmt",
            "6 qseqid sseqid bitscore pident length",
            "-dust",
            "no",
            "-soft_masking",
            "false",
            "-max_target_seqs",
            "100",
            "-max_hsps",
            "1",
            "-evalue",
            "1e-5",
            "-num_threads",
            str(threads),
        ],
        capture_output=True,
        text=True,
    )
    print(f"blastn returncode {r.returncode} [{time.time()-t0:.0f}s]", flush=True)
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit("blastn failed")
    # renamed only on success, so summarize never reads a half-written table
    tmp.rename(tab)


def score(rows, hits, rc):
    bo, bn, tie, same, fo, fn, ro, bso = [], [], [], [], [], [], [], []
    for qid, _, _, _, i, j, c in rows:
        d = hits.get(qid, {})
        top = max(d.values()) if d else None
        # equal bitscores are a real tie (the 50/50 shift), not something to break by id
        win = [w for w, b in d.items() if b == top]
        bo.append(i in win)
        bn.append(j in win)
        tie.append(len(win) > 1)
        same.append(any(int(rc[w]) == c for w in win))
        fo.append(i in d)
        fn.append(j in d)
        ro.append(sum(b > d[i] for b in d.values()) if i in d else np.inf)
        if i in d:
            bso.append(d[i])
    mr = float(np.median(ro))
    return {
        "n": len(rows),
        "best_is_original": float(np.mean(bo)),
        "best_is_next": float(np.mean(bn)),
        "top_is_tie": float(np.mean(tie)),
        "best_on_same_chromosome": float(np.mean(same)),
        "finds_original_at_all": float(np.mean(fo)),
        "finds_next_at_all": float(np.mean(fn)),
        "median_rank_original": mr if np.isfinite(mr) else None,
        "median_bitscore_original": float(np.median(bso)) if bso else None,
    }


def summarize():
    rc, _, _, sel = windows()
    meta = json.load(open(META))
    chroms = sorted({row[6] for row in meta})
    missing = [c for c in chroms if not (WORK / f"hits_chr{c}.tsv").exists()]
    if missing:
        raise SystemExit(f"no finished hit table for chromosomes {missing}")

    wid = re.compile(r"w(\d+)")
    hits = {}
    for c in chroms:
        for line in open(WORK / f"hits_chr{c}.tsv"):
            q, s, bs = line.split("\t")[:3]
            w, b = int(wid.search(s).group(1)), float(bs)
            h = hits.setdefault(q, {})
            h[w] = max(b, h.get(w, 0.0))

    groups = {}
    for row in meta:
        groups.setdefault((row[1], row[2], row[3]), []).append(row)
    res = {
        "database_windows": int(len(rc)),
        "n_windows": int(len(sel)),
        "per_chrom": PER_CHROM,
        "shifts": {},
        "truncation": {"prefix": {}, "suffix": {}},
        "shuffle": {"start": {}, "end": {}},
    }
    for (dist, arm, size), rows in groups.items():
        d = score(rows, hits, rc)
        if dist == "shift":
            res["shifts"][str(size)] = d
        else:
            res[dist][arm][str(size)] = d
        print(
            f"{dist:10s} {arm:7s} {size:>7,}  n={d['n']:<5d} "
            f"original {d['best_is_original']:.4f}  next {d['best_is_next']:.4f}  "
            f"tie {d['top_is_tie']:.4f}  finds original {d['finds_original_at_all']:.4f}",
            flush=True,
        )
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"\nSaved -> {OUT}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("queries", "blast", "summarize"))
    a.add_argument("--chrom", type=int)
    a.add_argument("--threads", type=int, default=16)
    x = a.parse_args()
    if x.stage == "queries":
        make_queries()
    elif x.stage == "blast":
        if x.chrom is None:
            a.error("--chrom is required for the blast stage")
        run_blast(x.chrom, x.threads)
    else:
        summarize()


if __name__ == "__main__":
    main()
