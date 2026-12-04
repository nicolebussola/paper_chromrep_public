"""MEGABLAST on the people's distortion queries: haplotype cache, query FASTA, search, summary."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manipulation_blast import BLASTN, BLOCKS, CHUNK, DB, KEEPS, SEED, SHIFTS, score, windows  # noqa: E402

HAPS = CP.HAPS
WORK = CP.BLAST_WORK_PATIENT
META = WORK / "queries_meta.json"
OUT = CP.RESULTS / "manipulation_blast_patient.json"
N_PATIENTS_TOTAL = 11593
PATIENT_SEED = 11
N_PATIENTS = 5


def panel():
    pats = np.sort(np.random.default_rng(PATIENT_SEED).choice(N_PATIENTS_TOTAL, N_PATIENTS, replace=False)).tolist()
    assert pats == [1490, 1550, 5787, 6840, 9238], pats
    return pats


def build_cache(chrom):
    rc, rs, nxt, sel = windows()
    pats = panel()
    mine = [int(i) for i in sel if int(rc[i]) == chrom]
    # the shift reads past the window's end into the next chunk
    cids = sorted({(int(rs[i]) - 1) // CHUNK for i in mine} | {(int(rs[i]) - 1) // CHUNK + 1 for i in mine})
    have, seqs = [], []
    t0 = time.time()
    for n, cid in enumerate(cids):
        f = HAPS / f"chr{chrom}" / f"chunk_{cid}_haplotypes.npz"
        if not f.exists():
            continue  # PatientChunks returns None here too
        rows = np.load(f, allow_pickle=True)["hap1_seqs"]
        block = np.zeros((len(pats), CHUNK), dtype=np.uint8)
        ok = True
        for k, p in enumerate(pats):
            s = str(rows[p]).encode("ascii")
            if len(s) != CHUNK:
                ok = False
                break
            block[k] = np.frombuffer(s, dtype=np.uint8)
        del rows
        if ok:
            have.append(cid)
            seqs.append(block)
        if n % 20 == 0:
            print(f"  chr{chrom}: {n + 1}/{len(cids)} chunks [{time.time() - t0:.0f}s]", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"hap_chr{chrom}.npz", chunk_ids=np.array(have), seqs=np.stack(seqs), patients=np.array(pats))
    print(f"chr{chrom}: cached {len(have)} of {len(cids)} chunks", flush=True)


class Cache:
    """PatientChunks.seq_at, reading the cache instead of the chunk files."""

    def __init__(self, chroms, pats):
        self.pk = {p: k for k, p in enumerate(pats)}
        self.d = {}
        for c in chroms:
            z = np.load(WORK / f"hap_chr{c}.npz")
            assert list(z["patients"]) == list(pats)
            # read each array once: indexing the npz in the loop re-reads it and exhausts memory
            ids, seqs = z["chunk_ids"], z["seqs"]
            for j, cid in enumerate(ids):
                self.d[(c, int(cid))] = seqs[j]

    def seq_at(self, chrom, patient, start0, length):
        cid0, cid1 = start0 // CHUNK, (start0 + length - 1) // CHUNK
        parts = []
        for cid in range(cid0, cid1 + 1):
            b = self.d.get((chrom, cid))
            if b is None:
                return None
            parts.append(b[self.pk[patient]])
        full = np.concatenate(parts)
        off = start0 - cid0 * CHUNK
        sub = full[off : off + length].tobytes().decode("ascii").upper()
        return sub if len(sub) == length else None


def make_queries():
    rc, rs, nxt, sel = windows()
    pats = panel()
    chroms = [int(c) for c in np.unique(rc[sel])]
    cache = Cache(chroms, pats)

    # check the cache against PatientChunks on shift queries; a mismatch exits non-zero and blocks BLAST
    from shift_pair_probe import PatientChunks

    pc = PatientChunks(HAPS, pats)
    vr = np.random.default_rng(0)
    checked = 0
    for i in vr.choice(sel, 8, replace=False):
        c, s0 = int(rc[i]), int(rs[i]) - 1
        for p in pats:
            want = pc.seq_at(c, p, s0 + SHIFTS[0], CHUNK)
            got = cache.seq_at(c, p, s0 + SHIFTS[0], CHUNK)
            if want != got:
                raise SystemExit(f"cache disagrees with PatientChunks at window {i}, person {p}")
            checked += 1
    print(f"cache matches PatientChunks on {checked} stitched shift queries", flush=True)

    fhs = {(c, k): open(WORK / f"queries_chr{c}_p{k}.fa.part", "w") for c in chroms for k in range(len(pats))}
    meta = []

    def put(dist, arm, size, i, p, s):
        qid = f"q{len(meta)}"
        fh = fhs[(int(rc[i]), cache.pk[p])]
        fh.write(f">{qid}\n")
        for b in range(0, len(s), 70):
            fh.write(s[b : b + 70] + "\n")
        meta.append([qid, dist, arm, size, int(i), nxt[int(i)], int(rc[i]), int(p)])

    t0 = time.time()
    # shift_pair_probe: shift -> window -> person
    for sh in SHIFTS:
        for i in sel:
            c, s0 = int(rc[i]), int(rs[i]) - 1
            for p in pats:
                s = cache.seq_at(c, p, s0 + sh, CHUNK)
                if s is None or len(s) < CHUNK or s.count("N") > 0.02 * CHUNK:
                    continue
                put("shift", "shift", sh, i, p, s)
    print(f"  shift done: {len(meta):,} queries [{time.time() - t0:.0f}s]", flush=True)

    # truncation_pair_probe: arm -> kept length -> window -> person
    for arm in ("prefix", "suffix"):
        for L in KEEPS:
            for i in sel:
                c, s0 = int(rc[i]), int(rs[i]) - 1
                for p in pats:
                    st = s0 if arm == "prefix" else s0 + (CHUNK - L)
                    s = cache.seq_at(c, p, st, L)
                    if s is not None and len(s) == L and s.count("N") <= 0.02 * L:
                        put("truncation", arm, L, i, p, s)
    print(f"  truncation done: {len(meta):,} queries [{time.time() - t0:.0f}s]", flush=True)

    # shuffle_pair_probe: arm -> block -> window -> person, one draw per usable query
    perm_rng = np.random.default_rng(SEED + 1)
    for arm in ("start", "end"):
        for blk in BLOCKS:
            for i in sel:
                c, s0 = int(rc[i]), int(rs[i]) - 1
                for p in pats:
                    s = cache.seq_at(c, p, s0, CHUNK)
                    if s is None or len(s) != CHUNK or s.count("N") > 0.02 * CHUNK:
                        continue
                    u = np.frombuffer(s.encode(), dtype=np.uint8).copy()
                    lo = 0 if arm == "start" else CHUNK - blk
                    u[lo : lo + blk] = perm_rng.permutation(u[lo : lo + blk])
                    put("shuffle", arm, blk, i, p, u.tobytes().decode())
    print(f"  shuffle done: {len(meta):,} queries [{time.time() - t0:.0f}s]", flush=True)

    for (c, k), fh in fhs.items():
        fh.close()
        (WORK / f"queries_chr{c}_p{k}.fa.part").rename(WORK / f"queries_chr{c}_p{k}.fa")
    json.dump(meta, open(META, "w"))
    print(f"{len(meta):,} queries from {len(sel):,} windows x {len(pats)} people", flush=True)


def run_blast(chrom, k, threads):
    q = WORK / f"queries_chr{chrom}_p{k}.fa"
    tab = WORK / f"hits_chr{chrom}_p{k}.tsv"
    tmp = WORK / f"hits_chr{chrom}_p{k}.tsv.part"
    print(f"chr{chrom} person {k}: {q.stat().st_size / 1e6:.0f} MB of query", flush=True)
    t0 = time.time()
    # identical settings to the reference arm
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
    print(f"blastn returncode {r.returncode} [{time.time() - t0:.0f}s]", flush=True)
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit("blastn failed")
    tmp.rename(tab)


def summarize():
    rc, _, _, sel = windows()
    pats = panel()
    meta = json.load(open(META))
    need = sorted({(row[6], pats.index(row[7])) for row in meta})
    missing = [f"chr{c}/p{k}" for c, k in need if not (WORK / f"hits_chr{c}_p{k}.tsv").exists()]
    if missing:
        raise SystemExit(f"no finished hit table for {len(missing)} pieces: {missing[:8]}")

    wid = re.compile(r"w(\d+)")
    hits = {}
    for c, k in need:
        for line in open(WORK / f"hits_chr{c}_p{k}.tsv"):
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
        "patients": pats,
        "query_source": "patient_hap1",
        "shifts": {},
        "truncation": {"prefix": {}, "suffix": {}},
        "shuffle": {"start": {}, "end": {}},
    }
    for (dist, arm, size), rows in groups.items():
        d = score([r[:7] for r in rows], hits, rc)
        d["per_patient_best_is_original"] = {
            str(p): score([r[:7] for r in rows if r[7] == p], hits, rc)["best_is_original"]
            for p in pats
            if any(r[7] == p for r in rows)
        }
        if dist == "shift":
            res["shifts"][str(size)] = d
        else:
            res[dist][arm][str(size)] = d
        print(
            f"{dist:10s} {arm:7s} {size:>7,}  n={d['n']:<6d} "
            f"original {d['best_is_original']:.4f}  tie {d['top_is_tie']:.4f}  "
            f"finds original {d['finds_original_at_all']:.4f}",
            flush=True,
        )
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"\nSaved -> {OUT}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("cache", "queries", "blast", "summarize"))
    a.add_argument("--chrom", type=int)
    a.add_argument("--patient", type=int, help="index 0-4 into the panel")
    a.add_argument("--threads", type=int, default=16)
    x = a.parse_args()
    if x.stage == "cache":
        build_cache(x.chrom)
    elif x.stage == "queries":
        make_queries()
    elif x.stage == "blast":
        run_blast(x.chrom, x.patient, x.threads)
    else:
        summarize()


if __name__ == "__main__":
    main()
