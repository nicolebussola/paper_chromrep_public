"""Scattered-shuffle query FASTA (prep), and MEGABLAST on it."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

BLASTN = CP.BLASTN
FASTA = CP.FASTA
REF = CP.REFWIN_INDEX  # the window set (chrom, chunk_start)
DB = CP.BLAST_WORK / "refwin"
WORK = CP.BLAST_WORK
OUT = CP.RESULTS / "shuffle_scatter_blast.json"
# embedding run whose bases_changed table the queries are checked against (same for every model)
EMB_JSON = CP.RESULTS / "shuffle_scatter_probe_zeroshot.json"
CHUNK = 131072
FRACTIONS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEED = 23  # shuffle_pair_probe.py --seed default
WRAP = 70


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("prep", "blast", "summarize"))
    a.add_argument(
        "--embedding-json",
        type=Path,
        default=EMB_JSON,
        help="prep: probe JSON containing bases_changed for query verification",
    )
    a.add_argument("--index", type=int, default=0, help="blast: which fraction, 0-based")
    a.add_argument("--per-chrom", type=int, default=100, help="must match the embedding runs")
    a.add_argument("--threads", type=int, default=16)
    a.add_argument(
        "--task",
        default="megablast",
        choices=("megablast", "blastn"),
        help="megablast (word 28) is what every other blast column in the paper uses; "
        "blastn (word 11) is far more sensitive and far slower",
    )
    a.add_argument("--out", default=str(OUT))
    return a.parse_args()


def stats(v):
    """shuffle_pair_probe.stats, so the check compares like with like."""
    v = np.asarray(v, float)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def sizes_of():
    return [int(round(f * CHUNK)) for f in FRACTIONS]


def qfa(k, task):
    return WORK / f"scatter_q{k}.fa"  # the queries do not depend on the task; only the hit table does


def tab(k, task):
    return WORK / f"scatter_hits{k}{'' if task == 'megablast' else '_blastn'}.tsv"


def load_ref():
    z = np.load(REF, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    order = np.full(len(rc), -1, np.int64)
    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        idx = idx[np.argsort(rs[idx])]
        order[idx] = np.arange(len(idx))
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)
    return rc, rs, order, nxt


def select(rc, nxt, per_chrom):
    """shuffle_pair_probe.py's draw, so the windows are the ones the models were asked about."""
    rng = np.random.default_rng(SEED)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        sel.extend(rng.choice(pool, min(per_chrom, len(pool)), replace=False).tolist())
    return np.array(sorted(sel))


def prep(a, rc, rs, sel):
    import pyfaidx

    emb = json.load(open(a.embedding_json))["arms"]["scatter"]
    handles = {}

    def seq_at(c, start, length):
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        k = f"chr{c}" if f"chr{c}" in handles[c] else list(handles[c].keys())[0]
        return str(handles[c][k][start : start + length]).upper()

    # one stream for every fraction, advanced in the probe's order; nothing may be skipped
    perm_rng = np.random.default_rng(SEED + 1)
    for k, N in enumerate(sizes_of()):
        t0 = time.time()
        changed, n = [], 0
        with open(qfa(k, a.task), "w") as fh:
            for i in sel:
                c, s0 = int(rc[i]), int(rs[i]) - 1
                s = seq_at(c, s0, CHUNK)
                if len(s) != CHUNK or s.count("N") > 0.02 * CHUNK:
                    continue
                u = np.frombuffer(s.encode(), dtype=np.uint8).copy()
                orig = u.copy()
                acgt = np.flatnonzero(u != ord("N"))
                pos = perm_rng.choice(acgt, min(N, len(acgt)), replace=False)
                u[pos] = u[perm_rng.permutation(pos)]
                changed.append(int((u != orig).sum()))
                q = u.tobytes().decode()
                fh.write(f">s{k}_{int(i)}\n")
                for b in range(0, len(q), WRAP):
                    fh.write(q[b : b + WRAP] + "\n")
                n += 1
        got, want = stats(changed), emb[str(N)]["bases_changed"]
        gap = max(abs(got[x] - want[x]) for x in ("mean", "sd", "median", "min", "max"))
        print(
            f"f={N / CHUNK:.5f} N={N:>7,}  n={n:,}  bases changed {got['mean']:.6f}"
            f"  (embedding run {want['mean']:.6f}, max |diff| {gap:.2e})"
            f"  {qfa(k, a.task).stat().st_size / 1e6:.0f} MB  [{time.time() - t0:.0f}s]",
            flush=True,
        )
        if n != emb[str(N)]["n"]:
            raise SystemExit(f"query count {n} != embedding run {emb[str(N)]['n']}")
        if gap > 1e-9:
            raise SystemExit("regenerated queries differ from the ones the models saw; stream is out of step")
    print("every fraction reproduces the embedding run's bases_changed exactly", flush=True)


def blast(a):
    k = a.index
    N = sizes_of()[k]
    q = qfa(k, a.task)
    if not q.exists():
        raise SystemExit(f"{q} missing; run prep first")
    print(f"blast {a.task} f={N / CHUNK:.5f} ({q.stat().st_size / 1e6:.0f} MB) -> {tab(k, a.task)}", flush=True)
    t0 = time.time()
    r = subprocess.run(
        [
            BLASTN,
            "-task",
            a.task,
            "-db",
            str(DB),
            "-query",
            str(q),
            "-out",
            str(tab(k, a.task)),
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
            str(a.threads),
        ],
        capture_output=True,
        text=True,
    )
    print(f"blastn returncode {r.returncode} [{time.time() - t0:.0f}s]", flush=True)
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit("blastn failed")


def summarize(a, rc, sel):
    wid = re.compile(r"w(\d+)")
    res = {
        "database_windows": int(len(rc)),
        "n_windows": int(len(sel)),
        "chunk_bp": CHUNK,
        "task": a.task,
        "queries": "shuffle_pair_probe.py --arms scatter, regenerated base for base",
        "same_chromosome_chance": float(np.mean([(rc == rc[i]).mean() for i in sel])),
        "scatter_fractions": FRACTIONS,
        "by_fraction": {},
    }
    for k, N in enumerate(sizes_of()):
        t = tab(k, a.task)
        if not t.exists():
            print(f"f={N / CHUNK:.5f}: no hit table yet")
            continue
        hits = {}
        for line in open(t):
            f = line.split("\t")
            hits.setdefault(f[0], []).append((float(f[2]), int(wid.search(f[1]).group(1))))
        n_orig = n_same_of_wrong = n_wrong_with_hit = n_no_hit = 0
        found, bs_o, rk_o = [], [], []
        for i in sel:
            h = sorted(hits.get(f"s{k}_{int(i)}", []), reverse=True)
            if not h:
                n_no_hit += 1
                found.append(False)
                continue
            top = h[0][1]
            d = {w: b for b, w in h}
            found.append(int(i) in d)
            if int(i) in d:
                bs_o.append(d[int(i)])
                rk_o.append(sum(1 for b, _ in h if b > d[int(i)]))
            if top == int(i):
                n_orig += 1
            else:
                n_wrong_with_hit += 1
                n_same_of_wrong += int(rc[top] == rc[int(i)])
        n = len(sel)
        n_wrong = n - n_orig
        res["by_fraction"][str(N)] = {
            "n": n,
            "block_bp": N,
            "fraction_destroyed": N / CHUNK,
            "no_hit_at_all": n_no_hit / n,
            "best_is_original": n_orig / n,
            "wrong_window": n_wrong / n,
            "wrong_with_a_hit": n_wrong_with_hit / n,
            # of the wrong matches that returned anything, the share on the right chromosome
            "same_chromosome_of_wrong": (n_same_of_wrong / n_wrong_with_hit) if n_wrong_with_hit else None,
            "finds_original_at_all": float(np.mean(found)),
            "median_bitscore_original": float(np.median(bs_o)) if bs_o else None,
            "median_rank_original": float(np.median(rk_o)) if rk_o else None,
        }
        d = res["by_fraction"][str(N)]
        sw = d["same_chromosome_of_wrong"]
        print(
            f"f={d['fraction_destroyed']:.5f}  top1 {d['best_is_original']:.4f}  "
            f"wrong {d['wrong_window']:.4f}  no hit {d['no_hit_at_all']:.4f}  "
            f"same-chrom of wrong {'n/a' if sw is None else f'{sw:.4f}'}",
            flush=True,
        )
        json.dump(res, open(a.out, "w"), indent=2)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"Saved -> {a.out}")


def main():
    a = parse_args()
    rc, rs, order, nxt = load_ref()
    sel = select(rc, nxt, a.per_chrom)
    print(f"{len(sel):,} query windows, database {len(rc):,}", flush=True)
    if a.mode == "prep":
        prep(a, rc, rs, sel)
    elif a.mode == "blast":
        blast(a)
    else:
        summarize(a, rc, sel)


if __name__ == "__main__":
    main()
