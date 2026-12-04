"""One benchmark task with negative sets A (published) and B (composition-matched genomic background)."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import bisect
import csv
import gzip
import hashlib
import json
import re
import time

import numpy as np
from bench_features import dinuc_shuffle  # noqa: E402

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

RAW = CP.BENCH_RAW
OUT = CP.BENCH
TASKS = {
    "nt_promoter_all": ("nt", "promoter_all"),
    "nt_enhancers": ("nt", "enhancers"),
    "nt_H3K4me3": ("nt", "H3K4me3"),
    "nt_H3K36me3": ("nt", "H3K36me3"),
    "gb_ocr": ("gb", "human_ocr_ensembl"),
}
AUTOSOMES = {f"chr{c}" for c in range(1, 23)}
ANNOT = RAW / "annotations"
TSS_FLANK = 1000
# extra annotation that set B must avoid, beyond every cCRE and GENCODE TSS +- TSS_FLANK
EXTRA_EXCLUDE = {"nt_H3K4me3": "k562_H3K4me3", "nt_H3K36me3": "k562_H3K36me3"}
POOL = 1000  # candidates drawn per positive for set B
NEIGHBOURS = 50  # nearest candidates considered per positive
CALIPER = np.array([0.01, 0.1, 0.05])  # largest accepted |difference| in GC, CpG o/e, repeat fraction
SEED = 61
NT_HEADER = re.compile(r"(chr[0-9XYMT]+):(\d+)-(\d+)\|([01])")
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s):
    return s.translate(COMP)[::-1]


def read_nt(dataset):
    """Records (seq, chrom, start, end, strand, label, split) of one revised Nucleotide Transformer task."""
    recs = []
    for split in ("train", "test"):
        name, parts = None, []
        with open(RAW / "nt_revised" / dataset / f"{split}.fna") as fh:
            for line in list(fh) + [">"]:
                if line.startswith(">"):
                    if name is not None:
                        m = NT_HEADER.search(name)
                        if not m:
                            raise SystemExit(f"{dataset}/{split}.fna: header {name!r} is not chr:start-end|label")
                        recs.append(("".join(parts).upper(), m[1], int(m[2]), int(m[3]), "+", int(m[4]), split))
                    name, parts = line[1:].strip(), []
                else:
                    parts.append(line.strip())
    return recs


def read_gb(dataset):
    """Records of one Genomic Benchmarks task: coordinates only (0-based, end-exclusive); sequences come later."""
    recs = []
    for split in ("train", "test"):
        for cls, label in (("positive", 1), ("negative", 0)):
            with gzip.open(RAW / "genomic_benchmarks" / dataset / split / f"{cls}.csv.gz", "rt") as fh:
                for r in csv.DictReader(fh):
                    recs.append((None, r["region"], int(r["start"]), int(r["end"]), r["strand"], label, split))
    return recs


def read_bed(path, out):
    """Append a (gzipped) BED file's intervals to out[chrom]."""
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.split("\t", 3)
            if f[0] in AUTOSOMES:
                out.setdefault(f[0], []).append((int(f[1]), int(f[2])))


def exclusions(task):
    """{chrom: (starts, ends)} set B avoids: ENCODE cCREs, GENCODE TSS +- TSS_FLANK, K562 peaks of the mark."""
    out = {}
    read_bed(ANNOT / "ccre_v4_ENCFF420VPZ.bed.gz", out)
    with gzip.open(ANNOT / "gencode.v44.basic.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 7)
            if f[2] != "transcript" or f[0] not in AUTOSOMES:
                continue
            tss = int(f[3]) - 1 if f[6] == "+" else int(f[4]) - 1  # GTF is 1-based, inclusive
            out.setdefault(f[0], []).append((max(0, tss - TSS_FLANK), tss + TSS_FLANK + 1))
    if task in EXTRA_EXCLUDE:
        files = sorted((ANNOT / EXTRA_EXCLUDE[task]).glob("*.bed.gz"))
        if not files:
            raise SystemExit(f"{task}: no peak files in {ANNOT / EXTRA_EXCLUDE[task]}")
        for f in files:
            read_bed(f, out)
    return {c: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for c, v in out.items()}


class Chromosome:
    """One soft-masked autosome with prefix sums, so GC, CpG and repeat fraction of any interval cost O(1)."""

    def __init__(self, c, raw=None):
        if raw is None:
            import pyfaidx

            raw = np.frombuffer(str(pyfaidx.Fasta(str(CP.FASTA / f"{c}.fa"))[c][:]).encode(), np.uint8)
        up = raw & 0xDF
        c_, g_ = up == ord("C"), up == ord("G")
        cg = np.zeros(len(raw), bool)
        cg[:-1] = c_[:-1] & g_[1:]
        acgt = c_ | g_ | (up == ord("A")) | (up == ord("T"))
        low = (raw >= 97) & (raw <= 122) & (raw != ord("n"))
        self.name, self.raw = c, raw
        self.cum = {
            k: np.concatenate([[0], np.cumsum(v, dtype=np.int32)])
            for k, v in (("acgt", acgt), ("c", c_), ("g", g_), ("cg", cg), ("low", low))
        }

    def text(self, s, e, strand="+"):
        t = self.raw[s:e].tobytes().decode().upper()
        return revcomp(t) if strand == "-" else t

    def stats(self, s, e):
        """(GC, CpG o/e, repeat fraction, share of A/C/G/T) for arrays of intervals [s, e)."""
        k = self.cum
        n = (k["acgt"][e] - k["acgt"][s]).astype(float)
        cc = (k["c"][e] - k["c"][s]).astype(float)
        gg = (k["g"][e] - k["g"][s]).astype(float)
        cg = (k["cg"][e - 1] - k["cg"][s]).astype(float)  # a CpG must start before the last base
        gc = (cc + gg) / np.maximum(n, 1)
        oe = cg * n / np.maximum(cc * gg, 1)
        rep = (k["low"][e] - k["low"][s]) / np.maximum(n, 1)
        return gc, oe, rep, n / (e - s)


def overlaps(s, e, ps, pe):
    """Does each interval [s, e) overlap any of the intervals [ps, pe)?"""
    o = np.argsort(ps)
    ps, pm = ps[o], np.maximum.accumulate(pe[o])
    j = np.searchsorted(ps, e) - 1
    return (j >= 0) & (pm[np.maximum(j, 0)] > s)


def match_background(ch, pos, rng, excl):
    """Set B on one chromosome: per positive, the nearest non-overlapping composition match within CALIPER.

    Also returns whether each positive's nearest candidate was annotated, and candidates skipped for overlap."""
    from sklearn.neighbors import NearestNeighbors

    P = np.array([[p["gc"], p["oe"], p["rep"]] for p in pos])
    scale = P.std(0) + 1e-3
    ps = np.array([p["start"] for p in pos])
    pe = np.array([p["end"] for p in pos])
    L = pe - ps
    lens = np.repeat(L, POOL)
    s = rng.integers(0, len(ch.raw) - lens.max(), len(lens))
    e = s + lens
    gc, oe, rep, full = ch.stats(s, e)
    ok = (full == 1.0) & ~overlaps(s, e, ps, pe)
    annotated = overlaps(s, e, *excl) if excl is not None else np.zeros(len(s), bool)
    out = [None] * len(pos)
    first_annotated = np.zeros(len(pos), bool)
    X0 = np.c_[gc, oe, rep] / scale
    for L1 in np.unique(L):  # before the annotation filter: would the best match have been regulatory DNA?
        cand = np.flatnonzero(ok & (lens == L1))
        if len(cand):
            mine = np.flatnonzero(L == L1)
            _, nb = NearestNeighbors(n_neighbors=1).fit(X0[cand]).kneighbors(P[mine] / scale)
            first_annotated[mine] = annotated[cand[nb[:, 0]]]
    ok &= ~annotated
    s, e, lens = s[ok], e[ok], lens[ok]
    X = X0[ok]
    cs, ce, clashes = [], [], 0  # chosen intervals, sorted and disjoint
    for L1 in np.unique(L):
        cand = np.flatnonzero(lens == L1)
        if len(cand) == 0:
            continue
        nn = NearestNeighbors(n_neighbors=min(NEIGHBOURS, len(cand))).fit(X[cand])
        mine = np.flatnonzero(L == L1)
        _, nb = nn.kneighbors(P[mine] / scale)
        for i, row in zip(mine, nb):
            for j in cand[row]:
                if not (np.abs(X[j] - P[i] / scale) * scale <= CALIPER).all():
                    continue
                k = bisect.bisect_left(cs, s[j])
                if (k < len(cs) and cs[k] < e[j]) or (k > 0 and ce[k - 1] > s[j]):
                    clashes += 1
                    continue
                cs.insert(k, int(s[j]))
                ce.insert(k, int(e[j]))
                out[i] = (int(s[j]), int(e[j]))
                break
    return out, first_annotated, clashes


def smd(a, b):
    """Standardised mean difference."""
    return float((np.mean(a) - np.mean(b)) / np.sqrt((np.var(a) + np.var(b)) / 2 + 1e-12))


def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def prep(task):
    t0 = time.time()
    src, ds = TASKS[task]
    recs = read_nt(ds) if src == "nt" else read_gb(ds)
    n_all = len(recs)
    recs = [r for r in recs if r[1] in AUTOSOMES]
    print(f"{task}: {n_all:,} records, {len(recs):,} on autosomes", flush=True)
    rng = np.random.default_rng(SEED)
    excl = exclusions(task)
    print(f"  excluded from set B: {sum(len(v[0]) for v in excl.values()):,} annotated intervals", flush=True)
    pos, neg_a, neg_b, offsets, b_first_annot, a_annot, clashes = [], [], [], {}, [], [], 0
    for c in sorted({r[1] for r in recs}, key=lambda x: int(x[3:])):
        ch = Chromosome(c)
        mine = [r for r in recs if r[1] == c]
        if src == "nt":
            # the revised set's coordinate convention is not documented: take the offset its sequences confirm
            sample = mine[:: max(1, len(mine) // 200)]
            hits = {o: np.mean([ch.text(s + o, e + o) == q for q, _, s, e, *_ in sample]) for o in (0, -1, 1)}
            off = max(hits, key=hits.get)
            offsets[c] = (off, float(hits[off]))
            if hits[off] < 0.95:
                raise SystemExit(f"{task} {c}: coordinates do not reproduce the sequences ({hits})")
            mine = [(q, c, s + off, e + off, st, lab, sp) for q, _, s, e, st, lab, sp in mine]
        else:
            mine = [(ch.text(s, e, st), c, s, e, st, lab, sp) for _, _, s, e, st, lab, sp in mine]
        s_ = np.array([r[2] for r in mine])
        e_ = np.array([r[3] for r in mine])
        gc, oe, rep, _ = ch.stats(s_, e_)
        rows = [
            dict(seq=q, chrom=c, start=s, end=e, strand=st, label=lab, split=sp, gc=float(g), oe=float(o), rep=float(r))
            for (q, _, s, e, st, lab, sp), g, o, r in zip(mine, gc, oe, rep)
        ]
        p_c = [r for r in rows if r["label"] == 1]
        a_c = [r for r in rows if r["label"] == 0]
        pos += p_c
        neg_a += a_c
        ex = excl.get(c, (np.array([], int), np.array([], int)))
        if a_c:
            a_annot += list(overlaps(np.array([r["start"] for r in a_c]), np.array([r["end"] for r in a_c]), *ex))
        if p_c:
            matched, first, n_clash = match_background(ch, p_c, rng, ex if len(ex[0]) else None)
            b_first_annot += list(first)
            clashes += n_clash
            for k, (p, m) in enumerate(zip(p_c, matched)):
                if m is None:
                    continue
                s, e = m
                g, o, r, _ = (float(v[0]) for v in ch.stats(np.array([s]), np.array([e])))
                neg_b.append(
                    dict(
                        seq=ch.text(s, e, p["strand"]),
                        chrom=c,
                        start=s,
                        end=e,
                        strand=p["strand"],
                        label=0,
                        split=p["split"],
                        gc=g,
                        oe=o,
                        rep=r,
                        pos_index=len(pos) - len(p_c) + k,
                    )
                )
        print(f"  {c}: {len(p_c):,} positives [{time.time() - t0:.0f}s]", flush=True)
        del ch
    if offsets:
        print(f"  coordinate offset confirmed by the sequences: {sorted({o for o, _ in offsets.values()})}")
    neg_c = []
    for p in pos:
        q = dinuc_shuffle(p["seq"], rng)
        neg_c.append(dict(p, seq=q, label=0, rep=np.nan))
    print(
        f"  {len(pos):,} positives; negatives A {len(neg_a):,}, B {len(neg_b):,}, C {len(neg_c):,} "
        f"[{time.time() - t0:.0f}s]",
        flush=True,
    )

    balance = {}
    for name, neg in (("A", neg_a), ("B", neg_b), ("C", neg_c)):
        balance[name] = {"n_neg": len(neg)}
        ref = [pos[r["pos_index"]] for r in neg] if name == "B" else pos  # B is scored on matched positives only
        for f in ("gc", "oe", "rep"):
            a = np.array([r[f] for r in ref])
            b = np.array([r[f] for r in neg])
            if np.isnan(b).all():
                continue
            balance[name][f] = {
                "pos_mean": float(a.mean()),
                "neg_mean": float(b.mean()),
                "smd": smd(a, b),
                "auroc_alone": auroc(a, b),
            }
        line = " | ".join(
            f"{f} {v['pos_mean']:.3f} vs {v['neg_mean']:.3f} (AUROC alone {v['auroc_alone']:.3f})"
            for f, v in balance[name].items()
            if isinstance(v, dict)
        )
        print(f"  {name}: {line}", flush=True)

    def pack(rs, prefix):
        return {
            f"{prefix}_{k}": np.array(
                [r[k] for r in rs], dtype=object if k in ("seq", "chrom", "strand", "split") else None
            )
            for k in ("seq", "chrom", "start", "end", "strand", "split", "gc", "oe", "rep")
        }

    h = hashlib.sha1()  # sequences, their splits and B's positives: anything that changes a score
    for rs in (pos, neg_a, neg_b, neg_c):
        h.update("\n".join(f"{r['split']}\t{r['seq']}" for r in rs).encode() + b"|")
    h.update(",".join(str(r["pos_index"]) for r in neg_b).encode())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{task}.npz",
        inputs=h.hexdigest(),  # ties every embedding result to the exact inputs they were made from
        **pack(pos, "pos"),
        **pack(neg_a, "A"),
        **pack(neg_b, "B"),
        **pack(neg_c, "C"),
        B_pos_index=np.array([r["pos_index"] for r in neg_b], dtype=int),
    )
    annot = {
        "B_positives_matched": len(neg_b) / max(len(pos), 1),
        "A_overlapping_annotation": float(np.mean(a_annot)) if a_annot else None,
        "B_best_match_was_annotated_before_exclusion": float(np.mean(b_first_annot)) if b_first_annot else None,
        "B_candidates_passed_over_for_overlap": clashes,
    }
    print(f"  annotated regulatory DNA: {annot}", flush=True)
    meta = {
        "task": task,
        "source": src,
        "dataset": ds,
        "records": n_all,
        "autosomal": len(recs),
        "positives": len(pos),
        "nt_offset": offsets,
        "balance": balance,
        "annotation": annot,
        "inputs": h.hexdigest(),
    }
    (OUT / f"{task}.json").write_text(json.dumps(meta, indent=1))
    print(f"  -> {OUT / task}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", type=int, help=f"1-{len(TASKS)}: {list(TASKS)}")
    a = ap.parse_args()
    if not a.task or not 1 <= a.task <= len(TASKS):
        raise SystemExit(f"--task 1-{len(TASKS)}")
    prep(list(TASKS)[a.task - 1])


if __name__ == "__main__":
    main()
