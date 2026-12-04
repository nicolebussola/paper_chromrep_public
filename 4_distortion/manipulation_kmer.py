"""4-mer frequency retrieval on the same query files MEGABLAST was given."""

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
from manipulation_blast import CHUNK, FASTA, windows  # noqa: E402
from scatter_blast import FRACTIONS, sizes_of  # noqa: E402

COMP = CP.RESULTS / "refwin22_composition.npz"
OUT = CP.RESULTS / "manipulation_kmer.json"
REF_WORK, PAT_WORK = CP.BLAST_WORK, CP.BLAST_WORK_PATIENT

LUT = np.full(256, 4, np.uint8)
for _ch, _code in zip(b"ACGT", range(4)):
    LUT[_ch] = _code
    LUT[_ch + 32] = _code


def kmer4(seq: bytes) -> np.ndarray:
    """build_refwin22_composition.py's 4-mer frequencies: 4-mers containing a non-ACGT base are skipped."""
    code = LUT[np.frombuffer(seq, np.uint8)]
    ok = code < 4
    valid = ok[:-3] & ok[1:-2] & ok[2:-1] & ok[3:]
    idx = (code[:-3].astype(np.int32) * 64 + code[1:-2] * 16 + code[2:-1] * 4 + code[3:])[valid]
    cnt = np.bincount(idx, minlength=256).astype(np.float64)
    return cnt / cnt.sum()


def read_fasta(path: Path) -> dict[str, np.ndarray]:
    """{query id: 4-mer frequencies} for every record of one query FASTA."""
    out, qid, parts = {}, None, []
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if qid is not None:
                    out[qid] = kmer4(b"".join(parts))
                qid, parts = line[1:].strip().decode(), []
            else:
                parts.append(line.rstrip())
    if qid is not None:
        out[qid] = kmer4(b"".join(parts))
    return out


class Scorer:
    """Top-1 cosine retrieval against the reference windows, for both feature versions."""

    def __init__(self, k4, rc):
        self.rc = rc
        self.mu, self.sd = k4.mean(0), k4.std(0)
        self.sd[self.sd == 0] = 1.0
        self.db = {"freq": self._unit(k4), "zscore": self._unit((k4 - self.mu) / self.sd)}

    @staticmethod
    def _unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def top(self, Q, feature):
        """Cosine similarity of each query row to every reference window."""
        X = Q if feature == "freq" else (Q - self.mu) / self.sd
        return self._unit(X) @ self.db[feature].T

    def score(self, Q, orig, nxt, chrom, feature):
        best, rank, cos_o = [], [], []
        for b in range(0, len(Q), 2000):
            S = self.top(Q[b : b + 2000], feature)
            o = orig[b : b + 2000]
            so = S[np.arange(len(o)), o]
            best.append(S.argmax(1))
            rank.append((S > so[:, None]).sum(1) + 1)
            cos_o.append(so)
        best, rank = np.concatenate(best), np.concatenate(rank)
        n_ok = nxt >= 0
        is_o, is_n = best == orig, n_ok & (best == nxt)
        neither, same = ~is_o & ~is_n, self.rc[best] == chrom
        return {
            "n": int(len(Q)),
            "best_is_original": float(is_o.mean()),
            "best_is_next": float(is_n.mean()),
            "best_is_neither": float((~is_o & ~is_n).mean()),
            "best_on_same_chromosome": float(same.mean()),
            # Table 1's neither rows: of the queries matching neither window, the share on the own chromosome
            "neither_on_same_chromosome": float(same[neither].mean()) if neither.any() else None,
            "median_rank_original": float(np.median(rank)),
            "median_cos_original": float(np.median(np.concatenate(cos_o))),
        }


def check_counter(k4, rc, rs, sel):
    import pyfaidx

    worst = 0.0
    for c in np.unique(rc[sel]):
        fa = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        key = f"chr{c}" if f"chr{c}" in fa else list(fa.keys())[0]
        for i in sel[rc[sel] == c]:
            s = str(fa[key][int(rs[i]) - 1 : int(rs[i]) - 1 + CHUNK]).encode()
            worst = max(worst, float(np.abs(kmer4(s) - k4[i]).max()))
        fa.close()
    print(f"counter check: {len(sel):,} windows, max |recomputed - stored| = {worst:.2e}", flush=True)
    if worst > 1e-6:
        raise SystemExit("4-mer counter disagrees with refwin22_composition.npz")


def grouped(meta, vecs, key=lambda r: (r[1], r[2], r[3])):
    """{(distortion, arm, size): (Q, orig, next, chrom, rows)} in meta order."""
    g = {}
    for r in meta:
        g.setdefault(key(r), []).append(r)
    out = {}
    for k, rows in g.items():
        out[k] = (
            np.stack([vecs[r[0]] for r in rows]),
            np.array([r[4] for r in rows]),
            np.array([r[5] for r in rows]),
            np.array([r[6] for r in rows]),
            rows,
        )
    return out


def score_meta(sc, meta, vecs, per_person=None):
    res = {}
    for (dist, arm, size), (Q, o, n, c, rows) in grouped(meta, vecs).items():
        d = {f: sc.score(Q, o, n, c, f) for f in sc.db}
        if per_person:
            p = np.array([r[7] for r in rows])
            d["freq"]["per_patient_best_is_original"] = {
                str(q): float(np.mean(np.argmax(sc.top(Q[p == q], "freq"), 1) == o[p == q]))
                for q in per_person
                if (p == q).any()
            }
        res.setdefault(dist, {}).setdefault(arm, {})[str(size)] = d
    return res


def reference_set(sc, nxt):
    meta = json.load(open(REF_WORK / "queries_meta.json"))
    vecs = {}
    for c in sorted({r[6] for r in meta}):
        vecs.update(read_fasta(REF_WORK / f"queries_chr{c}.fa"))
    print(f"reference: {len(vecs):,} queries read", flush=True)
    return score_meta(sc, meta, vecs)


def scatter_set(sc, rc, nxt, sel):
    res = {}
    for k, N in enumerate(sizes_of()):
        f = REF_WORK / f"scatter_q{k}.fa"
        if not f.exists():
            print(f"scatter: {f.name} missing, fraction {FRACTIONS[k]} skipped", flush=True)
            continue
        vecs = read_fasta(f)
        ids = sorted(vecs, key=lambda q: int(q.split("_")[1]))
        o = np.array([int(q.split("_")[1]) for q in ids])
        Q = np.stack([vecs[q] for q in ids])
        res[str(FRACTIONS[k])] = {
            feat: sc.score(Q, o, np.array([nxt.get(int(i), -1) for i in o]), rc[o], feat) for feat in sc.db
        }
        print(f"scatter f={FRACTIONS[k]}: {len(ids):,} queries", flush=True)
    return res


def patient_set(sc, rc, rs, nxt, sel):
    from manipulation_blast_patient import Cache, panel

    pats = panel()
    meta = json.load(open(PAT_WORK / "queries_meta.json"))
    vecs = {}
    for c in sorted({r[6] for r in meta}):
        for k in range(len(pats)):
            vecs.update(read_fasta(PAT_WORK / f"queries_chr{c}_p{k}.fa"))
        print(f"patient: chr{c} read, {len(vecs):,} queries so far", flush=True)
    res = score_meta(sc, meta, vecs, per_person=pats)

    # the undistorted control: the same windows and N filter the shuffle queries start from
    cache = Cache([int(c) for c in np.unique(rc[sel])], pats)
    rows, cvec = [], {}
    for i in sel:
        for p in pats:
            s = cache.seq_at(int(rc[i]), p, int(rs[i]) - 1, CHUNK)
            if s is None or len(s) != CHUNK or s.count("N") > 0.02 * CHUNK:
                continue
            q = f"c{len(rows)}"
            cvec[q] = kmer4(s.encode())
            rows.append([q, "control", "control", 0, int(i), nxt.get(int(i), -1), int(rc[i]), p])
    res.update(score_meta(sc, rows, cvec, per_person=pats))
    print(f"patient control: {len(rows):,} queries", flush=True)
    return res


def pct(x):
    return f"{100 * x:.1f}"


def report(res):
    """Rows in Table 1's order: top-1 original % (same chromosome %), and next / neither for the shifts."""
    for name in ("reference", "patient"):
        r = res.get(name)
        if not r:
            continue
        print(f"\n== {name} (4-mer frequencies, cosine; z-scored in brackets)")
        rows = [("control", "control", "0", "no distortion")] if "control" in r else []
        rows += [("shift", "shift", str(s), f"shift {100 * s / CHUNK:.1f}%") for s in (4096, 16384, 65536, 126976)]
        rows += [
            ("truncation", "suffix", str(L), f"first {100 * (1 - L / CHUNK):.1f}% removed")
            for L in (126976, 114688, 65536, 4096)
        ]
        rows += [
            ("truncation", "prefix", str(L), f"last {100 * (1 - L / CHUNK):.1f}% removed")
            for L in (126976, 114688, 65536, 4096)
        ]
        rows += [
            ("shuffle", arm, str(b), f"{arm} {b:,} bp shuffled")
            for arm in ("start", "end")
            for b in (4096, 16384, 65536, 126976)
        ]
        for d, a, s, lab in rows:
            e = r.get(d, {}).get(a, {}).get(s)
            if e is None:
                continue
            f, z = e["freq"], e["zscore"]
            extra = f"  next {pct(f['best_is_next'])}  neither {pct(f['best_is_neither'])}" if d == "shift" else ""
            print(
                f"  {lab:<24} {pct(f['best_is_original']):>5} ({pct(f['best_on_same_chromosome'])})"
                f"  [{pct(z['best_is_original'])}]  rank {f['median_rank_original']:.0f}{extra}  n={f['n']:,}"
            )
    if res.get("scatter"):
        print("\n== reference, scattered shuffle (share of positions permuted)")
        for fr, e in res["scatter"].items():
            f, z = e["freq"], e["zscore"]
            print(
                f"  {float(fr):<8} {pct(f['best_is_original']):>5} ({pct(f['best_on_same_chromosome'])})"
                f"  [{pct(z['best_is_original'])}]  n={f['n']:,}"
            )


def table_column(res, arm="patient"):
    """Table 1's 4-mer column from a finished json: top-1 % (of the misses, % on the query's own chromosome)."""
    r = res[arm]
    cells = [("shift", "shift", s, f"shift {p}%") for s, p in ((4096, 3), (16384, 12.5), (65536, 50), (126976, 97))]
    cells += [
        ("truncation", "suffix", CHUNK - s, f"first {p}% removed")
        for s, p in ((4096, 3), (16384, 12.5), (65536, 50), (126976, 97))
    ]
    cells += [
        ("truncation", "prefix", CHUNK - s, f"last {p}% removed")
        for s, p in ((4096, 3), (16384, 12.5), (65536, 50), (126976, 97))
    ]
    print(f"\n== Table 1, 4-mer column ({arm} arm, frequencies)")
    if "control" in r:
        e = r["control"]["control"]["0"]["freq"]
        print(
            f"  {'no distortion':<22} {pct(e['best_is_original'])}  (n={e['n']:,}, "
            f"{round(e['n'] * (1 - e['best_is_original']))} missed)"
        )
    for d, a, s, lab in cells:
        e = r[d][a][str(s)]["freq"]
        o, same = e["best_is_original"], e["best_on_same_chromosome"]
        miss = "--" if o == 1 else pct((same - o) / (1 - o))
        print(f"  {lab:<22} {pct(o)} ({miss})")
    for s, p in ((65536, 50), (126976, 97)):
        e = r["shift"]["shift"][str(s)]["freq"]
        ns = e.get("neither_on_same_chromosome")
        print(
            f"  {p}% shift: next {pct(e['best_is_next'])}  neither {pct(e['best_is_neither'])}, "
            f"of which own chromosome {'--' if ns is None else pct(ns)}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--sets", nargs="+", default=["reference", "scatter", "patient"], choices=("reference", "scatter", "patient")
    )
    ap.add_argument(
        "--table", action="store_true", help="print Table 1's 4-mer column from the finished json, then exit"
    )
    a = ap.parse_args()
    if a.table:
        res = json.loads(OUT.read_text())
        for arm in ("patient", "reference"):
            table_column(res, arm)
        return
    t0 = time.time()
    rc, rs, nxt, sel = windows()
    comp = np.load(COMP, allow_pickle=True)
    if not (np.array_equal(comp["chrom"].astype(int), rc) and np.array_equal(comp["chunk_start"], rs)):
        raise SystemExit("refwin22_composition.npz is not the window set of the reference databases")
    k4 = comp["k4"].astype(np.float64)
    check_counter(k4, rc, rs, sel)
    sc = Scorer(k4, rc)

    res = {
        "database_windows": int(len(rc)),
        "n_windows": int(len(sel)),
        "feature": "4-mer frequencies",
        "similarity": "cosine; 'freq' = frequencies as stored, 'zscore' = z-scored over the reference windows",
    }
    if "reference" in a.sets:
        res["reference"] = reference_set(sc, nxt)
    if "scatter" in a.sets:
        res["scatter"] = scatter_set(sc, rc, nxt, sel)
    if "patient" in a.sets:
        res["patient"] = patient_set(sc, rc, rs, nxt, sel)
    out = OUT if len(a.sets) == 3 else OUT.with_name(f"manipulation_kmer_{'_'.join(a.sets)}.json")
    out.write_text(json.dumps(res, indent=2))
    report(res)
    print(f"\nwrote {out}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
