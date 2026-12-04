"""Benchmark summary tables: every result, shortcut gaps, Table 2 and sequence counts."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import csv
import json

import numpy as np
from bench_data import TASKS  # noqa: E402

from chromrep import paths as CP

G = CP.RESULTS
NEGSETS = ("A", "B")
EMBEDDINGS = ("hyena_mean", "hyena_last", "caduceus", "ntv3", "genos")
CELLS = ("gc", "gc_cpg_rep", "best_kmer", "best_model")


def cell(r):
    """[AUROC, interval low, interval high] of one result, or blanks."""
    return [r["auroc"], *r["auroc_ci95"]] if r else ["", "", ""]


def f3(v):
    return f"{'':5s}" if v == "" else f"{v:.3f}"


def counts():
    """Per task: sequence length and train / test counts of the positives and both negative sets."""
    out = []
    for task in TASKS:
        f = CP.BENCH / f"{task}.npz"
        if not f.exists():
            print(f"{task}: {f.name} missing")
            continue
        z = np.load(f, allow_pickle=True)
        row = [task]
        for s in ("pos", *NEGSETS):
            L = np.array([len(q) for q in z[f"{s}_seq"]])
            sp = np.asarray(z[f"{s}_split"]).astype(str)  # an empty set is stored as float
            row += [int((sp == "train").sum()), int((sp == "test").sum())]
            row += [int(L.min()), int(np.median(L)), int(L.max())] if len(L) else ["", "", ""]
        row.append(len(np.unique(z["B_pos_index"])) / len(z["pos_split"]))
        out.append(row)
    return out


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows, derived, tables, inc = [], [], [], []
    for task in TASKS:
        f = CP.tagged(G / "bench" / f"probe_{task}.json")
        if not f.exists():
            print(f"{task}: {f.name} missing")
            continue
        res = json.loads(f.read_text())
        d = CP.BENCH / f"{task}.npz"
        if not d.exists() or res.get("inputs") != str(np.load(d, allow_pickle=True)["inputs"]):
            print(f"{task}: {f.name} was made from other inputs than {d.name}, left out")
            continue
        for ns in NEGSETS:
            arms = {k: v for k, v in res.get(ns, {}).items() if isinstance(v, dict) and "auroc" in v}
            for name, r in arms.items():
                rows.append([task, ns, name, r["auroc"], *r["auroc_ci95"], r["mcc"]])
            comp = {k: v["auroc"] for k, v in arms.items() if k.startswith("comp:")}
            if not comp:
                continue
            # the composition set is chosen on the training split (cross-validated AUROC), never on the test split
            cv = {k: arms[k].get("cv_auroc", float("nan")) for k in comp}
            if any(v != v for v in cv.values()):
                raise SystemExit(f"{task} {ns}: probe results lack cv_auroc; rerun bench_probe")
            best_k = max(cv, key=cv.get)
            for cfg in EMBEDDINGS:
                e = arms.get(f"emb:{cfg}")
                if e is not None:
                    derived.append([task, ns, cfg, e["auroc"], best_k, comp[best_k], e["auroc"] - comp[best_k]])
            # does the embedding add to composition? (bench_probe's both:/resid: arms)
            cset = res[ns].get("incremental_composition")
            for cfg in EMBEDDINGS:
                b, r_ = arms.get(f"both:{cfg}"), arms.get(f"resid:{cfg}")
                if cset and b and r_ and "gain_over_composition" in b:
                    g = b["gain_over_composition"]
                    inc.append(
                        [task, ns, cfg, cset, comp[cset], arms[f"emb:{cfg}"]["auroc"], b["auroc"], r_["auroc"]]
                        + [g["auroc_gain"], *g["ci95"], g["p_one_sided"]]
                    )
            # the table's k-mer column and best model are chosen the same way, among k-mer sets and embeddings only
            kmer = {k: arms[k] for k in comp if k.startswith("comp:kmer")}
            emb = {k: arms[k] for k in (f"emb:{c}" for c in EMBEDDINGS) if k in arms}
            if kmer and emb:
                bk = max(kmer, key=lambda k: kmer[k]["cv_auroc"])
                be = max(emb, key=lambda k: emb[k]["cv_auroc"])
                tables.append(
                    [task, ns, bk[len("comp:kmer1-") :], be[4:], emb[be]["auroc"] - kmer[bk]["auroc"]]
                    + cell(arms.get("comp:gc"))
                    + cell(arms.get("comp:gc_cpg_rep"))
                    + cell(kmer[bk])
                    + cell(emb[be])
                )
    if not rows:
        raise SystemExit(f"no probe results under {G / 'bench'} (CR_SUFFIX={CP.SUFFIX!r})")
    out = CP.tagged(G / "bench" / "bench_results.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "negatives", "features", "auroc", "ci_lo", "ci_hi", "mcc"])
        w.writerows(rows)
    out2 = CP.tagged(G / "bench" / "bench_gaps.csv")
    with open(out2, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "task",
                "negatives",
                "embedding",
                "auroc",
                "best_composition",
                "composition_auroc",
                "shortcut_gap",
            ]
        )
        w.writerows(derived)
    out3 = CP.tagged(G / "bench" / "bench_tables.csv")
    with open(out3, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["task", "negatives", "best_kmer_k", "best_model_name", "model_minus_kmer"]
            + [f"{c}{s}" for c in CELLS for s in ("", "_ci_lo", "_ci_hi")]
        )
        w.writerows(tables)
    out5 = CP.tagged(G / "bench" / "bench_incremental.csv")
    with open(out5, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["task", "negatives", "embedding", "composition_set", "composition", "embedding_auroc", "both"]
            + ["embedding_minus_composition", "gain", "gain_ci_lo", "gain_ci_hi", "p_one_sided"]
        )
        w.writerows(inc)
    if inc:
        print("\ndoes the embedding add to composition? test AUROC; gain = both - composition, paired bootstrap")
        for t, ns, cfg, cs, ca, ea, ba, ra, g, lo, hi, pv in inc:
            print(
                f"{t:16s} {ns:3s} {cfg:11s} comp {ca:.3f} emb {ea:.3f} both {ba:.3f} emb-comp {ra:.3f} "
                f"gain {g:+.3f} [{lo:+.3f}, {hi:+.3f}] p {pv:.3g}"
            )
    cnt = counts()
    out4 = CP.tagged(G / "bench" / "bench_counts.csv")
    with open(out4, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["task"]
            + [f"{s}_{c}" for s in ("pos", *NEGSETS) for c in ("train", "test", "len_min", "len_median", "len_max")]
            + ["share_positives_matched"]
        )
        w.writerows(cnt)
    print(f"{'task':16s} {'neg':3s} {'embedding':11s} {'AUROC':>6s} {'best composition':>22s} {'gap':>7s}")
    for t, ns, cfg, a, k, ca, gap in derived:
        print(f"{t:16s} {ns:3s} {cfg:11s} {a:6.3f} {k:>15s} {ca:6.3f} {gap:+7.3f}")
    print("\ntest AUROC [95% interval]; best k-mer (all k-mers of length 1 to k) and best model chosen on the training")
    print("split")
    for t, ns, k, m, gap, *v in tables:
        c = [f"{f3(v[i])} [{f3(v[i + 1])}, {f3(v[i + 2])}]" for i in range(0, len(v), 3)]
        print(
            f"{t:16s} {ns} | GC {c[0]} | GC+CpG+rep {c[1]} | k-mer k<={k} {c[2]} | {m} {c[3]} "
            f"| model - k-mer {gap:+.3f}"
        )
    print("\nsequences, train / test (length min-median-max)")
    for t, *r in cnt:
        print(
            f"{t:16s} "
            + " | ".join(
                f"{s} {r[5 * i]:,} / {r[5 * i + 1]:,} ({r[5 * i + 2]}-{r[5 * i + 3]}-{r[5 * i + 4]})"
                for i, s in enumerate(("positives", *NEGSETS))
            )
            + f" | positives matched {100 * r[-1]:.0f}%"
        )
    print(f"-> {out}\n-> {out2}\n-> {out3}\n-> {out4}")


if __name__ == "__main__":
    main()
