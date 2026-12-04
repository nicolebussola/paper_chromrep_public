"""Do chromosome-naming errors follow GC? From the saved confusion matrices."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
COMP = G / "refwin22_composition.npz"
MODELS = [
    ("zeroshot", "HyenaDNA"),
    ("caduceus", "Caduceus"),
    ("ntv3", "NTv3"),
    ("genos", "Genos"),
    ("jepa131k", "HyenaDNA-JEPA"),
    ("zeroshot_last", "HyenaDNA last token"),
    ("genos_eod", "Genos last token"),
]
SHARED = [("gc_only", "GC only"), ("kmer4", "4-mers"), ("kmer4_plus_fam", "4-mers + repeats")]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--clf", choices=("rf", "xgb", "lr"), default="lr")
    a.add_argument("--ks", nargs="+", default=["1", "8", "all"])
    a.add_argument("--radius", type=int, default=3, help="GC ranks either side counted as 'near'")
    a = a.parse_args()
    sfx = "" if a.clf == "rf" else f"_{a.clf}"
    Z = {m: np.load(G / f"refwin22_chrom_confusion_{m}{sfx}.npz", allow_pickle=True) for m, _ in MODELS}
    classes = Z["zeroshot"]["classes"].astype(int)

    comp = np.load(COMP, allow_pickle=True)
    chrom, gc = comp["chrom"].astype(int), comp["gc"].astype(np.float64)
    cgc = np.array([gc[chrom == c].mean() for c in classes])
    rank = np.argsort(np.argsort(cgc))
    n = len(classes)
    off = ~np.eye(n, dtype=bool)
    near = (np.abs(rank[:, None] - rank[None, :]) <= a.radius) & off
    dgc = np.abs(cgc[:, None] - cgc[None, :])

    arms = [(lab, "zeroshot", arm) for arm, lab in SHARED] + [(lab, m, "embedding") for m, lab in MODELS]
    res = {
        "clf": a.clf,
        "radius": a.radius,
        "chromosomes": classes.tolist(),
        "chromosome_gc": dict(zip(map(str, classes), cgc.round(4).tolist())),
        "by_k": {},
    }
    for k in a.ks:
        rows, ref = {}, None
        key_ref = f"kmer4_plus_fam__{k}"
        if key_ref in Z["zeroshot"]:
            C = Z["zeroshot"][key_ref].sum(0).astype(np.float64)
            ref = (C / C.sum(1, keepdims=True))[off]
        for lab, m, arm in arms:
            key = f"{arm}__{k}"
            if key not in Z[m]:
                print(f"  k={k}: no {arm} matrix in {m}, skipped")
                continue
            C = Z[m][key].sum(0).astype(np.float64)  # true x predicted, pooled over folds
            R = C / C.sum(1, keepdims=True)
            E = np.where(off, C, 0.0)  # the errors only
            err_row = E.sum(1)
            near_obs = float(E[near].sum() / E.sum())
            # chance: each chromosome's errors spread evenly over the other 21
            near_exp = float((err_row * near.sum(1) / (n - 1)).sum() / err_row.sum())
            dgc_obs = float((E * dgc).sum() / E.sum())
            dgc_exp = float((err_row * dgc.sum(1) / (n - 1)).sum() / err_row.sum())
            rows[lab] = {
                "recall": dict(zip(map(str, classes), np.diag(R).round(4).tolist())),
                "accuracy": float(np.trace(C) / C.sum()),
                "gc_near_errors": near_obs,
                "gc_near_chance": near_exp,
                "abs_dgc_errors": dgc_obs,
                "abs_dgc_chance": dgc_exp,
                "same_errors_as_composition_r": (float(np.corrcoef(R[off], ref)[0, 1]) if ref is not None else None),
            }
        res["by_k"][k] = rows

        print(f"\nk = {k} windows   (near = within +-{a.radius} GC ranks)")
        print(
            f"  {'arm':18s} {'acc':>6s} {'near err':>9s} {'chance':>7s} {'|dGC| err':>10s} {'chance':>7s}"
            f" {'r vs comp':>9s}   best-named chromosomes"
        )
        for lab, r in rows.items():
            top = sorted(r["recall"].items(), key=lambda t: -t[1])[:5]
            rc = r["same_errors_as_composition_r"]
            print(
                f"  {lab:18s} {r['accuracy']:6.3f} {r['gc_near_errors']:9.3f} {r['gc_near_chance']:7.3f}"
                f" {100 * r['abs_dgc_errors']:9.2f}% {100 * r['abs_dgc_chance']:6.2f}%"
                f" {('%+.3f' % rc) if rc is not None else '   -':>9s}   " + " ".join(f"chr{c} {v:.2f}" for c, v in top)
            )

    out = CP.tagged(G / f"confusion_gc_locality{sfx}.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
