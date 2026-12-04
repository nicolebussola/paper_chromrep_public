"""Does the embedding name the chromosome beyond composition? Paired fold differences from the LR runs."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json

import numpy as np
from refwin22_chrom_resolution import LABELS  # noqa: E402

from chromrep import paths as CP  # noqa: E402

G = CP.RESULTS
T4 = 2.776  # t, df 4: five folds
COMP, PLUS, RESID, EMB = "kmer4_plus_fam", "emb_plus_comp", "emb_resid_comp", "embedding"


def paired(a, b):
    """Mean of b - a over the folds, its 95% t interval, and how many folds favour b."""
    d = np.array(b) - np.array(a)
    h = T4 * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "ci95": [float(d.mean() - h), float(d.mean() + h)], "folds_up": int((d > 0).sum())}


def main():
    out = {}
    for m in LABELS:
        f = G / f"refwin22_chrom_resolution_{m}_lr_cm.json"
        if not f.exists():
            print(f"{m}: {f.name} missing")
            continue
        by_k = json.load(open(f))["by_k"]
        rows = {}
        for k, r in by_k.items():
            if not all(x in r for x in (COMP, PLUS, RESID, EMB)):
                continue
            rows[k] = {
                "approx_mb": r["approx_mb"],
                "composition": r[COMP]["mean"],
                "embedding": r[EMB]["mean"],
                "embedding_plus_composition": r[PLUS]["mean"],
                "embedding_minus_composition": r[RESID]["mean"],
                "gain_over_composition": paired(r[COMP]["folds"], r[PLUS]["folds"]),
            }
        if not rows:
            print(f"{m}: no incremental arms yet (run 01_classifiers lr_inc, then the merge)")
            continue
        out[m] = rows
        print(f"\n{LABELS[m]}  (MCC, LR; gain = composition + embedding minus composition, paired over 5 folds)")
        print(f"{'Mb':>7s} {'comp':>6s} {'emb':>6s} {'both':>6s} {'emb-comp':>8s}   gain [95% CI]  folds up")
        for r in rows.values():
            g = r["gain_over_composition"]
            print(
                f"{r['approx_mb']:7.2f} {r['composition']:6.3f} {r['embedding']:6.3f} "
                f"{r['embedding_plus_composition']:6.3f} {r['embedding_minus_composition']:8.3f}   "
                f"{g['mean']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]  {g['folds_up']}/5"
            )
    path = CP.tagged(G / "chrom_incremental.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
