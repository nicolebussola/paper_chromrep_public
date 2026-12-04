"""A person's two haplotypes vs another person's, vs another window: cosine distances per configuration."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json

import numpy as np
from scipy.stats import binomtest, wilcoxon

from chromrep import paths as CP  # noqa: E402

G = CP.RESULTS
JT = CP.JEPA_RETRAIN_TAG
# configuration -> (haplotype 1 run, haplotype 2 run, pooling); haplotype 1 files are patient_<p>.npz,
# haplotype 2 files patient_hap2_<p>.npz (sharded_embed.py --patient [--hap 2])
CONFIGS = {
    "HyenaDNA, mean": ("hyena_zeroshot_patient", "hyena_zeroshot_patient_hap2", "mean"),
    "HyenaDNA, last token": ("hyena_zeroshot_patient", "hyena_zeroshot_patient_hap2", "last"),
    "HyenaDNA-JEPA": (JT, f"{JT}_patient_hap2", "mean"),
    "Caduceus": ("caduceus_patient", "caduceus_patient_hap2", "mean"),
    "NTv3": ("ntv3_patient", "ntv3_patient_hap2", "mean"),
    "Genos, mean": ("genoseod", "genoseod_patient_hap2", "mean"),  # = the genos run's mean, checked at merge
    "Genos, last token": ("genoseod", "genoseod_patient_hap2", "last"),
}
SEED = 5


def unit(z, pool):
    """{window: L2-normalised final-layer vector} of one person's file, embedded windows only."""
    X = z[pool]
    X = (X[:, -1] if X.ndim == 3 else X).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return {int(w): x for w, x, ok in zip(z["window"], X, z["ok"]) if ok}


def load(run, stem):
    files = sorted((G / run).glob(f"{stem}_*.npz"))
    if stem == "patient":  # patient_hap2_* also matches patient_*
        files = [f for f in files if f.stem.split("_")[1].isdigit()]
    return {int(f.stem.rsplit("_", 1)[1]): f for f in files}


def measure(run1, run2, pool):
    f1, f2 = load(run1, "patient"), load(run2, "patient_hap2")
    people = sorted(set(f1) & set(f2))
    if len(people) < 2:
        return None
    h1 = {p: unit(np.load(f1[p]), pool) for p in people}
    h2 = {p: unit(np.load(f2[p]), pool) for p in people}
    wins = sorted(set.intersection(*[set(h1[p]) & set(h2[p]) for p in people]))
    A = np.stack([[h1[p][w] for w in wins] for p in people])  # people x windows x dim
    B = np.stack([[h2[p][w] for w in wins] for p in people])
    S = np.einsum("pwd,qwd->wpq", A, B)  # haplotype 1 of p vs haplotype 2 of q, per window
    P = len(people)
    own = 1 - np.stack([S[:, p, p] for p in range(P)], 1)  # windows x people
    other = 1 - np.stack([np.delete(S[:, p], p, 1).mean(1) for p in range(P)], 1)
    rng = np.random.default_rng(SEED)
    perm = (np.arange(len(wins)) + rng.integers(1, len(wins), len(wins))) % len(wins)  # never the same window
    window = 1 - np.einsum("pwd,pwd->wp", A, A[:, perm])  # haplotype 1 vs another window
    window2 = 1 - np.einsum("pwd,pwd->wp", B, B[:, perm])  # haplotype 2 vs another window
    # is a window's haplotype 2 still closer to its own haplotype 1 than to haplotype 1 of every other window?
    S12 = np.einsum("pwd,pvd->pwv", B, A)  # per person: haplotype 2 at window w vs haplotype 1 at window v
    own_window_nearest = float((S12.argmax(2) == np.arange(len(wins))[None]).mean())
    reid = S.argmax(2) == np.arange(P)[None]  # is own haplotype 2 the closest of the people's?
    tied = (S == S.max(2, keepdims=True)).sum(2) > 1  # windows where no one differs: identical vectors
    d = (own - other).ravel()
    return {
        "people": people,
        "windows": len(wins),
        "own_median": float(np.median(own)),
        "other_median": float(np.median(other)),
        "window_median": float(np.median(window)),
        "window_hap2_median": float(np.median(window2)),
        "own_mean": float(own.mean()),
        "other_mean": float(other.mean()),
        "window_mean": float(window.mean()),
        "window_hap2_mean": float(window2.mean()),
        "hap2_nearest_own_window_share": own_window_nearest,
        "own_over_other": float(np.median(own) / np.median(other)) if np.median(other) else None,
        "window_over_own": float(np.median(window) / np.median(own)) if np.median(own) else None,
        "own_closer_share": float((d < 0).mean()),
        "own_vs_other_p": float(wilcoxon(d[d != 0]).pvalue) if (d != 0).sum() >= 10 else None,
        "reid_share": float(reid[~tied].mean()) if (~tied).any() else None,
        "reid_chance": 1 / P,
        "reid_p_one_sided": (
            float(binomtest(int(reid[~tied].sum()), int((~tied).sum()), 1 / P, alternative="greater").pvalue)
            if (~tied).any()
            else None
        ),
        "tied_share": float(tied.mean()),
    }


def main():
    res = {}
    print(
        f"{'configuration':22s} {'windows':>7s} {'own hap':>9s} {'other':>9s} {'window':>9s} "
        f"{'own/oth':>7s} {'win/own':>8s} {'re-ID':>6s} (chance 0.20)"
    )
    for label, (r1, r2, pool) in CONFIGS.items():
        m = measure(r1, r2, pool)
        if m is None:
            print(f"{label:22s} missing ({G / r1}, {G / r2})")
            continue
        res[label] = m
        f = (lambda v: f"{v:7.2f}" if v is not None else f"{'':>7s}")  # noqa: E731
        print(
            f"{label:22s} {m['windows']:7d} {m['own_median']:9.2e} {m['other_median']:9.2e} "
            f"{m['window_median']:9.2e} {f(m['own_over_other'])} {f(m['window_over_own'])} "
            f"{m['reid_share'] if m['reid_share'] is not None else float('nan'):6.3f}"
            f"  p {m['reid_p_one_sided'] if m['reid_p_one_sided'] is not None else float('nan'):.2g}"
        )
    print("\nmeans, and haplotype 2 vs another window (is the choice of haplotype symmetric?)")
    print(
        f"{'configuration':22s} {'own mean':>9s} {'oth mean':>9s} {'win mean':>9s} {'win2 med':>9s} {'win2 mean':>9s} "
        f"{'hap2->own win':>13s}"
    )
    for label, m in res.items():
        print(
            f"{label:22s} {m['own_mean']:9.2e} {m['other_mean']:9.2e} {m['window_mean']:9.2e} "
            f"{m['window_hap2_median']:9.2e} {m['window_hap2_mean']:9.2e} {m['hap2_nearest_own_window_share']:13.4f}"
        )
    print(
        "\ncosine distance, medians over windows x people. own = the person's haplotype 1 vs 2; other = haplotype 1 "
        "vs the other people's haplotype 2; window = haplotype 1 vs the same person's haplotype 1 at another window. "
        "re-ID = share of (person, window) whose own haplotype 2 is the closest of the five (ties left out). "
        "win2 = haplotype 2 vs the same person's haplotype 2 at another window; hap2->own win = share of (person, "
        "window) whose haplotype 2 is closest to haplotype 1 of the same window among all windows"
    )
    out = CP.tagged(G / "hap_pair_distance.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
