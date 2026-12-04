"""Logistic-regression probe on one benchmark task: composition features and embeddings, both negative sets."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import time

import numpy as np
from bench_data import TASKS  # noqa: E402
from bench_embed import CONFIGS, emb_path  # noqa: E402
from bench_features import features  # noqa: E402

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

BENCH = CP.BENCH
G = CP.RESULTS
NEGSETS = ("A", "B")  # B is scored on the positives it matched
CS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
N_BOOT = 1000
SEED = 7


def probe(Xtr, ytr, Xte, yte, rng):
    """Standardise, choose C by 3-fold CV on the training split, refit, score the test split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    m = GridSearchCV(pipe, {"logisticregression__C": list(CS)}, cv=3, scoring="roc_auc")
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, p))
    boot = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(yte), len(yte))
        if 0 < yte[b].sum() < len(b):
            boot.append(roc_auc_score(yte[b], p[b]))
    return p, {
        "auroc": auc,
        "auroc_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "mcc": float(matthews_corrcoef(yte, p > 0.5)),
        "C": float(m.best_params_["logisticregression__C"]),
        "cv_auroc": float(m.best_score_),  # training split only
    }


def paired_gain(y, p0, p1, rng):
    """AUROC(p1) - AUROC(p0) on the test split, with a paired bootstrap interval and one-sided p (gain <= 0)."""
    from sklearn.metrics import roc_auc_score

    d0 = roc_auc_score(y, p1) - roc_auc_score(y, p0)
    boot = []
    for _ in range(N_BOOT):
        b = rng.integers(0, len(y), len(y))
        if 0 < y[b].sum() < len(b):
            boot.append(roc_auc_score(y[b], p1[b]) - roc_auc_score(y[b], p0[b]))
    boot = np.array(boot)
    return {
        "auroc_gain": float(d0),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "p_one_sided": float((1 + (boot <= 0).sum()) / (1 + len(boot))),
    }


def resid_on(C, E, tr):
    """Embedding minus its ridge prediction from composition, fitted on the training rows only."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(C[tr], E[tr])
    return (E - m.predict(C)).astype(np.float32)


def run(task):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z = np.load(BENCH / f"{task}.npz", allow_pickle=True)
    split = {s: z[f"{s}_split"] for s in ("pos", *NEGSETS)}
    print(f"{task}: computing composition features", flush=True)
    comp = {s: features([str(q) for q in z[f"{s}_seq"]]) for s in ("pos", *NEGSETS)}
    for s in ("pos", *NEGSETS):
        comp[s]["gc_cpg_rep"] = np.c_[comp[s]["gc_cpg"], z[f"{s}_rep"]]
    embs = {}
    for cfg in CONFIGS:
        f = emb_path(task, cfg)
        if not f.exists():
            print(f"  {cfg}: {f.name} missing, skipped", flush=True)
            continue
        e = np.load(f)
        if "inputs" not in e or str(e["inputs"]) != str(z["inputs"]):
            print(f"  {cfg}: {f.name} was made from other inputs, skipped", flush=True)
            continue
        embs[cfg] = {s: e[s] for s in ("pos", *NEGSETS)}
    res = {"inputs": str(z["inputs"])}
    for ns in NEGSETS:
        res[ns] = {}
        keep = np.unique(z["B_pos_index"]) if ns == "B" else np.arange(len(split["pos"]))
        y = np.r_[np.ones(len(keep)), np.zeros(len(split[ns]))]
        sp = np.r_[split["pos"][keep], split[ns]]
        tr, te = sp == "train", sp == "test"
        if any(len(np.unique(y[m])) < 2 for m in (tr, te)):
            res[ns] = {"skipped": f"{len(split[ns])} negatives: a split lacks one class"}
            print(f"  {ns}: skipped, {res[ns]['skipped']}", flush=True)
            continue
        arms = {f"comp:{k}": (comp["pos"][k][keep], comp[ns][k]) for k in comp[ns]}
        arms.update({f"emb:{c}": (embs[c]["pos"][keep], embs[c][ns]) for c in embs})
        stack = {name: np.vstack([P, N]).astype(np.float32) for name, (P, N) in arms.items()}

        preds = {}

        def score(name, X):
            preds[name], r = probe(X[tr], y[tr], X[te], y[te], rng)
            r.update(n_train=int(tr.sum()), n_test=int(te.sum()), dims=int(X.shape[1]))
            res[ns][name] = r
            print(
                f"  {ns:2s} {name:24s} AUROC {r['auroc']:.3f} [{r['auroc_ci95'][0]:.3f}-{r['auroc_ci95'][1]:.3f}] "
                f"MCC {r['mcc']:+.3f} [{time.time() - t0:.0f}s]",
                flush=True,
            )

        for name, X in stack.items():
            score(name, X)
        # does the embedding add to composition? paired with the composition set chosen on the training split
        best = max((k for k in res[ns] if k.startswith("comp:")), key=lambda k: res[ns][k]["cv_auroc"])
        res[ns]["incremental_composition"] = best
        C = stack[best]
        for cfg in embs:
            E = stack[f"emb:{cfg}"]
            score(f"both:{cfg}", np.hstack([C, E]))
            score(f"resid:{cfg}", resid_on(C, E, tr))
            res[ns][f"both:{cfg}"]["gain_over_composition"] = paired_gain(y[te], preds[best], preds[f"both:{cfg}"], rng)
    out = CP.tagged(G / "bench" / f"probe_{task}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", type=int, help=f"1-{len(TASKS)}: {list(TASKS)}")
    a = ap.parse_args()
    if not a.task or not 1 <= a.task <= len(TASKS):
        raise SystemExit(f"--task 1-{len(TASKS)}")
    run(list(TASKS)[a.task - 1])


if __name__ == "__main__":
    main()
