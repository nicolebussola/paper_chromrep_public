"""Name the chromosome from averages of k reference windows: embedding vs 4-mers vs GC."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, matthews_corrcoef

from chromrep import paths as CP

G = CP.RESULTS
REFS = {
    "zeroshot": G / "refwin_hyena_zeroshot_full.npz",
    "caduceus": G / "refwin_caduceus_full.npz",
    "ntv3": G / "refwin_ntv3_full.npz",
    "genos": G / "refwin_genos_full.npz",
    "jepa131k": G / f"refwin_{CP.JEPA_RETRAIN_TAG}_full.npz",
    # last-token read-outs of the two causal models (sharded_embed.py export_legacy)
    "zeroshot_last": G / "refwin_hyena_zeroshot_lasttoken_full.npz",
    "genos_eod": G / "refwin_genoseod_lasttoken_full.npz",
}  # at <EOD>: the paper's Genos last token
LABELS = {
    "zeroshot": "HyenaDNA public base",
    "caduceus": "Caduceus",
    "ntv3": "NTv3",
    "genos": "Genos",
    "jepa131k": "HyenaDNA-JEPA (131 kb retrain)",
    "zeroshot_last": "HyenaDNA public base, last token",
    "genos_eod": "Genos, last token",
}
COMP = G / "refwin22_composition.npz"
TRACKS = CP.WINDOW_TRACKS  # build_window_tracks_22chr.py
REPEAT_TRACKS = ("repeat_frac", "segdup_frac", "tr_frac", "tr_frac_hi")
FAM_FILE = G / "refwin22_repeat_families.npz"  # build_refwin22_repeat_families.py
ARM_SEED = 6000  # kmer4_plus_fam, the one extra arm
INC_SEEDS = {"emb_plus_comp": 7000, "emb_resid_comp": 8000}  # --incremental arms
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 0]
BLOCK = 10
N_FOLD = 5
SEED = 11
CHUNK = 131072
ARMS = ("embedding", "kmer4", "gc_only")


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--model", choices=sorted(REFS), default="zeroshot")
    a.add_argument(
        "--draws",
        type=int,
        default=300,
        help="rows per chromosome per fold; no people, so draws stand in for the per-patient rows",
    )
    a.add_argument("--n-trees", type=int, default=300, help="forest size, or boosting rounds for --clf xgb")
    a.add_argument(
        "--clf",
        choices=("rf", "xgb", "lr"),
        default="rf",
        help="rf: the published random forest; xgb: gradient-boosted trees; lr: multinomial logistic "
        "regression. Same draws and folds; outputs suffixed _xgb/_lr so the forest results are never "
        "overwritten",
    )
    a.add_argument("--out", default="")
    a.add_argument(
        "--confusion",
        action="store_true",
        help="also save per-fold confusion matrices; same draws and seeds, so the MCCs reproduce the "
        "saved run, and the json goes to a _cm path so the original is never overwritten",
    )
    a.add_argument(
        "--families",
        action="store_true",
        help="add the arm kmer4_plus_fam: 4-mer frequencies, the repeat tracks with their squares, and the "
        "repeat-family fractions and ages (292 features)",
    )
    a.add_argument(
        "--incremental",
        action="store_true",
        help="needs --families; add the arms emb_plus_comp (embedding beside the 292 composition features) and "
        "emb_resid_comp (embedding minus its linear prediction from them, fitted on the training rows)",
    )
    a.add_argument("--jobs", type=int, default=-1, help="--clf lr: arms fitted in parallel (-1: one per core)")
    a.add_argument("--arms", nargs="*", default=[], help="fit only these arms (default: all)")
    a.add_argument(
        "--only-k",
        nargs="*",
        default=[],
        help="fit only these window counts (1 2 ... 256 all); the others are drawn but not fitted, so the "
        "random draws stay exactly those of the full run. With --arms or --only-k the result is a part "
        "file under refwin22_parts/, folded into the full run by merge_refwin22_parts.py",
    )
    return a.parse_args()


def replay(pools, k_by_c, draws, rng):
    """The rng calls build() makes, without building anything: skips a window count but keeps later draws identical."""
    for c, rows in pools.items():
        n = k_by_c[c]
        if n < len(rows):
            for _ in range(draws):
                rng.choice(rows, n, replace=False)


def rf_predict(Xtr, ytr, Xte, n_trees, seed):
    m = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    return m.predict(Xte)


def xgb_predict(Xtr, ytr, Xte, n_rounds, seed):
    """XGBoost, fixed settings: depth 6, learning rate 0.1, 80% row and column subsampling."""
    from xgboost import XGBClassifier

    classes = np.unique(ytr)
    m = XGBClassifier(
        n_estimators=n_rounds,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        objective="multi:softmax",
        n_jobs=-1,
        random_state=seed,
    )
    m.fit(Xtr, np.searchsorted(classes, ytr))
    return classes[m.predict(Xte).astype(int)]


def lr_predict(Xtr, ytr, Xte, _n_trees, seed):
    """Multinomial logistic regression on standardised features, fixed L2 penalty C=1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=seed))
    return m.fit(Xtr, ytr).predict(Xte)


def resid_on(Ctr, Xtr, Cte, Xte):
    """Embedding rows minus their ridge prediction from composition, fitted on the training rows only."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Ctr, Xtr)
    return Xtr - m.predict(Ctr), Xte - m.predict(Cte)


def build(E, K, gc, pools, k_by_c, draws, rng, extra=None):
    """One row per draw: the k drawn windows' features averaged; every arm uses the same draws."""
    extra = extra or {}
    X, Xk, Xg, y = [], [], [], []
    Xe = {name: [] for name in extra}
    for c, rows in pools.items():
        n = k_by_c[c]
        for _ in range(draws):
            sel = rows if n >= len(rows) else rng.choice(rows, n, replace=False)
            X.append(E[sel].mean(0))
            Xk.append(K[sel].mean(0))
            Xg.append([gc[sel].mean()])
            y.append(c)
            for name, M in extra.items():
                Xe[name].append(M[sel].mean(0))
    return np.array(X), np.array(Xk), np.array(Xg), np.array(y), {name: np.array(v) for name, v in Xe.items()}


def plot(res, model, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, GRID, ACCENT, MUTE, KMER = "#1b1b1f", "#d9d6cf", "#b5442e", "#8a8578", "#1b1b1f"
    keys = [k for k in res if k != "all"] + ["all"]
    mb = np.array([res[k]["approx_mb"] for k in keys])
    if abs(mb[-2] - mb[-1]) / mb[-1] < 0.10:  # a capped fixed-k point sitting on "all"
        keys = keys[:-2] + [keys[-1]]
        mb = np.array([res[k]["approx_mb"] for k in keys])
    arms = [
        ("embedding", ACCENT, f"reference embedding ({LABELS[model]})", "-"),
        ("kmer4", KMER, "4-mer frequencies of the reference sequence", (0, (5, 3))),
        ("gc_only", MUTE, "GC only", "-"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    for arm, col, lab, ls in arms:
        m = np.array([res[k][arm]["mean"] for k in keys])
        e = np.array([res[k][arm]["ci95_halfwidth"] for k in keys])
        ax.errorbar(
            mb, m, yerr=e, fmt="o", ls=ls, color=col, lw=2.0, ms=6.5, capsize=3.5, elinewidth=1.4, label=lab, zorder=3
        )
    ax.axhline(0, color=INK, lw=1.0, zorder=1)
    ax.set_xscale("log")
    w1 = float(mb.min())
    decades = [t for t in (1.0, 10.0, 100.0) if t <= mb.max() * 1.5]
    ax.set_xticks([w1] + decades)
    ax.set_xticklabels([f"{w1:.2f}\none window\n{w1 * 1000:.0f} kb"] + [f"{t:g}" for t in decades])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.axvline(w1, color=GRID, lw=1.0, ls=(0, (4, 4)), zorder=0)
    ax.set_xlabel("windows averaged  (total Mb)", fontsize=12)
    ax.set_ylabel("MCC naming the chromosome (22 autosomes)", fontsize=12)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=11)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=170, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    print(f"Saved -> {path.with_suffix('.png')}  and .pdf")


def main():
    a = parse_args()
    rng = np.random.default_rng(SEED)
    z = np.load(REFS[a.model], allow_pickle=True)
    chrom, start = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    E = z["emb"].astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    comp = np.load(COMP, allow_pickle=True)
    if not (np.array_equal(comp["chrom"], chrom) and np.array_equal(comp["chunk_start"], start)):
        raise SystemExit("composition table windows differ from the reference set")
    K = comp["k4"].astype(np.float64)
    gc = comp["gc"].astype(np.float64)
    extra = {}
    if a.families:
        # repeat content: soft-masked, segdup and tandem fractions (+ squares), then repeat families
        for path in (TRACKS, FAM_FILE):
            if not path.exists():
                raise SystemExit(f"--families needs {path}")
        t = np.load(TRACKS, allow_pickle=True)
        fam = np.load(FAM_FILE, allow_pickle=True)
        for name, z_ in (("repeat tracks", t), ("repeat families", fam)):
            if not (np.array_equal(z_["chrom"], chrom) and np.array_equal(z_["chunk_start"], start)):
                raise SystemExit(f"{name} windows differ from the reference set")
        R = np.column_stack([t[x].astype(np.float64) for x in REPEAT_TRACKS])
        R = np.hstack([R, R**2])
        extra["kmer4_plus_fam"] = np.hstack([K, R, np.hstack([fam["frac"], fam["age"]]).astype(np.float64)])
    arms = ARMS + tuple(extra)
    if a.incremental:
        if not a.families:
            raise SystemExit("--incremental needs --families")
        arms += tuple(INC_SEEDS)
    if a.arms:
        bad = sorted(set(a.arms) - set(arms))
        if bad:
            raise SystemExit(f"unknown arms {bad}; this run has {list(arms)}")
        arms = tuple(x for x in arms if x in a.arms)
        # the composition matrix is still built when the incremental arms need it
        extra = {x: M for x, M in extra.items() if x in arms or a.incremental}
    part = bool(a.arms or a.only_k)
    print(
        f"{len(chrom):,} reference windows, {len(np.unique(chrom))} chromosomes, "
        f"{a.model} embedding, {a.draws} draws per chromosome per fold"
        + (f"; part run: arms {list(arms)}, window counts {a.only_k or 'all'}" if part else ""),
        flush=True,
    )

    win_fold, rows_by_c = {}, {}
    for c in np.unique(chrom):
        r = np.flatnonzero(chrom == c)
        r = r[np.argsort(start[r])]
        rows_by_c[int(c)] = r
        win_fold[int(c)] = (np.arange(len(r)) // BLOCK) % N_FOLD

    classes = np.unique(chrom)
    res, cms = {}, {}
    ks_run = [k for k in KS if not a.only_k or ("all" if k == 0 else str(k)) in a.only_k]
    for k in KS:
        per_fold = {x: [] for x in arms}
        per_cm = {x: [] for x in arms}
        nwin, t0 = [], time.time()
        for f in range(N_FOLD):
            tr_pool = {c: rows_by_c[c][win_fold[c] != f] for c in rows_by_c}
            te_pool = {c: rows_by_c[c][win_fold[c] == f] for c in rows_by_c}
            # the same window count on both sides, so only sequence length differs between points
            kb = {
                c: min(len(tr_pool[c]), len(te_pool[c])) if k == 0 else min(k, len(tr_pool[c]), len(te_pool[c]))
                for c in rows_by_c
            }
            nwin.append(float(np.mean(list(kb.values()))))
            if k not in ks_run:
                replay(tr_pool, kb, a.draws, rng)
                replay(te_pool, kb, a.draws, rng)
                continue
            Xtr, Ktr, Gtr, ytr, Etr = build(E, K, gc, tr_pool, kb, a.draws, rng, extra)
            Xte, Kte, Gte, yte, Ete = build(E, K, gc, te_pool, kb, a.draws, rng, extra)
            fit = {"rf": rf_predict, "xgb": xgb_predict, "lr": lr_predict}[a.clf]
            # fixed seed per arm, so adding an arm never changes another arm's forest
            jobs = [
                ("embedding", Xtr, Xte, 1000 + f),
                ("kmer4", Ktr, Kte, 2000 + f),
                ("gc_only", Gtr, Gte, 3000 + f),
            ] + [(name, Etr[name], Ete[name], ARM_SEED + f) for name in extra]
            if a.incremental:
                Ctr, Cte = Etr["kmer4_plus_fam"], Ete["kmer4_plus_fam"]
                both = (np.hstack([Xtr, Ctr]), np.hstack([Xte, Cte]))
                jobs.append(("emb_plus_comp", *both, INC_SEEDS["emb_plus_comp"] + f))
                if "emb_resid_comp" in arms:
                    Rtr, Rte = resid_on(Ctr, Xtr, Cte, Xte)
                    jobs.append(("emb_resid_comp", Rtr, Rte, INC_SEEDS["emb_resid_comp"] + f))
            jobs = [j for j in jobs if j[0] in arms]
            if a.clf == "lr":

                from joblib import Parallel, delayed

                out = Parallel(n_jobs=a.jobs)(delayed(fit)(Xa, ytr, Xb, a.n_trees, s) for _, Xa, Xb, s in jobs)
            else:
                out = [fit(Xa, ytr, Xb, a.n_trees, s) for _, Xa, Xb, s in jobs]
            preds = {name: p for (name, *_), p in zip(jobs, out)}
            for arm, pred in preds.items():
                per_fold[arm].append(float(matthews_corrcoef(yte, pred)))
                per_cm[arm].append(confusion_matrix(yte, pred, labels=classes))
        if k not in ks_run:
            continue
        row = {"n_windows_mean": float(np.mean(nwin)), "approx_mb": float(np.mean(nwin) * CHUNK / 1e6)}
        for arm in arms:
            v = np.array(per_fold[arm])
            row[arm] = {
                "folds": v.tolist(),
                "mean": float(v.mean()),
                "sd": float(v.std(ddof=1)),
                "ci95_halfwidth": float(2.776 * v.std(ddof=1) / np.sqrt(N_FOLD)),
            }
        res["all" if k == 0 else str(k)] = row
        for arm in arms:
            cms[f"{arm}__{'all' if k == 0 else k}"] = np.stack(per_cm[arm])  # folds x true x predicted
        print(
            f"k={row['n_windows_mean']:>6.1f} win ({row['approx_mb']:6.1f} Mb)  "
            + "  ".join(f"{x} {row[x]['mean']:+.4f} +-{row[x]['ci95_halfwidth']:.4f}" for x in arms)
            + f"  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    tag = a.model + ("" if a.clf == "rf" else f"_{a.clf}")
    out = Path(a.out) if a.out else G / f"refwin22_chrom_resolution_{tag}{'_cm' if a.confusion else ''}"
    if part:
        # never touches the full run's files; merge_refwin22_parts.py folds parts in
        (G / "refwin22_parts").mkdir(exist_ok=True)
        out = G / "refwin22_parts" / f"{tag}__k{'-'.join(res)}__{'-'.join(arms)}"
    if a.confusion or part:
        cm_path = out.with_suffix(".npz") if part else G / f"refwin22_chrom_confusion_{tag}.npz"
        np.savez_compressed(
            cm_path,
            classes=classes,
            arms=np.array(arms),
            ks=np.array(list(res)),
            approx_mb=np.array([res[k]["approx_mb"] for k in res]),
            **cms,
        )
        print(f"Saved -> {cm_path}")
    json.dump(
        {
            "model": a.model,
            "reference_windows": int(len(chrom)),
            "chromosomes": 22,
            "embedding_arm": "reference embedding, L2-normalised per window, averaged over k windows",
            "kmer4_arm": "GRCh38 4-mer frequencies averaged over the same k windows",
            "gc_arm": "mean GC of the same k windows, one feature",
            "kmer4_plus_fam_arm": (
                "4-mer frequencies, the repeat tracks "
                f"{REPEAT_TRACKS} with their squares, and the repeat-family fractions and ages "
                "(refwin22_repeat_families.npz) side by side"
                if a.families
                else None
            ),
            "incremental_arms": (
                "emb_plus_comp: embedding and kmer4_plus_fam side by side; emb_resid_comp: embedding minus its "
                "ridge (alpha 1, standardised) prediction from kmer4_plus_fam, fitted on the training rows"
                if a.incremental
                else None
            ),
            "rows": f"{a.draws} draws per chromosome per fold, one row per draw (no people)",
            "folds": f"{N_FOLD} folds of {BLOCK}-window blocks per chromosome",
            "classifier": {
                "rf": "random forest, min_samples_leaf 5",
                "xgb": "XGBoost, hist, depth 6, learning rate 0.1, subsample 0.8, colsample_bytree 0.8",
                "lr": "multinomial logistic regression, standardised features, L2 C=1, lbfgs",
            }[a.clf],
            "n_trees": None if a.clf == "lr" else int(a.n_trees),
            "ci": "95% t interval on 5 folds (df 4)",
            "by_k": res,
        },
        open(out.with_suffix(".json"), "w"),
        indent=2,
    )
    print(f"Saved -> {out.with_suffix('.json')}")
    if not (a.confusion or part):
        plot(res, a.model, G / "summary" / f"refwin22_chrom_resolution_{tag}")


if __name__ == "__main__":
    main()
