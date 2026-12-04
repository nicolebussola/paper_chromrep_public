"""At each shift: is the top match the own window, the next one, or neither?"""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CHUNK = 131072
SIZES = [4096, 16384, 65536, 126976]
N_PATIENTS = 5
WINDOWS = G / "refwin_hyena_zeroshot_full.npz"  # database order (sharded_embed.py WINDOWS)

# (table model, pool, route, probe-file suffix or sharded tag)
CONFIGS = [
    ("hyena_zeroshot", "mean", "probe", "_zeroshot"),
    ("hyena_zeroshot", "last", "probe", "_zeroshot_lasttoken"),
    ("jepa131k", "mean", "sharded", CP.JEPA_RETRAIN_TAG),
    ("caduceus", "mean", "probe", "_caduceus"),
    ("ntv3", "mean", "probe", "_ntv3"),
    ("genos", "mean", "sharded", "genos"),
    ("genos_eod", "last", "sharded", "genoseod"),  # Genos last token at <EOD>
]


def entry(own=None, nxt=None, n=None):
    return {
        "own": None if own is None else float(own),
        "next": None if nxt is None else float(nxt),
        "n": None if n is None else int(n),
    }


def unit(X):
    X = X.astype(np.float32)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


# ---------------------------------------------------------------- probe route
def probe_arm(suf, pool, patient):
    f = G / f"shift_pair_probe{suf}{'_patient' if patient else ''}.json"
    if not f.exists():
        print(f"  missing {f.name}")
        return {}
    d = json.load(open(f))
    if str(d.get("source", "")).startswith("sharded_retrieval"):
        print(f"  refusing {f.name}: it holds {d['source']}, not this probe's run")
        return {}
    npat = d.get("n_patients", 0) or 0
    if d.get("pool") != pool or npat != (N_PATIENTS if patient else 0):
        raise SystemExit(
            f"{f.name}: pool {d.get('pool')}, n_patients {npat}; " f"expected {pool}, {N_PATIENTS if patient else 0}"
        )
    out = {}
    for sz in SIZES:
        e = d.get("shifts", {}).get(str(sz))
        if e is not None:
            out[sz] = entry(e.get("best_is_original"), e.get("best_is_next"), e.get("n"))
    return out


# ---------------------------------------------------------------- sharded route
_NEXT = None


def next_index():
    """next[i] = database index of the window one chunk to the right on i's chromosome, else -1."""
    global _NEXT
    if _NEXT is None:
        z = np.load(WINDOWS, allow_pickle=True)
        rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
        nxt = np.full(len(rc), -1, np.int64)
        for c in np.unique(rc):
            idx = np.flatnonzero(rc == c)
            pos = {int(s): i for i, s in zip(idx, rs[idx])}
            for i in idx:
                nxt[i] = pos.get(int(rs[i]) + CHUNK, -1)
        _NEXT = nxt
    return _NEXT


def own_next(win, best, what):
    nxt = next_index()[win]
    if (nxt < 0).any():
        raise SystemExit(f"{what}: {int((nxt < 0).sum())} query windows have no right-hand neighbour")
    return entry((best == win).mean(), (best == nxt).mean(), len(win))


def argmax_best(DB, Q, block=2048):
    return np.concatenate([(Q[s : s + block] @ DB.T).argmax(1) for s in range(0, len(Q), block)])


_DB = {}


def database(tag, pool):
    f = G / tag / "db.npz"
    if not f.exists():
        return None
    if (tag, pool) not in _DB:
        db = np.load(f)
        assert db["ok"].all() and np.array_equal(db["window"], np.arange(len(next_index())))
        _DB[(tag, pool)] = unit(db[pool][:, -1])
    return _DB[(tag, pool)]


def sharded_reference(tag, pool):
    out = {}
    DB = database(tag, pool)
    rec = G / "chord_records" / f"{tag}_{pool}.npz"
    rec = np.load(rec) if rec.exists() else None
    summ = G / f"sharded_retrieval_{tag}.json"
    summ = json.load(open(summ)) if summ.exists() else None
    for sz in SIZES:
        q = G / tag / f"shift_{sz}.npz"
        if DB is not None and q.exists():
            z = np.load(q)
            ok = z["ok"]
            out[sz] = own_next(z["window"][ok], argmax_best(DB, unit(z[pool][ok, -1])), f"{tag}/{q.name}")
        elif rec is not None and f"shift_{sz}_q" in rec.files:
            out[sz] = own_next(rec[f"shift_{sz}_q"], rec[f"shift_{sz}_best"], f"chord_records/{tag}_{pool} shift_{sz}")
        elif summ is not None:
            r = summ["conditions"].get(f"shift_{sz}", {}).get(f"{pool}_L{summ['readout_layer']}")
            if r is not None:
                print(f"  {tag}/{pool} shift {sz}: own from sharded_retrieval_{tag}.json, next unavailable")
                out[sz] = entry(r["top1"], None, r["n"])
    return out


def sharded_patient(tag, pool):
    out = {}
    DB = database(tag, pool)
    summ = G / f"sharded_patient_{tag}_{pool}.json"
    summ = json.load(open(summ)) if summ.exists() else None
    for sz in SIZES:
        files = sorted((G / f"{tag}_patdist").glob(f"patdist_shift_{sz}_*.npz"))
        if DB is not None and len(files) == N_PATIENTS:
            W, B = [], []
            for f in files:
                z = np.load(f)
                ok = z["ok"]
                W.append(z["window"][ok])
                B.append(argmax_best(DB, unit(z[pool][ok, -1])))
            out[sz] = own_next(np.concatenate(W), np.concatenate(B), f"{tag}_patdist shift {sz}")
        else:
            if files:
                print(f"  {tag}_patdist shift {sz}: {len(files)} of {N_PATIENTS} people present")
            r = summ["conditions"].get(f"shift_{sz}") if summ is not None else None
            if r is not None:
                print(f"  {tag}/{pool} patient shift {sz}: own from sharded_patient summary, next unavailable")
                out[sz] = entry(r["top1"], None, r["n"])
    return out


# ---------------------------------------------------------------- main
def compare(new, old_path):
    old = json.load(open(old_path))
    bad = 0
    for arm in ("reference", "patient"):
        for k in sorted(set(old.get(arm, {})) | set(new.get(arm, {}))):
            o, n = old.get(arm, {}).get(k), new.get(arm, {}).get(k)
            if o is None or n is None:
                print(f"  {arm:9s} {k:28s} only in {'new' if o is None else 'old'}")
                continue
            for f in ("own", "next", "n"):
                if o.get(f) != n.get(f) and not (
                    o.get(f) is not None and n.get(f) is not None and abs(o[f] - n[f]) < 1e-12
                ):
                    bad += 1
                    print(f"  {arm:9s} {k:28s} {f:4s} old {o.get(f)}  new {n.get(f)}")
    print(f"{bad} differing values")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(CP.tagged(G / "shift_own_next_neither.json")))
    ap.add_argument("--compare", default=None, help="print every value that differs from this JSON")
    a = ap.parse_args()

    res = {"reference": {}, "patient": {}}
    for model, pool, route, src in CONFIGS:
        print(f"{model}|{pool} ({route}: {src})")
        if route == "probe":
            arms = {"reference": probe_arm(src, pool, False), "patient": probe_arm(src, pool, True)}
        else:
            arms = {"reference": sharded_reference(src, pool), "patient": sharded_patient(src, pool)}
        for arm, vals in arms.items():
            for sz in SIZES:
                res[arm][f"{model}|{pool}|{sz}"] = vals.get(sz, entry())

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for arm in ("reference", "patient"):
        print(f"\n{arm}: top-1 own / next, %")

        def fmt(x):
            return "  null" if x is None else f"{100 * x:6.1f}"

        for k, v in res[arm].items():
            print(f"  {k:28s} {fmt(v['own'])} {fmt(v['next'])}  n={v['n']}")
    print(f"-> {out}")
    if a.compare:
        compare(res, a.compare)


if __name__ == "__main__":
    main()
