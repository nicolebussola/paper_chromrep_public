"""Where wrong top matches land, pooled over the seven configurations."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json

import numpy as np
from scipy.stats import pearsonr

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
REC = G / "miss_records"
CHUNK = 131072
SCATTER = {3: 0.01, 4: 0.03, 5: 0.1, 6: 0.3}  # scatter_q{k} -> share of positions permuted
CONDITIONS = (
    [f"shift_{s}" for s in (4096, 16384, 65536)]
    + [f"{t}_{L}" for t in ("keepfirst", "keeplast") for L in (126976, 114688, 65536, 4096)]
    + [f"shuf{a}_{N}" for a in ("start", "end") for N in (4096, 16384, 65536, 126976)]
    + [f"scatter_{k}" for k in SCATTER]
)
# config -> (label, last-token read-out?, sharded (tag, pool) or None for the probe route)
CONFIGS = {
    "hyena_zeroshot_mean": ("HyenaDNA mean pooling", False, None),
    "hyena_zeroshot_last": ("HyenaDNA last token", True, None),
    "caduceus_mean": ("Caduceus", False, None),
    "ntv3_mean": ("NTv3", False, None),
    "genos_mean": ("Genos mean pooling", False, ("genos", "mean")),
    "genoseod_last": ("Genos last token", True, ("genoseod", "last")),
    "jepa131k_mean": ("HyenaDNA-JEPA", False, (CP.JEPA_RETRAIN_TAG, "mean")),
}
PROBE_KINDS = ("shift", "truncation", "shuffle", "scatter")


def window_order(comp):
    """Rank of each window along its chromosome, from its start coordinate."""
    chrom, start = comp["chrom"].astype(int), comp["chunk_start"].astype(np.int64)
    order = np.zeros(len(chrom), int)
    for c in np.unique(chrom):
        idx = np.flatnonzero(chrom == c)
        order[idx[np.argsort(start[idx], kind="stable")]] = np.arange(len(idx))
    return chrom, order


def stats(rows):
    if not rows:
        return {}
    miss = sum(r["misses"] for r in rows)
    adj = sum(r["adjacent"] for r in rows)
    near = sum(r["within10"] for r in rows)
    mean_r = [r["gc_r"] for r in rows if not r["last"] and r["gc_r"] is not None]
    last_r = [r["gc_r"] for r in rows if r["last"] and r["gc_r"] is not None]
    return {
        "pairs": len(rows),
        "misses": miss,
        "adjacent": adj,
        "adjacent_pct": 100 * adj / miss,
        "within10": near,
        "within10_pct": 100 * near / miss,
        "same_chrom_pct_range": [min(r["same_pct"] for r in rows), max(r["same_pct"] for r in rows)],
        "chance_pct_range": [min(r["chance_pct"] for r in rows), max(r["chance_pct"] for r in rows)],
        "same_over_chance_median": float(np.median([r["same_pct"] / r["chance_pct"] for r in rows])),
        "gc_r_mean_pooling": [min(mean_r), max(mean_r), len(mean_r)] if mean_r else None,
        "gc_r_last_token": [min(last_r), max(last_r), len(last_r)] if last_r else None,
    }


def show(name, s):
    if not s:
        print(f"{name}: no pairs")
        return
    print(
        f"{name}: {s['misses']:,} misses across {s['pairs']} pairs | adjacent {s['adjacent']:,} "
        f"({s['adjacent_pct']:.2f}%) | within 10 windows {s['within10']:,} ({s['within10_pct']:.2f}%)"
    )
    print(
        f"    same chromosome {s['same_chrom_pct_range'][0]:.1f}-{s['same_chrom_pct_range'][1]:.1f}% vs "
        f"chance {s['chance_pct_range'][0]:.1f}-{s['chance_pct_range'][1]:.1f}% "
        f"(median {s['same_over_chance_median']:.2f}x chance)"
    )
    for lab, key in (("mean pooling", "gc_r_mean_pooling"), ("last token", "gc_r_last_token")):
        if s[key]:
            lo, hi, n = s[key]
            print(f"    GC r, {lab}: {lo:.2f}-{hi:.2f} over {n} conditions")


def canonical(key):
    """A record key's condition in the sharded naming (shift_4096, keepfirst_114688, shufend_4096, scatter_5)."""
    if key.startswith("s") and key[1:].isdigit():  # shift probe: s4096
        return f"shift_{key[1:]}"
    for probe_arm, name in (
        ("prefix", "keepfirst"),
        ("suffix", "keeplast"),
        ("start", "shufstart"),
        ("end", "shufend"),
    ):
        if key.startswith(probe_arm) and key[len(probe_arm) :].isdigit():
            return f"{name}_{key[len(probe_arm):]}"
    if key.startswith("scatter") and key[7:].isdigit():  # shuffle probe: scatter13107
        n = int(key[7:])
        for k, f in SCATTER.items():
            if int(round(f * CHUNK)) == n:
                return f"scatter_{k}"
        return None  # a fraction outside the pooled set
    return key  # already sharded naming


def export(a):
    """Per-query best matches at the last layer for every condition of every stage of each sharded run."""
    REC.mkdir(parents=True, exist_ok=True)
    for cfg, (label, _, sh) in CONFIGS.items():
        if sh is None:
            continue
        tag, pool = sh
        base = G / tag
        if not (base / "db.npz").exists():
            print(f"{label}: {base}/db.npz missing, skipped")
            continue
        E = np.load(base / "db.npz")[pool][:, -1].astype(np.float32)
        U = E / np.linalg.norm(E, axis=1, keepdims=True)
        rec, where = {"database_n": np.int64(len(U))}, {}
        for d in [base] + [G / f"{tag}{s}" for s in ("_extra", "_s30", "_blk")]:
            for c in CONDITIONS:
                f = d / f"{c}.npz"
                if c in where or not f.exists():
                    continue
                z = np.load(f)
                ok = z["ok"].astype(bool)
                Q = z[pool][ok, -1].astype(np.float32)
                Q /= np.linalg.norm(Q, axis=1, keepdims=True)
                rec[f"{c}_q"] = z["window"][ok].astype(np.int32)
                rec[f"{c}_best"] = np.concatenate(
                    [(Q[i : i + 2000] @ U.T).argmax(1) for i in range(0, len(Q), 2000)]
                ).astype(np.int32)
                where[c] = d.name
        np.savez_compressed(REC / f"{cfg}.npz", **rec)
        missing = [c for c in CONDITIONS if c not in where]
        print(
            f"{label}: {len(where)} of {len(CONDITIONS)} conditions -> miss_records/{cfg}.npz"
            + (f"; not found: {missing}" if missing else ""),
            flush=True,
        )


def records(cfg):
    """{condition: (q, best)} for one configuration, from its record file(s)."""
    files = [REC / f"{cfg}.npz"] if CONFIGS[cfg][2] is not None else [REC / f"probe_{cfg}_{k}.npz" for k in PROBE_KINDS]
    out = {}
    for f in files:
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            if k.endswith("_q") and k[:-2] + "_best" in z.files:
                c = canonical(k[:-2])
                if c in CONDITIONS:
                    out[c] = (z[k].astype(int), z[k[:-2] + "_best"].astype(int))
    return out


def pool(a):
    comp = np.load(G / "refwin22_composition.npz", allow_pickle=True)
    chrom, order = window_order(comp)
    gc = comp["gc"].astype(float)
    n_db, n_c = len(chrom), np.bincount(chrom)

    bad = [c for c in a.exclude if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"--exclude: not a pooled condition: {bad}")
    conds = [c for c in CONDITIONS if c not in a.exclude]
    rows, gaps = [], []
    for cfg, (label, last, _) in CONFIGS.items():
        rec = records(cfg)
        cells = []
        for c in conds:
            if c not in rec:
                gaps.append(f"{cfg}:{c}")
                cells.append(f"{c} --")
                continue
            q, b = rec[c]
            if q.max() >= n_db:
                raise SystemExit(f"{cfg} {c}: window index beyond the {n_db:,}-window database")
            m = q != b
            top1 = 100 * (1 - m.mean())
            cells.append(f"{c} {top1:.1f}")
            if top1 >= a.max_top1:
                continue
            qm, bm = q[m], b[m]
            same = chrom[qm] == chrom[bm]
            step = np.abs(order[bm] - order[qm])
            rows.append(
                {
                    "config": cfg,
                    "label": label,
                    "cond": c,
                    "last": last,
                    "n": int(len(q)),
                    "top1": top1,
                    "misses": int(m.sum()),
                    "adjacent": int((same & (step == 1)).sum()),
                    "within10": int((same & (step <= 10)).sum()),
                    "same_pct": 100 * float(same.mean()),
                    "chance_pct": 100 * float(((n_c[chrom[qm]] - 1) / (n_db - 1)).mean()),
                    "gc_r": float(pearsonr(gc[qm], gc[bm]).statistic) if m.sum() > 2 else None,
                }
            )
        print(f"{label}: " + " | ".join(cells), flush=True)

    if gaps:
        print(f"\n{len(gaps)} configuration-condition pairs have no records: {gaps}")
        if not a.allow_missing:
            raise SystemExit("not pooling over an incomplete set (--allow-missing to look anyway)")
    print(
        f"\nPooled: top-1 below {a.max_top1:g}%, {len(conds)} conditions x {len(CONFIGS)} configurations"
        + (f" (excluded: {' '.join(a.exclude)})" if a.exclude else "")
        + "\n"
    )
    s = stats(rows)
    show("All seven configurations", s)
    # GC r per read-out: how typical the composition match is, and what the 4,096 bp cuts do to it
    for name, last in (("mean pooling", False), ("last token", True)):
        r = [x["gc_r"] for x in rows if x["last"] == last and x["gc_r"] is not None]
        long_ = [
            x["gc_r"]
            for x in rows
            if x["last"] == last and x["gc_r"] is not None and x["cond"] not in ("keepfirst_4096", "keeplast_4096")
        ]
        if r:
            print(
                f"    GC r, {name}: median {np.median(r):.2f}, {sum(v >= 0.9 for v in r)} of {len(r)} pairs >= 0.90; "
                f"without the 4,096 bp cuts {min(long_):.2f}-{max(long_):.2f} over {len(long_)} pairs"
            )
    for cfg, (label, _, _) in CONFIGS.items():
        r = [x for x in rows if x["config"] == cfg]
        print(
            f"  {label:24s} {len(r):2d} pairs, {sum(x['misses'] for x in r):7,d} misses, "
            f"adjacent {sum(x['adjacent'] for x in r):4d}, within 10 {sum(x['within10'] for x in r):5d}"
        )
    out = CP.tagged(G / "miss_records_pooled.json")
    json.dump(
        {
            "max_top1": a.max_top1,
            "conditions": conds,
            "excluded": a.exclude,
            "missing": gaps,
            "pooled": s,
            "pairs": rows,
        },
        open(out, "w"),
        indent=1,
    )
    print(f"\nSaved -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("export", "pool"))
    ap.add_argument("--max-top1", type=float, default=50.0, help="a pair is pooled when its top-1 (%%) is below this")
    ap.add_argument("--allow-missing", action="store_true", help="pool even if some pairs have no records")
    ap.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        metavar="COND",
        help="conditions left out of the pool, e.g. shift_65536 (half the query is the next window)",
    )
    a = ap.parse_args()
    export(a) if a.mode == "export" else pool(a)


if __name__ == "__main__":
    main()
