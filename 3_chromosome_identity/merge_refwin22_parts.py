"""Fold the classifier's part runs into a model's full run."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import shutil

import numpy as np

from chromrep import paths as CP

G = CP.RESULTS


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--clf", choices=("rf", "xgb", "lr"), default="lr")
    a = a.parse_args()
    tag = a.model + ("" if a.clf == "rf" else f"_{a.clf}")
    jpath = G / f"refwin22_chrom_resolution_{tag}_cm.json"
    npath = G / f"refwin22_chrom_confusion_{tag}.npz"
    parts = sorted((G / "refwin22_parts").glob(f"{tag}__k*.json"))
    if not parts:
        raise SystemExit(f"no parts for {tag}")
    plain = G / f"refwin22_chrom_resolution_{tag}.json"
    others = [plain] if plain.exists() else []
    for p in [jpath, npath] + others:
        if not p.with_name(p.name + ".bak").exists():
            shutil.copy2(p, p.with_name(p.name + ".bak"))

    full = json.load(open(jpath))
    cm = dict(np.load(npath, allow_pickle=True))
    added = []
    for p in parts:
        pj = json.load(open(p))["by_k"]
        pz = np.load(p.with_suffix(".npz"), allow_pickle=True)
        for k, row in pj.items():
            if row["n_windows_mean"] != full["by_k"][k]["n_windows_mean"]:
                raise SystemExit(f"{p.name}: k={k} drew different windows from the full run")
            for arm, v in row.items():
                if not isinstance(v, dict):
                    continue
                if arm in full["by_k"][k] and "_plus_" not in arm and "_resid" not in arm:
                    d = np.abs(np.array(v["folds"]) - np.array(full["by_k"][k][arm]["folds"])).max()
                    print(f"  {p.name}: k={k} {arm} reproduces the full run to {d:.4f} MCC")
                full["by_k"][k][arm] = v
                cm[f"{arm}__{k}"] = pz[f"{arm}__{k}"]
                added.append((k, arm))
    arms = list(dict.fromkeys(list(cm["arms"]) + [arm for _, arm in added]))
    cm["arms"] = np.array(arms)
    json.dump(full, open(jpath, "w"), indent=2)
    np.savez_compressed(npath, **cm)
    for p in others:
        o = json.load(open(p))
        for k, arm in added:
            if o["by_k"][k]["n_windows_mean"] != full["by_k"][k]["n_windows_mean"]:
                raise SystemExit(f"{p.name}: k={k} drew different windows from {jpath.name}")
            o["by_k"][k][arm] = full["by_k"][k][arm]
        json.dump(o, open(p, "w"), indent=2)
        print(f"  also merged into {p.name}")
    ks = sorted({k for k, _ in added}, key=lambda k: (k == "all", int(k) if k != "all" else 0))
    missing = [k for k in full["by_k"] if k not in ks]
    print(
        f"{tag}: merged {len(parts)} parts, arms {sorted({x for _, x in added})} at k {ks}"
        + (f"; NOT yet at k {missing}" if missing else "")
        + f" -> {jpath.name}, {npath.name}"
    )


if __name__ == "__main__":
    main()
