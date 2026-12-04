"""End-to-end runs of three pure numpy / stdlib pipeline scripts on tiny synthetic inputs.

Inputs are written under a temp CR_OUT (results/), exactly where the
scripts look for upstream outputs; the scripts are run unmodified.
"""

import csv
import json

import numpy as np
import pytest
from conftest import PIPELINE, run_script

pytestmark = pytest.mark.slow


def results(tmp):
    g = tmp / "out" / "results"
    g.mkdir(parents=True, exist_ok=True)
    return g


# ---------------------------------------------------------------- refwin22_self_retrieval.py
def test_refwin22_self_retrieval(tmp_path):
    g = results(tmp_path)
    rng = np.random.default_rng(0)
    n, d = 40, 16
    chrom = np.repeat(np.arange(1, 5), n // 4)
    E = rng.normal(size=(n, d)).astype(np.float32)
    np.savez(g / "refwin_hyena_zeroshot_full.npz", emb=E, chrom=chrom)
    T = E.copy()
    T[7] = T[3] * 2.0  # same direction after L2 normalisation -> an exact tie, as Caduceus has
    np.savez(g / "refwin_caduceus_full.npz", emb=T, chrom=chrom)

    r = run_script(PIPELINE / "refwin22_self_retrieval.py", ["--block", "7"], tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads((g / "refwin22_self_retrieval.json").read_text())
    assert res["database_windows"] == n
    z = res["zeroshot"]
    assert z["top1"] == 1.0 and z["n_errors"] == 0 and z["n_margin_zero"] == 0
    assert z["margin"]["min"] > 0 and z["same_chromosome"] == 1.0
    c = res["caduceus"]
    assert c["n_margin_zero"] == 2 and c["n_margin_negative"] == 0
    assert c["margin"]["min"] == pytest.approx(0.0, abs=1e-6)
    # configurations without a database file are skipped, not invented
    for k in ("zeroshot_last", "jepa131k", "ntv3", "genos", "genos_eod"):
        assert k not in res
        if k != "genos_eod":
            assert f"{k}:" in r.stdout


# ---------------------------------------------------------------- confusion_gc_locality.py
CONF_MODELS = ["zeroshot", "caduceus", "ntv3", "genos", "jepa131k", "zeroshot_last", "genos_eod"]


def test_confusion_gc_locality(tmp_path):
    g = results(tmp_path)
    rng = np.random.default_rng(1)
    classes = np.arange(1, 7)
    nc, folds, ks = len(classes), 5, ["1", "8", "all"]
    # composition: GC rises with chromosome number, so GC rank == chromosome order
    chrom = np.repeat(classes, 10)
    gc = 0.35 + 0.02 * chrom + rng.normal(0, 1e-3, len(chrom))
    np.savez(g / "refwin22_composition.npz", chrom=chrom, gc=gc)

    def conf():
        C = rng.integers(0, 5, size=(folds, nc, nc))
        C[:, np.arange(nc), np.arange(nc)] += 20
        return C

    comp_ref = {k: conf() for k in ks}
    for m in CONF_MODELS:
        d = {"classes": classes}
        for k in ks:
            d[f"embedding__{k}"] = comp_ref[k] if m == "ntv3" else conf()
            if m == "zeroshot":
                d[f"kmer4_plus_fam__{k}"] = comp_ref[k]
                d[f"kmer4__{k}"] = conf()
                d[f"gc_only__{k}"] = conf()
        np.savez(g / f"refwin22_chrom_confusion_{m}_lr.npz", **d)

    r = run_script(PIPELINE / "confusion_gc_locality.py", ["--clf", "lr"], tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads((g / "confusion_gc_locality_lr.json").read_text())
    assert res["clf"] == "lr" and res["radius"] == 3
    assert res["chromosomes"] == classes.tolist()
    assert set(res["by_k"]) == set(ks)
    for k in ks:
        rows = res["by_k"][k]
        assert set(rows) == {
            "GC only",
            "4-mers",
            "4-mers + repeats",
            "HyenaDNA",
            "Caduceus",
            "NTv3",
            "Genos",
            "HyenaDNA-JEPA",
            "HyenaDNA last token",
            "Genos last token",
        }
        # an arm compared with itself has r = 1; NTv3 was given the composition matrices
        assert rows["4-mers + repeats"]["same_errors_as_composition_r"] == pytest.approx(1.0)
        assert rows["NTv3"]["same_errors_as_composition_r"] == pytest.approx(1.0)
        C = comp_ref[k].sum(0)
        assert rows["NTv3"]["accuracy"] == pytest.approx(np.trace(C) / C.sum())
        for v in rows.values():
            assert 0.0 <= v["gc_near_errors"] <= 1.0 and 0.0 <= v["gc_near_chance"] <= 1.0


# ---------------------------------------------------------------- sharded_to_manip_csv.py
def test_sharded_to_manip_csv(tmp_path):
    g = results(tmp_path)
    cond = {
        "shift_4096": {
            "mean_L12": {"n": 2200, "top1": 0.906, "rank_true_median": 0.0, "misses_same_chrom": 0.05},
            "last_L12": {"n": 2200, "top1": 0.0005, "rank_true_median": 8088.0, "misses_same_chrom": 0.04},
        },
        "keeplast_114688": {"last_L12": {"n": 2200, "top1": 0.8809, "rank_true_median": 0.0}},
        "scatter_4": {"last_L12": {"n": 2200, "top1": 0.2982, "rank_true_median": 464.5}},  # not a figure condition
    }
    (g / "sharded_retrieval_genos.json").write_text(
        json.dumps({"tag": "genos", "readout_layer": 12, "conditions": cond})
    )
    out = tmp_path / "out" / "results" / "manip.csv"
    r = run_script(
        PIPELINE / "sharded_to_manip_csv.py",
        ["--runs", "genos:genos:mean", "genos:genos_last:last", "--out", str(out)],
        tmp_path,
    )
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 3
    by = {(x["model"], x["arm"], x["size_bp"]): x for x in rows}
    m = by[("genos", "shift", "4096")]
    assert m["pooling"] == "mean" and float(m["emb_best_is_original"]) == pytest.approx(0.906)
    assert float(m["intact_fraction"]) == pytest.approx((131072 - 4096) / 131072, abs=1e-6)
    assert float(m["emb_best_on_same_chromosome"]) == pytest.approx(0.906 + 0.094 * 0.05)
    t = by[("genos_last", "keep_last", "114688")]
    assert t["distortion"] == "truncation" and float(t["intact_fraction"]) == pytest.approx(114688 / 131072, abs=1e-6)
    assert float(t["emb_best_on_same_chromosome"]) == pytest.approx(0.8809)  # no misses_same_chrom -> 0
    assert ("genos_last", "shift", "4096") in by
