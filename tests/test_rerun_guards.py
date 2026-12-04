"""Guards against stale or broken inputs: BLAST FASTA reuse, probe cross-validation, report provenance."""

import json

import numpy as np

# isort: off
import chromrep  # noqa: F401  puts the stage folders on sys.path
from chromrep import paths as CP
import bench_report
import build_refwin_blastdb as blastdb
from bench_probe import probe

# isort: on


def test_blast_fasta_reused_only_for_the_same_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(blastdb, "FA", tmp_path / "refwin.fa")
    chrom, start = np.array([2, 1, 1]), np.array([1, 131073, 1])
    order = [i for c in np.unique(chrom) for i in np.flatnonzero(chrom == c)]
    blastdb.FA.write_text("".join(f">w{i} chr{chrom[i]}:{start[i]}-{start[i] + 131071}\nACGT\n" for i in order))
    assert blastdb.headers_match(chrom, start)
    assert not blastdb.headers_match(chrom, start + 1)
    assert not blastdb.headers_match(np.r_[chrom, 2], np.r_[start, 262145])
    assert not blastdb.headers_match(chrom[:2], start[:2])


def test_probe_scales_within_each_fold():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3)) * [1, 100, 0.01]
    y = (X[:, 0] + rng.normal(size=120) > 0).astype(int)
    _, r = probe(X[:90], y[:90], X[90:], y[90:], rng)
    assert r["C"] in (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    assert 0.5 < r["cv_auroc"] <= 1.0 and 0.5 < r["auroc"] <= 1.0


def test_incremental_helpers():
    """resid_on leaves no linear trace of composition on the training rows; paired_gain is ~0 for one predictor."""
    from bench_probe import paired_gain, resid_on

    rng = np.random.default_rng(1)
    C = rng.normal(size=(200, 4))
    E = C @ rng.normal(size=(4, 6)) + 0.1 * rng.normal(size=(200, 6))
    tr = np.arange(200) < 150
    R = resid_on(C, E, tr)
    beta = np.linalg.lstsq(np.c_[np.ones(150), C[tr]], R[tr], rcond=None)[0][1:]
    assert np.abs(beta).max() < 0.05  # ridge (alpha 1) shrinks, so a trace of ~1-2% stays
    y = (rng.random(50) > 0.5).astype(int)
    p = rng.random(50)
    g = paired_gain(y, p, p, rng)
    assert g["auroc_gain"] == 0 and g["ci95"] == [0.0, 0.0] and g["p_one_sided"] == 1.0


def _task(tmp, task, inputs, n_b):
    np.savez(
        CP.BENCH / f"{task}.npz",
        inputs=inputs,
        pos_seq=np.array(["ACGT" * 75] * 4, object),
        pos_split=np.array(["train", "train", "test", "test"]),
        A_seq=np.array(["ACGT" * 75] * 4, object),
        A_split=np.array(["train", "train", "test", "test"]),
        B_seq=np.array(["ACGT" * 75] * n_b, object),
        B_split=np.array(["train", "test"][:n_b]),
        B_pos_index=np.arange(n_b),
    )


def test_report_leaves_out_stale_probes_and_counts_empty_sets(monkeypatch, capsys):
    tasks = list(bench_report.TASKS)[:2]
    monkeypatch.setattr(bench_report, "TASKS", {t: None for t in tasks})
    monkeypatch.setattr("sys.argv", ["bench_report.py"])
    CP.BENCH.mkdir(parents=True, exist_ok=True)
    (bench_report.G / "bench").mkdir(parents=True, exist_ok=True)
    arm = {"auroc": 0.7, "auroc_ci95": [0.6, 0.8], "mcc": 0.1, "cv_auroc": 0.7}
    arms = {k: dict(arm) for k in ("comp:gc", "comp:gc_cpg_rep", "comp:kmer1-4", "emb:genos")}
    for t, made_from, n_b in zip(tasks, ("current", "old"), (2, 0)):
        _task(CP.BENCH, t, "current", n_b)
        res = {"inputs": made_from, "A": arms, "B": arms if n_b else {"skipped": "a split lacks one class"}}
        CP.tagged(bench_report.G / "bench" / f"probe_{t}.json").write_text(json.dumps(res))
    bench_report.main()
    out = capsys.readouterr().out
    assert f"{tasks[1]}: probe_{tasks[1]}.json was made from other inputs" in out
    tables = CP.tagged(bench_report.G / "bench" / "bench_tables.csv").read_text().splitlines()
    assert all(r.startswith(tasks[0]) for r in tables[1:]) and len(tables) == 3
    counts = CP.tagged(bench_report.G / "bench" / "bench_counts.csv").read_text().splitlines()
    assert counts[2].split(",")[11:16] == ["0", "0", "", "", ""]  # task 2: set B empty
