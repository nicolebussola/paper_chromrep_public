"""chromrep.paths / chromrep.configs resolve as documented, with defaults and with CR_* overrides.

Each case runs in a fresh interpreter, because paths.py reads the environment once at import.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import REPO, isolated_env

DUMP = r"""
import json, pathlib, sys
if {no_mkdir}:
    pathlib.Path.mkdir = lambda *a, **k: None      # defaults would point OUT into the repo: create nothing
sys.path.insert(0, {repo!r})
from chromrep import paths as P, configs as C
names = ["REPO", "PROJECT", "OUT", "MODELS", "FASTA", "HAPS", "WINDOWS_22CHROM", "RESULTS", "FIGURES",
         "BLAST_WORK", "BLAST_WORK_PATIENT",
         "TANDEM_TRACK", "WINDOW_TRACKS", "REFWIN_INDEX", "JEPA_RETRAIN", "JEPA_RETRAIN_TAG",
         "HYENA_ZEROSHOT", "GENOS", "CADUCEUS"]
d = {{n: str(getattr(P, n)) for n in names}}
d["configs"] = {{c["key"]: {{"refwin": c["refwin"], "sharded_tag": c["sharded_tag"], "checkpoint": c["checkpoint"]}}
                for c in C.CONFIGS}}
d["embedding_sets"] = [(k, str(p)) for k, p, *_ in C.EMBEDDING_SETS]
print(json.dumps(d))
"""


def dump(tmp: Path, no_mkdir=False, drop=(), **env):
    e = isolated_env(tmp, **env)
    for k in drop:
        e.pop(k, None)
    r = subprocess.run(
        [sys.executable, "-c", DUMP.format(repo=str(REPO), no_mkdir=no_mkdir)],
        cwd=tmp,
        env=e,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_defaults(tmp_path):
    d = dump(tmp_path, no_mkdir=True, drop=("CR_PROJECT", "CR_OUT", "CR_MODELS", "CR_JEPA_RETRAIN"))
    repo = REPO
    assert d["REPO"] == str(repo)
    assert d["PROJECT"] == str(repo.parent)
    assert d["OUT"] == str(repo / "outputs")
    assert d["MODELS"] == str(repo.parent.parent)
    assert d["RESULTS"] == str(repo / "outputs/results")
    assert d["FIGURES"] == str(repo / "outputs/figures")
    assert d["FASTA"] == str(repo.parent / "fasta")
    assert d["WINDOWS_22CHROM"] == str(repo.parent / "data/ml/multichr/allsnp/chunk_windows_22chrom.npz")
    assert d["JEPA_RETRAIN_TAG"] == "jepa131k_s4000_all"
    assert d["JEPA_RETRAIN"] == str(repo.parent.parent / "hyenadna-jepa-131k")
    assert d["configs"]["jepa131k"]["refwin"] == "refwin_jepa131k_s4000_all_full.npz"


def test_overrides(tmp_path):
    proj, out, models = tmp_path / "P", tmp_path / "O", tmp_path / "M"
    proj.mkdir()
    d = dump(tmp_path, CR_PROJECT=proj, CR_OUT=out, CR_MODELS=models, drop=("CR_JEPA_RETRAIN",))
    assert d["PROJECT"] == str(proj) and d["OUT"] == str(out) and d["MODELS"] == str(models)
    # inputs under PROJECT, outputs under OUT, checkpoints under MODELS
    assert d["FASTA"] == str(proj / "fasta")
    assert d["HAPS"] == str(proj / "haplotype_sequences_all")
    assert d["WINDOWS_22CHROM"] == str(proj / "data/ml/multichr/allsnp/chunk_windows_22chrom.npz")
    assert d["CADUCEUS"] == str(proj / "checkpoints/caduceus_ps_131k_local")
    for k, sub in (
        ("RESULTS", "results"),
        ("FIGURES", "figures"),
        ("BLAST_WORK", "data/blast22"),
        ("BLAST_WORK_PATIENT", "data/blast22_patient"),
        ("WINDOW_TRACKS", "data/ml/multichr/allsnp/window_tracks_22chr.npz"),
    ):
        assert d[k] == str(out / sub), k
    assert d["TANDEM_TRACK"] == str(out / "data/ml/multichr/allsnp/window_tandem_repeats.npz")
    assert d["REFWIN_INDEX"] == str(out / "results/refwin_hyena_zeroshot_full.npz")
    assert d["HYENA_ZEROSHOT"] == str(models / "hyenadna-medium-160k-seqlen-hf")
    assert d["GENOS"] == str(models / "genos-1.2b")
    # the JEPA retrain is a checkpoint folder under MODELS; its results keep the run's tag
    assert d["JEPA_RETRAIN"] == str(models / "hyenadna-jepa-131k")
    assert d["configs"]["jepa131k"]["checkpoint"] == str(models / "hyenadna-jepa-131k")
    assert d["configs"]["jepa131k"]["sharded_tag"] == "jepa131k_s4000_all"
    assert dict(d["embedding_sets"])["jepa131k"] == str(out / "results/refwin_jepa131k_s4000_all_full.npz")
    # import creates the OUT tree and nothing under PROJECT
    assert (out / "results").is_dir() and (out / "figures").is_dir()
    assert list(proj.iterdir()) == []
    assert not models.exists()


def test_jepa_retrain_dir_override(tmp_path):
    d = dump(tmp_path, CR_JEPA_RETRAIN=tmp_path / "R")
    assert d["JEPA_RETRAIN"] == str(tmp_path / "R")


def test_configs_shape(tmp_path):
    d = dump(tmp_path)
    assert list(d["configs"]) == ["zeroshot", "zeroshot_last", "jepa131k", "caduceus", "ntv3", "genos", "genos_eod"]
    # EMBEDDING_SETS: the six configurations, then Genos last token (at <EOD>)
    keys = [k for k, _ in d["embedding_sets"]]
    assert keys[:6] == ["zeroshot", "zeroshot_last", "jepa131k", "caduceus", "ntv3", "genos"]
    assert set(keys) <= set(d["configs"])
    # every EMBEDDING_SETS database is the same file CONFIGS names for that key
    for k, p in d["embedding_sets"]:
        assert p.endswith("/" + d["configs"][k]["refwin"]), k


def test_module_report_runs(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "chromrep.paths"],
        cwd=REPO,
        env=isolated_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert "JEPA_RETRAIN_TAG" in r.stdout and str(tmp_path / "out") in r.stdout


def test_tagged_suffix(tmp_path):
    """CR_SUFFIX goes before a known extension, after an extension-less stem; unset = identity."""
    code = (
        "from chromrep import paths as CP; " "print(CP.tagged('a/b.json'), CP.tagged('a/fig_x'), CP.tagged('a/t.tex'))"
    )
    env = {**os.environ, "CR_OUT": str(tmp_path / "out"), "CR_SUFFIX": "_7cfg"}
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["a/b_7cfg.json", "a/fig_x_7cfg", "a/t_7cfg.tex"]
    env.pop("CR_SUFFIX")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.stdout.split() == ["a/b.json", "a/fig_x", "a/t.tex"]
