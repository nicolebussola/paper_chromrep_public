"""Exercise concurrent updates and retries of the shared patient table."""

import csv
import multiprocessing

# isort: off
import chromrep  # noqa: F401  puts the stage folders on sys.path
from conftest import PIPELINE
from sharded_patient_report import COLS, update_table

# isort: on


def write_model(path, model):
    row = dict.fromkeys(COLS, "")
    row.update(model=model, pooling="mean", n="10")
    update_table(path, [row], model, "mean")


def test_concurrent_patient_updates_and_retry(tmp_path):
    path = tmp_path / "patients.csv"
    context = multiprocessing.get_context("fork")
    jobs = [context.Process(target=write_model, args=(path, f"model_{i}")) for i in range(12)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(20)
        assert job.exitcode == 0
    write_model(path, "model_0")
    with path.open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 12
    assert {row["model"] for row in rows} == {f"model_{i}" for i in range(12)}


def test_failed_update_preserves_previous_table(tmp_path):
    import pytest

    path = tmp_path / "patients.csv"
    write_model(path, "genos")
    original = path.read_bytes()
    with pytest.raises(ValueError):
        update_table(path, [{"unexpected_column": 1}], "jepa", "mean")
    assert path.read_bytes() == original


def test_scatter_step_uses_explicit_verification_input():
    step = (PIPELINE / "scatter_blast.py").with_name("02_scatter_queries.sh").read_text()
    assert '--embedding-json "${SRC}"' in step
    assert "JEPA_JSON" not in step
