"""run/compare_results.py: what counts as a difference."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "run"))
from compare_results import compare  # noqa: E402


def test_nan_against_a_number_differs(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": float("nan"), "y": 1.0}))
    b.write_text(json.dumps({"x": 0.5, "y": 1.0}))
    assert compare(a, b, 1e-6, 1e-9).n_diff == 1
    b.write_text(json.dumps({"x": float("nan"), "y": 1.0}))
    assert compare(a, b, 1e-6, 1e-9).n_diff == 0


def test_inf_in_arrays(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, v=np.array([np.inf, 1.0, np.nan]))
    np.savez(b, v=np.array([np.inf, 1.0, np.nan]))
    assert compare(a, b, 1e-6, 1e-9).n_diff == 0
    np.savez(b, v=np.array([2.0, 1.0, np.nan]))
    assert compare(a, b, 1e-6, 1e-9).n_diff == 1
    for orig in (np.nan, np.inf, -np.inf):
        np.savez(a, v=np.array([0.8]))
        np.savez(b, v=np.array([orig]))
        assert compare(a, b, 1e-6, 1e-9).n_diff == 1
        assert compare(b, a, 1e-6, 1e-9).n_diff == 1


def test_dropped_field_fails_unless_allowed(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir(), old.mkdir()
    (new / "r.json").write_text(json.dumps({"auroc": 0.7}))
    (old / "r.json").write_text(json.dumps({"auroc": 0.7, "mcc": 0.3}))
    run = [sys.executable, str(REPO / "run/compare_results.py"), str(new), str(old), "--skip"]
    assert subprocess.run(run, capture_output=True).returncode == 1
    assert subprocess.run(run[:4] + ["--allow-dropped"] + run[4:], capture_output=True).returncode == 0
