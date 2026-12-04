"""Shared fixtures for the paper_chromrep test suite.

Isolation rules every test follows:
  * no real data is read: CR_PROJECT and CR_MODELS point at empty temp dirs;
  * nothing is written outside temp dirs: CR_OUT points at a temp dir, bytecode
    writing is disabled (in-process and in every subprocess), and scripts run
    with a temp cwd.

The environment variables are set here, at import time, before any test module
can import `chromrep.paths` (which creates the OUT tree on import).
"""

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parent.parent
CHROMREP = REPO / "chromrep"
SETUP = REPO / "setup"
MANIFEST = REPO / "manifest.csv"
RUN = REPO / "run"
STAGE_DIRS = sorted(d for d in REPO.glob("[0-9]_*") if d.is_dir())
PIPELINE_SCRIPTS = sorted(p for d in STAGE_DIRS for p in d.glob("*.py"))
STEP_SCRIPTS = sorted(p for d in STAGE_DIRS for p in d.glob("*.sh"))


class _Scripts:
    """`PIPELINE / "x.py"`: the script of that name in whichever stage folder holds it."""

    def __truediv__(self, name):
        for d in STAGE_DIRS:
            if (d / name).exists():
                return d / name
        return STAGE_DIRS[0] / name

    def glob(self, pattern):
        return sorted(p for d in STAGE_DIRS for p in d.glob(pattern))


PIPELINE = _Scripts()

# third-party packages the pipeline imports; anything else must resolve locally
THIRD_PARTY = {
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "pandas",
    "joblib",
    "torch",
    "transformers",
    "pyfaidx",
    "umap",
    "xgboost",
}

_SESSION_TMP = Path(tempfile.mkdtemp(prefix="chromrep_tests_"))
_ISOLATED = {
    "CR_PROJECT": str(_SESSION_TMP / "project"),  # empty: no raw input can be found
    "CR_MODELS": str(_SESSION_TMP / "models"),
    "CR_OUT": str(_SESSION_TMP / "out"),
    "CR_JEPA_RETRAIN": str(_SESSION_TMP / "models" / "hyenadna-jepa-131k"),
}
for _d in ("project", "models"):
    (_SESSION_TMP / _d).mkdir(parents=True, exist_ok=True)
os.environ.update(_ISOLATED)
sys.path.insert(0, str(REPO))


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_SESSION_TMP, ignore_errors=True)


def isolated_env(tmp: Path, **extra) -> dict:
    """Environment for a pipeline subprocess: every CR_* root under `tmp`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CR_")}
    for d in ("project", "models", "out"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "CR_PROJECT": str(tmp / "project"),
            "CR_MODELS": str(tmp / "models"),
            "CR_OUT": str(tmp / "out"),
            "CR_JEPA_RETRAIN": str(tmp / "models" / "hyenadna-jepa-131k"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp / "mpl"),
            "NUMBA_CACHE_DIR": str(tmp / "numba"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "LOKY_MAX_CPU_COUNT": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run_script(script: Path, args, tmp: Path, timeout=300, **env_extra) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=tmp,
        env=isolated_env(tmp, **env_extra),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def imported_modules(path: Path):
    """(top-level module name, lineno, is_relative) for every import statement anywhere in the file."""
    for n in ast.walk(parse(path)):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name.split(".")[0], n.lineno, False
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                yield (n.module or "").split(".")[0], n.lineno, True
            elif n.module:
                yield n.module.split(".")[0], n.lineno, False


def uses_argparse(path: Path) -> bool:
    return any(m == "argparse" for m, _, _ in imported_modules(path))


@pytest.fixture
def out_tmp(tmp_path):
    return tmp_path
