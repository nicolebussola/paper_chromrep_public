"""`python pipeline/<x>.py --help` exits 0 for every argparse script whose third-party imports are installed.

Run in a subprocess with every CR_* root in a temp dir, so a script that does work
before parsing arguments can neither read real data nor write outside the temp dir.
Scripts without argparse are skipped: for them `--help` is not a help flag, it runs
the script (README, "Running a script by hand").
"""

import importlib.util
import re

import pytest
from conftest import PIPELINE_SCRIPTS, THIRD_PARTY, imported_modules, run_script, uses_argparse

# (script name) -> reason, for argparse scripts known to fail --help for a reason other than a missing package
KNOWN_HELP_FAILURES: dict[str, str] = {}


def _missing_packages(path):
    return sorted(
        {
            m
            for m, _, rel in imported_modules(path)
            if not rel and m in THIRD_PARTY and importlib.util.find_spec(m) is None
        }
    )


@pytest.mark.slow
@pytest.mark.parametrize("path", PIPELINE_SCRIPTS, ids=lambda p: p.name)
def test_help(path, tmp_path):
    if not uses_argparse(path):
        pytest.skip("no argparse: --help would run the script, not print usage")
    if path.name in KNOWN_HELP_FAILURES:
        pytest.xfail(KNOWN_HELP_FAILURES[path.name])
    r = run_script(path, ["--help"], tmp_path, timeout=300)
    if r.returncode != 0:
        m = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", r.stderr)
        if m and m.group(1).split(".")[0] in THIRD_PARTY:
            pytest.skip(f"optional dependency not installed: {m.group(1)}")
        missing = _missing_packages(path)
        if missing:
            pytest.skip(f"optional dependency not installed: {', '.join(missing)}")
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stderr[-2000:]}"
    assert "usage" in r.stdout.lower()
    # --help must not have produced any output file
    out = tmp_path / "out"
    written = [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    assert not written, f"--help wrote files: {written}"
