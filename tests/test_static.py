"""Static checks on pipeline/: compiles, no hard-coded cluster paths, local imports resolve."""

import re
import sys

import pytest
from conftest import CHROMREP, PIPELINE, PIPELINE_SCRIPTS, REPO, RUN, SETUP, STEP_SCRIPTS, THIRD_PARTY, imported_modules

ALL_PY = PIPELINE_SCRIPTS + sorted(CHROMREP.glob("*.py"))


def test_pipeline_is_not_empty():
    assert len(PIPELINE_SCRIPTS) >= 40


@pytest.mark.parametrize("path", ALL_PY, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_compiles(path):
    # compile() rather than py_compile: nothing is written to __pycache__
    compile(path.read_text(), str(path), "exec", dont_inherit=True)


FORBIDDEN = ("/Users/", "/sc/arion", "/hpc")
# results built from the project (input) root instead of CP.RESULTS
FROM_PROJECT = re.compile(
    r"""(?:\bP|\bPROJECT|CP\.PROJECT|\bPROJ)\s*/\s*f?["']results(?:/geometry)?\b"""
    r"""|project\(\s*["']results"""
    r"""|PROJECT\.joinpath\(\s*["']results"""
)


@pytest.mark.parametrize("path", PIPELINE_SCRIPTS, ids=lambda p: p.name)
def test_no_cluster_paths(path):
    text = path.read_text()
    hits = [(i, s) for s in FORBIDDEN for i, line in enumerate(text.splitlines(), 1) if s in line]
    assert not hits, f"hard-coded path(s) in {path.name}: {hits}"


@pytest.mark.parametrize("path", PIPELINE_SCRIPTS, ids=lambda p: p.name)
def test_results_not_built_from_project_root(path):
    hits = [(i, line.strip()) for i, line in enumerate(path.read_text().splitlines(), 1) if FROM_PROJECT.search(line)]
    assert not hits, f"{path.name} builds results/ from the project root: {hits}"


def test_cluster_defaults_only_in_paths_py():
    """chromrep/paths.py is the one file allowed to hold cluster defaults."""
    offenders = []
    for p in CHROMREP.glob("*.py"):
        if p.name == "paths.py":
            continue
        for s in FORBIDDEN:
            if s in p.read_text():
                offenders.append((p.name, s))
    assert not offenders


def _resolves(name: str) -> bool:
    return any(
        p.exists()
        for p in (
            PIPELINE / f"{name}.py",
            PIPELINE / name / "__init__.py",
            REPO / name / "__init__.py",  # chromrep
            SETUP / f"{name}.py",
        )
    )


@pytest.mark.parametrize("path", PIPELINE_SCRIPTS, ids=lambda p: p.name)
def test_local_imports_resolve(path):
    bad = []
    for mod, line, rel in imported_modules(path):
        if rel:
            bad.append((mod, line, "relative import in a script"))
            continue
        if mod in sys.stdlib_module_names or mod in THIRD_PARTY or mod == "__future__":
            continue
        if not _resolves(mod):
            bad.append((mod, line, "not in pipeline/, chromrep/ or setup/"))
    assert not bad, f"{path.name}: {bad}"


def test_bootstrap_header_everywhere():
    """Each script inserts the repo root and imports chromrep.paths (the bootstrap line)."""
    missing = [p.name for p in PIPELINE_SCRIPTS if "from chromrep import paths as CP" not in p.read_text()]
    assert not missing, missing


def test_every_step_can_find_common_sh():
    """Every step sources run/common.sh, and common.sh sources lib_tables.sh."""
    assert (RUN / "common.sh").is_file() and (RUN / "lib_tables.sh").is_file()
    assert len(STEP_SCRIPTS) >= 30
    for f in STEP_SCRIPTS:
        assert "/run/common.sh" in f.read_text(), f.name


def test_every_step_in_pipeline_sh_exists():
    """Every step pipeline.sh lists is a file, and every step file is listed."""
    import re

    listed = set(re.findall(r"\|\$\{d\}/([0-9]{2}_[a-z0-9_]+\.sh)\|", (RUN / "pipeline.sh").read_text()))
    on_disk = {f.name for f in STEP_SCRIPTS}
    assert listed == on_disk, (sorted(listed - on_disk), sorted(on_disk - listed))
