"""Gaps between the scripts and the 7-configuration paper, closed and kept as regression tests."""

import ast
import re

from conftest import PIPELINE, REPO


def _assigned_list(path, name):
    """Literal value of a module-level `name = [...]` assignment."""
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise AssertionError(f"{name} not found in {path.name}")


def test_refwin22_chrom_resolution_default_model_is_valid():
    src = (PIPELINE / "refwin22_chrom_resolution.py").read_text()
    default = re.search(r'add_argument\("--model",.*default="(\w+)"', src).group(1)
    refs_block = src[src.index("REFS = {") : src.index("}", src.index("REFS = {"))]
    assert f'"{default}"' in refs_block


def test_scatter_thresholds_cover_genos():
    keys = [m[0] for m in _assigned_list(PIPELINE / "plot_scatter_shuffle.py", "MODELS")]
    assert "genos" in keys and "genoseod_last" in keys


def test_scatter_bars_read_the_retrain_by_its_own_name():
    src = (PIPELINE / "plot_scatter_shuffle_bars.py").read_text()
    assert '"jepa131k"' in src or "JEPA_RETRAIN_TAG" in src


OLD_NAMES = re.compile(r"jepa_final|[_/]jepa[._\"']|--name jepa\b|finalbase|genos_last|genoseod_base")


def test_no_output_uses_a_name_that_is_not_a_configuration():
    """Outputs are named by the paper's configurations: no chr22 `jepa`, no Genos final base."""
    hits = []
    for p in sorted(REPO.glob("[0-9]_*/*")) + sorted((REPO / "run").glob("*")):
        if p.suffix in (".py", ".sh") and p.name != "compare_results.py":  # it reads the old results
            hits += [
                f"{p.relative_to(REPO)}:{i}: {l.strip()}"
                for i, l in enumerate(p.read_text().splitlines(), 1)
                if OLD_NAMES.search(l)
            ]
    assert not hits, "\n".join(hits)
