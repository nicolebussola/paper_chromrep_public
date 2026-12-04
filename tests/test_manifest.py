"""manifest.csv is well formed and consistent with pipeline/.

* every producing_script exists;
* every output_file of a traced / hand-copied row is written somewhere in pipeline/
  (its basename, or a string / f-string in a pipeline file that builds it), or its
  name is passed on the command line in the row's args (e.g. --out <stem>);
* producer-missing rows name no producer;
* the objects known to be untraceable / hand-copied / producer-missing are marked so.
"""

import ast
import csv
import os
import re
from functools import lru_cache
from pathlib import Path

import pytest
from conftest import MANIFEST, PIPELINE, REPO

COLUMNS = [
    "object_id",
    "where_in_paper",
    "value",
    "producing_script",
    "args",
    "output_file",
    "source_key",
    "stage",
    "status",
]
STATUSES = {"traced", "producer-missing", "hand-copied", "untraceable"}
STAGES = {d.name for d in REPO.glob("[0-9]_*") if d.is_dir()} | {""}
NOT_A_FILE = {"", "stdout"}


def load():
    with open(MANIFEST, newline="") as fh:
        r = csv.DictReader(fh)
        assert r.fieldnames == COLUMNS
        return list(r)


ROWS = load()


def split(cell):
    return [x.strip() for x in cell.split(";") if x.strip()]


# -------------------------------------------------------------------- what pipeline/ can write
@lru_cache(maxsize=None)
def pipeline_patterns():
    """Literal strings and f-string regexes from every pipeline file, reduced to their last path component."""
    literals, regexes = set(), []
    texts = []
    for p in sorted(PIPELINE.glob("*.py")):
        src = p.read_text()
        texts.append(src)
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                s = n.value.rsplit("/", 1)[-1]
                if len(s) >= 6 and "\n" not in s:
                    literals.add(s)
            elif isinstance(n, ast.JoinedStr):
                parts, lit = [], 0
                for v in n.values:
                    if isinstance(v, ast.Constant):
                        parts.append(re.escape(v.value))
                        lit += len(v.value)
                    else:
                        parts.append(r"[^/]*")
                pat = "".join(parts).rsplit("/", 1)[-1]
                if lit >= 6:
                    regexes.append(re.compile(pat))
    return literals, regexes, "\n".join(texts)


def written_by_pipeline(path: str) -> bool:
    literals, regexes, text = pipeline_patterns()
    base = path.rsplit("/", 1)[-1]
    stem = base.split(".", 1)[0]
    if base in text:
        return True
    if any(rx.fullmatch(base) or rx.fullmatch(stem) for rx in regexes):
        return True
    # names assembled with .with_suffix() / .with_name(): a long literal that is the stem or its prefix
    return any(len(s) >= 10 and stem.startswith(s) for s in literals)


# -------------------------------------------------------------------- tests
def test_manifest_shape():
    assert len(ROWS) > 100
    ids = [r["object_id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate object_id"
    for r in ROWS:
        assert r["status"] in STATUSES, r
        assert r["stage"] in STAGES, r
        assert r["value"], r


def test_every_paper_figure_label_is_listed():
    """CR_PAPER_TEX = the manuscript's .tex (not shipped with the repo); labels behind % are ignored."""
    tex = Path(os.environ.get("CR_PAPER_TEX", ""))
    if not tex.is_file():
        pytest.skip("set CR_PAPER_TEX to the manuscript .tex to check its labels")
    live = "\n".join(line.split("%", 1)[0] for line in tex.read_text().splitlines())
    labels = set(re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", live))
    ids = {r["object_id"] for r in ROWS}
    assert labels <= ids, f"labels missing from manifest: {sorted(labels - ids)}"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["object_id"])
def test_producing_script_exists(row):
    for s in split(row["producing_script"]):
        assert (REPO / s).is_file(), f"{row['object_id']}: {s} does not exist"


@pytest.mark.parametrize(
    "row", [r for r in ROWS if r["status"] in ("traced", "hand-copied")], ids=lambda r: r["object_id"]
)
def test_output_is_written_by_pipeline(row):
    if row["status"] == "traced":
        assert row["producing_script"] or "paths.py" in row["args"], f"{row['object_id']}: traced but no producer"
    for f in split(row["output_file"]):
        if f in NOT_A_FILE:
            continue
        stem = f.rsplit("/", 1)[-1].split(".", 1)[0]
        assert written_by_pipeline(f) or stem in row["args"], f"{row['object_id']}: nothing in pipeline/ writes {f}"


@pytest.mark.parametrize("row", [r for r in ROWS if r["status"] == "producer-missing"], ids=lambda r: r["object_id"])
def test_producer_missing_rows_name_no_producer(row):
    assert not row["producing_script"], row


# objects not reproducible from code
KNOWN = {
    "fig:distortion_strategies": "untraceable",  # distortion_pipeline.png
    "num:patient_median_diff_0.03pp": "untraceable",
    "num:patient_median_119_positions": "untraceable",
    "num:halfloss_genos_lt1": "untraceable",
    "input:chunk_windows_22chrom": "producer-missing",
}


@pytest.mark.parametrize("oid,status", sorted(KNOWN.items()))
def test_known_gaps_are_marked(oid, status):
    row = {r["object_id"]: r for r in ROWS}.get(oid)
    assert row is not None, f"{oid} missing from manifest"
    assert row["status"] == status, f"{oid}: {row['status']} != {status}"


def test_chunk_windows_really_has_no_producer():
    _, _, text = pipeline_patterns()
    writes = re.findall(r"(?:savez\w*|open)\([^)]*chunk_windows_22chrom", text)
    assert not writes
