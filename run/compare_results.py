"""Compare a rerun's results directory with the original one, file by file and number by number."""

import argparse
import csv
import fnmatch
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
EXTS = {".json", ".csv", ".npz", ".tex", ".txt"}
SKIP = ["provenance/*", "*/shard*.npz", "hapcache/*", "*.log"]
IGNORE_KEYS = re.compile(
    r"(^|_)(time|elapsed|seconds|date|host|path|dir|file|ckpt|checkpoint|out|log|cmd|argv)(_|$)", re.I
)
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
# older result names for some configurations: old -> new
RENAMES = [
    (re.compile(r"(?<![A-Za-z0-9-])jepa_final(?![A-Za-z0-9])"), "jepa131k"),
    (re.compile(r"(?<![A-Za-z0-9-])jepa(?![A-Za-z0-9-])"), "jepa131k"),
]
OLD_PATHS = [("jepa", re.compile(r"jepa131k(?!_s4000)")), ("jepa_final", re.compile(r"jepa131k(?!_s4000)"))]


def renamed(x):
    """An original string, with its configuration names as the rerun writes them."""
    if isinstance(x, str):
        for rx, new in RENAMES:
            x = rx.sub(new, x)
    return x


def original_of(rel, original):
    """The original file of a rerun path: the same name, else the name under an old configuration name."""
    for cand in [rel] + [rx.sub(old, rel) for old, rx in OLD_PATHS]:
        if (original / cand).exists():
            return original / cand
    return None


class Diff:
    def __init__(self):
        self.n = 0  # numbers compared
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.n_diff = 0  # numbers outside tolerance
        self.text = []  # non-numeric mismatches
        self.dropped = []  # fields or rows only the original has: outputs no longer written
        self.where = []  # first few locations outside tolerance

    def num(self, a, b, loc, rtol, atol):
        self.n += 1
        if a == b or (math.isnan(a) and math.isnan(b)):
            return
        if not (math.isfinite(a) and math.isfinite(b)):  # NaN or inf on one side only
            self.n_diff += 1
            self.max_abs = self.max_rel = math.inf
            if len(self.where) < 5:
                self.where.append(f"{loc}: {b!r} -> {a!r}")
            return
        d = abs(a - b)
        r = d / max(abs(a), abs(b), 1e-300)
        self.max_abs, self.max_rel = max(self.max_abs, d), max(self.max_rel, r if d else 0.0)
        if d > atol + rtol * abs(b):
            self.n_diff += 1
            if len(self.where) < 5:
                self.where.append(f"{loc}: {b!r} -> {a!r}")

    def array(self, a, b, loc, rtol, atol):
        if a.shape != b.shape:
            self.text.append(f"{loc}: shape {b.shape} -> {a.shape}")
            return
        if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
            a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
            same = (a64 == b64) | (np.isnan(a64) & np.isnan(b64))
            fin = np.isfinite(a64) & np.isfinite(b64)
            odd = ~same & ~fin  # NaN or inf on one side only, or infinities of opposite sign
            d = np.where(same | ~fin, 0.0, np.abs(a64 - b64))
            self.n += d.size
            if d.size:
                den = np.maximum(np.maximum(np.abs(a64), np.abs(b64)), 1e-300)
                self.max_abs = max(self.max_abs, math.inf if odd.any() else float(d.max()))
                self.max_rel = max(self.max_rel, math.inf if odd.any() else float((d / den).max()))
                bad = odd | (d > atol + rtol * np.abs(np.where(fin, b64, 0.0)))
                k = int(bad.sum())
                if k:
                    self.n_diff += k
                    i = int(np.argmax(odd)) if odd.any() else int(np.argmax(d))
                    self.where.append(f"{loc}[{i}]: {b64[i]!r} -> {a64[i]!r} ({k} elements)")
        elif not np.array_equal(a, b):
            self.text.append(f"{loc}: non-numeric array differs")


def walk(a, b, loc, d, rtol, atol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            d.text.append(f"{loc}: {b!r} -> {a!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d.num(float(a), float(b), loc, rtol, atol)
    elif isinstance(a, dict) and isinstance(b, dict):
        b = {renamed(k): v for k, v in b.items()}
        for k in sorted(set(a) | set(b), key=str):
            if IGNORE_KEYS.search(str(k)):
                continue
            if k not in a:
                d.dropped.append(f"{loc}.{k}")
            elif k not in b:
                d.text.append(f"{loc}.{k}: only in rerun")
            else:
                walk(a[k], b[k], f"{loc}.{k}", d, rtol, atol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            d.text.append(f"{loc}: length {len(b)} -> {len(a)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{loc}[{i}]", d, rtol, atol)
    elif isinstance(a, str) and isinstance(b, str):
        b = renamed(b)
        if a != b and "/" not in a + b:
            d.text.append(f"{loc}: {b!r} -> {a!r}")
    elif type(a) is not type(b):
        d.text.append(f"{loc}: type {type(b).__name__} -> {type(a).__name__}")


def is_num(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def compare_csv(new, old, d, rtol, atol):
    """Rows matched by their text cells (model, pooling, condition ...), columns by name."""
    with open(new, newline="") as fa, open(old, newline="") as fb:
        ra, rb = list(csv.DictReader(fa)), [{renamed(k): renamed(v) for k, v in r.items()} for r in csv.DictReader(fb)]
    if not ra and not rb:
        return
    cols = [c for c in (ra or rb)[0] if not IGNORE_KEYS.search(c)]
    d.dropped += [f"column {c}" for c in (rb[0] if rb else {}) if c not in cols and not IGNORE_KEYS.search(c)]

    def key(r):
        return tuple((c, r.get(c, "")) for c in cols if r.get(c, "") != "" and not is_num(r.get(c, "")))

    old_rows = {}
    for r in rb:
        old_rows.setdefault(key(r), []).append(r)
    for i, r in enumerate(ra):
        match = old_rows.get(key(r))
        if not match:
            d.text.append(f"row {i} only in rerun: {dict(key(r))}")
            continue
        o = match.pop(0)
        for c in cols:
            u, v = r.get(c, ""), o.get(c, "")
            if is_num(u) and is_num(v):
                d.num(float(u), float(v), f"row {i} {c}", rtol, atol)
            elif u != v:
                d.text.append(f"row {i} {c}: {v!r} -> {u!r}")
    d.dropped += [f"row {dict(key(r))}" for rs in old_rows.values() for r in rs]


def tokens(text):
    """Numbers and the text between them."""
    return [float(x) for x in NUM.findall(text)], NUM.sub("#", text)


def compare(new, old, rtol, atol):
    d = Diff()
    ext = new.suffix
    if ext == ".json":
        walk(json.loads(new.read_text()), json.loads(old.read_text()), "", d, rtol, atol)
    elif ext == ".npz":
        with np.load(new, allow_pickle=True) as a, np.load(old, allow_pickle=True) as b:
            for k in sorted(set(a.files) | set(b.files)):
                if k not in a.files:
                    d.dropped.append(k)
                elif k not in b.files:
                    d.text.append(f"{k}: only in rerun")
                else:
                    d.array(a[k], b[k], k, rtol, atol)
    elif ext == ".csv":
        compare_csv(new, old, d, rtol, atol)
    else:
        na, ta = tokens(new.read_text(errors="replace"))
        nb, tb = tokens(old.read_text(errors="replace"))
        if ta != tb:
            d.text.append("text differs outside the numbers")
        if len(na) != len(nb):
            d.text.append(f"{len(nb)} numbers -> {len(na)}")
        for i, (x, y) in enumerate(zip(na, nb)):
            d.num(x, y, f"number {i}", rtol, atol)
    return d


def manifest_outputs():
    with open(REPO / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = set()
    for r in rows:
        if r["status"] != "traced":
            continue
        for f in r["output_file"].split(";"):
            f = f.strip()
            if f.startswith("results/") and Path(f).suffix in EXTS:
                out.add(f[len("results/") :])
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rerun", type=Path, help="the rerun's results directory (its CR_RESULTS)")
    ap.add_argument("original", type=Path, help="the original results directory")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--skip", nargs="*", default=SKIP, help="glob patterns, relative to the rerun directory")
    ap.add_argument("--only", nargs="*", default=None, help="compare only paths matching these globs")
    ap.add_argument("--report", type=Path, default=None, help="write the per-file results here as TSV")
    ap.add_argument(
        "--allow-dropped", action="store_true", help="exit 0 when the rerun no longer writes some fields or rows"
    )
    a = ap.parse_args()

    files = sorted(p for p in a.rerun.rglob("*") if p.is_file() and p.suffix in EXTS)
    rows, counts = [], {}
    for p in files:
        rel = p.relative_to(a.rerun).as_posix()
        if any(fnmatch.fnmatch(rel, g) for g in a.skip):
            continue
        if a.only and not any(fnmatch.fnmatch(rel, g) for g in a.only):
            continue
        old = original_of(rel, a.original)
        if old is None:
            status, d, note = "new-only", None, ""
        else:
            try:
                d = compare(p, old, a.rtol, a.atol)
                status = (
                    "differs"
                    if d.n_diff or d.text
                    else "dropped-fields" if d.dropped else "identical" if d.max_abs == 0 else "within-tolerance"
                )
                note = "; ".join(d.where[:3] + d.text[:3] + [f"not written any more: {x}" for x in d.dropped[:3]])
                if old.name != p.name:
                    note = f"original {old.name}; " + note
            except Exception as e:  # unreadable file: report it, keep going
                status, d, note = "error", None, f"{type(e).__name__}: {e}"
        counts[status] = counts.get(status, 0) + 1
        rows.append(
            (
                rel,
                status,
                d.n if d else "",
                d.n_diff if d else "",
                f"{d.max_abs:.3g}" if d else "",
                f"{d.max_rel:.3g}" if d else "",
                note,
            )
        )

    produced = {r[0] for r in rows}
    missing = [
        f
        for f in manifest_outputs()
        if f not in produced
        and original_of(f, a.original)
        and (not a.only or any(fnmatch.fnmatch(f, g) for g in a.only))
    ]
    for f in missing:
        rows.append((f, "missing-in-rerun", "", "", "", "", "a paper output (manifest.csv)"))
    if missing:
        counts["missing-in-rerun"] = len(missing)

    order = {
        "error": 0,
        "missing-in-rerun": 1,
        "differs": 2,
        "dropped-fields": 3,
        "within-tolerance": 4,
        "new-only": 5,
        "identical": 6,
    }
    rows.sort(key=lambda r: (order[r[1]], r[0]))
    header = ("file", "status", "numbers", "outside_tol", "max_abs", "max_rel", "first differences")
    if a.report:
        with open(a.report, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(header)
            w.writerows(rows)
    for r in rows:
        if r[1] != "identical":
            print("\t".join(map(str, r)))
    print("\n" + "  ".join(f"{k}: {counts[k]}" for k in sorted(counts, key=order.get)), file=sys.stderr)
    dropped = counts.get("dropped-fields") and not a.allow_dropped
    sys.exit(1 if counts.get("differs") or counts.get("error") or missing or dropped else 0)


if __name__ == "__main__":
    main()
