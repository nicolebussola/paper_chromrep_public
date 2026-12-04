"""Paths and configuration registry; importing it puts every stage folder on sys.path."""

import sys as _sys
from pathlib import Path as _Path

for _d in sorted(_Path(__file__).resolve().parent.parent.glob("[0-9]_*")):
    if _d.is_dir() and str(_d) not in _sys.path:
        _sys.path.append(str(_d))
