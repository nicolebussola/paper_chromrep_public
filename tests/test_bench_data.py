"""bench_data.py: set B matching."""

import numpy as np

# isort: off
import chromrep  # noqa: F401  puts the stage folders on sys.path
from bench_data import Chromosome, match_background

# isort: on


def test_matched_background_never_overlaps():
    rng = np.random.default_rng(0)
    raw = rng.choice(np.frombuffer(b"ACGTacgt", np.uint8), 1_000_000)
    ch = Chromosome("chr1", raw)
    starts = np.arange(200) * 5_000
    gc, oe, rep, _ = ch.stats(starts, starts + 300)
    pos = [dict(start=int(s), end=int(s) + 300, gc=g, oe=o, rep=r) for s, g, o, r in zip(starts, gc, oe, rep)]
    out, _, clashes = match_background(ch, pos, rng, None)
    iv = sorted(m for m in out if m is not None)
    assert len(iv) > 150
    assert all(a[1] <= b[0] for a, b in zip(iv, iv[1:]))
    assert all(e <= p["start"] or s >= p["end"] for s, e in iv for p in pos)
