"""Composition features of short sequences and the dinucleotide shuffle."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import numpy as np

from chromrep import paths as CP  # noqa: F401  (bootstrap import every pipeline script carries)

KS = (1, 2, 3, 4, 5, 6)
CODE = np.full(256, 4, np.uint8)
for _ch, _c in zip(b"ACGT", range(4)):
    CODE[_ch] = _c
    CODE[_ch + 32] = _c


def encode(seq):
    """A, C, G, T -> 0-3, anything else 4."""
    return CODE[np.frombuffer(seq.encode() if isinstance(seq, str) else seq, np.uint8)]


def kmer_freqs(seq, k):
    """Frequencies of the 4**k k-mers; k-mers containing a non-ACGT base are skipped."""
    code = encode(seq)
    if len(code) < k:
        return np.zeros(4**k)
    win = np.lib.stride_tricks.sliding_window_view(code, k)
    win = win[(win < 4).all(1)]
    cnt = np.bincount(win @ (4 ** np.arange(k - 1, -1, -1)), minlength=4**k).astype(np.float64)
    return cnt / max(cnt.sum(), 1.0)


def gc_cpg(seq):
    """(GC fraction, CpG observed/expected), over A, C, G, T only."""
    code = encode(seq)
    n = (code < 4).sum()
    c, g = (code == 1).sum(), (code == 2).sum()
    cg = ((code[:-1] == 1) & (code[1:] == 2)).sum()
    return (c + g) / max(n, 1), cg * n / max(c * g, 1)


def features(seqs, ks=KS):
    """{name: (n, d) matrix}: gc, gc_cpg, and k-mer frequencies for k = 1 .. each k in ks (cumulative)."""
    gcc = np.array([gc_cpg(s) for s in seqs]).reshape(-1, 2)
    out = {"gc": gcc[:, :1], "gc_cpg": gcc}
    blocks = []
    for k in sorted(ks):
        blocks.append(np.array([kmer_freqs(s, k) for s in seqs], np.float32).reshape(-1, 4**k))
        out[f"kmer1-{k}"] = np.hstack(blocks)
    return out


def dinuc_shuffle(seq, rng):
    """Random sequence with the dinucleotide counts and end letters of seq (Altschul & Erickson 1985)."""
    s = seq
    if len(s) < 3:
        return s
    chars = sorted(set(s))
    edges = {c: [] for c in chars}
    for a, b in zip(s, s[1:]):
        edges[a].append(b)
    last = s[-1]
    while True:
        # the last exits must form a tree to the final letter, or the walk strands edges
        exit_ = {c: edges[c][rng.integers(len(edges[c]))] for c in chars if c != last and edges[c]}
        ok = True
        for c in exit_:
            seen, v = set(), c
            while v != last:
                if v in seen or v not in exit_:
                    ok = False
                    break
                seen.add(v)
                v = exit_[v]
            if not ok:
                break
        if ok:
            break
    order = {}
    for c in chars:
        rest = list(edges[c])
        if c in exit_:
            rest.remove(exit_[c])
        rng.shuffle(rest)
        order[c] = rest + ([exit_[c]] if c in exit_ else [])
    out, pos, v = [s[0]], {c: 0 for c in chars}, s[0]
    for _ in range(len(s) - 1):
        v = order[v][pos[v]]
        pos[out[-1]] += 1
        out.append(v)
    return "".join(out)
