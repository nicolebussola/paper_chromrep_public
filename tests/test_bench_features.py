"""bench_features.py: k-mer frequencies, GC/CpG and the dinucleotide shuffle."""

from collections import Counter
from itertools import product

import numpy as np
import pytest

# isort: off
import chromrep  # noqa: F401  puts the stage folders on sys.path
from bench_features import dinuc_shuffle, features, gc_cpg, kmer_freqs

# isort: on


def dinucs(s):
    return Counter(a + b for a, b in zip(s, s[1:]))


@pytest.mark.parametrize("seed", range(20))
def test_dinuc_shuffle_keeps_dinucleotides_and_ends(seed):
    rng = np.random.default_rng(seed)
    s = "".join(rng.choice(list("ACGTN"), p=[0.3, 0.2, 0.2, 0.29, 0.01], size=int(rng.integers(3, 400))))
    t = dinuc_shuffle(s, np.random.default_rng(seed + 100))
    assert len(t) == len(s) and t[0] == s[0] and t[-1] == s[-1]
    assert dinucs(t) == dinucs(s)


def test_dinuc_shuffle_changes_order_and_is_seeded():
    s = "".join(np.random.default_rng(1).choice(list("ACGT"), size=1000))
    a, b = dinuc_shuffle(s, np.random.default_rng(7)), dinuc_shuffle(s, np.random.default_rng(7))
    assert a == b and a != s
    assert sum(x != y for x, y in zip(a, s)) > 300


def test_kmer_freqs_matches_counting():
    s = "ACGTNACGTTTGCA"
    for k in (1, 2, 3):
        f = kmer_freqs(s, k)
        words = ["".join(w) for w in product("ACGT", repeat=k)]
        c = Counter(s[i : i + k] for i in range(len(s) - k + 1) if "N" not in s[i : i + k])
        assert np.allclose(f, np.array([c[w] for w in words]) / sum(c.values()))


def test_gc_cpg_and_feature_shapes():
    gc, oe = gc_cpg("CGCGAATT")
    assert gc == 0.5 and oe == pytest.approx(2 * 8 / (2 * 2))
    f = features(["ACGTACGT", "GGGCCCAT"], ks=(1, 2, 3))
    assert f["gc_cpg"].shape == (2, 2) and f["kmer1-3"].shape == (2, 4 + 16 + 64)
