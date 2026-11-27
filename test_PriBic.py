"""Parity of secure and plaintext CCA: run with `python -m pytest test_PriBic.py`; Rust tests: `cargo test --release`."""
from fractions import Fraction

import numpy as np

import bench
import datasets
import origCCA


def same(sec, ref):
    return [(list(r), list(c)) for r, c in sec["biclusters"]] == [(x.rows.tolist(), x.cols.tolist()) for x in ref]


def test_matches_plaintext():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        data = rng.integers(0, 100, (40, 8))
        data[:10, :4] = rng.integers(40, 45, (10, 4))
        ref = origCCA.ChengChurchAlgorithm(4, 100, 1.2, 100, seed=seed).run(data).biclusters
        for mal in (False, True):
            assert same(bench.secure(data, 4, Fraction(100), mal, seed), ref)


def test_yeast():
    data = datasets.yeast()
    ref = origCCA.ChengChurchAlgorithm(3, 300, 1.2, 100).run(data).biclusters
    assert same(bench.secure(data, 3, Fraction(300)), ref)
