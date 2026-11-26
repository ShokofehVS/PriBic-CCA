"""Tests: run with `python -m pytest test_PriBic.py` or `python test_PriBic.py`."""
import numpy as np

import cca
import datasets
import dcf
import origCCA
from mpc import Abort, Engine, Ring


def same(a, b):
    key = lambda bs: [(x.rows.tolist(), x.cols.tolist()) for x in bs.biclusters]
    return key(a) == key(b)


def test_dcf():
    rng = np.random.default_rng(1)
    for bits, d in ((64, 1), (128, 2)):
        R, n = Ring(bits), 500
        alpha, beta = rng.integers(0, 1 << 63, n, dtype=np.uint64), R.rand(rng, (n, d))
        k = dcf.gen(R, 63, alpha, beta, rng)
        for x in (rng.integers(0, 1 << 63, n, dtype=np.uint64), alpha - np.uint64(1), alpha):
            out = R.add(dcf.eval(R, 63, 0, k[0], x), dcf.eval(R, 63, 1, k[1], x))
            assert (out == np.where((x < alpha)[:, None, None], beta, R.zeros((n, d)))).all()


def test_protocols():
    rng = np.random.default_rng(5)
    a, b = rng.integers(-1000, 1000, (7, 5)), rng.integers(-1000, 1000, 5)
    x = rng.integers(-(1 << 62), 1 << 62, 300)
    x[:5] = [0, -1, 1, 1 << 62, -(1 << 62)]
    for mal in (False, True):
        e = Engine(mal, seed=3)
        A, B = e.share(e.R.arr(a)), e.share(e.R.arr(b))
        z, d = e.mul((A, A), (A, B, "dot"))
        assert (e.reveal(z) == a * a).all() and (e.reveal(d) == a @ b).all()
        assert (e.reveal(e.ge0(e.share(e.R.arr(x)))) == (x >= 0)).all()
        for v in (rng.integers(-50, 50, 13), np.array([3, 3, 1, 3]), np.array([5])):
            assert e.argmax(e.share(e.R.arr(v))) == np.argmax(v)


def test_malicious_deviation_aborts():
    a = np.arange(35).reshape(7, 5)
    for kind, party in (("mul", 1), ("fss", 0), ("fss", 1), ("open", 2)):
        e = Engine(True, seed=3)
        e.tamper[kind] = (party, 1 << 5)
        A = e.share(e.R.arr(a))
        (z,) = e.mul((A, A))
        try:
            e.reveal(e.ge0(z.sum(1) - 1000))
            raise AssertionError(f"{kind} by P{party} not detected")
        except Abort:
            pass


def test_matches_plaintext():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 100, (40, 8))
    data[:10, :4] = rng.integers(40, 45, (10, 4))
    ref = origCCA.ChengChurchAlgorithm(3, 100, 1.2, 100, seed=1).run(data)
    for mal in (False, True):
        assert same(cca.ChengChurchAlgorithm(3, 100, 1.2, 100, malicious=mal, seed=1).run(data), ref)


def test_yeast():
    data = datasets.yeast()
    ref = origCCA.ChengChurchAlgorithm(2, 300, 1.2, 100).run(data)
    assert same(cca.ChengChurchAlgorithm(2, 300, 1.2, 100).run(data), ref)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
