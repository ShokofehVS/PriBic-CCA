"""Gene expression datasets as integer matrices (genes x conditions), with Cheng and Church's imputation."""
import csv
from fractions import Fraction
from os.path import dirname, join

import numpy as np

DIR = dirname(__file__)


def yeast(seed=0):
    """Tavazoie et al. (1999), 2884 x 17; missing values (-1) replaced by random integers in [0, 800]."""
    a = np.loadtxt(join(DIR, "yeast_tavazoie.txt")).astype(np.int64)
    miss = a == -1
    a[miss] = np.random.default_rng(seed).integers(0, 801, miss.sum())
    return a


def human(seed=0):
    """Alizadeh et al. (2000) lymphoma, 4026 x 96; missing values (999) replaced by random integers in [-800, 800]."""
    with open(join(DIR, "lymphoma.matrix.txt")) as f:
        a = np.array([[int(v) for v in " -".join(line.split("-")).split()] for line in f.read().strip().split("\n")])
    miss = a == 999
    a[miss] = np.random.default_rng(seed).integers(-800, 801, miss.sum())
    return a


def leukemia(seed=0):
    """CuMiDa GSE9476, 22283 genes x 64 samples of log2 expression, encoded with one decimal digit."""
    with open(join(DIR, "Leukemia_GSE9476.csv")) as f:
        rows = list(csv.reader(f))[1:]
    return np.rint(10 * np.array([r[2:] for r in rows], dtype=float).T).astype(np.int64)


def msr(a):
    """Mean squared residue H of the whole matrix."""
    a = np.asarray(a, float)
    r = a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    return (r * r).mean()


def threshold(a, spec):
    """delta from "p/q" or a number, or from "H/d": H(A)/d rounded to two decimals (denominator <= 100)."""
    spec = str(spec)
    if spec.startswith("H/"):
        return Fraction(round(msr(a) / int(spec[2:]), 2)).limit_denominator(100)
    return Fraction(spec)


ALL = dict(yeast=(yeast, "300"), human=(human, "1200"), leukemia=(leukemia, "H/4"))
