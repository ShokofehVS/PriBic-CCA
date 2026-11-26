"""Gene expression datasets as integer matrices (genes x conditions), with Cheng and Church's imputation."""
import csv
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


def alzheimer(seed=0):
    """GSE28379 familial Alzheimer's disease, probes x 4 samples (incomplete rows dropped) of log2 intensity, one decimal digit."""
    with open(join(DIR, "alzeimer.csv")) as f:
        rows = [r[1:5] for r in list(csv.reader(f))[1:] if all(r[1:5])]
    return np.rint(10 * np.log2(np.array(rows, dtype=float))).astype(np.int64)


ALL = dict(yeast=(yeast, 300), human=(human, 1200), leukemia=(leukemia, 300), alzheimer=(alzheimer, 300))
