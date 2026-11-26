"""
    PriBic-CCA: Cheng and Church biclustering over three-party replicated secret sharing.

    Copyright (C) 2025  Shokofeh VahidianSadegh

    This file is part of PriBic-CCA.

    Scores use exact integers. With m = |I|, n = |J|, row sums S_i, column sums T_j and total S:
        SS   = m^2 n^2 H    = mn sum a^2 - m sum S_i^2 - n sum T_j^2 + S^2
        RS_i = m^2 n^2 d(i) = m^2 n Q_i - 2mn P_i + 2m S_i S + n sum T_j^2 - S^2 - m^2 S_i^2
        CS_j = m^2 n^2 e(j) = n^2 m Q'_j - 2mn P'_j + 2n T_j S + m sum S_i^2 - S^2 - n^2 T_j^2
    where Q_i = sum_j a_ij^2, P_i = sum_j a_ij T_j, Q'_j = sum_i a_ij^2, P'_j = sum_i a_ij S_i.
    Every CCA test becomes the sign of an integer, so no division or truncation is needed.
"""
import time
from fractions import Fraction

import numpy as np

from models import Bicluster, Biclustering
from mpc import Engine, _cat


class ChengChurchAlgorithm:
    """Secure Cheng and Church algorithm, following biclustlib's plaintext implementation step by step.

    Parameters
    ----------
    num_biclusters : int
        Number of biclusters to be found.
    msr_threshold : float
        Maximum mean squared residue accepted (delta).
    multiple_node_deletion_threshold : float
        Scaling factor to remove multiple rows or columns (alpha in the original paper).
    data_min_cols : int
        Minimum number of dataset columns required to perform multiple column deletion.
    malicious : bool
        Security with abort against one malicious server (MACs) instead of semi-honest security.
    seed : int
        Seed of the dealer's randomness and of the masking values.
    """

    def __init__(self, num_biclusters=100, msr_threshold=300, multiple_node_deletion_threshold=1.2,
                 data_min_cols=100, malicious=False, seed=0):
        self.num_biclusters = num_biclusters
        self.delta = Fraction(msr_threshold).limit_denominator(1000)
        self.ratio = Fraction(multiple_node_deletion_threshold).limit_denominator(1000)
        self.data_min_cols = data_min_cols
        self.malicious, self.seed = malicious, seed

    def run(self, data):
        """Computes the biclusters of an integer matrix; returns (Biclustering, per-step timings)."""
        data = np.asarray(data, dtype=np.int64)
        M, N = data.shape
        lo, hi = int(data.min()), int(data.max())
        # residual scores are at most (hi - lo)^2 and H at most (hi - lo)^2 / 4, so compared values are bounded by:
        r, d, w = self.ratio, self.delta, (M * N * (hi - lo)) ** 2
        assert max((r.numerator + r.denominator) * w, d.numerator * (M * N) ** 2 + d.denominator * w) < 1 << 63, \
            "data too large for 64-bit comparisons"
        self.e = e = Engine(self.malicious, self.seed)
        mask_rng = np.random.default_rng(self.seed)
        e.ch.label = "input"
        self.A, self.A2 = e.share(e.R.arr(data)), e.share(e.R.arr(data * data))
        self.times, self.trace = {}, []
        biclusters = []
        for k in range(self.num_biclusters):
            rows, cols = np.ones(M, bool), np.ones(N, bool)
            self._step("multiple", self._multiple_node_deletion, rows, cols)
            self._step("single", self._single_node_deletion, rows, cols)
            self._step("addition", self._node_addition, rows, cols)
            if not rows.any() or not cols.any():
                break
            if k < self.num_biclusters - 1:
                e.ch.label = "mask"
                block = mask_rng.integers(lo, hi + 1, (rows.sum(), cols.sum()))
                ix = np.ix_(rows, cols)
                for sh, val in ((self.A, block), (self.A2, block * block)):
                    new = e.share(e.R.arr(val))
                    sh.v[(slice(None),) + ix] = new.v
                    if e.mal:
                        sh.t[(slice(None),) + ix] = new.t
            biclusters.append(Bicluster(np.nonzero(rows)[0], np.nonzero(cols)[0]))
            self.trace.append(dict(times=dict(self.times), dealer=e.t_dealer, log_len=len(e.ch.log)))
        return Biclustering(biclusters)

    def _step(self, label, f, *args):
        """Runs one CCA step and adds its online computation time (dealer time excluded) to self.times."""
        self.e.ch.label = label
        t, d = time.perf_counter(), self.e.t_dealer
        f(*args)
        self.times[label] = self.times.get(label, 0) + time.perf_counter() - t - (self.e.t_dealer - d)

    def _scores(self, rows, cols, row_set=None, col_set=None):
        """Shared SS, RS_i for i in row_set and CS_j for j in col_set, over the bicluster (rows, cols)."""
        e, A, A2 = self.e, self.A, self.A2
        m, n = int(rows.sum()), int(cols.sum())
        S_all = A[:, cols].sum(1)
        T_all = A[rows].sum(0)
        S_I, T_J = S_all[rows], T_all[cols]
        S = S_I.sum()
        pairs = [(S_I, S_I, "dot"), (T_J, T_J, "dot"), (S, S)]
        if row_set is not None:
            pairs += [(A[row_set][:, cols], T_J, "dot"), (S_all[row_set], S), (S_all[row_set], S_all[row_set])]
        if col_set is not None:
            At = A[rows][:, col_set]
            pairs += [(At._map(lambda a: np.swapaxes(a, 1, 2)), S_I, "dot"), (T_all[col_set], S),
                      (T_all[col_set], T_all[col_set])]
        sS2, sT2, S2, *p = e.mul(*pairs)
        SS = A2[rows][:, cols].sum() * (m * n) - sS2 * m - sT2 * n + S2
        RS = CS = None
        if row_set is not None:
            P, SSi, Si2 = p[:3]
            Q = A2[row_set][:, cols].sum(1)
            RS = Q * (m * m * n) - P * (2 * m * n) + SSi * (2 * m) + (sT2 * n - S2) - Si2 * (m * m)
        if col_set is not None:
            P, STj, Tj2 = p[-3:]
            Q = A2[rows][:, col_set].sum(0)
            CS = Q * (n * n * m) - P * (2 * m * n) + STj * (2 * n) + (sS2 * m - S2) - Tj2 * (n * n)
        return SS, RS, CS

    def _below(self, SS, rows, cols):
        """Value v with [v >= 0] = [H <= delta]."""
        m, n = int(rows.sum()), int(cols.sum())
        d = self.delta
        return (d.numerator * (m * n) ** 2 - SS * d.denominator)[None]

    def _above(self, scores, SS):
        """Values v with [v >= 0] = [score > ratio * H], for scores at scale m^2 n^2."""
        r = self.ratio
        return scores * r.denominator - SS * r.numerator - 1

    def _open(self, bits):
        return self.e.reveal(bits).astype(bool)

    def _multiple_node_deletion(self, rows, cols):
        SS, RS, _ = self._scores(rows, cols, row_set=rows)
        while True:
            # the stop test and the row tests share one comparison batch; row bits are opened only if needed
            bits = self.e.ge0(_cat([self._below(SS, rows, cols), self._above(RS, SS)]))
            if self._open(bits[:1])[0]:
                return
            old_rows, old_cols = rows.copy(), cols.copy()
            rows[np.nonzero(rows)[0][self._open(bits[1:])]] = False
            if len(cols) >= self.data_min_cols and rows.any():
                SS, _, CS = self._scores(rows, cols, col_set=cols)
                cols[np.nonzero(cols)[0][self._open(self.e.ge0(self._above(CS, SS)))]] = False
            if not rows.any() or not cols.any() or ((rows == old_rows).all() and (cols == old_cols).all()):
                return
            SS, RS, _ = self._scores(rows, cols, row_set=rows)

    def _single_node_deletion(self, rows, cols):
        if not rows.any() or not cols.any():
            return
        SS, RS, CS = self._scores(rows, cols, row_set=rows, col_set=cols)
        while not self._open(self.e.ge0(self._below(SS, rows, cols)))[0]:
            m = int(rows.sum())
            i = self.e.argmax(_cat([RS, CS]))
            if i < m:
                rows[np.nonzero(rows)[0][i]] = False
            else:
                cols[np.nonzero(cols)[0][i - m]] = False
            SS, RS, CS = self._scores(rows, cols, row_set=rows, col_set=cols)

    def _node_addition(self, rows, cols):
        if not rows.any() or not cols.any():
            return
        all_rows, all_cols = np.ones_like(rows), np.ones_like(cols)
        while True:
            old_rows, old_cols = rows.copy(), cols.copy()
            SS, _, CS = self._scores(rows, cols, col_set=all_cols)
            cols |= self._open(self.e.ge0(SS - CS))
            SS, RS, _ = self._scores(rows, cols, row_set=all_rows)
            rows |= self._open(self.e.ge0(SS - RS))
            if (rows == old_rows).all() and (cols == old_cols).all():
                return

