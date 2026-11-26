"""
    Three-party replicated secret sharing (RSS) over Z_2^k with a trusted dealer, simulated in one process.

    Party P_i holds components i and i+1 (mod 3) of every sharing. Every message between parties goes through a
    Channel, which counts bytes and rounds. With malicious=True, every sharing carries a SPDZ2k-style tag
    <alpha * x> over Z_2^(64+s); products and lifted FSS outputs are checked before every opening.
"""
import time

import numpy as np

import dcf

M32, S32 = np.uint64(0xFFFFFFFF), np.uint64(32)


class Abort(Exception):
    """Raised by honest parties when a check fails."""


def _mulhi(a, b):
    """High 64 bits of the 128-bit product of uint64 arrays."""
    a0, a1, b0, b1 = a & M32, a >> S32, b & M32, b >> S32
    t = a1 * b0 + ((a0 * b0) >> S32)
    u = a0 * b1 + (t & M32)
    return a1 * b1 + (t >> S32) + (u >> S32)


class Ring:
    """Z_2^bits, bits in {64, 128}; elements are bits/64 uint64 limbs on a trailing axis, least significant first."""

    def __init__(self, bits):
        self.bits, self.L, self.bytes = bits, bits // 64, bits // 8

    def zeros(self, shape):
        return np.zeros(tuple(shape) + (self.L,), np.uint64)

    def rand(self, rng, shape):
        return rng.integers(0, 1 << 64, tuple(shape) + (self.L,), dtype=np.uint64)

    def const(self, c):
        return np.array([(c >> (64 * w)) & ((1 << 64) - 1) for w in range(self.L)], np.uint64)

    def arr(self, x):
        """Signed 64-bit integers to ring elements."""
        x = np.asarray(x, np.int64)
        ext = np.where(x < 0, np.uint64(2 ** 64 - 1), np.uint64(0))
        return np.stack([x.astype(np.uint64)] + [ext] * (self.L - 1), -1)

    def signed(self, a):
        """Ring elements of absolute value below 2^63 to int64."""
        return a[..., 0].view(np.int64)

    def add(self, a, b):
        if self.L == 1:
            return a + b
        lo = a[..., 0] + b[..., 0]
        return np.stack(np.broadcast_arrays(lo, a[..., 1] + b[..., 1] + (lo < a[..., 0])), -1)

    def neg(self, a):
        if self.L == 1:
            return np.uint64(0) - a
        return np.stack([np.uint64(0) - a[..., 0], ~a[..., 1] + (a[..., 0] == 0)], -1)

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        if self.L == 1:
            return a * b
        a0, a1, b0, b1 = a[..., 0], a[..., 1], b[..., 0], b[..., 1]
        return np.stack(np.broadcast_arrays(a0 * b0, _mulhi(a0, b0) + a0 * b1 + a1 * b0), -1)

    def sum(self, a, axis=None):
        """Sum over value axes; exact for fewer than 2^32 terms."""
        axis = tuple(range(a.ndim - 1)) if axis is None else axis
        if self.L == 1:
            return np.asarray(a.sum(axis))
        lo = a[..., 0]
        s0, s1, sh = (lo & M32).sum(axis), (lo >> S32).sum(axis), a[..., 1].sum(axis)
        low = s0 + (s1 << S32)
        return np.stack(np.broadcast_arrays(low, sh + (s1 >> S32) + (low < s0)), -1)


class Channel:
    """Counts rounds and bytes per label; one entry per communication round."""

    def __init__(self):
        self.label, self.log = "setup", []

    def send(self, links, phase="online"):
        """links: bytes sent on each directed link during one round."""
        self.log.append((self.label, phase, sum(links), max(links)))

    def stats(self, phase="online", label=None, nets=()):
        """Rounds, bytes and, for each (bandwidth bit/s, one-way delay s), the time spent communicating."""
        rows = [r for r in self.log if r[1] == phase and label in (None, r[0])]
        out = dict(rounds=len(rows), bytes=sum(r[2] for r in rows))
        return out | {f"comm_{i}": sum(d + 8 * r[3] / bw for r in rows) for i, (bw, d) in enumerate(nets)}


class Sh:
    """A replicated sharing: v[i] is component i, held by P_i and P_{i-1}; t holds the tag components."""

    __array_ufunc__ = None

    def __init__(self, e, v, t=None):
        self.e, self.v, self.t = e, v, t

    def _map(self, f):
        return Sh(self.e, f(self.v), None if self.t is None else f(self.t))

    def _zip(self, o, f):
        return Sh(self.e, f(self.v, o.v), None if self.t is None else f(self.t, o.t))

    def __getitem__(self, k):
        return self._map(lambda a: a[(slice(None),) + (k if isinstance(k, tuple) else (k,))])

    @property
    def shape(self):
        return self.v.shape[1:-1]

    def _as(self, ndim):
        """Adds trailing unit value axes so that a lower-rank sharing broadcasts against rank ndim."""
        pad = (1,) * (ndim - len(self.shape))
        return self._map(lambda a: a.reshape((3,) + self.shape + pad + a.shape[-1:])) if pad else self

    def sum(self, axis=None):
        ax = tuple(range(1, self.v.ndim - 1)) if axis is None else axis + 1
        return self._map(lambda a: self.e.R.sum(a, ax))

    def __add__(self, o):
        R = self.e.R
        if isinstance(o, Sh):
            return self._as(len(o.shape))._zip(o._as(len(self.shape)), R.add)
        c = R.arr(o) if np.ndim(o) else R.const(o)
        v = self.v.copy()
        v[0] = R.add(v[0], c)
        t = None if self.t is None else R.add(self.t, R.mul(self.e.alpha_b(self.t.ndim), c))
        return Sh(self.e, v, t)

    def __radd__(self, o):
        return self + o

    def __neg__(self):
        return self._map(self.e.R.neg)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, c):
        """Product with a public integer or integer array."""
        R = self.e.R
        c = R.arr(c) if np.ndim(c) else R.const(c)
        return self._map(lambda a: R.mul(a, c))

    __rmul__ = __mul__


def _cat(xs):
    return Sh(xs[0].e, np.concatenate([x.v for x in xs], 1),
              None if xs[0].t is None else np.concatenate([x.t for x in xs], 1))


class Engine:
    """The three servers and the trusted dealer."""

    def __init__(self, malicious=False, seed=0, s=64):
        self.mal, self.s = malicious, s
        self.R = Ring(64 + s if malicious else 64)
        self.rng = np.random.default_rng(seed)
        self.ch = Channel()
        self.tamper = {}  # kind -> (party, error): an adversarial deviation used by the tests
        self.pending, self.pool = [], None
        self.t_dealer = 0.0  # time spent by the dealer, excluded from online time
        if malicious:
            self.alpha_clear = int(self.rng.integers(0, 1 << 63)) * 2 + int(self.rng.integers(0, 2))
            self.alpha = self._comps(self.R.const(self.alpha_clear))

    def alpha_b(self, ndim):
        """MAC key components reshaped to broadcast against arrays of rank ndim."""
        return self.alpha.reshape((3,) + (1,) * (ndim - 2) + (self.R.L,))

    # ---------------------------------------------------------------- dealer and data owner
    def _comps(self, x):
        R = self.R
        r = R.rand(self.rng, (2,) + x.shape[:-1])
        return np.stack([r[0], r[1], R.sub(R.sub(x, r[0]), r[1])])

    def share(self, x, phase="offline"):
        """Dealer or data owner shares ring elements x; each party receives two components (and tags)."""
        t = self._comps(self.R.mul(x, self.R.const(self.alpha_clear))) if self.mal else None
        self.ch.send([2 * x.size * 8 * (2 if self.mal else 1)] * 3, phase)
        return Sh(self, self._comps(x), t)

    def pub(self, c):
        """Sharing of public integers c without communication."""
        R, c = self.R, self.R.arr(c)
        v = np.stack([c, R.zeros(c.shape[:-1]), R.zeros(c.shape[:-1])])
        return Sh(self, v, R.mul(self.alpha_b(v.ndim), c) if self.mal else None)

    def _zero(self, shape):
        r = self.R.rand(self.rng, (3,) + shape)
        return self.R.sub(r, np.roll(r, -1, 0))

    # ---------------------------------------------------------------- multiplication
    def _local(self, x, y, dot):
        """z_i = x_i (y_i + y_{i+1}) + x_{i+1} y_i plus a zero sharing; dot sums over the last value axis."""
        R = self.R
        y = y.reshape((3,) + (1,) * (x.ndim - y.ndim) + y.shape[1:])
        z = R.add(R.mul(x, R.add(y, np.roll(y, -1, 0))), R.mul(np.roll(x, -1, 0), y))
        z = R.sum(z, x.ndim - 2) if dot else z
        return R.add(z, self._zero(z.shape[1:-1]))

    def mul(self, *pairs):
        """One round of products; each pair is (x, y) elementwise or (A, y, 'dot') for A @ y."""
        out, size = [], 0
        for p in pairs:
            x, y, dot = p[0], p[1], len(p) > 2
            if not dot:
                y = y._as(len(x.shape))
            z = Sh(self, self._local(x.v, y.v, dot), self._local(x.t, y.v, dot) if self.mal else None)
            if self.mal:
                self.pending.append(z)
            if "mul" in self.tamper:
                party, err = self.tamper["mul"]
                z.v[party] = self.R.add(z.v[party], self.R.const(err))
            out.append(z)
            size += z.v[0].size * 8 * (2 if self.mal else 1)
        self.ch.send([size] * 3)
        return out

    # ---------------------------------------------------------------- opening and checks
    def open(self, x):
        """Each party receives its missing component from one holder and, if malicious, a hash from the other."""
        v = x.v
        if "open" in self.tamper:
            party, err = self.tamper["open"]
            if self.mal:
                raise Abort("hash mismatch in opening")
            v = v.copy()
            v[(party + 1) % 3] = self.R.add(v[(party + 1) % 3], self.R.const(err))
        self.ch.send([v[0].size * 8 + (32 if self.mal else 0)] * 3)
        return self.R.sum(v, 0)

    def check(self):
        """Batched MAC check of all pending products and lifted values (SPDZ2k style, honest majority)."""
        if not self.mal or not self.pending:
            return
        R = self.R
        z = _cat([p._map(lambda a: a.reshape(3, -1, R.L)) for p in self.pending])
        self.pending = []
        chi = R.zeros((z.shape[0],))
        chi[:, 0] = self.rng.integers(0, 1 << 64, z.shape[0], dtype=np.uint64)
        self.ch.send([16] * 3)
        y = z._map(lambda a: R.sum(R.mul(a, chi), 1)) + self.share(R.rand(self.rng, ()))
        u = Sh(self, R.sub(y.t, R.mul(self.alpha, self.open(y))))
        if self.open(u).any():
            raise Abort("MAC check failed")

    def reveal(self, x):
        """Checks, then opens x as signed integers."""
        self.check()
        return self.R.signed(self.open(x))

    # ---------------------------------------------------------------- comparison
    def _gates(self, n):
        """Dealer material for n comparisons, drawn from a pool generated in large batches: (r, keys, offsets)."""
        R, low = self.R, np.uint64((1 << 63) - 1)
        if self.pool is None or len(self.pool[0]) < n:
            t0, m = time.perf_counter(), max(n, 1 << 14)
            r = R.rand(self.rng, (m,))
            mr = (r[:, 0] >> np.uint64(63)).astype(np.int64)
            beta, off = R.arr(1 - 2 * mr)[:, None], R.arr(mr)[:, None]
            if self.mal:
                a = R.const(self.alpha_clear)
                beta, off = (np.concatenate([b, R.mul(b, a)], 1) for b in (beta, off))
            off0 = R.rand(self.rng, off.shape[:-1])
            self.pool = (r, dcf.gen(R, 63, r[:, 0] & low, beta, self.rng), np.stack([off0, R.sub(off, off0)], 1))
            self.t_dealer += time.perf_counter() - t0
        r, k, offs = self.pool
        self.pool = (r[n:], dcf.take(k, slice(n, None)), offs[n:])
        return r[:n], dcf.take(k, slice(None, n)), np.moveaxis(offs[:n], 1, 0)

    def ge0(self, x):
        """Sharing of [x >= 0] for |x| < 2^63, from one DCF on the low 63 bits of x + r."""
        R, n, low = self.R, x.shape[0], np.uint64((1 << 63) - 1)
        r, k, offs = self._gates(n)
        d = offs.shape[2]
        rs = self.share(r)
        self.ch.send([n * dcf.key_bytes(R, 63, d) + n * d * 8 * R.L] * 2, "offline")
        xh = self.open(x + rs)[:, 0]
        mh = (xh >> np.uint64(63)).astype(np.int64)
        o = R.add(dcf.eval(R, 63, k, xh & low), offs)
        if "fss" in self.tamper:
            party, err = self.tamper["fss"]
            o[party][:, 0] = R.add(o[party][:, 0], R.const(err))
        return (1 - mh) - self._lift(o) * (1 - 2 * mh)

    def _lift(self, o):
        """2-out-of-2 shares o[0] (P0), o[1] (P1) to RSS: P0 and P1 exchange o_b minus a PRF mask."""
        R = self.R
        c0, c2 = R.rand(self.rng, o[0].shape[:-1]), R.rand(self.rng, o[0].shape[:-1])
        v = np.stack([c0, R.add(R.sub(o[0], c0), R.sub(o[1], c2)), c2])
        self.ch.send([o[0].size * 8] * 2)
        sh = Sh(self, v[:, :, 0], v[:, :, 1] if self.mal else None)
        if self.mal:
            self.pending.append(sh)
        return sh

    def argmax(self, x):
        """Index of the first maximum of x; only the index is opened."""
        idx = np.arange(x.shape[0])
        while x.shape[0] > 1:
            h = x.shape[0] // 2
            a, b = x[:2 * h:2], x[1:2 * h:2]
            ia, ib = idx[:2 * h:2], idx[1:2 * h:2]
            bit = self.ge0(a - b)
            if isinstance(idx, np.ndarray):
                (dx,) = self.mul((bit, a - b))
                idx = _cat([bit * (ia - ib) + ib, self.pub(idx[2 * h:])])
            else:
                dx, di = self.mul((bit, a - b), (bit, ia - ib))
                idx = _cat([di + ib, idx[2 * h:]])
            x = _cat([dx + b, x[2 * h:]])
        return 0 if isinstance(idx, np.ndarray) else int(self.reveal(idx)[0])
