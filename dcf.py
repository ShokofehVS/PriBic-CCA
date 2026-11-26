"""
    Distributed comparison function (DCF) of Boyle et al., "Function Secret Sharing for Mixed-Mode and
    Fixed-Point Secure Computation", EUROCRYPT 2021, Fig. 3. Vectorised over a batch of independent gates.

    gen(alpha, beta) returns keys k0, k1 with eval(0, k0, x) + eval(1, k1, x) = beta if x < alpha else 0.
"""
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

_AES = Cipher(algorithms.AES(bytes(range(16))), modes.ECB()).encryptor()


def _prg(seeds, nbytes, tweak=0):
    """Fixed-key AES in MMO mode: block i of G(s) is AES(s ^ i) ^ (s ^ i)."""
    nblocks = -(-nbytes // 16)
    x = np.repeat(seeds[:, None, :], nblocks, axis=1)
    x[:, :, 0] ^= np.arange(tweak, tweak + nblocks, dtype=np.uint8)
    x = x.reshape(-1)
    y = np.frombuffer(_AES.update(x.tobytes()), dtype=np.uint8) ^ x
    return y.reshape(len(seeds), nblocks * 16)[:, :nbytes]


def _limbs(raw, d):
    """Maps (N, d * 8L) PRG bytes to (N, d, L) ring elements."""
    return np.ascontiguousarray(raw).view(np.uint64).reshape(len(raw), d, -1).copy()


def _expand(ring, seeds, d):
    """Splits G(s) into ([s_L, s_R], [v_L, v_R], [t_L, t_R])."""
    vb = d * ring.bits // 8
    g = _prg(seeds, 32 + 2 * vb + 1)
    v = [_limbs(g[:, 32 + k * vb:32 + (k + 1) * vb], d) for k in (0, 1)]
    return [g[:, :16], g[:, 16:32]], v, [g[:, -1] & 1, (g[:, -1] >> 1) & 1]


def _final(ring, seeds, d):
    return _limbs(_prg(seeds, d * ring.bits // 8, 128), d)


def _neg_if(ring, t, v):
    """Returns (-1)^t * v."""
    return np.where(t[:, None, None].astype(bool), ring.neg(v), v)


class _Sel:
    """Selector by a bit vector, with the mask reshaped once per rank."""

    def __init__(self, bit):
        m = bit.astype(bool)
        self.m = {1: m, 2: m[:, None], 3: m[:, None, None]}

    def __call__(self, pair):
        return np.where(self.m[pair[0].ndim], pair[1], pair[0])


def gen(ring, nbits, alpha, beta, rng):
    """Keys for N gates; alpha (N,) uint64 below 2^nbits, beta (N, d) ring elements."""
    n, d = beta.shape[:2]
    add, sub = ring.add, ring.sub
    seeds = [rng.integers(0, 256, (n, 16), dtype=np.uint8) for _ in (0, 1)]
    s, t = list(seeds), [np.zeros(n, np.uint8), np.ones(n, np.uint8)]
    va = np.zeros_like(beta)
    cw = {k: [] for k in ("s", "v", "tl", "tr")}
    for i in reversed(range(nbits)):
        a = ((alpha >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
        (s0, v0, t0), (s1, v1, t1) = _expand(ring, s[0], d), _expand(ring, s[1], d)
        keep = _Sel(a)
        lose = lambda p: keep(p[::-1])
        scw = lose(s0) ^ lose(s1)
        vcw = _neg_if(ring, t[1], sub(sub(lose(v1), lose(v0)), va))
        vcw = keep((vcw, add(vcw, _neg_if(ring, t[1], beta))))
        va = add(sub(add(va, keep(v0)), keep(v1)), _neg_if(ring, t[1], vcw))
        tcw = [t0[0] ^ t1[0] ^ a ^ 1, t0[1] ^ t1[1] ^ a]
        for b, (sb, tb) in enumerate(((s0, t0), (s1, t1))):
            s[b] = keep(sb) ^ (t[b][:, None] * scw)
            t[b] = keep(tb) ^ (t[b] * keep(tcw))
        for k, x in zip(cw, (scw, vcw, *tcw)):
            cw[k].append(x)
    last = _neg_if(ring, t[1], sub(sub(_final(ring, s[1], d), _final(ring, s[0], d)), va))
    cw = {k: np.stack(x) for k, x in cw.items()} | {"last": last}
    return [dict(seed=seeds[b], **cw) for b in (0, 1)]


def eval(ring, nbits, b, key, x):
    """Party b's output share (N, d) on public inputs x (N,) uint64."""
    n = len(x)
    s, t = key["seed"], np.full(n, b, np.uint8)
    v = np.zeros_like(key["last"])
    for lvl, i in enumerate(reversed(range(nbits))):
        xi = ((x >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
        sp, vp, tp = _expand(ring, s, key["last"].shape[1])
        sel, tb = _Sel(xi), t.astype(bool)[:, None, None]
        v = ring.add(v, sel(vp))
        v = np.where(tb, ring.add(v, key["v"][lvl]), v)
        s = sel(sp) ^ (t[:, None] * key["s"][lvl])
        t = sel(tp) ^ (t * sel((key["tl"][lvl], key["tr"][lvl])))
    v = ring.add(v, _final(ring, s, key["last"].shape[1]))
    v = np.where(t[:, None, None].astype(bool), ring.add(v, key["last"]), v)
    return ring.neg(v) if b else v


def key_bytes(ring, nbits, d):
    """Size of one party's key for one gate."""
    return 16 + nbits * (16 + d * ring.bits // 8) + -(-2 * nbits // 8) + d * ring.bits // 8
