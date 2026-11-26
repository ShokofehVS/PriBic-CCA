"""
    Distributed comparison function (DCF) of Boyle et al., "Function Secret Sharing for Mixed-Mode and
    Fixed-Point Secure Computation", EUROCRYPT 2021, Fig. 3. Vectorised over a batch of independent gates.

    gen(alpha, beta) returns a key pair whose shares satisfy, for eval's two outputs o0, o1:
    o0 + o1 = beta if x < alpha else 0. Both keys share their correction words; only the seeds differ.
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


def _half(ring, d):
    """Bytes of one half of G(s): seed (16), value (8 d L), control bit (padded to 8)."""
    return 24 + 8 * d * ring.L


def _expand(ring, seeds, d):
    """G(s) as (N, 2, H) bytes; index 0 is the left half, 1 the right half."""
    h = _half(ring, d)
    return np.ascontiguousarray(_prg(seeds, 2 * h)).reshape(len(seeds), 2, h)


def _parts(ring, half, d):
    """Splits halves (..., H) into seed (..., 16), value (..., d, L) and control bit (...)."""
    w = half.view(np.uint64)
    return half[..., :16], w[..., 2:2 + d * ring.L].reshape(half.shape[:-1] + (d, ring.L)), half[..., -8] & 1


def _final(ring, seeds, d):
    return np.ascontiguousarray(_prg(seeds, 8 * d * ring.L, 128)).view(np.uint64).reshape(len(seeds), d, ring.L)


def _neg_if(ring, t, v):
    """Returns (-1)^t * v."""
    return np.where(t[:, None, None].astype(bool), ring.neg(v), v)


def _bits(x, nbits):
    """(nbits, N) bits of x, most significant first."""
    return ((x[None, :] >> np.arange(nbits - 1, -1, -1, dtype=np.uint64)[:, None]) & np.uint64(1)).astype(np.intp)


def gen(ring, nbits, alpha, beta, rng):
    """Key pair for N gates; alpha (N,) uint64 below 2^nbits, beta (N, d) ring elements."""
    n, d = beta.shape[:2]
    seeds = rng.integers(0, 256, (2 * n, 16), dtype=np.uint8)
    s, t = seeds, np.repeat(np.array([0, 1], np.uint8), n)
    va, rows = np.zeros_like(beta), np.arange(2 * n)
    cw = {k: [] for k in ("s", "v", "tl", "tr")}
    for a in _bits(alpha, nbits):
        sd, vd, td = _parts(ring, _expand(ring, s, d), d)
        a2 = np.tile(a, 2)
        keep, lose = (sd[rows, a2], vd[rows, a2]), (sd[rows, 1 - a2], vd[rows, 1 - a2])
        t1 = t[n:]
        scw = lose[0][:n] ^ lose[0][n:]
        vcw = _neg_if(ring, t1, ring.sub(ring.sub(lose[1][n:], lose[1][:n]), va))
        vcw = ring.add(vcw, _neg_if(ring, t1, beta) * a.astype(np.uint64)[:, None, None])
        va = ring.add(ring.sub(ring.add(va, keep[1][:n]), keep[1][n:]), _neg_if(ring, t1, vcw))
        tl, tr = td[:n, 0] ^ td[n:, 0] ^ a ^ 1, td[:n, 1] ^ td[n:, 1] ^ a
        tk = np.tile(np.where(a, tr, tl), 2).astype(np.uint8)
        s = keep[0] ^ (t[:, None] * np.tile(scw, (2, 1)))
        t = td[rows, a2] ^ (t & tk)
        for k, x in zip(cw, (scw, vcw, tl.astype(np.uint8), tr.astype(np.uint8))):
            cw[k].append(x)
    last = _neg_if(ring, t[n:], ring.sub(ring.sub(_final(ring, s[n:], d), _final(ring, s[:n], d)), va))
    return {k: np.stack(x, 1) for k, x in cw.items()} | dict(last=last, seed=seeds.reshape(2, n, 16))


def take(key, sl):
    """Keys of the gates in slice sl."""
    return {k: v[:, sl] if k == "seed" else v[sl] for k, v in key.items()}


def eval(ring, nbits, key, x):
    """Outputs (2, N, d) of both parties on public inputs x (N,) uint64."""
    n, d = key["last"].shape[:2]
    cw = {k: np.concatenate([v, v]) for k, v in key.items() if k != "seed"}
    s, t = key["seed"].reshape(2 * n, 16), np.repeat(np.array([0, 1], np.uint8), n)
    v, rows = np.zeros((2 * n, d, ring.L), np.uint64), np.arange(2 * n)
    for lvl, xi in enumerate(_bits(np.tile(x, 2), nbits)):
        sx, vx, tx = _parts(ring, _expand(ring, s, d)[rows, xi], d)
        v = ring.add(ring.add(v, vx), cw["v"][:, lvl] * t.astype(np.uint64)[:, None, None])
        s = sx ^ (t[:, None] * cw["s"][:, lvl])
        t = tx ^ (t & np.where(xi, cw["tr"][:, lvl], cw["tl"][:, lvl]))
    v = ring.add(ring.add(v, _final(ring, s, d)), cw["last"] * t.astype(np.uint64)[:, None, None])
    return np.stack([v[:n], ring.neg(v[n:])])


def key_bytes(ring, nbits, d):
    """Size of one party's key for one gate."""
    return 16 + nbits * (16 + d * ring.bits // 8) + -(-2 * nbits // 8) + d * ring.bits // 8
