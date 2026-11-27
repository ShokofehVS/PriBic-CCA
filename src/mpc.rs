//! One server of three-party replicated secret sharing (RSS) with DCF-based comparisons.
//!
//! Server P_d holds components d and d+1 of every sharing. In the malicious variant each sharing
//! also carries the components of its tag α·x, products and lifted FSS outputs are queued for a
//! batched MAC check, and the check runs before every opening of a decision.

use std::sync::{
    Arc, Mutex,
    mpsc::{Receiver, Sender},
};

use num_traits::{WrappingAdd, WrappingMul, WrappingSub, Zero};
use rand09::{RngCore, SeedableRng, rngs::StdRng};

use crate::{
    algebra::block::Block,
    dealer::{DealerStats, Gates, Mat, Req},
    fss::{Dcf, Fss},
    net::{Link, Net},
    ring::{Mode, Payload, Ring},
};

const LOW63: u64 = (1 << 63) - 1;

/// Stops this server: an honest server aborts when a check fails.
pub fn abort(msg: &str) -> ! {
    panic!("Abort: {msg}")
}

pub fn rand<R: Ring>(rng: &mut impl RngCore) -> R {
    let mut b = [0u8; 16];
    rng.fill_bytes(&mut b);
    R::read(&b[..R::BYTES])
}

fn rands<R: Ring>(rng: &mut impl RngCore, n: usize) -> Vec<R> {
    (0..n).map(|_| rand(rng)).collect()
}

/// Elementwise f(a, b), broadcasting a length-1 operand.
fn zipv<R: Ring>(a: &[R], b: &[R], f: impl Fn(R, R) -> R) -> Vec<R> {
    match (a.len(), b.len()) {
        (n, 1) if n != 1 => a.iter().map(|&x| f(x, b[0])).collect(),
        (1, n) if n != 1 => b.iter().map(|&y| f(a[0], y)).collect(),
        (n, m) => {
            assert_eq!(n, m, "length mismatch");
            a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
        }
    }
}

/// This server's two components of a sharing, v, and of its tag, t (empty if semi-honest).
#[derive(Clone, Debug, Default)]
pub struct Sh<R> {
    pub v: [Vec<R>; 2],
    pub t: [Vec<R>; 2],
}

impl<R: Ring> Sh<R> {
    pub fn len(&self) -> usize {
        self.v[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Applies f to the components and, if present, to the tag components.
    fn map(&self, f: impl Fn(&[R]) -> Vec<R>) -> Self {
        let t = |a: &[R]| if a.is_empty() { vec![] } else { f(a) };
        Sh {
            v: [f(&self.v[0]), f(&self.v[1])],
            t: [t(&self.t[0]), t(&self.t[1])],
        }
    }

    fn zip(&self, o: &Self, f: impl Fn(R, R) -> R + Copy) -> Self {
        let z = |a: &[R], b: &[R]| zipv(a, b, f);
        Sh {
            v: [z(&self.v[0], &o.v[0]), z(&self.v[1], &o.v[1])],
            t: [z(&self.t[0], &o.t[0]), z(&self.t[1], &o.t[1])],
        }
    }

    pub fn add(&self, o: &Self) -> Self {
        self.zip(o, |a, b| a.wrapping_add(&b))
    }

    pub fn sub(&self, o: &Self) -> Self {
        self.zip(o, |a, b| a.wrapping_sub(&b))
    }

    pub fn scale(&self, c: i64) -> Self {
        let c = R::from_i64(c);
        self.map(|a| a.iter().map(|x| x.wrapping_mul(&c)).collect())
    }

    /// Product with public values c, one per element.
    pub fn scale_each(&self, c: &[R]) -> Self {
        self.map(|a| zipv(a, c, |x, y| x.wrapping_mul(&y)))
    }

    pub fn gather(&self, idx: &[usize]) -> Self {
        self.map(|a| idx.iter().map(|&i| a[i]).collect())
    }

    pub fn range(&self, from: usize, to: usize) -> Self {
        self.map(|a| a[from..to].to_vec())
    }

    pub fn cat(xs: &[&Self]) -> Self {
        let c = |f: fn(&Self) -> &[Vec<R>; 2], k: usize| -> Vec<R> {
            xs.iter().flat_map(|x| f(x)[k].iter().copied()).collect()
        };
        Sh {
            v: [c(|x| &x.v, 0), c(|x| &x.v, 1)],
            t: [c(|x| &x.t, 0), c(|x| &x.t, 1)],
        }
    }

    /// Sums of consecutive blocks of k elements.
    pub fn block_sums(&self, k: usize) -> Self {
        self.map(|a| {
            a.chunks(k.max(1))
                .map(|c| c.iter().fold(R::zero(), |s, x| s.wrapping_add(x)))
                .collect()
        })
    }

    pub fn sum(&self) -> Self {
        self.block_sums(self.len())
    }

    /// Writes x into the positions idx.
    pub fn scatter(&mut self, idx: &[usize], x: &Self) {
        for (dst, src) in self
            .v
            .iter_mut()
            .chain(&mut self.t)
            .zip(x.v.iter().chain(&x.t))
        {
            for (&i, &s) in idx.iter().zip(src) {
                dst[i] = s;
            }
        }
    }
}

/// How the elements of x and y are multiplied.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// Elementwise; y may have length 1.
    Elem,
    /// x has n * k elements, y has k; the result has the n dot products of x's blocks with y.
    Dot(usize),
}

/// A product request: x, y and how their elements are multiplied.
pub type MulReq<'a, R> = (&'a Sh<R>, &'a Sh<R>, Kind);

/// An injected deviation of one server, used by the tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dev {
    /// Additive error on the value (v) and tag (t) of its multiplication message.
    Mul,
    /// Additive error on the component it sends in an opening.
    Open,
    /// Additive error on the value and tag of its lift message.
    Lift,
    /// Additive error on the value of its DCF output.
    FssValue,
    /// Evaluates its DCF key at a wrong point.
    FssPoint,
    /// Additive error on its messages in the MAC check.
    Check,
}

#[derive(Clone, Copy, Debug)]
pub struct Tamper {
    pub dev: Dev,
    pub party: usize,
    /// The deviation applies to the at-th event of its kind (0-based).
    pub at: usize,
    pub v: u128,
    pub t: u128,
}

pub struct DealerLink<M: Mode> {
    pub req: Option<Sender<Req>>,
    pub mat: Receiver<Mat<M>>,
    pub stats: Arc<Mutex<DealerStats>>,
}

pub struct Party<M: Mode> {
    pub id: usize,
    pub net: Net,
    dealer: DealerLink<M>,
    next: StdRng,
    prev: StdRng,
    alpha: [M::R; 2],
    pending: Vec<Sh<M::R>>,
    dcf: Dcf,
    pub tamper: Option<Tamper>,
    events: [usize; 6],
    /// Opened decision bits and argmax indices.
    pub opened: [u64; 2],
    /// Wall-clock time spent waiting for dealer material.
    pub dealer_wait: f64,
}

/// PRF seed of the key shared by P_d and P_{d+1}.
fn pair_seed(seed: u64, d: usize) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (d as u64 + 1) << 56
}

pub fn dcf_session(seed: u64) -> Dcf {
    Dcf::new(Block::from(seed as u128 | 1 << 100))
}

impl<M: Mode> Party<M> {
    pub fn new(id: usize, links: [Option<Link>; 3], dealer: DealerLink<M>, seed: u64) -> Self {
        let mut p = Party {
            id,
            net: Net::new(links, None),
            dealer,
            next: StdRng::seed_from_u64(pair_seed(seed, id)),
            prev: StdRng::seed_from_u64(pair_seed(seed, (id + 2) % 3)),
            alpha: [M::R::zero(); 2],
            pending: vec![],
            dcf: dcf_session(seed),
            tamper: None,
            events: [0; 6],
            opened: [0; 2],
            dealer_wait: 0.0,
        };
        if M::MAL {
            let a = p.sh(Req::Alpha);
            p.alpha = [a.v[0][0], a.v[1][0]];
        }
        p
    }

    fn prev_id(&self) -> usize {
        (self.id + 2) % 3
    }

    fn next_id(&self) -> usize {
        (self.id + 1) % 3
    }

    /// Returns the deviation's errors if this server deviates at this event.
    fn deviate(&mut self, dev: Dev) -> Option<(M::R, M::R)> {
        let k = dev as usize;
        self.events[k] += 1;
        let t = self
            .tamper
            .filter(|t| t.dev == dev && t.party == self.id && t.at == self.events[k] - 1)?;
        let r = |x: u128| M::R::read(&x.to_le_bytes()[..M::R::BYTES]);
        Some((r(t.v), r(t.t)))
    }

    // ------------------------------------------------------------------ dealer

    /// Sends a request that the dealer does not answer.
    pub fn notify(&mut self, req: Req) {
        if let Some(tx) = &self.dealer.req {
            tx.send(req).expect("dealer stopped");
        }
    }

    pub fn dealer_stats(&self) -> Arc<Mutex<DealerStats>> {
        self.dealer.stats.clone()
    }

    pub fn material(&mut self, req: Req) -> Mat<M> {
        self.notify(req);
        let t = crate::net::wall();
        let m = self.dealer.mat.recv().expect("dealer stopped");
        self.dealer_wait += crate::net::wall() - t;
        m
    }

    pub fn sh(&mut self, req: Req) -> Sh<M::R> {
        match self.material(req) {
            Mat::Sh(s) => s,
            _ => panic!("unexpected dealer material"),
        }
    }

    // ------------------------------------------------------------------ local operations

    /// Sharing of zeros of length n (tags included in the malicious variant).
    pub fn zeros(&self, n: usize) -> Sh<M::R> {
        let z = vec![M::R::zero(); n];
        let t = if M::MAL { z.clone() } else { vec![] };
        Sh {
            v: [z.clone(), z],
            t: [t.clone(), t],
        }
    }

    /// x + c for public c (length n or 1).
    pub fn add_pub(&self, x: &Sh<M::R>, c: &[M::R]) -> Sh<M::R> {
        let mut y = x.clone();
        // component 0 is the first component of P0 and the second of P2
        if let Some(k) = [Some(0), None, Some(1)][self.id] {
            y.v[k] = zipv(&y.v[k], c, |a, b| a.wrapping_add(&b));
        }
        for k in 0..2 {
            if M::MAL {
                let a = self.alpha[k];
                y.t[k] = zipv(&y.t[k], c, |t, c| t.wrapping_add(&a.wrapping_mul(&c)));
            }
        }
        y
    }

    pub fn public(&self, c: &[M::R]) -> Sh<M::R> {
        self.add_pub(&self.zeros(c.len()), c)
    }

    /// A random sharing from the pairwise PRF keys, without tags.
    fn prf_sharing(&mut self, n: usize) -> Sh<M::R> {
        Sh {
            v: [rands(&mut self.prev, n), rands(&mut self.next, n)],
            t: Default::default(),
        }
    }

    fn zero_share(&mut self, n: usize) -> Vec<M::R> {
        let (a, b): (Vec<M::R>, Vec<M::R>) = (rands(&mut self.next, n), rands(&mut self.prev, n));
        zipv(&a, &b, |x, y| x.wrapping_sub(&y))
    }

    // ------------------------------------------------------------------ communication

    /// One round: products of the pairs in `muls` and openings of `opens` (full: in the whole
    /// ring, otherwise modulo 2^64). Returns the opened values and the product sharings.
    pub fn round(
        &mut self,
        opens: &[(&Sh<M::R>, bool)],
        muls: &[MulReq<M::R>],
    ) -> (Vec<Vec<M::R>>, Vec<Sh<M::R>>) {
        let w = M::R::BYTES;
        let mut to_prev = vec![];
        let mut mine = vec![];
        for (x, y, kind) in muls {
            let mut z = self.local_mul(&x.v, &y.v, *kind);
            let mut t = if M::MAL {
                self.local_mul(&x.t, &y.v, *kind)
            } else {
                vec![]
            };
            // untagged products in the malicious variant are those of the MAC check
            let dev = if M::MAL && t.is_empty() {
                Dev::Check
            } else {
                Dev::Mul
            };
            if !z.is_empty()
                && let Some((ev, et)) = self.deviate(dev)
            {
                z[0] = z[0].wrapping_add(&ev);
                if !t.is_empty() {
                    t[0] = t[0].wrapping_add(&et);
                }
            }
            z.iter().chain(&t).for_each(|e| e.write(&mut to_prev));
            mine.push((z, t));
        }
        let ser = |a: &[M::R], full: bool, out: &mut Vec<u8>| {
            a.iter().for_each(|e| {
                if full {
                    e.write(out)
                } else {
                    out.extend_from_slice(&e.low().to_le_bytes())
                }
            })
        };
        let mut hashed = vec![];
        for (x, full) in opens {
            let mut sent = x.v[1].clone();
            if !x.is_empty()
                && let Some((ev, _)) = self.deviate(Dev::Open)
            {
                sent[0] = sent[0].wrapping_add(&ev);
            }
            ser(&sent, *full, &mut to_prev);
            ser(&x.v[0], *full, &mut hashed);
        }
        let mal_open = M::MAL && opens.iter().any(|(x, _)| !x.is_empty());
        self.net.round();
        let (prev, next) = (self.prev_id(), self.next_id());
        if !to_prev.is_empty() {
            self.net.send(prev, &to_prev);
        }
        if mal_open {
            self.net.send(next, blake3::hash(&hashed).as_bytes());
        }
        let from_next = if to_prev.is_empty() {
            vec![]
        } else {
            self.net.recv(next)
        };
        if mal_open {
            let h = self.net.recv(prev);
            let n: usize = muls
                .iter()
                .zip(&mine)
                .map(|(_, (z, t))| (z.len() + t.len()) * w)
                .sum();
            if blake3::hash(&from_next[n..]).as_bytes()[..] != h[..] {
                abort("hash mismatch in opening");
            }
        }
        // products: own component d and the received component d+1
        let mut pos = 0;
        // reads n elements, of w bytes or, if reduced, of 8 bytes
        let mut take = |n: usize, full: bool| -> Vec<M::R> {
            let b = if full { w } else { 8 };
            let v = from_next[pos..pos + n * b].chunks(b);
            pos += n * b;
            if full {
                v.map(M::R::read).collect()
            } else {
                v.map(|c| M::R::from_u64(u64::from_le_bytes(c.try_into().unwrap())))
                    .collect()
            }
        };
        let mut prods = vec![];
        for (z, t) in mine {
            let (zn, tn) = (take(z.len(), true), take(t.len(), true));
            let s = Sh {
                v: [z, zn],
                t: [t, tn],
            };
            if !s.t[0].is_empty() {
                self.pending.push(s.clone());
            }
            prods.push(s);
        }
        let mut out = vec![];
        for (x, full) in opens {
            let n = x.len();
            let got = take(n, *full);
            out.push(
                (0..n)
                    .map(|i| {
                        let s = x.v[0][i].wrapping_add(&x.v[1][i]).wrapping_add(&got[i]);
                        if *full { s } else { M::R::from_u64(s.low()) }
                    })
                    .collect(),
            );
        }
        (out, prods)
    }

    /// z_d = x_d (y_d + y_{d+1}) + x_{d+1} y_d plus a zero sharing, summed per Dot block.
    fn local_mul(&mut self, x: &[Vec<M::R>; 2], y: &[Vec<M::R>; 2], kind: Kind) -> Vec<M::R> {
        let f = |i: usize, j: usize| {
            x[0][i]
                .wrapping_mul(&y[0][j].wrapping_add(&y[1][j]))
                .wrapping_add(&x[1][i].wrapping_mul(&y[0][j]))
        };
        let z: Vec<M::R> = match kind {
            Kind::Elem => {
                let one = y[0].len() == 1;
                (0..x[0].len())
                    .map(|i| f(i, if one { 0 } else { i }))
                    .collect()
            }
            Kind::Dot(k) => (0..x[0].len() / k.max(1))
                .map(|i| (0..k).fold(M::R::zero(), |s, j| s.wrapping_add(&f(i * k + j, j))))
                .collect(),
        };
        let r = self.zero_share(z.len());
        zipv(&z, &r, |a, b| a.wrapping_add(&b))
    }

    /// Converts additive shares held by P0 and P1 (values, then tags) into a sharing:
    /// components (c0, o0 - c0 + o1 - c2, c2) with c0 and c2 from the PRF keys P0-P2 and P1-P2.
    fn lift(&mut self, o: Option<Vec<M::R>>, n: usize) -> Sh<M::R> {
        let total = if M::MAL { 2 * n } else { n };
        let w = M::R::BYTES;
        self.net.round();
        let (c, own) = match self.id {
            2 => {
                let c2 = rands(&mut self.prev, total);
                let c0 = rands(&mut self.next, total);
                (c2, c0)
            }
            id => {
                let c = if id == 0 {
                    rands(&mut self.prev, total)
                } else {
                    rands(&mut self.next, total)
                };
                let mut m = zipv(&o.unwrap(), &c, |a, b| a.wrapping_sub(&b));
                if total > 0
                    && let Some((ev, et)) = self.deviate(Dev::Lift)
                {
                    m[0] = m[0].wrapping_add(&ev);
                    if M::MAL {
                        m[n] = m[n].wrapping_add(&et);
                    }
                }
                let mut b = vec![];
                m.iter().for_each(|e| e.write(&mut b));
                let peer = 1 - id;
                self.net.send(peer, &b);
                let got: Vec<M::R> = self.net.recv(peer).chunks(w).map(M::R::read).collect();
                let mid = zipv(&m, &got, |a, b| a.wrapping_add(&b));
                if id == 0 { (c, mid) } else { (mid, c) }
            }
        };
        let split = |a: &[M::R]| (a[..n].to_vec(), a[n..].to_vec());
        let ((v0, t0), (v1, t1)) = (split(&c), split(&own));
        let s = Sh {
            v: [v0, v1],
            t: [t0, t1],
        };
        if M::MAL {
            self.pending.push(s.clone());
        }
        s
    }

    // ------------------------------------------------------------------ comparisons

    fn gates<G: Payload<M::R>>(
        &mut self,
        req: Req,
        pick: fn(Mat<M>) -> Option<Gates<M::R, G>>,
    ) -> Gates<M::R, G> {
        pick(self.material(req)).expect("unexpected dealer material")
    }

    /// One batch of comparison gates on `plain` and select gates on `sel`, plus the products
    /// `muls` sent with the opening. Returns [plain >= 0], [sel >= 0], sel * [sel >= 0] and
    /// the products. Two rounds: opening of the masked inputs, then the lift.
    pub fn compare(
        &mut self,
        plain: &Sh<M::R>,
        sel: &Sh<M::R>,
        muls: &[MulReq<M::R>],
    ) -> (Sh<M::R>, Sh<M::R>, Sh<M::R>, Vec<Sh<M::R>>) {
        let (np, ns) = (plain.len(), sel.len());
        let gp = self.gates(Req::Cmp(np), |m| {
            if let Mat::Cmp(g) = m { Some(g) } else { None }
        });
        let gs = self.gates(Req::Sel(ns), |m| {
            if let Mat::Sel(g) = m { Some(g) } else { None }
        });
        let (xp, xs) = (plain.add(&gp.r), sel.add(&gs.r));
        let (opened, prods) = self.round(&[(&xp, false), (&xs, false)], muls);
        let o = (self.id < 2).then(|| {
            let mut v = vec![M::R::zero(); np + 2 * ns];
            let mut t = if M::MAL { v.clone() } else { vec![] };
            let b = self.id as u8;
            let eval = |p: &mut Self, h: M::R| {
                let mut x = h.low() & LOW63;
                if p.deviate(Dev::FssPoint).is_some() {
                    x ^= 1;
                }
                x
            };
            for (i, (key, off)) in gp.keys.into_iter().zip(&gp.offs).enumerate() {
                let x = eval(self, opened[0][i]);
                let y: M::Cmp = Fss::eval(&self.dcf, b, key, x).unwrap().wrapping_add(off);
                v[i] = y.get(0);
                if M::MAL {
                    t[i] = y.get(1);
                }
            }
            for (i, (key, off)) in gs.keys.into_iter().zip(&gs.offs).enumerate() {
                let x = eval(self, opened[1][i]);
                let y: M::Sel = Fss::eval(&self.dcf, b, key, x).unwrap().wrapping_add(off);
                v[np + i] = y.get(0);
                v[np + ns + i] = y.get(1);
                if M::MAL {
                    t[np + i] = y.get(2);
                    t[np + ns + i] = y.get(3);
                }
            }
            if np + ns > 0
                && let Some((ev, _)) = self.deviate(Dev::FssValue)
            {
                v[0] = v[0].wrapping_add(&ev);
            }
            v.extend(t);
            v
        });
        let l = self.lift(o, np + 2 * ns);
        // b = (1 - m) - (1 - 2m) t, with m the top bit of the opened value
        let msb = |h: &[M::R]| h.iter().map(|x| x.low() >> 63).collect::<Vec<_>>();
        let bit = |p: &Self, t: &Sh<M::R>, m: &[u64]| {
            let coef: Vec<M::R> = m
                .iter()
                .map(|&m| M::R::from_i64(2 * m as i64 - 1))
                .collect();
            let cst: Vec<M::R> = m.iter().map(|&m| M::R::from_u64(1 - m)).collect();
            p.add_pub(&t.scale_each(&coef), &cst)
        };
        let (mp, ms) = (msb(&opened[0]), msb(&opened[1]));
        let bp = bit(self, &l.range(0, np), &mp);
        let bs = bit(self, &l.range(np, np + ns), &ms);
        // b x = b x̂ - (1 - m) r + (1 - 2m) (t r)
        let c1: Vec<M::R> = ms.iter().map(|&m| M::R::from_u64(1 - m)).collect();
        let c2: Vec<M::R> = ms
            .iter()
            .map(|&m| M::R::from_i64(1 - 2 * m as i64))
            .collect();
        let bx = bs
            .scale_each(&opened[1])
            .sub(&gs.r.scale_each(&c1))
            .add(&l.range(np + ns, np + 2 * ns).scale_each(&c2));
        (bp, bs, bx, prods)
    }

    /// Index of the first maximum of x, and [plain >= 0] computed in the first level's batch.
    /// Each level opens the masked differences and lifts the select outputs; from the second
    /// level on, the index products are sent with the next level's opening.
    pub fn argmax(&mut self, x: &Sh<M::R>, plain: &Sh<M::R>) -> (Sh<M::R>, Sh<M::R>) {
        enum Idx<R> {
            Pub(Vec<i64>),
            Shared(Sh<R>),
        }
        let r = |v: &[i64]| v.iter().map(|&i| M::R::from_i64(i)).collect::<Vec<_>>();
        let mut v = x.clone();
        let mut idx = Idx::Pub((0..x.len() as i64).collect());
        let mut pend: Option<(Sh<M::R>, Sh<M::R>, Sh<M::R>, Sh<M::R>)> = None;
        let mut bits = None;
        while v.len() > 1 || bits.is_none() {
            let h = v.len() / 2;
            let ev: Vec<usize> = (0..h).map(|i| 2 * i).collect();
            let od: Vec<usize> = (0..h).map(|i| 2 * i + 1).collect();
            let rest: Vec<usize> = (2 * h..v.len()).collect();
            let (a, c) = (v.gather(&ev), v.gather(&od));
            let muls: Vec<_> = pend.iter().map(|(b, d, _, _)| (b, d, Kind::Elem)).collect();
            let p = if bits.is_none() {
                plain.clone()
            } else {
                self.zeros(0)
            };
            let (bp, bs, bx, prods) = self.compare(&p, &a.sub(&c), &muls);
            bits.get_or_insert(bp);
            if let Some((_, _, ic, ri)) = pend.take() {
                idx = Idx::Shared(Sh::cat(&[&ic.add(&prods[0]), &ri]));
            }
            v = Sh::cat(&[&c.add(&bx), &v.gather(&rest)]);
            match &idx {
                Idx::Pub(ix) => {
                    let d: Vec<i64> = (0..h).map(|i| ix[2 * i] - ix[2 * i + 1]).collect();
                    let ic: Vec<i64> = od.iter().map(|&i| ix[i]).collect();
                    let rs: Vec<i64> = rest.iter().map(|&i| ix[i]).collect();
                    let sel = self.add_pub(&bs.scale_each(&r(&d)), &r(&ic));
                    idx = Idx::Shared(Sh::cat(&[&sel, &self.public(&r(&rs))]));
                }
                Idx::Shared(s) => {
                    let (ia, ic) = (s.gather(&ev), s.gather(&od));
                    pend = Some((bs, ia.sub(&ic), ic, s.gather(&rest)));
                }
            }
        }
        if let Some((b, d, ic, ri)) = pend {
            let (_, p) = self.round(&[], &[(&b, &d, Kind::Elem)]);
            idx = Idx::Shared(Sh::cat(&[&ic.add(&p[0]), &ri]));
        }
        let idx = match idx {
            Idx::Pub(ix) => self.public(&r(&ix)),
            Idx::Shared(s) => s,
        };
        (bits.unwrap(), idx)
    }

    // ------------------------------------------------------------------ checks and openings

    /// Batched MAC check of all queued products and lifted values (SPDZ2k style), with secret
    /// coefficients chi from the PRF keys: y = sum chi z + nu is opened, then
    /// u = sum chi tau + alpha nu - y alpha, which must be zero.
    pub fn check(&mut self) {
        if !M::MAL || self.pending.is_empty() {
            return;
        }
        let z = Sh::cat(&self.pending.iter().collect::<Vec<_>>());
        self.pending.clear();
        let n = z.len();
        let chi = self.prf_sharing(n);
        let nu = self.sh(Req::Rho);
        let untagged = |a: &[Vec<M::R>; 2]| Sh {
            v: a.clone(),
            t: Default::default(),
        };
        let (zv, zt) = (untagged(&z.v), untagged(&z.t));
        let (_, p) = self.round(&[], &[(&zv, &chi, Kind::Dot(n)), (&zt, &chi, Kind::Dot(n))]);
        let y = Sh {
            v: [0, 1].map(|k| vec![p[0].v[k][0].wrapping_add(&nu.v[k][0])]),
            t: Default::default(),
        };
        let yo = self.round(&[(&y, true)], &[]).0[0][0];
        let u = Sh {
            v: [0, 1].map(|k| {
                let w = p[1].v[k][0].wrapping_add(&nu.t[k][0]);
                vec![w.wrapping_sub(&self.alpha[k].wrapping_mul(&yo))]
            }),
            t: Default::default(),
        };
        if self.round(&[(&u, true)], &[]).0[0][0] != M::R::zero() {
            abort("MAC check failed");
        }
    }

    /// Checks, then opens x modulo 2^64 as signed integers. `index` counts it as an argmax index.
    pub fn reveal(&mut self, x: &Sh<M::R>, index: bool) -> Vec<i64> {
        self.check();
        self.opened[index as usize] += x.len() as u64;
        self.round(&[(x, false)], &[]).0[0]
            .iter()
            .map(|e| e.low() as i64)
            .collect()
    }
}
