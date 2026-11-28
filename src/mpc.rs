//! One server of three-party replicated secret sharing (RSS) with DCF-based comparisons.
//!
//! Server P_d holds components d and d+1 of every sharing. A batch of comparisons is evaluated
//! by a pair (a, b) = (P_e, P_{e+1}); the helper h = P_{e+2} only holds components. The pair
//! receives the masked inputs in the same round as the products or the lift they depend on, and
//! keeps the gate outputs as additive shares until a later round lifts them to RSS. In the
//! malicious variant each sharing also carries the components of its tag α·x; products and lifted
//! outputs are queued for a batched MAC check, the pair's openings are cross-checked by hashes,
//! and both checks run before every opening of a decision.

use std::sync::{
    Arc, Mutex,
    mpsc::{Receiver, Sender},
};

use num_traits::{WrappingAdd, WrappingMul, WrappingSub, Zero};
use rand09::{RngCore, SeedableRng, rngs::StdRng};

use crate::{
    algebra::block::Block,
    dealer::{DealerStats, Gates, Mat, Req},
    fss::Dcf,
    net::{Link, Net},
    ring::{Mode, Payload, Ring},
};

const PREV: usize = 0;
const NEXT: usize = 1;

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

fn low<R: Ring>(x: &[R]) -> Vec<u64> {
    x.iter().map(|e| e.low()).collect()
}

fn bytes64(x: &[u64]) -> Vec<u8> {
    x.iter().flat_map(|e| e.to_le_bytes()).collect()
}

/// This server's two components of a sharing, v, and of its tag, t (empty if semi-honest).
/// A pair's additive shares use the same type: the share is in v[0] and t[0], v[1] and t[1] are
/// zero, and the helper holds zeros.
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

    /// Elements at even positions below 2h, at odd positions, and from 2h on (h = len / 2).
    fn pairs(&self) -> (Self, Self, Self) {
        let h = self.len() / 2;
        (
            self.gather(&(0..h).map(|i| 2 * i).collect::<Vec<_>>()),
            self.gather(&(0..h).map(|i| 2 * i + 1).collect::<Vec<_>>()),
            self.range(2 * h, self.len()),
        )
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
    /// Additive error on the component it sends when opening a decision.
    Open,
    /// Additive error on the component it sends when opening to a pair.
    Pair,
    /// Additive error on the value and tag of its lift message.
    Lift,
    /// Additive error on the value of its DCF output.
    FssValue,
    /// Evaluates its DCF key at a wrong point.
    FssPoint,
    /// Additive error on its shares in the MAC check.
    Check,
    /// Additive error on the additive share it sends to prev only.
    Split,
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

/// The messages of one round to the previous and the next server, and those received.
#[derive(Default)]
struct Wire {
    out: [Vec<u8>; 2],
    inp: [Vec<u8>; 2],
    pos: [usize; 2],
}

impl Wire {
    fn put<R: Ring>(&mut self, to: usize, x: &[R], full: bool) {
        for e in x {
            if full {
                e.write(&mut self.out[to]);
            } else {
                self.out[to].extend_from_slice(&e.low().to_le_bytes());
            }
        }
    }

    fn raw(&mut self, from: usize, n: usize) -> &[u8] {
        let p = self.pos[from];
        self.pos[from] += n;
        &self.inp[from][p..p + n]
    }

    /// n elements, of the ring or, if reduced, of 64 bits.
    fn get<R: Ring>(&mut self, from: usize, n: usize, full: bool) -> Vec<R> {
        let b = if full { R::BYTES } else { 8 };
        self.raw(from, n * b)
            .chunks(b)
            .map(|c| {
                if full {
                    R::read(c)
                } else {
                    R::from_u64(u64::from_le_bytes(c.try_into().unwrap()))
                }
            })
            .collect()
    }
}

/// Index sharing during the argmax: public at the first level.
enum Idx<R> {
    Pub(Vec<i64>),
    Shared(Sh<R>),
}

pub struct Party<M: Mode> {
    pub id: usize,
    pub net: Net,
    dealer: DealerLink<M>,
    next: StdRng,
    prev: StdRng,
    alpha: [M::R; 2],
    pending: Vec<Sh<M::R>>,
    /// Pair-opened components to hash for prev, and received ones whose hash comes from next.
    hs: blake3::Hasher,
    he: blake3::Hasher,
    hashed: bool,
    dcf: Dcf,
    calls: usize,
    pub tamper: Option<Tamper>,
    events: [usize; 8],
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
            hs: blake3::Hasher::new(),
            he: blake3::Hasher::new(),
            hashed: false,
            dcf: dcf_session(seed),
            calls: 0,
            tamper: None,
            events: [0; 8],
            opened: [0; 2],
            dealer_wait: 0.0,
        };
        if M::MAL {
            let a = p.sh(Req::Alpha);
            p.alpha = [a.v[0][0], a.v[1][0]];
        }
        p
    }

    /// This server's role for the pair (P_e, P_{e+1}): 0 = a, 1 = b, 2 = helper.
    fn role(&self, e: usize) -> usize {
        (self.id + 3 - e) % 3
    }

    /// The pair of the next comparison batch; it rotates to spread the DCF evaluations.
    fn pair(&mut self) -> usize {
        self.calls += 1;
        (self.calls - 1) % 3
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

    /// Adds the deviation's value error to x[0] and tag error to t[0].
    fn tamper_with(&mut self, dev: Dev, x: &mut [M::R], t: &mut [M::R]) {
        if !x.is_empty()
            && let Some((ev, et)) = self.deviate(dev)
        {
            x[0] = x[0].wrapping_add(&ev);
            if let Some(t) = t.first_mut() {
                *t = t.wrapping_add(&et);
            }
        }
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

    fn cmp_gates(&mut self, n: usize, k: usize, e: usize) -> Gates<M::R, M::Cmp> {
        match self.material(Req::Cmp(n, k, e)) {
            Mat::Cmp(g) => g,
            _ => panic!("unexpected dealer material"),
        }
    }

    fn sel_gates(&mut self, n: usize, k: usize, e: usize) -> Gates<M::R, M::Sel> {
        match self.material(Req::Sel(n, k, e)) {
            Mat::Sel(g) => g,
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

    /// Pair e's additive shares of x: a takes components e and e+1, b takes e+2.
    fn to_pair(&self, e: usize, x: &Sh<M::R>) -> Sh<M::R> {
        let s = |c: &[Vec<M::R>; 2]| match self.role(e) {
            0 => zipv(&c[0], &c[1], |a, b| a.wrapping_add(&b)),
            1 => c[1].clone(),
            _ => vec![M::R::zero(); c[0].len()],
        };
        let (v, t) = (s(&x.v), s(&x.t));
        Sh {
            v: [v.clone(), vec![M::R::zero(); v.len()]],
            t: [t.clone(), vec![M::R::zero(); t.len()]],
        }
    }

    /// Pair-additive x + c for public c.
    fn pair_add_pub(&self, e: usize, x: &Sh<M::R>, c: &[M::R]) -> Sh<M::R> {
        let mut y = x.clone();
        if self.role(e) == 0 {
            y.v[0] = zipv(&y.v[0], c, |a, b| a.wrapping_add(&b));
        }
        if M::MAL {
            let a = match self.role(e) {
                0 => self.alpha[0].wrapping_add(&self.alpha[1]),
                1 => self.alpha[1],
                _ => M::R::zero(),
            };
            y.t[0] = zipv(&y.t[0], c, |t, c| t.wrapping_add(&a.wrapping_mul(&c)));
        }
        y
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

    // ------------------------------------------------------------------ one round
    //
    // A round is built by the w_* calls, which write the messages and return what is known before
    // the round, then `flush`, then the r_* calls in the same order, which read the messages.

    fn flush(&mut self, w: &mut Wire) {
        self.net.round();
        let (p, n) = ((self.id + 2) % 3, (self.id + 1) % 3);
        self.net.send(p, &w.out[PREV]);
        self.net.send(n, &w.out[NEXT]);
        w.inp = [self.net.recv(p), self.net.recv(n)];
    }

    /// Products: this server's share z_d goes to prev. Returns the sharings with component d+1
    /// still zero.
    fn w_mul(&mut self, w: &mut Wire, muls: &[MulReq<M::R>]) -> Vec<Sh<M::R>> {
        muls.iter()
            .map(|(x, y, kind)| {
                let mut z = self.local_mul(&x.v, &y.v, *kind);
                let mut t = if M::MAL {
                    self.local_mul(&x.t, &y.v, *kind)
                } else {
                    vec![]
                };
                // untagged products in the malicious variant are those of the MAC check
                let dev = if M::MAL && x.t[0].is_empty() { Dev::Check } else { Dev::Mul };
                self.tamper_with(dev, &mut z, &mut t);
                w.put(PREV, &z, true);
                w.put(PREV, &t, true);
                let (nz, nt) = (vec![M::R::zero(); z.len()], vec![M::R::zero(); t.len()]);
                Sh {
                    v: [z, nz],
                    t: [t, nt],
                }
            })
            .collect()
    }

    fn r_mul(&mut self, w: &mut Wire, prods: &mut [Sh<M::R>]) {
        for s in prods {
            s.v[1] = w.get(NEXT, s.v[0].len(), true);
            s.t[1] = w.get(NEXT, s.t[0].len(), true);
            if !s.t[0].is_empty() {
                self.pending.push(s.clone());
            }
        }
    }

    /// Lift of pair e's additive shares o to components (ρ_ah, o - ρ_ah - ρ_bh, ρ_bh), with ρ_ah
    /// and ρ_bh from the PRF keys of a and b with the helper; a and b exchange o - ρ. Returns the
    /// sharing with the exchanged part still missing.
    fn w_lift(&mut self, w: &mut Wire, e: usize, o: &Sh<M::R>) -> Sh<M::R> {
        let (n, nt) = (o.len(), o.t[0].len());
        let role = self.role(e);
        if role == 2 {
            let (vb, tb) = (rands(&mut self.prev, n), rands(&mut self.prev, nt));
            let (va, ta) = (rands(&mut self.next, n), rands(&mut self.next, nt));
            return Sh {
                v: [vb, va],
                t: [tb, ta],
            };
        }
        let rng = if role == 0 { &mut self.prev } else { &mut self.next };
        let (c, ct): (Vec<M::R>, Vec<M::R>) = (rands(rng, n), rands(rng, nt));
        let mut m = zipv(&o.v[0], &c, |a, b| a.wrapping_sub(&b));
        let mut mt = zipv(&o.t[0], &ct, |a, b| a.wrapping_sub(&b));
        self.tamper_with(Dev::Lift, &mut m, &mut mt);
        let to = if role == 0 { NEXT } else { PREV };
        w.put(to, &m, true);
        w.put(to, &mt, true);
        if role == 0 {
            Sh {
                v: [c, m],
                t: [ct, mt],
            }
        } else {
            Sh {
                v: [m, c],
                t: [mt, ct],
            }
        }
    }

    fn r_lift(&mut self, w: &mut Wire, e: usize, s: &mut Sh<M::R>) {
        let role = self.role(e);
        if role < 2 {
            let (from, k) = if role == 0 { (NEXT, 1) } else { (PREV, 0) };
            let (m, mt): (Vec<M::R>, Vec<M::R>) =
                (w.get(from, s.len(), true), w.get(from, s.t[k].len(), true));
            s.v[k] = zipv(&s.v[k], &m, |a, b| a.wrapping_add(&b));
            s.t[k] = zipv(&s.t[k], &mt, |a, b| a.wrapping_add(&b));
        }
        if M::MAL {
            self.pending.push(s.clone());
        }
    }

    /// Opening to pair e: a and the helper send their first component of x, known before the
    /// round, to next (b and a respectively).
    fn w_pair(&mut self, w: &mut Wire, e: usize, x: &Sh<M::R>) {
        if self.role(e) != 1 {
            let mut s = x.v[0].clone();
            self.tamper_with(Dev::Pair, &mut s, &mut []);
            w.put(NEXT, &s, false);
        }
    }

    /// The received component; zeros at the helper.
    fn r_pair(&mut self, w: &mut Wire, e: usize, n: usize) -> Vec<u64> {
        if self.role(e) == 2 {
            return vec![0; n];
        }
        low(&w.get::<M::R>(PREV, n, false))
    }

    /// The value opened to pair e from x, complete after the round, and the received component
    /// (zeros at the helper). The received component is hashed for the check against its other
    /// holder, next, which hashes its second component for prev.
    fn pair_value(&mut self, e: usize, x: &Sh<M::R>, got: &[u64]) -> Vec<u64> {
        let role = self.role(e);
        self.hashed = M::MAL;
        if M::MAL && role != 0 {
            self.hs.update(&bytes64(&low(&x.v[1])));
        }
        if role == 2 {
            return got.to_vec();
        }
        if M::MAL {
            self.he.update(&bytes64(got));
        }
        (0..got.len())
            .map(|i| x.v[0][i].low().wrapping_add(x.v[1][i].low()).wrapping_add(got[i]))
            .collect()
    }

    /// Opening to all of a decision: this server sends its first component to next and the hash
    /// of its second to prev (malicious), so that each component comes from both its holders.
    fn w_open(&mut self, w: &mut Wire, x: &Sh<M::R>, full: bool) {
        let mut s = x.v[0].clone();
        self.tamper_with(Dev::Open, &mut s, &mut []);
        w.put(NEXT, &s, full);
        if M::MAL {
            let mut h = Wire::default();
            h.put(0, &x.v[1], full);
            w.out[PREV].extend_from_slice(blake3::hash(&h.out[0]).as_bytes());
        }
    }

    fn r_open(&mut self, w: &mut Wire, x: &Sh<M::R>, full: bool) -> Vec<M::R> {
        let n = x.len();
        let b = if full { M::R::BYTES } else { 8 };
        let raw = w.raw(PREV, n * b).to_vec();
        if M::MAL && blake3::hash(&raw).as_bytes() != w.raw(NEXT, 32) {
            abort("hash mismatch in opening");
        }
        let mut r = Wire::default();
        r.inp[0] = raw;
        let got: Vec<M::R> = r.get(0, n, full);
        (0..n)
            .map(|i| {
                let s = x.v[0][i].wrapping_add(&x.v[1][i]).wrapping_add(&got[i]);
                if full { s } else { M::R::from_u64(s.low()) }
            })
            .collect()
    }

    /// Opening to all from additive shares s; with `pair`, only the pair holds shares.
    fn w_add(&mut self, w: &mut Wire, s: &[M::R], pair: Option<usize>) {
        if pair.is_none_or(|e| self.role(e) != 2) {
            let mut s = s.to_vec();
            self.tamper_with(Dev::Check, &mut s, &mut []);
            let mut p = s.clone();
            self.tamper_with(Dev::Split, &mut p, &mut []);
            w.put(PREV, &p, true);
            w.put(NEXT, &s, true);
        }
    }

    fn r_add(&mut self, w: &mut Wire, s: &[M::R], pair: Option<usize>) -> Vec<M::R> {
        let mut y = s.to_vec();
        for (side, peer) in [(PREV, (self.id + 2) % 3), (NEXT, (self.id + 1) % 3)] {
            if pair.is_none_or(|e| (peer + 3 - e) % 3 != 2) {
                let g = w.get(side, s.len(), true);
                y = zipv(&y, &g, |a, b| a.wrapping_add(&b));
            }
        }
        y
    }

    /// One round of products.
    pub fn mul(&mut self, muls: &[MulReq<M::R>]) -> Vec<Sh<M::R>> {
        let mut w = Wire::default();
        let mut p = self.w_mul(&mut w, muls);
        self.flush(&mut w);
        self.r_mul(&mut w, &mut p);
        p
    }

    // ------------------------------------------------------------------ comparisons

    /// DCF outputs plus offsets of pair e at the opened k-bit inputs (empty at the helper).
    fn eval<G: Payload<M::R>>(&mut self, e: usize, g: &Gates<M::R, G>, xh: &[u64], k: usize) -> Vec<G> {
        let role = self.role(e);
        if role == 2 {
            return vec![];
        }
        let mut xs: Vec<u64> = xh.iter().map(|x| x & ((1 << (k - 1)) - 1)).collect();
        if !xs.is_empty() && self.deviate(Dev::FssPoint).is_some() {
            xs[0] ^= 1;
        }
        let mut y: Vec<G> = self
            .dcf
            .eval_many(role as u8, &g.keys, &xs, k - 1)
            .into_iter()
            .zip(&g.offs)
            .map(|(y, o)| y.wrapping_add(o))
            .collect();
        if !y.is_empty()
            && let Some((ev, _)) = self.deviate(Dev::FssValue)
        {
            let mut v: Vec<M::R> = (0..G::D).map(|i| y[0].get(i)).collect();
            v[0] = v[0].wrapping_add(&ev);
            y[0] = G::from_slice(&v);
        }
        y
    }

    /// Component i (value) and j (tag) of the payloads as pair-additive shares.
    fn payload<G: Payload<M::R>>(&self, y: &[G], n: usize, i: usize, j: usize) -> Sh<M::R> {
        let get = |c: usize| -> Vec<M::R> {
            if y.is_empty() {
                vec![M::R::zero(); n]
            } else {
                y.iter().map(|g| g.get(c)).collect()
            }
        };
        let t = if M::MAL { get(j) } else { vec![] };
        Sh {
            v: [get(i), vec![M::R::zero(); n]],
            t: [t.clone(), vec![M::R::zero(); t.len()]],
        }
    }

    /// [x >= 0] = (1 - m) - (1 - 2m) t, with m bit k-1 of x^ and t = msb(r) xor [x^' < r'].
    fn sign(&self, e: usize, t: &Sh<M::R>, xh: &[u64], k: usize) -> Sh<M::R> {
        let m: Vec<u64> = xh.iter().map(|x| (x >> (k - 1)) & 1).collect();
        let coef: Vec<M::R> = m.iter().map(|&m| M::R::from_i64(2 * m as i64 - 1)).collect();
        let cst: Vec<M::R> = m.iter().map(|&m| M::R::from_u64(1 - m)).collect();
        self.pair_add_pub(e, &t.scale_each(&coef), &cst)
    }

    /// Comparison gates: [x >= 0] as pair-additive shares.
    fn cmp_out(&mut self, e: usize, g: &Gates<M::R, M::Cmp>, xh: &[u64], k: usize) -> Sh<M::R> {
        let y = self.eval(e, g, xh, k);
        let t = self.payload(&y, xh.len(), 0, 1);
        self.sign(e, &t, xh, k)
    }

    /// Select gates: b = [x >= 0] and b x = b x^ - (1 - m) r + (1 - 2m) (t r), pair-additive.
    fn sel_out(
        &mut self,
        e: usize,
        g: &Gates<M::R, M::Sel>,
        xh: &[u64],
        k: usize,
    ) -> (Sh<M::R>, Sh<M::R>) {
        let n = xh.len();
        let y = self.eval(e, g, xh, k);
        let b = self.sign(e, &self.payload(&y, n, 0, 2), xh, k);
        let tr = self.payload(&y, n, 1, 3);
        let m: Vec<u64> = xh.iter().map(|x| (x >> (k - 1)) & 1).collect();
        let c1: Vec<M::R> = m.iter().map(|&m| M::R::from_u64(1 - m)).collect();
        let c2: Vec<M::R> = m.iter().map(|&m| M::R::from_i64(1 - 2 * m as i64)).collect();
        let xr: Vec<M::R> = xh.iter().map(|&x| M::R::from_u64(x)).collect();
        let bx = b
            .scale_each(&xr)
            .sub(&self.to_pair(e, &g.r).scale_each(&c1))
            .add(&tr.scale_each(&c2));
        (b, bx)
    }

    /// Opens the pair-additive bits o to all: lift, MAC check and opening (malicious), or the
    /// shares themselves (semi-honest). With `stop`, bit 0 is opened first, and the others only if
    /// it is 0; otherwise the result has length 1.
    fn open_bits(&mut self, e: usize, o: &Sh<M::R>, stop: bool) -> Vec<bool> {
        let parts = if stop && o.len() > 1 {
            vec![(0, 1), (1, o.len())]
        } else {
            vec![(0, o.len())]
        };
        let l = if M::MAL {
            let mut w = Wire::default();
            let mut l = self.w_lift(&mut w, e, o);
            self.flush(&mut w);
            self.r_lift(&mut w, e, &mut l);
            self.check();
            l
        } else {
            o.clone()
        };
        let mut bits = vec![];
        for (i, j) in parts {
            self.opened[0] += (j - i) as u64;
            let x = l.range(i, j);
            let v = if M::MAL {
                self.open(&x)
            } else {
                let mut w = Wire::default();
                self.w_add(&mut w, &x.v[0], Some(e));
                self.flush(&mut w);
                self.r_add(&mut w, &x.v[0], Some(e))
            };
            bits.extend(v.iter().map(|b| b.low() == 1));
            if stop && bits[0] {
                break;
            }
        }
        bits
    }

    /// The signs [f(p) >= 0], where p are the products of `muls` and f is linear, for inputs
    /// below 2^(k-1) in absolute value. The masked inputs are opened to the pair in the round of
    /// the products. With `stop`, see [`Self::open_bits`].
    pub fn decide(
        &mut self,
        muls: &[MulReq<M::R>],
        f: impl Fn(&[Sh<M::R>]) -> Sh<M::R>,
        k: usize,
        stop: bool,
    ) -> Vec<bool> {
        let e = self.pair();
        let mut w = Wire::default();
        let mut p = self.w_mul(&mut w, muls);
        let x = f(&p);
        let g = self.cmp_gates(x.len(), k, e);
        self.w_pair(&mut w, e, &x.add(&g.r));
        self.flush(&mut w);
        self.r_mul(&mut w, &mut p);
        let got = self.r_pair(&mut w, e, x.len());
        let xh = self.pair_value(e, &f(&p).add(&g.r), &got);
        let o = self.cmp_out(e, &g, &xh, k);
        self.open_bits(e, &o, stop)
    }

    /// The index of the first maximum of vals(p), unless [stop(p) >= 0], where p are the products
    /// of `muls` and vals, stop are linear; inputs below 2^(k-1) in absolute value. Each level of
    /// the tournament takes one round: its masked differences are opened to the pair in the round
    /// that lifts the previous level's outputs. Index products follow two rounds behind.
    pub fn argmax(
        &mut self,
        muls: &[MulReq<M::R>],
        vals: impl Fn(&[Sh<M::R>]) -> Sh<M::R>,
        stop: impl Fn(&[Sh<M::R>]) -> Sh<M::R>,
        k: usize,
    ) -> Option<usize> {
        let e = self.pair();
        let ints = |v: &[i64]| v.iter().map(|&i| M::R::from_i64(i)).collect::<Vec<_>>();
        let diff = |v: &Sh<M::R>| {
            let (a, c, _) = v.pairs();
            a.sub(&c)
        };
        // round 1: products, then the stop value and the first differences, opened to the pair
        let mut w = Wire::default();
        let mut p = self.w_mul(&mut w, muls);
        let n0 = vals(&p).len();
        let gs = self.cmp_gates(1, k, e);
        let mut g = self.sel_gates(n0 / 2, k, e);
        let masked = |p: &[Sh<M::R>], g: &Gates<M::R, M::Sel>| {
            Sh::cat(&[&stop(p).add(&gs.r), &diff(&vals(p)).add(&g.r)])
        };
        self.w_pair(&mut w, e, &masked(&p, &g));
        self.flush(&mut w);
        self.r_mul(&mut w, &mut p);
        let got = self.r_pair(&mut w, e, 1 + n0 / 2);
        let mut v = vals(&p);
        let xh = self.pair_value(e, &masked(&p, &g), &got);
        let bstop = self.cmp_out(e, &gs, &xh[..xh.len().min(1)], k);
        let (mut b, mut bx) = self.sel_out(e, &g, &xh[xh.len().min(1)..], k);
        let mut stop_sh = None;
        let mut idx = Idx::Pub((0..n0 as i64).collect());
        // the level whose index product is due: its select bits, ia - ic, ic and the rest
        let mut due: Option<[Sh<M::R>; 4]> = None;
        let mut first = true;
        loop {
            let last = v.len() <= 2;
            let mut w = Wire::default();
            let mut prod = due
                .as_ref()
                .map(|[b, d, _, _]| self.w_mul(&mut w, &[(b, d, Kind::Elem)]));
            let lift_in = match (first && M::MAL, last) {
                (true, _) => Sh::cat(&[&bstop, &b, &bx]),
                (false, false) => Sh::cat(&[&b, &bx]),
                (false, true) => b.clone(),
            };
            let mut l = self.w_lift(&mut w, e, &lift_in);
            let off = (first && M::MAL) as usize;
            let h = b.len();
            let (_, c, rest) = v.pairs();
            let next = |l: &Sh<M::R>| Sh::cat(&[&c.add(&l.range(off + h, off + 2 * h)), &rest]);
            let pre = (!last).then(|| next(&l));
            if let Some(pre) = &pre {
                g = self.sel_gates(pre.len() / 2, k, e);
                self.w_pair(&mut w, e, &diff(pre).add(&g.r));
            }
            if first && !M::MAL {
                self.w_add(&mut w, &bstop.v[0], Some(e));
            }
            self.flush(&mut w);
            if let Some(pr) = &mut prod {
                self.r_mul(&mut w, pr);
            }
            self.r_lift(&mut w, e, &mut l);
            let got = pre.as_ref().map(|pre| self.r_pair(&mut w, e, pre.len() / 2));
            if first {
                if M::MAL {
                    stop_sh = Some(l.range(0, 1));
                } else {
                    self.opened[0] += 1;
                    if self.r_add(&mut w, &bstop.v[0], Some(e))[0].low() == 1 {
                        return None;
                    }
                }
            }
            // indices: complete the due product, then queue this level's
            if let (Some(pr), Some([_, _, ic, ri])) = (prod, due.take()) {
                idx = Idx::Shared(Sh::cat(&[&ic.add(&pr[0]), &ri]));
            }
            let bl = l.range(off, off + h);
            idx = match idx {
                Idx::Pub(ix) => {
                    let d: Vec<i64> = (0..h).map(|i| ix[2 * i] - ix[2 * i + 1]).collect();
                    let ic: Vec<i64> = (0..h).map(|i| ix[2 * i + 1]).collect();
                    let sel = self.add_pub(&bl.scale_each(&ints(&d)), &ints(&ic));
                    Idx::Shared(Sh::cat(&[&sel, &self.public(&ints(&ix[2 * h..]))]))
                }
                Idx::Shared(s) => {
                    let (ia, ic, ri) = s.pairs();
                    due = Some([bl, ia.sub(&ic), ic, ri]);
                    Idx::Shared(s)
                }
            };
            first = false;
            if last {
                break;
            }
            v = next(&l);
            let xh = self.pair_value(e, &diff(&v).add(&g.r), &got.unwrap());
            (b, bx) = self.sel_out(e, &g, &xh, k);
        }
        // the last index product; semi-honest: opened in the same round
        if let Some([b, d, ic, ri]) = due {
            let mut w = Wire::default();
            let mut pr = self.w_mul(&mut w, &[(&b, &d, Kind::Elem)]);
            let part = Sh::cat(&[&ic.add(&pr[0]), &ri]);
            if !M::MAL {
                self.w_add(&mut w, &part.v[0], None);
            }
            self.flush(&mut w);
            self.r_mul(&mut w, &mut pr);
            if !M::MAL {
                self.opened[1] += 1;
                return Some(self.r_add(&mut w, &part.v[0], None)[0].low() as usize);
            }
            idx = Idx::Shared(Sh::cat(&[&ic.add(&pr[0]), &ri]));
        }
        if let Some(s) = stop_sh
            && self.reveal(&s, false)[0] == 1
        {
            return None;
        }
        match idx {
            Idx::Pub(ix) => Some(ix[0] as usize),
            Idx::Shared(s) => Some(self.reveal(&s, true)[0] as usize),
        }
    }

    // ------------------------------------------------------------------ checks and openings

    /// Batched MAC check of all queued products and lifted values (SPDZ2k style), with secret
    /// coefficients chi from the PRF keys, in two rounds. First, y = sum chi z + nu is opened from
    /// additive shares, sum chi tau is reshared, and the digests of the pair-opening hashes are
    /// compared. Then u = sum chi tau + alpha nu - y alpha, which must be zero, is opened with
    /// redundancy, together with the hash of y.
    pub fn check(&mut self) {
        if !M::MAL || (self.pending.is_empty() && !self.hashed) {
            return;
        }
        self.hashed = false;
        let z = Sh::cat(&self.pending.iter().collect::<Vec<_>>());
        self.pending.clear();
        let n = z.len();
        let chi = self.prf_sharing(n);
        let nu = self.sh(Req::Rho);
        let zt = Sh {
            v: z.t.clone(),
            t: Default::default(),
        };
        let y = [self.local_mul(&z.v, &chi.v, Kind::Dot(n))[0].wrapping_add(&nu.v[0][0])];
        let mut w = Wire::default();
        let mut pt = self.w_mul(&mut w, &[(&zt, &chi, Kind::Dot(n))]);
        self.w_add(&mut w, &y, None);
        w.out[PREV].extend_from_slice(self.hs.finalize().as_bytes());
        self.flush(&mut w);
        self.r_mul(&mut w, &mut pt);
        let yo = self.r_add(&mut w, &y, None)[0];
        if w.raw(NEXT, 32) != self.he.finalize().as_bytes() {
            abort("hash mismatch in pair opening");
        }
        self.hs.reset();
        self.he.reset();
        let u = Sh {
            v: [0, 1].map(|k| {
                let w = pt[0].v[k][0].wrapping_add(&nu.t[k][0]);
                vec![w.wrapping_sub(&self.alpha[k].wrapping_mul(&yo))]
            }),
            t: Default::default(),
        };
        let mut hy = vec![];
        yo.write(&mut hy);
        let hy = *blake3::hash(&hy).as_bytes();
        let mut w = Wire::default();
        self.w_open(&mut w, &u, true);
        w.out[PREV].extend_from_slice(&hy);
        w.out[NEXT].extend_from_slice(&hy);
        self.flush(&mut w);
        let uo = self.r_open(&mut w, &u, true)[0];
        if w.raw(PREV, 32) != hy || w.raw(NEXT, 32) != hy {
            abort("MAC check: inconsistent y");
        }
        if uo != M::R::zero() {
            abort("MAC check failed");
        }
    }

    /// Opens x modulo 2^64 after a check (malicious).
    fn open(&mut self, x: &Sh<M::R>) -> Vec<M::R> {
        let mut w = Wire::default();
        self.w_open(&mut w, x, false);
        self.flush(&mut w);
        self.r_open(&mut w, x, false)
    }

    /// Checks, then opens x modulo 2^64 as signed integers. `index` counts it as an argmax index.
    pub fn reveal(&mut self, x: &Sh<M::R>, index: bool) -> Vec<i64> {
        self.check();
        self.opened[index as usize] += x.len() as u64;
        self.open(x).iter().map(|e| e.low() as i64).collect()
    }
}
