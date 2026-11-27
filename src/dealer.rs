//! The trusted dealer (which also plays the data owner's input step) and the in-process launcher.

use std::sync::{
    Arc, Mutex,
    mpsc::{Receiver, Sender, channel},
};

use num_traits::{WrappingMul, WrappingSub};
use rand09::{SeedableRng, rngs::StdRng};

use crate::{
    fss::{Dcf, DcfKey},
    mpc::{DealerLink, Party, Sh, Tamper, dcf_session, rand},
    net::{Link, thread_cpu},
    ring::{Mode, Payload, Ring, key_bytes},
};

/// A request for correlated randomness; only one server sends requests, all three receive.
#[derive(Debug)]
pub enum Req {
    Alpha,
    Rho,
    Input,
    /// n comparison or select gates on inputs of k bits, evaluated by the pair (P_e, P_{e+1}).
    Cmp(usize, usize, usize),
    Sel(usize, usize, usize),
    /// Masks of bicluster k at the (row, column) positions.
    Mask(u64, Vec<(usize, usize)>),
    /// Marks the start of a CCA iteration, for the per-iteration peak of dealer traffic.
    Iter,
}

/// Material for comparison or select gates: the mask r, the DCF keys and the offsets.
pub struct Gates<R, G: crate::algebra::group::Group> {
    pub r: Sh<R>,
    pub keys: Vec<DcfKey<G>>,
    pub offs: Vec<G>,
}

pub enum Mat<M: Mode> {
    Sh(Sh<M::R>),
    Cmp(Gates<M::R, M::Cmp>),
    Sel(Gates<M::R, M::Sel>),
    /// Input sharing and the public values A - rho (malicious) or nothing (semi-honest).
    Input(Sh<M::R>, Vec<M::R>),
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Masking value of bicluster k at (i, j), uniform in [lo, hi]; origCCA.py uses the same function.
pub fn mask(seed: u64, k: u64, i: usize, j: usize, lo: i64, hi: i64) -> i64 {
    let h = splitmix(splitmix(splitmix(seed ^ k) ^ i as u64) ^ j as u64);
    lo + (h % (hi - lo + 1) as u64) as i64
}

/// Dealer statistics: CPU time, bytes sent to each server, and the largest per-iteration total.
#[derive(Clone, Copy, Debug, Default)]
pub struct DealerStats {
    pub cpu: f64,
    pub bytes: [u64; 3],
    pub peak: u64,
}

pub struct Dealer<M: Mode> {
    rng: StdRng,
    alpha: M::R,
    dcf: Dcf,
    outs: [Option<Sender<Mat<M>>>; 3],
    data: Vec<i64>,
    seed: u64,
    lo: i64,
    hi: i64,
    iter: u64,
    pub stats: Arc<Mutex<DealerStats>>,
}

impl<M: Mode> Dealer<M> {
    pub fn new(
        seed: u64,
        data: Vec<i64>,
        lo: i64,
        hi: i64,
        outs: [Option<Sender<Mat<M>>>; 3],
        stats: Arc<Mutex<DealerStats>>,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed ^ 0xDEA1);
        let alpha = rand(&mut rng);
        Dealer {
            rng,
            alpha,
            dcf: dcf_session(seed),
            outs,
            data,
            seed,
            lo,
            hi,
            iter: 0,
            stats,
        }
    }

    fn rands(&mut self, n: usize) -> Vec<M::R> {
        (0..n).map(|_| rand(&mut self.rng)).collect()
    }

    fn comps(&mut self, x: &[M::R]) -> [Vec<M::R>; 3] {
        let (c0, c1) = (self.rands(x.len()), self.rands(x.len()));
        let c2 = (0..x.len())
            .map(|i| x[i].wrapping_sub(&c0[i]).wrapping_sub(&c1[i]))
            .collect();
        [c0, c1, c2]
    }

    /// Replicated sharing of x, with tags in the malicious variant.
    fn share(&mut self, x: &[M::R], tags: bool) -> [Sh<M::R>; 3] {
        let v = self.comps(x);
        let t = if M::MAL && tags {
            let a = self.alpha;
            self.comps(&x.iter().map(|e| a.wrapping_mul(e)).collect::<Vec<_>>())
        } else {
            Default::default()
        };
        [0, 1, 2].map(|d| Sh {
            v: [v[d].clone(), v[(d + 1) % 3].clone()],
            t: [t[d].clone(), t[(d + 1) % 3].clone()],
        })
    }

    fn send(&mut self, mats: [Mat<M>; 3], bytes: [u64; 3]) {
        self.iter += bytes.iter().sum::<u64>();
        {
            let mut st = self.stats.lock().unwrap();
            (0..3).for_each(|d| st.bytes[d] += bytes[d]);
            st.peak = st.peak.max(self.iter);
        }
        for (d, m) in mats.into_iter().enumerate() {
            if let Some(tx) = &self.outs[d] {
                let _ = tx.send(m);
            }
        }
    }

    fn sh_bytes(s: &Sh<M::R>) -> u64 {
        ((s.v[0].len() + s.t[0].len()) * 2 * M::R::BYTES) as u64
    }

    fn send_sh(&mut self, s: [Sh<M::R>; 3]) {
        let b = s.each_ref().map(Self::sh_bytes);
        self.send(s.map(Mat::Sh), b)
    }

    /// Gates on k-bit inputs with payload (beta[, beta r]) and offsets (msb r[, r msb r]), tags
    /// appended, where msb is bit k-1; the DCF compares the low k-1 bits.
    fn gates<G: Payload<M::R>>(
        &mut self,
        n: usize,
        sel: bool,
        k: usize,
        e: usize,
    ) -> ([Gates<M::R, G>; 3], [u64; 3]) {
        let rs = self.rands(n);
        let (mut pays, mut o0, mut o1) = (vec![], vec![], vec![]);
        for &r in &rs {
            let m = (r.low() >> (k - 1)) & 1;
            let beta = M::R::from_i64(1 - 2 * m as i64);
            let mr = M::R::from_u64(m);
            let (mut pay, mut off) = (vec![beta], vec![mr]);
            if sel {
                pay.push(beta.wrapping_mul(&r));
                off.push(mr.wrapping_mul(&r));
            }
            if M::MAL {
                let a = self.alpha;
                pay.extend(pay.clone().iter().map(|x| a.wrapping_mul(x)));
                off.extend(off.clone().iter().map(|x| a.wrapping_mul(x)));
            }
            pays.push(G::from_slice(&pay));
            let z = G::from_slice(&self.rands(G::D));
            o1.push(G::from_slice(&off).wrapping_sub(&z));
            o0.push(z);
        }
        let alphas: Vec<u64> = rs.iter().map(|r| r.low() & ((1 << (k - 1)) - 1)).collect();
        let (k0, k1) = self
            .dcf
            .keygen_many(&alphas, &pays, k - 1, &mut self.rng)
            .into_iter()
            .unzip();
        let s = self.share(&rs, true);
        let g = G::D * M::R::BYTES;
        let extra = (n * (key_bytes(k - 1, g) + g)) as u64;
        let mut keys = [(vec![], vec![]), (vec![], vec![]), (vec![], vec![])];
        keys[e] = (k0, o0);
        keys[(e + 1) % 3] = (k1, o1);
        let b = std::array::from_fn(|d| Self::sh_bytes(&s[d]) + extra * (d != (e + 2) % 3) as u64);
        let mut keys = keys.into_iter();
        (
            s.map(|r| {
                let (keys, offs) = keys.next().unwrap();
                Gates { r, keys, offs }
            }),
            b,
        )
    }

    /// Serves requests until the requesting server hangs up.
    pub fn run(mut self, reqs: Receiver<Req>) {
        for req in reqs {
            let t = thread_cpu();
            match req {
                Req::Alpha => {
                    let a = self.alpha;
                    let s = self.share(&[a], false);
                    self.send_sh(s);
                }
                Req::Rho => {
                    let x = self.rands(1);
                    let s = self.share(&x, true);
                    self.send_sh(s);
                }
                Req::Input => {
                    let a: Vec<M::R> = self.data.iter().map(|&x| M::R::from_i64(x)).collect();
                    let a2: Vec<M::R> = self
                        .data
                        .iter()
                        .map(|&x| M::R::from_i64(x.wrapping_mul(x)))
                        .collect();
                    let x = [a, a2].concat();
                    let (s, public) = if M::MAL {
                        let rho = self.rands(x.len());
                        let p: Vec<M::R> =
                            x.iter().zip(&rho).map(|(a, r)| a.wrapping_sub(r)).collect();
                        (self.share(&rho, true), p)
                    } else {
                        (self.share(&x, false), vec![])
                    };
                    let b = s
                        .each_ref()
                        .map(|s| Self::sh_bytes(s) + (public.len() * M::R::BYTES) as u64);
                    self.send(s.map(|s| Mat::Input(s, public.clone())), b);
                }
                Req::Cmp(n, k, e) => {
                    let (g, b) = self.gates::<M::Cmp>(n, false, k, e);
                    self.send(g.map(Mat::Cmp), b);
                }
                Req::Sel(n, k, e) => {
                    let (g, b) = self.gates::<M::Sel>(n, true, k, e);
                    self.send(g.map(Mat::Sel), b);
                }
                Req::Mask(k, pos) => {
                    let r: Vec<i64> = pos
                        .iter()
                        .map(|&(i, j)| mask(self.seed, k, i, j, self.lo, self.hi))
                        .collect();
                    let x: Vec<M::R> = r
                        .iter()
                        .chain(&r.iter().map(|x| x * x).collect::<Vec<_>>())
                        .map(|&x| M::R::from_i64(x))
                        .collect();
                    let s = self.share(&x, true);
                    self.send_sh(s);
                }
                Req::Iter => self.iter = 0,
            }
            self.stats.lock().unwrap().cpu += thread_cpu() - t;
        }
    }
}

/// Runs f on three server threads connected in memory, with a dealer thread holding `data`.
pub fn local<M: Mode, T: Send>(
    seed: u64,
    data: Vec<i64>,
    lo: i64,
    hi: i64,
    tamper: Option<Tamper>,
    f: impl Fn(&mut Party<M>) -> T + Sync,
) -> ([std::thread::Result<T>; 3], DealerStats) {
    let (l01, l10) = Link::pair();
    let (l12, l21) = Link::pair();
    let (l20, l02) = Link::pair();
    let links = [
        [None, Some(l01), Some(l02)],
        [Some(l10), None, Some(l12)],
        [Some(l20), Some(l21), None],
    ];
    let (req_tx, req_rx) = channel();
    let (txs, rxs): (Vec<_>, Vec<_>) = (0..3).map(|_| channel()).unzip();
    let outs: [Option<Sender<Mat<M>>>; 3] = txs
        .into_iter()
        .map(Some)
        .collect::<Vec<_>>()
        .try_into()
        .ok()
        .unwrap();
    let stats = Arc::new(Mutex::new(DealerStats::default()));
    let dealer = Dealer::<M>::new(seed, data, lo, hi, outs, stats.clone());
    let f = &f;
    std::thread::scope(|s| {
        let dh = s.spawn(move || dealer.run(req_rx));
        let hs: Vec<_> = links
            .into_iter()
            .zip(rxs)
            .enumerate()
            .map(|(d, (links, mat))| {
                let req = (d == 0).then(|| req_tx.clone());
                let stats = stats.clone();
                s.spawn(move || {
                    let mut p = Party::<M>::new(d, links, DealerLink { req, mat, stats }, seed);
                    p.tamper = tamper;
                    f(&mut p)
                })
            })
            .collect();
        drop(req_tx);
        let res: Vec<_> = hs.into_iter().map(|h| h.join()).collect();
        dh.join().unwrap();
        let st = *stats.lock().unwrap();
        (res.try_into().ok().unwrap(), st)
    })
}
