//! Secure Cheng and Church biclustering with exact integer scores.
//!
//! With m = |I|, n = |J|, row sums S_i, column sums T_j and total S:
//!   SS   = m^2 n^2 H    = mn sum a^2 - m sum S_i^2 - n sum T_j^2 + S^2
//!   RS_i = m^2 n^2 d(i) = m^2 n Q_i - 2mn P_i + 2m S_i S + n sum T_j^2 - S^2 - m^2 S_i^2
//!   CS_j = m^2 n^2 e(j) = n^2 m Q'_j - 2mn P'_j + 2n T_j S + m sum S_i^2 - S^2 - n^2 T_j^2
//! where Q_i = sum_j a_ij^2, P_i = sum_j a_ij T_j, Q'_j = sum_i a_ij^2, P'_j = sum_i a_ij S_i.
//! Every CCA test is the sign of an integer, so no division or truncation is needed.

use crate::{
    dealer::{DealerStats, Mat, Req},
    mpc::{Kind, Party, Sh},
    net::{Counters, NETS},
    ring::{Mode, Ring},
};

pub struct Params {
    pub k: usize,
    /// delta = delta.0 / delta.1 and omega = omega.0 / omega.1.
    pub delta: (i64, i64),
    pub omega: (i64, i64),
    pub min_cols: usize,
    pub m: usize,
    pub n: usize,
    /// Public bound on a_max - a_min declared by the data owner.
    pub range: i64,
}

impl Params {
    /// log2 of the largest compared value for an m x n bicluster (Lemma 2).
    pub fn bound_bits_at(&self, m: usize, n: usize) -> f64 {
        let w = ((m * n) as f64 * self.range as f64).powi(2);
        let (d, o) = (self.delta, self.omega);
        let mn2 = ((m * n) as f64).powi(2);
        ((o.0 + o.1) as f64 * w)
            .max(d.0 as f64 * mn2 + d.1 as f64 * w)
            .max(1.0)
            .log2()
    }

    /// log2 of the largest compared value on the whole matrix; must be below 63.
    pub fn bound_bits(&self) -> f64 {
        self.bound_bits_at(self.m, self.n)
    }

    /// Bits of the comparisons on an m x n bicluster: values lie in (-2^(k-1), 2^(k-1)).
    fn width(&self, m: usize, n: usize) -> usize {
        (self.bound_bits_at(m, n).floor() as usize + 2).min(64)
    }
}

/// Cumulative counters of one server after a bicluster.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub dealer: DealerStats,
    pub labels: Vec<(&'static str, Counters)>,
    pub clocks: [f64; NETS.len()],
    pub opened: [u64; 2],
    pub dealer_wait: f64,
    /// Wall-clock seconds since the start of the run.
    pub wall: f64,
}

#[derive(Clone)]
pub struct Output {
    pub biclusters: Vec<(Vec<usize>, Vec<usize>)>,
    pub trace: Vec<Snapshot>,
}

struct Cca<'a, M: Mode> {
    p: &'a mut Party<M>,
    a: Sh<M::R>,
    a2: Sh<M::R>,
    prm: &'a Params,
}

/// The products and local sums of SS, RS_i (i in rset) and CS_j (j in cset) over a bicluster.
struct Terms<R> {
    muls: Vec<(Sh<R>, Sh<R>, Kind)>,
    q: Sh<R>,
    qr: Option<Sh<R>>,
    qc: Option<Sh<R>>,
    m: i64,
    n: i64,
}

impl<R: Ring> Terms<R> {
    fn reqs(&self) -> Vec<(&Sh<R>, &Sh<R>, Kind)> {
        self.muls.iter().map(|(x, y, k)| (x, y, *k)).collect()
    }

    /// [SS, RS, CS] from the products p.
    fn scores(&self, p: &[Sh<R>]) -> [Sh<R>; 3] {
        let (m, n) = (self.m, self.n);
        let (ss2, st2, s2) = (&p[0], &p[1], &p[2]);
        let ss = self.q.scale(m * n).sub(&ss2.scale(m)).sub(&st2.scale(n)).add(s2);
        let empty = || Sh { v: [vec![], vec![]], t: Default::default() };
        let rs = self.qr.as_ref().map_or_else(empty, |qr| {
            qr.scale(m * m * n)
                .sub(&p[3].scale(2 * m * n))
                .add(&p[4].scale(2 * m))
                .add(&st2.scale(n).sub(s2))
                .sub(&p[5].scale(m * m))
        });
        let o = if self.qr.is_some() { 6 } else { 3 };
        let cs = self.qc.as_ref().map_or_else(empty, |qc| {
            qc.scale(n * n * m)
                .sub(&p[o].scale(2 * m * n))
                .add(&p[o + 1].scale(2 * n))
                .add(&ss2.scale(m).sub(s2))
                .sub(&p[o + 2].scale(n * n))
        });
        [ss, rs, cs]
    }
}

fn ids(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter(|(_, b)| **b)
        .map(|(i, _)| i)
        .collect()
}

impl<M: Mode> Cca<'_, M> {
    /// Positions of the submatrix rows x cols, row-major or, with `t`, column-major.
    fn pos(&self, rows: &[usize], cols: &[usize], t: bool) -> Vec<usize> {
        let n = self.prm.n;
        if t {
            cols.iter()
                .flat_map(|&c| rows.iter().map(move |&r| r * n + c))
                .collect()
        } else {
            rows.iter()
                .flat_map(|&r| cols.iter().map(move |&c| r * n + c))
                .collect()
        }
    }

    fn terms(&self, rows: &[usize], cols: &[usize], rset: &[usize], cset: &[usize]) -> Terms<M::R> {
        let (a, a2) = (&self.a, &self.a2);
        let si = a.gather(&self.pos(rows, cols, false)).block_sums(cols.len());
        let tj = a.gather(&self.pos(rows, cols, true)).block_sums(rows.len());
        let s = si.sum();
        let mut muls = vec![
            (si.clone(), si.clone(), Kind::Dot(rows.len())),
            (tj.clone(), tj.clone(), Kind::Dot(cols.len())),
            (s.clone(), s.clone(), Kind::Elem),
        ];
        let (mut qr, mut qc) = (None, None);
        if !rset.is_empty() {
            let ar = a.gather(&self.pos(rset, cols, false));
            let sr = ar.block_sums(cols.len());
            muls.extend([
                (ar, tj.clone(), Kind::Dot(cols.len())),
                (sr.clone(), s.clone(), Kind::Dot(1)),
                (sr.clone(), sr, Kind::Elem),
            ]);
            qr = Some(a2.gather(&self.pos(rset, cols, false)).block_sums(cols.len()));
        }
        if !cset.is_empty() {
            let ac = a.gather(&self.pos(rows, cset, true));
            let tc = ac.block_sums(rows.len());
            muls.extend([
                (ac, si, Kind::Dot(rows.len())),
                (tc.clone(), s, Kind::Dot(1)),
                (tc.clone(), tc, Kind::Elem),
            ]);
            qc = Some(a2.gather(&self.pos(rows, cset, true)).block_sums(rows.len()));
        }
        Terms {
            muls,
            q: a2.gather(&self.pos(rows, cols, false)).sum(),
            qr,
            qc,
            m: rows.len() as i64,
            n: cols.len() as i64,
        }
    }

    /// Public sharings c and -1 such that [delta_2 * -SS + c >= 0] = [H <= delta] and
    /// [omega_2 score - omega_1 SS - 1 >= 0] = [score > omega H], for scores at scale m^2 n^2.
    fn consts(&self, m: usize, n: usize) -> (Sh<M::R>, Sh<M::R>) {
        let mn = (m * n) as i64;
        (
            self.p.public(&[M::R::from_i64(self.prm.delta.0 * mn * mn)]),
            self.p.public(&[M::R::from_i64(-1)]),
        )
    }

    fn multiple(&mut self, rows: &mut [bool], cols: &mut [bool]) {
        let (d2, (o1, o2)) = (self.prm.delta.1, self.prm.omega);
        loop {
            self.p.notify(Req::Iter);
            let (ri, ci) = (ids(rows), ids(cols));
            let t = self.terms(&ri, &ci, &ri, &[]);
            let (c, m1) = self.consts(ri.len(), ci.len());
            let k = self.prm.width(ri.len(), ci.len());
            let b = self.p.decide(
                &t.reqs(),
                |p| {
                    let [ss, rs, _] = t.scores(p);
                    let below = ss.scale(-d2).add(&c);
                    Sh::cat(&[&below, &rs.scale(o2).sub(&ss.scale(o1)).add(&m1)])
                },
                k,
                true,
            );
            if b[0] {
                return;
            }
            let old = (rows.to_vec(), cols.to_vec());
            for (i, del) in ri.iter().zip(&b[1..]) {
                rows[*i] &= !del;
            }
            let ri = ids(rows);
            if self.prm.n >= self.prm.min_cols && !ri.is_empty() {
                let t = self.terms(&ri, &ci, &[], &ci);
                let (_, m1) = self.consts(ri.len(), ci.len());
                let k = self.prm.width(ri.len(), ci.len());
                let b = self.p.decide(
                    &t.reqs(),
                    |p| {
                        let [ss, _, cs] = t.scores(p);
                        cs.scale(o2).sub(&ss.scale(o1)).add(&m1)
                    },
                    k,
                    false,
                );
                for (j, del) in ci.iter().zip(b) {
                    cols[*j] &= !del;
                }
            }
            if ids(rows).is_empty() || ids(cols).is_empty() || (rows.to_vec(), cols.to_vec()) == old
            {
                return;
            }
        }
    }

    fn single(&mut self, rows: &mut [bool], cols: &mut [bool]) {
        let d2 = self.prm.delta.1;
        loop {
            let (ri, ci) = (ids(rows), ids(cols));
            if ri.is_empty() || ci.is_empty() {
                return;
            }
            self.p.notify(Req::Iter);
            let t = self.terms(&ri, &ci, &ri, &ci);
            let (c, _) = self.consts(ri.len(), ci.len());
            let k = self.prm.width(ri.len(), ci.len());
            let i = self.p.argmax(
                &t.reqs(),
                |p| {
                    let [_, rs, cs] = t.scores(p);
                    Sh::cat(&[&rs, &cs])
                },
                |p| t.scores(p)[0].scale(-d2).add(&c),
                k,
            );
            match i {
                None => return,
                Some(i) if i < ri.len() => rows[ri[i]] = false,
                Some(i) => cols[ci[i - ri.len()]] = false,
            }
        }
    }

    fn addition(&mut self, rows: &mut [bool], cols: &mut [bool]) {
        if ids(rows).is_empty() || ids(cols).is_empty() {
            return;
        }
        loop {
            self.p.notify(Req::Iter);
            let old = (rows.to_vec(), cols.to_vec());
            let out: Vec<usize> = (0..cols.len()).filter(|&j| !cols[j]).collect();
            if !out.is_empty() {
                let (ri, ci) = (ids(rows), ids(cols));
                let t = self.terms(&ri, &ci, &[], &out);
                let k = self.prm.width(ri.len(), ci.len());
                let b = self.p.decide(
                    &t.reqs(),
                    |p| {
                        let [ss, _, cs] = t.scores(p);
                        ss.sub(&cs)
                    },
                    k,
                    false,
                );
                for (j, add) in out.iter().zip(b) {
                    cols[*j] |= add;
                }
            }
            let out: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i]).collect();
            if !out.is_empty() {
                let (ri, ci) = (ids(rows), ids(cols));
                let t = self.terms(&ri, &ci, &out, &[]);
                let k = self.prm.width(ri.len(), ci.len());
                let b = self.p.decide(
                    &t.reqs(),
                    |p| {
                        let [ss, rs, _] = t.scores(p);
                        ss.sub(&rs)
                    },
                    k,
                    false,
                );
                for (i, add) in out.iter().zip(b) {
                    rows[*i] |= add;
                }
            }
            if (rows.to_vec(), cols.to_vec()) == old {
                return;
            }
        }
    }
}

/// Runs secure CCA on this server; the data owner's matrix reaches it through the dealer.
pub fn run<M: Mode>(p: &mut Party<M>, prm: &Params) -> Output {
    let start = crate::net::wall();
    assert!(
        prm.bound_bits() < 63.0,
        "data too large for 64-bit comparisons"
    );
    p.net.set_label("input");
    let (s, public) = match p.material(Req::Input) {
        Mat::Input(s, public) => (s, public),
        _ => panic!("unexpected dealer material"),
    };
    let x = if public.is_empty() {
        s
    } else {
        p.add_pub(&s, &public)
    };
    let mn = prm.m * prm.n;
    let (a, a2) = (x.range(0, mn), x.range(mn, 2 * mn));
    let mut c = Cca { p, a, a2, prm };
    let (mut biclusters, mut trace) = (vec![], vec![]);
    for k in 0..prm.k {
        let (mut rows, mut cols) = (vec![true; prm.m], vec![true; prm.n]);
        c.p.net.set_label("multiple");
        c.multiple(&mut rows, &mut cols);
        c.p.net.set_label("single");
        c.single(&mut rows, &mut cols);
        c.p.net.set_label("addition");
        c.addition(&mut rows, &mut cols);
        let (ri, ci) = (ids(&rows), ids(&cols));
        if ri.is_empty() || ci.is_empty() {
            break;
        }
        if k + 1 < prm.k {
            c.p.net.set_label("mask");
            let pos: Vec<(usize, usize)> = ri
                .iter()
                .flat_map(|&i| ci.iter().map(move |&j| (i, j)))
                .collect();
            let at = c.pos(&ri, &ci, false);
            let s = c.p.sh(Req::Mask(k as u64, pos));
            c.a.scatter(&at, &s.range(0, at.len()));
            c.a2.scatter(&at, &s.range(at.len(), 2 * at.len()));
        }
        biclusters.push((ri, ci));
        trace.push(Snapshot {
            dealer: *c.p.dealer_stats().lock().unwrap(),
            clocks: c.p.net.clocks(),
            labels: c.p.net.labels.clone(),
            opened: c.p.opened,
            dealer_wait: c.p.dealer_wait,
            wall: crate::net::wall() - start,
        });
    }
    Output { biclusters, trace }
}
