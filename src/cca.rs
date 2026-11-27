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
    pub lo: i64,
    pub hi: i64,
}

impl Params {
    /// log2 of the largest compared value (Lemma 2); must be below 63.
    pub fn bound_bits(&self) -> f64 {
        let w = ((self.m * self.n) as f64 * (self.hi - self.lo) as f64).powi(2);
        let (d, o) = (self.delta, self.omega);
        let mn2 = ((self.m * self.n) as f64).powi(2);
        ((o.0 + o.1) as f64 * w)
            .max(d.0 as f64 * mn2 + d.1 as f64 * w)
            .log2()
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

fn ids(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter(|(_, b)| **b)
        .map(|(i, _)| i)
        .collect()
}

fn r<R: Ring>(x: i64) -> R {
    R::from_i64(x)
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

    /// SS, RS_i for i in rset and CS_j for j in cset, over the bicluster (rows, cols).
    fn scores(
        &mut self,
        rows: &[usize],
        cols: &[usize],
        rset: &[usize],
        cset: &[usize],
    ) -> [Sh<M::R>; 3] {
        let (m, n) = (rows.len() as i64, cols.len() as i64);
        let (a, a2) = (&self.a, &self.a2);
        let si = a
            .gather(&self.pos(rows, cols, false))
            .block_sums(cols.len());
        let tj = a.gather(&self.pos(rows, cols, true)).block_sums(rows.len());
        let s = si.sum();
        let ar = a.gather(&self.pos(rset, cols, false));
        let sr = ar.block_sums(cols.len());
        let ac = a.gather(&self.pos(rows, cset, true));
        let tc = ac.block_sums(rows.len());
        let mut muls = vec![
            (&si, &si, Kind::Dot(rows.len())),
            (&tj, &tj, Kind::Dot(cols.len())),
            (&s, &s, Kind::Elem),
        ];
        if !rset.is_empty() {
            muls.extend([
                (&ar, &tj, Kind::Dot(cols.len())),
                (&sr, &s, Kind::Dot(1)),
                (&sr, &sr, Kind::Elem),
            ]);
        }
        if !cset.is_empty() {
            muls.extend([
                (&ac, &si, Kind::Dot(rows.len())),
                (&tc, &s, Kind::Dot(1)),
                (&tc, &tc, Kind::Elem),
            ]);
        }
        let (_, p) = self.p.round(&[], &muls);
        let (ss2, st2, s2) = (&p[0], &p[1], &p[2]);
        let q = a2.gather(&self.pos(rows, cols, false)).sum();
        let ss = q.scale(m * n).sub(&ss2.scale(m)).sub(&st2.scale(n)).add(s2);
        let mut rs = self.p.zeros(0);
        if !rset.is_empty() {
            let qr = a2
                .gather(&self.pos(rset, cols, false))
                .block_sums(cols.len());
            let c = st2.scale(n).sub(s2);
            rs = qr
                .scale(m * m * n)
                .sub(&p[3].scale(2 * m * n))
                .add(&p[4].scale(2 * m))
                .add(&c)
                .sub(&p[5].scale(m * m));
        }
        let mut cs = self.p.zeros(0);
        if !cset.is_empty() {
            let o = if rset.is_empty() { 3 } else { 6 };
            let qc = a2
                .gather(&self.pos(rows, cset, true))
                .block_sums(rows.len());
            let c = ss2.scale(m).sub(s2);
            cs = qc
                .scale(n * n * m)
                .sub(&p[o].scale(2 * m * n))
                .add(&p[o + 1].scale(2 * n))
                .add(&c)
                .sub(&p[o + 2].scale(n * n));
        }
        [ss, rs, cs]
    }

    /// v with [v >= 0] = [H <= delta].
    fn below(&self, ss: &Sh<M::R>, rows: &[usize], cols: &[usize]) -> Sh<M::R> {
        let mn = (rows.len() * cols.len()) as i64;
        let (d1, d2) = self.prm.delta;
        self.p.add_pub(&ss.scale(-d2), &[r(d1 * mn * mn)])
    }

    /// v with [v >= 0] = [score > omega H], for scores at scale m^2 n^2.
    fn above(&self, scores: &Sh<M::R>, ss: &Sh<M::R>) -> Sh<M::R> {
        let (o1, o2) = self.prm.omega;
        self.p
            .add_pub(&scores.scale(o2).sub(&ss.scale(o1)), &[r(-1)])
    }

    fn bits(&mut self, x: &Sh<M::R>) -> Vec<bool> {
        self.p.reveal(x, false).iter().map(|&b| b == 1).collect()
    }

    fn compare(&mut self, x: &Sh<M::R>) -> Sh<M::R> {
        let e = self.p.zeros(0);
        self.p.compare(x, &e, &[]).0
    }

    fn multiple(&mut self, rows: &mut [bool], cols: &mut [bool]) {
        loop {
            self.p.notify(Req::Iter);
            let (ri, ci) = (ids(rows), ids(cols));
            let [ss, rs, _] = self.scores(&ri, &ci, &ri, &[]);
            let b = self.compare(&Sh::cat(&[
                &self.below(&ss, &ri, &ci),
                &self.above(&rs, &ss),
            ]));
            if self.bits(&b.range(0, 1))[0] {
                return;
            }
            let old = (rows.to_vec(), cols.to_vec());
            for (i, del) in ri.iter().zip(self.bits(&b.range(1, b.len()))) {
                rows[*i] &= !del;
            }
            let ri = ids(rows);
            if self.prm.n >= self.prm.min_cols && !ri.is_empty() {
                let [ss, _, cs] = self.scores(&ri, &ci, &[], &ci);
                let b = self.compare(&self.above(&cs, &ss));
                for (j, del) in ci.iter().zip(self.bits(&b)) {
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
        loop {
            let (ri, ci) = (ids(rows), ids(cols));
            if ri.is_empty() || ci.is_empty() {
                return;
            }
            self.p.notify(Req::Iter);
            let [ss, rs, cs] = self.scores(&ri, &ci, &ri, &ci);
            let stop = self.below(&ss, &ri, &ci);
            let (bit, idx) = self.p.argmax(&Sh::cat(&[&rs, &cs]), &stop);
            if self.bits(&bit)[0] {
                return;
            }
            let i = self.p.reveal(&idx, true)[0] as usize;
            if i < ri.len() {
                rows[ri[i]] = false;
            } else {
                cols[ci[i - ri.len()]] = false;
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
                let [ss, _, cs] = self.scores(&ri, &ci, &[], &out);
                let b = self.compare(&ss.sub(&cs));
                for (j, add) in out.iter().zip(self.bits(&b)) {
                    cols[*j] |= add;
                }
            }
            let out: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i]).collect();
            if !out.is_empty() {
                let (ri, ci) = (ids(rows), ids(cols));
                let [ss, rs, _] = self.scores(&ri, &ci, &out, &[]);
                let b = self.compare(&ss.sub(&rs));
                for (i, add) in out.iter().zip(self.bits(&b)) {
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
