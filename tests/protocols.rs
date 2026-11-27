use pribic::{
    dealer::{Mat, Req, local},
    mpc::{Dev, Kind, Party, Sh, Tamper},
    ring::{Mal, Mode, Semi},
};

/// The dealer's sharing of x (the first half of its input sharing).
fn input<M: Mode>(p: &mut Party<M>, n: usize) -> Sh<M::R> {
    match p.material(Req::Input) {
        Mat::Input(s, public) => {
            let s = if public.is_empty() {
                s
            } else {
                p.add_pub(&s, &public)
            };
            s.range(0, n)
        }
        _ => panic!(),
    }
}

/// Runs f on the three servers with input x; returns server 0's result or the abort messages.
fn run<M: Mode, T: Send>(
    x: &[i64],
    tamper: Option<Tamper>,
    seed: u64,
    f: impl Fn(&mut Party<M>, Sh<M::R>) -> T + Sync,
) -> Result<T, Vec<String>> {
    let n = x.len();
    let (res, _) = local::<M, _>(seed, x.to_vec(), 0, 0, tamper, |p| {
        let s = input(p, n);
        f(p, s)
    });
    let msgs: Vec<String> = res
        .iter()
        .filter_map(|r| r.as_ref().err())
        .map(|e| {
            e.downcast_ref::<String>()
                .cloned()
                .or(e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        })
        .collect();
    if msgs.is_empty() {
        Ok(res.into_iter().next().unwrap().ok().unwrap())
    } else {
        Err(msgs)
    }
}

fn protocols<M: Mode>() {
    let mut x: Vec<i64> = vec![0, -1, 1, 1 << 62, -(1 << 62), 7, -7, 12345, -99999];
    x.extend((0..40).map(|i: i64| (i * 7919 % 2001 - 1000) * (1 << (i % 40))));
    let n = x.len();
    let (open, sq, dot, ge, relu) = run::<M, _>(&x, None, 1, |p, s| {
        let open = p.reveal(&s, false);
        let (_, prods) = p.round(&[], &[(&s, &s, Kind::Elem), (&s, &s, Kind::Dot(n))]);
        let (bp, _, bx, _) = p.compare(&s, &s, &[]);
        let r = (
            p.reveal(&prods[0], false),
            p.reveal(&prods[1], false),
            p.reveal(&bp, false),
            p.reveal(&bx, false),
        );
        (open, r.0, r.1, r.2, r.3)
    })
    .unwrap();
    assert_eq!(open, x);
    assert_eq!(sq, x.iter().map(|v| v.wrapping_mul(*v)).collect::<Vec<_>>());
    assert_eq!(
        dot[0],
        x.iter()
            .fold(0i64, |s, v| s.wrapping_add(v.wrapping_mul(*v)))
    );
    assert_eq!(ge, x.iter().map(|&v| (v >= 0) as i64).collect::<Vec<_>>());
    assert_eq!(relu, x.iter().map(|&v| v.max(0)).collect::<Vec<_>>());
    for v in [
        vec![3, 3, 1, 3],
        vec![5],
        vec![-4, 9, 9, 2, 9, -1, 0],
        (0..37).map(|i| (i * 31 % 17) - 8).collect(),
    ] {
        let (bit, idx) = run::<M, _>(&v, None, 2, |p, s| {
            let stop = p.public(&[M::R::from_u64(0)]);
            let (b, i) = p.argmax(&s, &stop);
            (p.reveal(&b, false)[0], p.reveal(&i, true)[0])
        })
        .unwrap();
        let first = v.iter().position(|e| e == v.iter().max().unwrap()).unwrap();
        assert_eq!((bit, idx), (1, first as i64), "{v:?}");
    }
}

use pribic::ring::Ring;

#[test]
fn semi_honest_protocols() {
    protocols::<Semi>();
}

#[test]
fn malicious_protocols() {
    protocols::<Mal>();
}

/// A multiplication, a comparison batch and an argmax, then an opening.
fn workload(p: &mut Party<Mal>, s: Sh<u128>) -> i64 {
    let (_, prods) = p.round(&[], &[(&s, &s, Kind::Elem)]);
    let (b, _, _, _) = p.compare(&prods[0], &s, &[]);
    let (_, i) = p.argmax(&s.add(&b), &b.range(0, 1));
    p.reveal(&i, true)[0]
}

#[test]
fn every_deviation_aborts() {
    let x = [5, -3, 8, 1, 0, -6, 2, 7];
    let honest = run::<Mal, _>(&x, None, 3, workload).unwrap();
    for (dev, party, at, v, t) in [
        (Dev::Mul, 1, 0, 1u128 << 5, 0),
        (Dev::Mul, 2, 0, 0, 1),
        (Dev::Open, 2, 0, 1, 0),
        (Dev::Lift, 0, 0, 1 << 3, 0),
        (Dev::Lift, 1, 0, 0, 1 << 70),
        (Dev::FssValue, 0, 0, 1, 0),
        (Dev::FssPoint, 1, 0, 0, 0),
        (Dev::Check, 0, 0, 1, 0),
        (Dev::Check, 2, 1, 1 << 100, 0),
    ] {
        let tamper = Tamper {
            dev,
            party,
            at,
            v,
            t,
        };
        match run::<Mal, _>(&x, Some(tamper), 3, workload) {
            Err(m) => assert!(m.iter().any(|m| m.starts_with("Abort")), "{dev:?}: {m:?}"),
            Ok(i) => panic!("{dev:?} by P{party} not detected (output {i}, honest {honest})"),
        }
    }
}

/// Errors that vanish modulo 2^64 may pass the check, but the adversary's openings are the same
/// for two inputs with the same leakage, and the abort rate does not depend on the input.
#[test]
fn high_bit_errors_do_not_leak() {
    let argmax = |p: &mut Party<Mal>, s: Sh<u128>| {
        let e = p.zeros(0);
        let (_, i) = p.argmax(&s, &e);
        p.reveal(&i, true)[0]
    };
    let mut aborts = [0u32; 2];
    for seed in 0..40 {
        for (k, x) in [[9, 3, 1, 5], [9, 3, 5, 1]].iter().enumerate() {
            let tamper = Tamper {
                dev: Dev::Lift,
                party: 0,
                at: 1,
                v: 1 << 127,
                t: (seed as u128 & 1) << 127,
            };
            match run::<Mal, _>(x, Some(tamper), seed, argmax) {
                Ok(i) => assert_eq!(i, 0),
                Err(_) => aborts[k] += 1,
            }
        }
    }
    assert!(
        aborts[0].abs_diff(aborts[1]) <= 8 && aborts[0] < 40,
        "{aborts:?}"
    );
}
