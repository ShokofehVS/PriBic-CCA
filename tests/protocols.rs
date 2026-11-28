use pribic::{
    dealer::{Mat, Req, local},
    mpc::{Dev, Kind, Party, Sh, Tamper},
    ring::{Mal, Mode, Ring, Semi},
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
    let (open, sq, dot, ge) = run::<M, _>(&x, None, 1, |p, s| {
        let open = p.reveal(&s, false);
        let prods = p.mul(&[(&s, &s, Kind::Elem), (&s, &s, Kind::Dot(n))]);
        let ge = p.decide(&[], |_| s.clone(), 64, false);
        (open, p.reveal(&prods[0], false), p.reveal(&prods[1], false), ge)
    })
    .unwrap();
    assert_eq!(open, x);
    assert_eq!(sq, x.iter().map(|v| v.wrapping_mul(*v)).collect::<Vec<_>>());
    assert_eq!(
        dot[0],
        x.iter()
            .fold(0i64, |s, v| s.wrapping_add(v.wrapping_mul(*v)))
    );
    assert_eq!(ge, x.iter().map(|&v| v >= 0).collect::<Vec<_>>());

    // narrow comparisons fused with products: [x^2 - 9 x >= 0] on 20 bits, with the stop bit first
    let y: Vec<i64> = (-12..12).collect();
    let (fused, stopped) = run::<M, _>(&y, None, 4, |p, s| {
        let f = |q: &[Sh<M::R>]| q[0].sub(&s.scale(9));
        let a = p.decide(&[(&s, &s, Kind::Elem)], f, 20, false);
        let b = p.decide(&[(&s, &s, Kind::Elem)], f, 20, true);
        (a, b)
    })
    .unwrap();
    assert_eq!(fused, y.iter().map(|&v| v * v - 9 * v >= 0).collect::<Vec<_>>());
    assert_eq!(stopped, vec![true]);

    for v in [
        vec![3, 3, 1, 3],
        vec![5],
        vec![-4, 9, 9, 2, 9, -1, 0],
        (0..37).map(|i| (i * 31 % 17) - 8).collect(),
    ] {
        let (i, sq, stop) = run::<M, _>(&v, None, 2, |p, s| {
            let go = p.public(&[M::R::from_i64(-1)]);
            let halt = p.public(&[M::R::from_i64(0)]);
            let i = p.argmax(&[], |_| s.clone(), |_| go.clone(), 64);
            let sq = p.argmax(&[(&s, &s, Kind::Elem)], |q| q[0].clone(), |_| go.clone(), 16);
            let stop = p.argmax(&[], |_| s.clone(), |_| halt.clone(), 64);
            (i, sq, stop)
        })
        .unwrap();
        let first = |w: &[i64]| w.iter().position(|e| e == w.iter().max().unwrap());
        assert_eq!(i, first(&v), "{v:?}");
        assert_eq!(sq, first(&v.iter().map(|e| e * e).collect::<Vec<_>>()), "{v:?}");
        assert_eq!(stop, None);
    }
}

#[test]
fn semi_honest_protocols() {
    protocols::<Semi>();
}

#[test]
fn malicious_protocols() {
    protocols::<Mal>();
}

/// A multiplication, a comparison batch (pair 0) and an argmax (pair 1), then an opening.
fn workload(p: &mut Party<Mal>, s: Sh<u128>) -> i64 {
    let prods = p.mul(&[(&s, &s, Kind::Elem)]);
    let b = p.decide(&[(&s, &s, Kind::Elem)], |q| q[0].sub(&prods[0]).add(&s), 64, false);
    let w = s.add(&p.public(&b.iter().map(|&b| b as u128).collect::<Vec<_>>()));
    let stop = p.public(&[u128::MAX]);
    let i = p.argmax(&[(&w, &s, Kind::Elem)], |q| q[0].clone(), |_| stop.clone(), 64);
    p.reveal(&s.range(0, 1), true)[0] + i.unwrap() as i64
}

#[test]
fn every_deviation_aborts() {
    let x = [5, -3, 8, 1, 0, -6, 2, 7];
    let honest = run::<Mal, _>(&x, None, 3, workload).unwrap();
    for (dev, party, at, v, t) in [
        (Dev::Mul, 1, 0, 1u128 << 5, 0),
        (Dev::Mul, 2, 0, 0, 1),
        (Dev::Mul, 0, 2, 1, 0),
        // decide: P0 is a, P2 the helper; argmax: P1 is a, P0 the helper
        (Dev::Pair, 0, 0, 1, 0),
        (Dev::Pair, 2, 0, 1 << 40, 0),
        (Dev::Pair, 1, 0, 1, 0),
        (Dev::Pair, 0, 1, 1, 0),
        (Dev::Pair, 1, 1, 1, 0),
        (Dev::Lift, 0, 0, 1 << 3, 0),
        (Dev::Lift, 1, 0, 0, 1 << 70),
        (Dev::Lift, 2, 1, 1, 0),
        (Dev::FssValue, 0, 0, 1, 0),
        (Dev::FssPoint, 1, 0, 0, 0),
        (Dev::FssPoint, 2, 0, 0, 0),
        (Dev::FssPoint, 1, 1, 0, 0),
        (Dev::Open, 2, 0, 1, 0),
        (Dev::Open, 1, 1, 1, 0),
        (Dev::Check, 0, 0, 1, 0),
        (Dev::Check, 2, 1, 1 << 100, 0),
        (Dev::Check, 1, 1, 1, 0),
        // different terms of y to the two other servers
        (Dev::Split, 0, 0, 1, 0),
        (Dev::Split, 2, 0, 1 << 90, 0),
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
            Ok(i) => panic!("{dev:?} by P{party} at {at} not detected (output {i}, honest {honest})"),
        }
    }
}

/// Errors that vanish modulo 2^64 may pass the check, but the output is unchanged and the abort
/// rate does not depend on the input: both are about 1/4, and the bound is three standard
/// deviations of the difference over 200 seeds.
#[test]
fn high_bit_errors_do_not_leak() {
    let argmax = |p: &mut Party<Mal>, s: Sh<u128>| {
        let go = p.public(&[u128::MAX]);
        p.argmax(&[], |_| s.clone(), |_| go.clone(), 64).unwrap()
    };
    let mut aborts = [0u32; 2];
    for seed in 0..200 {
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
        aborts[0].abs_diff(aborts[1]) <= 26 && aborts[0] < 200,
        "{aborts:?}"
    );
}
