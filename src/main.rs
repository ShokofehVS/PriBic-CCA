//! Runs secure CCA on an integer matrix and writes the biclusters and costs as JSON.
//!
//! pribic --data FILE --out FILE [--k 100] [--delta 300/1] [--omega 6/5] [--min-cols 100]
//!        [--range R] [--seed 0] [--malicious] [--real lan|wan] [--party D --port BASE]
//!
//! FILE holds "M N" followed by the M*N entries, row-major. R is the public bound on the
//! range of the entries, rounded up to a power of two (default: from the data). Without --party, the three servers
//! and the dealer run as threads of this process. With --party D, this process is server D and
//! connects over TCP to the servers listening on ports BASE, BASE+1 and BASE+2; each process runs
//! an identical seeded dealer and keeps only its own material.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex, mpsc::channel},
    time::Duration,
};

use pribic::{
    cca::{Output, Params, run},
    dealer::{Dealer, DealerStats, local},
    mpc::{DealerLink, Party},
    net::{Link, NETS},
    ring::{Mal, Mode, Semi},
};
use serde_json::{Value, json};

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter()
        .position(|a| a == k)
        .map(|i| args[i + 1].clone())
}

fn frac(s: &str) -> (i64, i64) {
    let (a, b) = s.split_once('/').unwrap_or((s, "1"));
    (a.parse().unwrap(), b.parse().unwrap())
}

/// Connects server d to the other two: lower ids accept, higher ids connect.
fn tcp_links(d: usize, base: u16) -> [Option<Link>; 3] {
    let listener = TcpListener::bind(("127.0.0.1", base + d as u16)).unwrap();
    let mut links: [Option<Link>; 3] = [None, None, None];
    for j in 0..d {
        let mut s = loop {
            match TcpStream::connect(("127.0.0.1", base + j as u16)) {
                Ok(s) => break s,
                Err(_) => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        s.write_all(&[d as u8]).unwrap();
        links[j] = Some(Link::tcp(s));
    }
    for _ in d + 1..3 {
        let (mut s, _) = listener.accept().unwrap();
        let mut id = [0u8];
        s.read_exact(&mut id).unwrap();
        links[id[0] as usize] = Some(Link::tcp(s));
    }
    links
}

fn server_json(o: &Output, k: usize) -> Value {
    let s = &o.trace[k];
    let labels: serde_json::Map<String, Value> = s
        .labels
        .iter()
        .map(|(n, c)| {
            (
                n.to_string(),
                json!({"rounds": c.rounds, "bytes": c.bytes, "cpu": c.cpu}),
            )
        })
        .collect();
    let clocks: serde_json::Map<String, Value> = NETS
        .iter()
        .zip(s.clocks)
        .map(|(n, c)| (n.name.to_string(), json!(c)))
        .collect();
    json!({"labels": labels, "clocks": clocks, "opened_bits": s.opened[0], "opened_indices": s.opened[1],
           "dealer_wait": s.dealer_wait, "wall": s.wall})
}

fn go<M: Mode>(args: &[String], prm: Params, data: Vec<i64>, (lo, hi): (i64, i64), seed: u64) -> Value {
    let real = arg(args, "--real").map(|n| {
        NETS.iter()
            .position(|c| c.name == n)
            .expect("unknown network")
    });
    let outs: Vec<Option<Output>> = match arg(args, "--party") {
        None => {
            let (res, _) = local::<M, _>(seed, data, lo, hi, None, |p| {
                p.net.real = real;
                run(p, &prm)
            });
            res.into_iter()
                .map(|r| Some(r.expect("server failed")))
                .collect()
        }
        Some(d) => {
            let d: usize = d.parse().unwrap();
            let links = tcp_links(d, arg(args, "--port").unwrap().parse().unwrap());
            let (tx, rx) = channel();
            let (req_tx, req_rx) = channel();
            let stats = Arc::new(Mutex::new(DealerStats::default()));
            let mut outs: [Option<_>; 3] = [None, None, None];
            outs[d] = Some(tx);
            let dealer = Dealer::<M>::new(seed, data, lo, hi, outs, stats.clone());
            let dh = std::thread::spawn(move || dealer.run(req_rx));
            let mut p = Party::<M>::new(
                d,
                links,
                DealerLink {
                    req: Some(req_tx),
                    mat: rx,
                    stats,
                },
                seed,
            );
            p.net.real = real;
            let o = run(&mut p, &prm);
            drop(p);
            dh.join().unwrap();
            (0..3).map(|j| (j == d).then(|| o.clone())).collect()
        }
    };
    let first = outs.iter().flatten().next().unwrap();
    let trace: Vec<Value> = (0..first.trace.len())
        .map(|k| {
            let servers: Vec<Value> = outs
                .iter()
                .map(|o| o.as_ref().map_or(Value::Null, |o| server_json(o, k)))
                .collect();
            let d = &first.trace[k].dealer;
            json!({"k": k + 1, "servers": servers,
                   "dealer": {"cpu": d.cpu, "bytes": d.bytes, "peak_iteration_bytes": d.peak}})
        })
        .collect();
    json!({
        "params": {"k": prm.k, "delta": [prm.delta.0, prm.delta.1], "omega": [prm.omega.0, prm.omega.1],
                   "min_cols": prm.min_cols, "shape": [prm.m, prm.n], "lo": lo, "hi": hi, "range": prm.range,
                   "malicious": M::MAL, "seed": seed, "real": arg(args, "--real"), "party": arg(args, "--party")},
        "bound_bits": prm.bound_bits(),
        "networks": NETS.iter().map(|n| json!({"name": n.name, "bandwidth": n.bw, "delay": n.delay})).collect::<Vec<_>>(),
        "biclusters": first.biclusters,
        "trace": trace,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(arg(&args, "--data").expect("--data FILE")).unwrap();
    let nums: Vec<i64> = text
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (m, n) = (nums[0] as usize, nums[1] as usize);
    let data = nums[2..2 + m * n].to_vec();
    let (lo, hi) = (*data.iter().min().unwrap(), *data.iter().max().unwrap());
    let prm = Params {
        k: arg(&args, "--k").map_or(100, |x| x.parse().unwrap()),
        delta: frac(&arg(&args, "--delta").unwrap_or("300".into())),
        omega: frac(&arg(&args, "--omega").unwrap_or("6/5".into())),
        min_cols: arg(&args, "--min-cols").map_or(100, |x| x.parse().unwrap()),
        m,
        n,
        range: arg(&args, "--range").map_or((hi - lo).max(1) as u64, |x| x.parse().unwrap()).next_power_of_two() as i64,
    };
    let seed = arg(&args, "--seed").map_or(0, |x| x.parse().unwrap());
    let out = if args.iter().any(|a| a == "--malicious") {
        go::<Mal>(&args, prm, data, (lo, hi), seed)
    } else {
        go::<Semi>(&args, prm, data, (lo, hi), seed)
    };
    std::fs::write(
        arg(&args, "--out").expect("--out FILE"),
        serde_json::to_string(&out).unwrap(),
    )
    .unwrap();
}
