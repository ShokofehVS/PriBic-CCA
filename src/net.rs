//! Point-to-point links between the three servers, with per-label counters and a network model.
//!
//! Each server keeps one virtual clock per modelled network. The clock advances with the thread's
//! CPU time and, on every receive, jumps to the message's arrival time: the sender's clock plus the
//! queueing on the link, the transfer time and the one-way delay. Optionally, one network is also
//! emulated in real time: receivers sleep until the modelled wall-clock arrival.

use std::{
    io::{BufReader, BufWriter, Read, Write},
    net::TcpStream,
    sync::mpsc::{Receiver, Sender, channel},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Bandwidth (bit/s) and one-way delay (s) of a link.
#[derive(Clone, Copy, Debug)]
pub struct NetCfg {
    pub name: &'static str,
    pub bw: f64,
    pub delay: f64,
}

pub const NETS: [NetCfg; 2] = [
    NetCfg {
        name: "lan",
        bw: 1e9,
        delay: 0.25e-3,
    },
    NetCfg {
        name: "wan",
        bw: 100e6,
        delay: 25e-3,
    },
];
const HDR: usize = 8 * (NETS.len() + 1);

/// CPU time of the calling thread, in seconds.
pub fn thread_cpu() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// Wall-clock time in seconds since the Unix epoch (comparable across processes on one host).
pub fn wall() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// A bidirectional link to one peer.
pub enum Link {
    Chan(Sender<Vec<u8>>, Receiver<Vec<u8>>),
    /// Writes go through a background thread so that simultaneous large sends cannot deadlock.
    Tcp(Sender<Vec<u8>>, BufReader<TcpStream>),
}

impl Link {
    /// A connected pair of in-memory links.
    pub fn pair() -> (Link, Link) {
        let ((s0, r0), (s1, r1)) = (channel(), channel());
        (Link::Chan(s0, r1), Link::Chan(s1, r0))
    }

    pub fn tcp(stream: TcpStream) -> Link {
        stream.set_nodelay(true).unwrap();
        let (tx, rx) = channel::<Vec<u8>>();
        let mut w = BufWriter::new(stream.try_clone().unwrap());
        std::thread::spawn(move || {
            for m in rx {
                w.write_all(&(m.len() as u64).to_le_bytes()).unwrap();
                w.write_all(&m).unwrap();
                w.flush().unwrap();
            }
        });
        Link::Tcp(tx, BufReader::new(stream))
    }

    fn send(&mut self, m: Vec<u8>) {
        let (Link::Chan(s, _) | Link::Tcp(s, _)) = self;
        s.send(m).expect("peer disconnected");
    }

    fn recv(&mut self) -> Vec<u8> {
        match self {
            Link::Chan(_, r) => r.recv().expect("peer disconnected"),
            Link::Tcp(_, r) => {
                let mut len = [0u8; 8];
                r.read_exact(&mut len).expect("peer disconnected");
                let mut m = vec![0u8; u64::from_le_bytes(len) as usize];
                r.read_exact(&mut m).expect("peer disconnected");
                m
            }
        }
    }
}

/// Rounds, bytes sent and CPU time attributed to one label.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub rounds: u64,
    pub bytes: u64,
    pub cpu: f64,
}

pub struct Net {
    links: [Option<Link>; 3],
    clock: [f64; NETS.len()],
    free: [[f64; NETS.len()]; 3],
    cpu_last: f64,
    /// Index of the network emulated in real time.
    pub real: Option<usize>,
    wall_free: [f64; 3],
    label: usize,
    pub labels: Vec<(&'static str, Counters)>,
}

impl Net {
    pub fn new(links: [Option<Link>; 3], real: Option<usize>) -> Self {
        Net {
            links,
            clock: [0.0; NETS.len()],
            free: [[0.0; NETS.len()]; 3],
            cpu_last: thread_cpu(),
            real,
            wall_free: [0.0; 3],
            label: 0,
            labels: vec![("setup", Counters::default())],
        }
    }

    /// Charges the CPU time since the last call to the current label and to the clocks.
    fn tick(&mut self) {
        let now = thread_cpu();
        let dt = now - self.cpu_last;
        self.cpu_last = now;
        self.labels[self.label].1.cpu += dt;
        self.clock.iter_mut().for_each(|c| *c += dt);
    }

    pub fn set_label(&mut self, l: &'static str) {
        self.tick();
        self.label = match self.labels.iter().position(|(n, _)| *n == l) {
            Some(i) => i,
            None => {
                self.labels.push((l, Counters::default()));
                self.labels.len() - 1
            }
        };
    }

    /// Modelled time of this server on each network.
    pub fn clocks(&mut self) -> [f64; NETS.len()] {
        self.tick();
        self.clock
    }

    pub fn round(&mut self) {
        self.labels[self.label].1.rounds += 1;
    }

    /// Sends payload to server `to`; an empty payload stands for no message and costs nothing.
    pub fn send(&mut self, to: usize, payload: &[u8]) {
        self.tick();
        if payload.is_empty() {
            self.links[to].as_mut().unwrap().send(vec![0; HDR]);
            return;
        }
        let bits = 8.0 * payload.len() as f64;
        let mut m = Vec::with_capacity(HDR + payload.len());
        for (k, n) in NETS.iter().enumerate() {
            let start = self.clock[k].max(self.free[to][k]);
            self.free[to][k] = start + bits / n.bw;
            m.extend_from_slice(&(self.free[to][k] + n.delay).to_le_bytes());
        }
        let arrival = self.real.map_or(0.0, |k| {
            let start = wall().max(self.wall_free[to]);
            self.wall_free[to] = start + bits / NETS[k].bw;
            self.wall_free[to] + NETS[k].delay
        });
        m.extend_from_slice(&arrival.to_le_bytes());
        m.extend_from_slice(payload);
        self.labels[self.label].1.bytes += payload.len() as u64;
        self.links[to].as_mut().unwrap().send(m);
    }

    pub fn recv(&mut self, from: usize) -> Vec<u8> {
        self.tick();
        let m = self.links[from].as_mut().unwrap().recv();
        let f = |i: usize| f64::from_le_bytes(m[8 * i..8 * i + 8].try_into().unwrap());
        for k in 0..NETS.len() {
            self.clock[k] = self.clock[k].max(f(k));
        }
        if self.real.is_some() {
            let wait = f(NETS.len()) - wall();
            if wait > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(wait));
            }
        }
        self.cpu_last = thread_cpu();
        m[HDR..].to_vec()
    }
}
