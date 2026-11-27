# PriBic-CCA

**Pri**vate **Bic**lustering Analysis with the **C**heng and **C**hurch **A**lgorithm: the Cheng and Church biclustering algorithm (CCA) computed by three servers on secret-shared gene expression data.

## Protocol

- Three servers hold the data in replicated secret sharing (RSS) over Z_2^64; at most one is corrupted.
- A trusted dealer provides correlated randomness: random sharings and DCF keys.
- Scores are exact integers. With m = |I| and n = |J| public, every CCA test is the sign of an integer combination of row sums, column sums and sums of squares, scaled by powers of m and n. No division or truncation is needed, and the output equals plaintext CCA on the integer matrix.
- Comparisons use one distributed comparison function (DCF) on the masked value. The DCF is the half-tree construction (Guo et al. 2023). Each batch is evaluated by a pair of servers, rotating over the three pairs; the masked values are opened to the pair in the same round as the products they depend on, and the outputs stay additive between the pair until a later round lifts them back to RSS.
- The comparison width follows Lemma 2 for the current bicluster size and a public bound on the data range, so DCF keys shrink as the bicluster shrinks.
- Single deletion uses a tournament argmax with one round per level: each level opens its masked differences to the pair in the round that lifts the previous level's outputs. The selection uses a DCF whose payload also carries the mask (as in the ReLU gate of Boyle et al. 2021), and the index products follow two rounds behind. Only the winning index is opened.
- The malicious variant adds SPDZ2k-style MAC tags over Z_2^128 (s = 64). Every product is computed on values and tags, DCF payloads carry the tag, openings to the pair are cross-checked by hashes from the third server, and openings of decisions are checked by redundancy and reduced modulo 2^64. A batched two-round MAC check, with secret coefficients derived from the pairwise PRF keys, runs before every opening of a decision.
- Leakage: the servers learn every opened decision (stop bits, removed and added rows and columns, argmax indices), hence the members of each bicluster.

## Files

| File | Content |
|---|---|
| `src/fss.rs`, `src/algebra/` | Half-tree DPF and DCF with fixed-key AES (from biface-code), with batched key generation and evaluation |
| `src/ring.rs` | Rings Z_2^64 and Z_2^128, DCF payloads, semi-honest and malicious variants |
| `src/mpc.rs` | One server: RSS operations, rounds that combine products, lifts and openings, comparison and select gates, argmax, MAC check |
| `src/dealer.rs` | Trusted dealer and in-process launcher |
| `src/net.rs` | Links (in memory or TCP), counters, LAN and WAN model, real-time emulation |
| `src/cca.rs` | Secure CCA |
| `src/main.rs` | Command-line runner |
| `tests/protocols.rs` | Protocol tests and injected malicious deviations |
| `origCCA.py`, `accuracy.py`, `models.py`, `_base.py` | Plaintext CCA and accuracy measures from biclustlib |
| `datasets.py` | Yeast, human lymphoma and leukemia datasets as integer matrices |
| `bench.py` | Runs secure and plaintext CCA and writes costs and accuracy per bicluster |
| `report.py` | Summarises `results/*.json` |
| `test_PriBic.py` | Parity of secure and plaintext CCA |

## Usage

```sh
pip install -r requirements.txt
cargo test --release
python -m pytest test_PriBic.py
python bench.py yeast -k 100 -o results/yeast-300-sh.json
python bench.py human -k 100 --malicious -o results/human-1200-mal.json
python bench.py leukemia --delta H/4 -o results/leukemia-H4-sh.json
python bench.py yeast -k 10 --tcp 47000 --real wan -o results/yeast-tcp-wan.json
python report.py
```

By default the three servers and the dealer run as four threads of one process, each server single-threaded. With `--tcp PORT` the servers are three processes connected over TCP, each with an identical seeded dealer. Each server's clock advances with its CPU time and with message arrivals under a LAN (1 Gbit/s, 0.25 ms one-way) and a WAN (100 Mbit/s, 25 ms one-way) model; `--real lan|wan` also delays every message in real time, to compare the model with measured time. Dealer computation and traffic are reported separately and excluded from the latency.

## Datasets

The public range bound is the data range rounded up to a power of two (`--range` overrides it).

- Yeast cell cycle (Tavazoie et al. 1999), 2884 x 17; missing values replaced by random integers in [0, 800].
- Human lymphoma (Alizadeh et al. 2000), 4026 x 96; missing values replaced by random integers in [-800, 800].
- Leukemia GSE9476 (CuMiDa), 22283 x 64; log2 values with one decimal digit. `--delta H/d` sets delta to the matrix's mean squared residue divided by d, rounded to two decimals.

## License

The secure protocol code is released under the MIT license. `origCCA.py`, `accuracy.py`, `models.py` and `_base.py` come from [biclustlib](https://github.com/padilha/biclustlib) and remain under GPL-3.0.
