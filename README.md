# PriBic-CCA

**Pri**vate **Bic**lustering Analysis with the **C**heng and **C**hurch **A**lgorithm: the Cheng and Church biclustering algorithm (CCA) computed by three servers on secret-shared gene expression data.

## Protocol

- Three servers hold the data in replicated secret sharing (RSS) over Z_2^64; at most one is corrupted.
- A trusted dealer provides correlated randomness: random sharings and DCF keys.
- Scores are exact integers. With m = |I| and n = |J| public, every CCA test is the sign of an integer combination of row sums, column sums and sums of squares, scaled by powers of m and n. No division or truncation is needed, and the output equals plaintext CCA on the integer matrix.
- Comparisons use one distributed comparison function (DCF) on the masked value. The DCF is the half-tree construction (Guo et al. 2023), evaluated by two servers and lifted back to RSS.
- Single deletion uses a tournament argmax. Each level selects the winners with a DCF whose payload also carries the mask (as in the ReLU gate of Boyle et al. 2021), so it costs two rounds; the index products travel with the next level's opening. Only the winning index is opened.
- The malicious variant adds SPDZ2k-style MAC tags over Z_2^128 (s = 64). Every product is computed on values and tags, DCF payloads carry the tag, and openings are checked by redundancy and reduced modulo 2^64. A batched MAC check, with a challenge derived from a seed opened after the checked round, runs before every opening of a decision.
- Leakage: the servers learn every opened decision (stop bits, removed and added rows and columns, argmax indices), hence the members of each bicluster.

## Files

| File | Content |
|---|---|
| `src/fss.rs`, `src/algebra/` | Half-tree DPF and DCF with fixed-key AES (from biface-code) |
| `src/ring.rs` | Rings Z_2^64 and Z_2^128, DCF payloads, semi-honest and malicious variants |
| `src/mpc.rs` | One server: RSS operations, multiplication and opening rounds, comparison and select gates, argmax, MAC check |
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

- Yeast cell cycle (Tavazoie et al. 1999), 2884 x 17; missing values replaced by random integers in [0, 800].
- Human lymphoma (Alizadeh et al. 2000), 4026 x 96; missing values replaced by random integers in [-800, 800].
- Leukemia GSE9476 (CuMiDa), 22283 x 64; log2 values with one decimal digit. `--delta H/d` sets delta to the matrix's mean squared residue divided by d, rounded to two decimals.

## License

The secure protocol code is released under the MIT license. `origCCA.py`, `accuracy.py`, `models.py` and `_base.py` come from [biclustlib](https://github.com/padilha/biclustlib) and remain under GPL-3.0.
