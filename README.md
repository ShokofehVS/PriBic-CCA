# PriBic-CCA

**Pri**vate **Bic**lustering Analysis with the **C**heng and **C**hurch **A**lgorithm: the Cheng and Church biclustering algorithm (CCA) computed by three servers on secret-shared gene expression data.

## Protocol

- Three servers hold the data in replicated secret sharing (RSS) over Z_2^64; at most one is corrupted.
- A trusted dealer provides correlated randomness: random sharings and DCF keys.
- Scores are exact integers. With m = |I| and n = |J| public, every CCA test (stop, multiple deletion, single deletion, addition) is the sign of an integer combination of row sums, column sums and sums of squares, scaled by powers of m and n. No division or truncation is needed, and the output equals plaintext CCA.
- One score update costs one round of multiplications, with O(m + n) elements sent.
- Comparisons use one distributed comparison function (DCF, Boyle et al. 2021) on the masked value, evaluated by two servers and lifted back to RSS.
- Single deletion uses a tournament argmax: m + n - 1 comparisons in log2(m + n) levels; only the winning index is opened.
- `malicious=True` adds SPDZ2k-style MACs over Z_2^128 (s = 64): every product is computed on values and tags, DCF keys output both the bit and its tag, openings are checked by redundancy, and a batched MAC check runs before every opening.
- Leakage: the servers learn every opened decision (stop bits, removed and added rows and columns, argmax indices), hence the sizes and members of each bicluster.

## Files

| File | Content |
|---|---|
| `mpc.py` | Ring Z_2^64 or Z_2^128 (uint64 limbs), RSS engine, communication accounting, comparison, argmax, MAC check |
| `dcf.py` | Vectorised DCF with fixed-key AES |
| `cca.py` | Secure CCA |
| `origCCA.py`, `accuracy.py`, `models.py`, `_base.py` | Plaintext CCA and accuracy measures from biclustlib |
| `datasets.py` | Yeast, human lymphoma, leukemia and Alzheimer datasets as integer matrices |
| `bench.py` | Runs secure and plaintext CCA and writes costs and accuracy per bicluster |
| `test_PriBic.py` | Tests |

## Usage

```sh
pip install -r requirements.txt
python test_PriBic.py
python bench.py yeast --delta 300 -k 100 -o results/yeast-300-sh.json
python bench.py human --delta 1200 -k 100 --malicious -o results/human-1200-mal.json
```

`bench.py` simulates the three servers in one process. It reports the online computation time, the rounds and bytes sent by the servers, the dealer's material, and the communication time under a LAN (1 Gbit/s, 0.25 ms one-way) and a WAN (100 Mbit/s, 25 ms one-way) model.

## Datasets

- Yeast cell cycle (Tavazoie et al. 1999), 2884 x 17; missing values replaced by random integers in [0, 800].
- Human lymphoma (Alizadeh et al. 2000), 4026 x 96; missing values replaced by random integers in [-800, 800].
- Leukemia GSE9476 (CuMiDa), 22283 x 64, and familial Alzheimer's disease GSE28379, 54675 x 4; log2 values with one decimal digit.

## License

The secure protocol code is released under the MIT license. `origCCA.py`, `accuracy.py`, `models.py` and `_base.py` come from [biclustlib](https://github.com/padilha/biclustlib) and remain under GPL-3.0.
