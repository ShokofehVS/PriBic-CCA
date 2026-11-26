"""Runs secure and plaintext CCA on one dataset; writes per-bicluster costs and accuracy as JSON."""
import argparse
import json
import time

import accuracy
import cca
import datasets
import origCCA
from models import Biclustering

# bandwidth (bit/s) and one-way delay (s) of each link
NETS = dict(lan=(1e9, 0.25e-3), wan=(100e6, 25e-3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=datasets.ALL)
    p.add_argument("--delta", type=float, help="MSR threshold; defaults to the dataset's usual value")
    p.add_argument("-k", type=int, default=100, help="number of biclusters")
    p.add_argument("--malicious", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    load, delta = datasets.ALL[a.dataset]
    delta = a.delta or delta
    data = load(a.seed)
    t = time.perf_counter()
    ref = origCCA.ChengChurchAlgorithm(a.k, delta, 1.2, 100, a.seed).run(data).biclusters
    t_plain = time.perf_counter() - t
    alg = cca.ChengChurchAlgorithm(a.k, delta, 1.2, 100, a.malicious, a.seed)
    sec = alg.run(data).biclusters
    log, rows = alg.e.ch, []
    for k, snap in enumerate(alg.trace, 1):
        log_k = type(log)()
        log_k.log = log.log[:snap["log_len"]]
        pre, pref = Biclustering(sec[:k]), Biclustering(ref[:k])
        rows.append(dict(
            k=k, times=snap["times"], dealer=snap["dealer"],
            online=log_k.stats("online", nets=NETS.values()), offline=log_k.stats("offline"),
            input=log_k.stats("offline", "input"),
            steps={s: log_k.stats("online", s) for s in ("multiple", "single", "addition")},
            exact=all((x.rows.tolist(), x.cols.tolist()) == (y.rows.tolist(), y.cols.tolist())
                      for x, y in zip(sec[:k], ref[:k])) and len(sec) >= k and len(ref) >= k,
            prelic=accuracy.prelic_relevance(pre, pref), liu_wang=accuracy.liu_wang_match_score(pre, pref)))
    with open(a.out, "w") as f:
        json.dump(dict(args=vars(a), delta=delta, shape=data.shape, plain_time=t_plain, nets=NETS,
                       sizes=[(len(b.rows), len(b.cols)) for b in sec], trace=rows), f, indent=1)


if __name__ == "__main__":
    main()
