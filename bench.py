"""Runs secure CCA (the Rust binary) and plaintext CCA on one dataset; writes costs and accuracy as JSON."""
import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np

import accuracy
import datasets
import origCCA
from models import Bicluster, Biclustering

DIR = os.path.dirname(os.path.abspath(__file__))


def binary():
    """Builds the release binary and returns its path."""
    subprocess.run(["cargo", "build", "--release", "-q"], cwd=DIR, check=True, env=os.environ | {"RUSTC_WRAPPER": ""})
    meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=DIR))
    return os.path.join(meta["target_directory"], "release", "pribic")


def secure(data, k, delta, malicious=False, seed=0, tcp=None, real=None, cpus=None):
    """Runs the three servers in one process or, with tcp=PORT, as three processes; returns the binary's JSON."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.txt")
        with open(path, "w") as f:
            f.write(f"{data.shape[0]} {data.shape[1]}\n")
            np.savetxt(f, data, fmt="%d")
        cmd = [binary(), "--data", path, "--k", str(k), "--delta", f"{delta.numerator}/{delta.denominator}",
               "--seed", str(seed)] + ["--malicious"] * malicious + (["--real", real] if real else [])
        pin = lambda c: ["taskset", "-c", c] if c else []
        if tcp is None:
            subprocess.run(pin(cpus) + cmd + ["--out", f"{tmp}/out.json"], check=True)
            with open(f"{tmp}/out.json") as f:
                return json.load(f)
        cpu = (cpus or "//").split("/")
        procs = [subprocess.Popen(pin(cpu[d]) + cmd + ["--party", str(d), "--port", str(tcp), "--out", f"{tmp}/{d}.json"])
                 for d in range(3)]
        assert all(p.wait() == 0 for p in procs), "a server failed"
        outs = []
        for d in range(3):
            with open(f"{tmp}/{d}.json") as f:
                outs.append(json.load(f))
        for k_, row in enumerate(outs[0]["trace"]):
            row["servers"] = [outs[d]["trace"][k_]["servers"][d] for d in range(3)]
        return outs[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=datasets.ALL)
    p.add_argument("--delta", help='MSR threshold: "p/q", a number, or "H/d" for H(A)/d; default per dataset')
    p.add_argument("-k", type=int, default=100, help="number of biclusters")
    p.add_argument("--malicious", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tcp", type=int, metavar="PORT", help="run the servers as three processes over TCP")
    p.add_argument("--real", choices=["lan", "wan"], help="also emulate this network in real time")
    p.add_argument("--cpus", help="CPU list for taskset; with --tcp, one list per server separated by /")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()
    load, spec = datasets.ALL[a.dataset]
    data = load(a.seed)
    delta = datasets.threshold(data, a.delta or spec)
    t = time.perf_counter()
    ref = origCCA.ChengChurchAlgorithm(a.k, float(delta), 1.2, 100, a.seed).run(data).biclusters
    t_plain = time.perf_counter() - t
    d = secure(data, a.k, delta, a.malicious, a.seed, a.tcp, a.real, a.cpus)
    sec = [Bicluster(np.array(r), np.array(c)) for r, c in d["biclusters"]]
    for k, row in enumerate(d["trace"], 1):
        pre, pref = Biclustering(sec[:k]), Biclustering(ref[:k])
        row["exact"] = len(ref) >= k and all(
            (x.rows.tolist(), x.cols.tolist()) == (y.rows.tolist(), y.cols.tolist()) for x, y in zip(sec[:k], ref[:k]))
        row["prelic"] = accuracy.prelic_relevance(pre, pref)
        row["liu_wang"] = accuracy.liu_wang_match_score(pre, pref)
    d |= dict(dataset=a.dataset, msr=datasets.msr(data), delta=str(delta), plain_time=t_plain, plain_k=len(ref))
    with open(a.out, "w") as f:
        json.dump(d, f)


if __name__ == "__main__":
    main()
