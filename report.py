"""Prints the LaTeX rows of the paper's tables from results/*.json."""
import glob
import json
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def summary(d, k=None):
    r = d["trace"][(k or len(d["trace"])) - 1]
    online = sum(r["times"].values())
    return dict(
        k=r["k"], exact=r["exact"], prelic=r["prelic"], lw=r["liu_wang"], online=online, dealer=r["dealer"],
        rounds=r["online"]["rounds"], mb=r["online"]["bytes"] / 1e6, lan=online + r["online"]["comm_0"],
        wan=online + r["online"]["comm_1"], pre_gb=(r["offline"]["bytes"] - r["input"]["bytes"]) / 1e9,
        steps={s: r["times"].get(s, 0) for s in ("multiple", "single", "addition")},
        step_mb={s: v["bytes"] / 1e6 for s, v in r["steps"].items()},
        size=sum(a * b for a, b in d["sizes"][:r["k"]]) / r["k"])


def main(pattern="results/*.json"):
    for path in sorted(glob.glob(pattern)):
        d = load(path)
        s = summary(d)
        print(f"% {path}: k={s['k']} exact={s['exact']} prelic={s['prelic']:.4f} lw={s['lw']:.4f} "
              f"plain={d['plain_time']:.2f}s mean size={s['size']:.0f}")
        print(f"{path.split('/')[-1][:-5]} & {s['online']:.1f} & {s['dealer']:.1f} & {s['rounds']} & {s['mb']:.1f} & "
              f"{s['lan']:.1f} & {s['wan']:.1f} & {s['pre_gb']:.2f} \\\\")
        print("%   steps (s):", {k: round(v, 1) for k, v in s["steps"].items()},
              "steps (MB):", {k: round(v, 1) for k, v in s["step_mb"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
