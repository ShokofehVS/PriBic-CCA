"""Prints a summary and the LaTeX rows of the paper's tables from results/*.json."""
import glob
import json
import sys

STEPS = ("multiple", "single", "addition")


def summary(d, k=None):
    """Costs after k biclusters (default: all)."""
    r = d["trace"][(k or len(d["trace"])) - 1]
    sv = r["servers"]
    m, n = d["params"]["shape"]
    w = 16 if d["params"]["malicious"] else 8
    tags = 2 if d["params"]["malicious"] else 1
    # input sharing sent to the three servers (two components, with tags, and the public A - B if malicious)
    inp = 3 * (2 * tags * 2 * m * n * w + (2 * m * n * w if tags == 2 else 0))
    step = lambda s, f: max(x["labels"].get(s, {}).get(f, 0) for x in sv) if f == "cpu" else sv[0]["labels"].get(s, {}).get(f, 0)
    online = max(sum(x["labels"].get(s, {}).get("cpu", 0) for s in STEPS) for x in sv)
    return dict(
        k=r["k"], exact=r["exact"], prelic=r["prelic"], lw=r["liu_wang"], online=online, dealer=r["dealer"]["cpu"],
        rounds=sum(sv[0]["labels"][s]["rounds"] for s in sv[0]["labels"]),
        mb=sum(x["labels"][s]["bytes"] for x in sv for s in x["labels"]) / 1e6,
        lan=max(x["clocks"]["lan"] for x in sv), wan=max(x["clocks"]["wan"] for x in sv),
        pre_gb=(sum(r["dealer"]["bytes"]) - inp) / 1e9, peak_mb=r["dealer"]["peak_iteration_bytes"] / 1e6,
        bits=sv[0]["opened_bits"], idx=sv[0]["opened_indices"],
        cpu_share={s: step(s, "cpu") / online for s in STEPS},
        round_share={s: step(s, "rounds") for s in STEPS},
        size=sum(len(a) * len(b) for a, b in d["biclusters"][:r["k"]]) / r["k"])


def main(pattern="results/*.json"):
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            d = json.load(f)
        s = summary(d)
        tot = sum(s["round_share"].values())
        print(f"% {path}: k={s['k']} exact={s['exact']} prelic={s['prelic']:.4f} lw={s['lw']:.4f} delta={d['delta']} "
              f"H(A)={d['msr']:.2f} bound=2^{d['bound_bits']:.2f} plain={d['plain_time']:.2f}s size={s['size']:.0f} "
              f"bits={s['bits']} indices={s['idx']} peak={s['peak_mb']:.1f}MB")
        print("%   cpu share:", {a: round(b, 2) for a, b in s["cpu_share"].items()},
              "round share:", {a: round(b / tot, 2) for a, b in s["round_share"].items()})
        print(f"{path.split('/')[-1][:-5]} & {s['online']:.1f} & {s['dealer']:.1f} & {s['rounds']} & {s['mb']:.0f} & "
              f"{s['lan']:.1f} & {s['wan']:.0f} & {s['pre_gb']:.1f} \\\\")


if __name__ == "__main__":
    main(*sys.argv[1:])
