"""Benchmark driver for Part-I: runs every configuration ROUND-ROBIN for R rounds.

Laptop CPUs change clock speed with temperature/power state, and hybrid CPUs (P-cores +
E-cores) give different speeds depending on where the OS places a process. Running the
configurations interleaved (round 1: all configs, round 2: all configs, ...) spreads that
drift evenly over every configuration, and the MEDIAN of the rounds is reported.

Writes: results.csv (every single run), summary_<mode>.json (median run of the reported
configuration of each mode, exact schema of the brief) and pipeline_timeline.csv.

Usage: python pipeline/bench.py <roll> [log.txt] [--rounds 5]
"""
import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import append_result, write_summary  # noqa: E402
from data_parallel import run_baseline, run_data_parallel  # noqa: E402
from pipeline import run_pipeline  # noqa: E402
from threaded import run_threaded  # noqa: E402

WORKERS = [1, 2, 4, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log", nargs="?", default="log.txt")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--report-n", type=int, default=4,
                    help="worker count whose median run goes into summary_<mode>.json")
    a = ap.parse_args()
    if os.path.exists("results.csv"):
        os.remove("results.csv")

    configs = [("sequential", 1, lambda: run_baseline(a.log))]
    configs += [("data_parallel", n, (lambda n=n: run_data_parallel(a.log, n))) for n in WORKERS]
    configs += [("threaded", n, (lambda n=n: run_threaded(a.log, n))) for n in WORKERS]
    configs += [("pipeline", 3, lambda: run_pipeline(a.log, a.chunk))]

    run_baseline(a.log)                                   # warm-up (file cache, imports)
    runs = {}                                             # (mode, n) -> [(elapsed, acc, extra)]
    for r in range(1, a.rounds + 1):
        for mode, n, fn in configs:
            out = fn()
            elapsed, acc = out[0], out[1]
            runs.setdefault((mode, n), []).append(out)
            append_result("results.csv", mode, n, r, elapsed, acc["lines"])
            print(f"round {r}  {mode:13s} N={n}  {elapsed:6.3f}s")

    def median_run(key):
        lst = sorted(runs[key], key=lambda o: o[0])
        return lst[len(lst) // 2]

    print("\nmode           N   median_s  speedup_vs_N1")
    t1 = statistics.median(o[0] for o in runs[("data_parallel", 1)])
    for (mode, n) in runs:
        med = statistics.median(o[0] for o in runs[(mode, n)])
        print(f"{mode:13s} {n:2d}   {med:7.3f}   {t1 / med:5.2f}")

    for mode, n in (("data_parallel", a.report_n), ("threaded", a.report_n), ("pipeline", 3)):
        out = median_run((mode, n))
        write_summary(a.roll, mode, n, out[0], out[1])
        if mode == "pipeline":
            with open("pipeline_timeline.csv", "w") as f:
                f.write("stage,chunk,start_s,end_s\n")
                for s, i, t_start, t_end in sorted(out[2], key=lambda t: t[2]):
                    f.write(f"{s},{i},{t_start:.4f},{t_end:.4f}\n")


if __name__ == "__main__":
    t = time.perf_counter()
    main()
    print(f"\nbenchmark took {time.perf_counter() - t:.1f}s")
