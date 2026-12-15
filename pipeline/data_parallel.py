"""Version 1 - DATA parallelism.

log.txt is cut into N equal byte ranges (on line boundaries). Every worker process in a
multiprocessing.Pool runs the FULL Parse -> Filter -> Aggregate sequence on its own chunk;
the root process merges the N partial results.

Usage: python pipeline/data_parallel.py <roll> [log.txt] [N ...] [--runs R]
       N = 0 means the plain single-process baseline (no pool at all).
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (append_result, chunk_offsets, merge, process_range,  # noqa: E402
                    read_range, run_stages, write_summary)


def run_data_parallel(path, n):
    t0 = time.perf_counter()
    ranges = [(path, s, e) for s, e in chunk_offsets(path, n)]
    with Pool(processes=n) as pool:
        partials = pool.map(process_range, ranges)
    acc = merge(partials)
    return time.perf_counter() - t0, acc


def run_baseline(path):
    t0 = time.perf_counter()
    acc = run_stages(read_range(path, 0, os.path.getsize(path)))
    return time.perf_counter() - t0, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log", nargs="?", default="log.txt")
    ap.add_argument("workers", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    roll, path, workers, runs = a.roll, a.log, a.workers, a.runs
    for n in workers:
        for r in range(1, runs + 1):
            if n == 0:
                elapsed, acc = run_baseline(path)
                append_result("results.csv", "sequential", 1, r, elapsed, acc["lines"])
                print(f"sequential baseline run {r}: {elapsed:.3f}s")
                continue
            elapsed, acc = run_data_parallel(path, n)
            append_result("results.csv", "data_parallel", n, r, elapsed, acc["lines"])
            print(f"data_parallel N={n} run {r}: {elapsed:.3f}s")
            write_summary(roll, "data_parallel", n, elapsed, acc)


if __name__ == "__main__":
    main()
