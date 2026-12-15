"""Version 3 - the data-parallel version (#1) re-implemented with THREADS.

Everything is the same as data_parallel.py (same byte-range chunks, same per-chunk
Parse -> Filter -> Aggregate, same merge on the root) except that the N workers are
threads of ONE process instead of N processes. Because CPython's Global Interpreter Lock
lets only one thread execute Python bytecode at a time, this CPU-bound work cannot run
in parallel and the speedup stays at ~1x (or below, due to GIL hand-off overhead).

Usage: python pipeline/threaded.py <roll> [log.txt] [N ...] [--runs R]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (append_result, chunk_offsets, merge, process_range,  # noqa: E402
                    write_summary)


def run_threaded(path, n):
    t0 = time.perf_counter()
    ranges = [(path, s, e) for s, e in chunk_offsets(path, n)]
    with ThreadPoolExecutor(max_workers=n) as pool:
        partials = list(pool.map(process_range, ranges))
    acc = merge(partials)
    return time.perf_counter() - t0, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log", nargs="?", default="log.txt")
    ap.add_argument("workers", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    roll, path, workers, runs = a.roll, a.log, a.workers, a.runs
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"Python {sys.version.split()[0]}, GIL enabled: {gil}")
    for n in workers:
        for r in range(1, runs + 1):
            elapsed, acc = run_threaded(path, n)
            append_result("results.csv", "threaded", n, r, elapsed, acc["lines"])
            print(f"threaded N={n} run {r}: {elapsed:.3f}s")
            write_summary(roll, "threaded", n, elapsed, acc)


if __name__ == "__main__":
    main()
