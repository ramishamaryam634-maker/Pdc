"""Version 2 - TASK / PIPELINE parallelism.

The data is NOT split between identical workers; the STAGES are split between three
different processes joined by bounded queues (producer-consumer):

    [Parse proc] --q1--> [Filter proc] --q2--> [Aggregate proc] --result_q--> main

The file is streamed in chunks of CHUNK lines. While chunk i is being aggregated,
chunk i+1 is in Filter and chunk i+2 is being parsed. Each stage stamps the start/end
time of every chunk into pipeline_timeline.csv so the overlap can be shown in the report.

Usage: python pipeline/pipeline.py <roll> [log.txt] [--runs R] [--chunk LINES]
"""
import argparse
import os
import sys
import time
from multiprocessing import Process, Queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (aggregate, append_result, filter_transform, new_acc,  # noqa: E402
                    parse, write_summary)

DONE = None


def parse_stage(path, chunk, q_out, q_times):
    with open(path, "r") as f:
        i = 0
        while True:
            lines = [ln for _, ln in zip(range(chunk), f)]
            if not lines:
                break
            t0 = time.perf_counter()
            recs = parse(lines)
            q_times.put(("parse", i, t0, time.perf_counter()))
            q_out.put((i, len(lines), recs))
            i += 1
    q_out.put(DONE)


def filter_stage(q_in, q_out, q_times):
    while (item := q_in.get()) is not DONE:
        i, n, recs = item
        t0 = time.perf_counter()
        out = filter_transform(recs)
        q_times.put(("filter", i, t0, time.perf_counter()))
        q_out.put((i, n, out))
    q_out.put(DONE)


def aggregate_stage(q_in, q_result, q_times):
    acc = new_acc()
    while (item := q_in.get()) is not DONE:
        i, n, recs = item
        t0 = time.perf_counter()
        acc["lines"] += n
        aggregate(recs, acc)
        q_times.put(("aggregate", i, t0, time.perf_counter()))
    q_times.put(DONE)
    q_result.put(acc)


def run_pipeline(path, chunk):
    q1, q2, q_res, q_times = Queue(maxsize=8), Queue(maxsize=8), Queue(), Queue()
    t0 = time.perf_counter()
    procs = [Process(target=parse_stage, args=(path, chunk, q1, q_times)),
             Process(target=filter_stage, args=(q1, q2, q_times)),
             Process(target=aggregate_stage, args=(q2, q_res, q_times))]
    for p in procs:
        p.start()
    acc = q_res.get()
    elapsed = time.perf_counter() - t0
    times = []
    while (t := q_times.get()) is not DONE:
        times.append(t)
    for p in procs:
        p.join()
    times = [(s, i, a - t0, b - t0) for s, i, a, b in times]
    return elapsed, acc, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log", nargs="?", default="log.txt")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=20000, help="lines per chunk")
    a = ap.parse_args()
    roll, path = a.roll, a.log
    for r in range(1, a.runs + 1):
        elapsed, acc, times = run_pipeline(path, a.chunk)
        append_result("results.csv", "pipeline", 3, r, elapsed, acc["lines"])
        print(f"pipeline run {r}: {elapsed:.3f}s  ->  {acc['lines'] / elapsed:,.0f} lines/s")
        write_summary(roll, "pipeline", 3, elapsed, acc)
        with open("pipeline_timeline.csv", "w") as f:
            f.write("stage,chunk,start_s,end_s\n")
            for s, i, t_start, t_end in sorted(times, key=lambda t: t[2]):
                f.write(f"{s},{i},{t_start:.4f},{t_end:.4f}\n")


if __name__ == "__main__":
    main()
