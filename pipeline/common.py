"""Shared stage functions for the three Part-I pipeline versions.

Stage 1  Parse            raw line            -> (ip, status, bytes)  or None if malformed
Stage 2  Filter/Transform (ip, status, bytes) -> (ip, bucket, bytes)  malformed records dropped
Stage 3  Aggregate        records             -> per-IP [count, bytes] + per-bucket counts
"""
import json
import os
import re

# 66.249.73.135 - - [12/Mar/2026:10:00:01] "GET /index.html HTTP/1.1" 200 1024
LINE_RE = re.compile(r'^(\d{1,3}(?:\.\d{1,3}){3}) \S+ \S+ \[[^\]]+\] "[^"]*" (\d{3}) (\d+)\s*$')
BUCKETS = ("2xx", "3xx", "4xx", "5xx")


def parse(lines):
    """Stage 1: raw text lines -> list of (ip, status, bytes) or None for malformed lines."""
    out = []
    match = LINE_RE.match
    for line in lines:
        m = match(line)
        out.append((m.group(1), int(m.group(2)), int(m.group(3))) if m else None)
    return out


def filter_transform(records):
    """Stage 2: drop malformed records and bucket each status code into 2xx/3xx/4xx/5xx."""
    out = []
    for r in records:
        if r is None:
            continue
        ip, status, nbytes = r
        if not 200 <= status <= 599:
            continue
        out.append((ip, BUCKETS[status // 100 - 2], nbytes))
    return out


def new_acc():
    return {"ips": {}, "status": {b: 0 for b in BUCKETS}, "lines": 0}


def aggregate(records, acc):
    """Stage 3: per-IP request count + bytes, and overall count per status bucket."""
    ips, status = acc["ips"], acc["status"]
    for ip, bucket, nbytes in records:
        e = ips.get(ip)
        if e is None:
            ips[ip] = [1, nbytes]
        else:
            e[0] += 1
            e[1] += nbytes
        status[bucket] += 1
    return acc


def merge(accs):
    """Root process: merge the partial results of N workers."""
    total = new_acc()
    for a in accs:
        total["lines"] += a["lines"]
        for b in BUCKETS:
            total["status"][b] += a["status"][b]
        for ip, (c, n) in a["ips"].items():
            e = total["ips"].setdefault(ip, [0, 0])
            e[0] += c
            e[1] += n
    return total


def run_stages(lines, acc=None):
    """Full Parse -> Filter -> Aggregate on one list of lines."""
    acc = acc or new_acc()
    acc["lines"] += len(lines)
    return aggregate(filter_transform(parse(lines)), acc)


def chunk_offsets(path, n):
    """Split a file into n byte ranges that start and end on line boundaries."""
    size = os.path.getsize(path)
    cuts = [0]
    with open(path, "rb") as f:
        for i in range(1, n):
            f.seek(size * i // n)
            f.readline()                      # move to the start of the next full line
            cuts.append(min(f.tell(), size))
    cuts.append(size)
    return [(cuts[i], cuts[i + 1]) for i in range(n)]


def read_range(path, start, end):
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    return data.decode("ascii", "replace").splitlines()


def process_range(args):
    """Worker body for data parallelism: read own chunk and run all three stages on it."""
    path, start, end = args
    return run_stages(read_range(path, start, end))


def write_summary(roll, mode, workers, elapsed, acc, out_dir="."):
    """Write summary_<mode>.json (and summary.json) in the exact schema of the brief."""
    top_ip, (top_req, _) = max(acc["ips"].items(), key=lambda kv: (kv[1][0], kv[0]))
    summary = {
        "roll": roll,
        "mode": mode,
        "num_workers": workers,
        "elapsed_seconds": round(elapsed, 3),
        "total_lines": acc["lines"],
        "status_counts": dict(acc["status"]),
        "top_ip": top_ip,
        "top_ip_requests": top_req,
    }
    for name in (f"summary_{mode}.json", "summary.json"):
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def append_result(csv_path, mode, workers, run, elapsed, lines):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a") as f:
        if new:
            f.write("mode,num_workers,run,elapsed_seconds,lines_per_second\n")
        f.write(f"{mode},{workers},{run},{elapsed:.4f},{lines / elapsed:.0f}\n")
