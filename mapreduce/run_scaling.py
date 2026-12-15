"""Part-V scaling runs: the top-20 job with 1 and with 2 workers, interleaved for R rounds.

    python run_scaling.py <roll> [../log.txt] [--master spark://127.0.0.1:7077] [--rounds 3]

Needs a running Spark standalone master with 2 workers (1 core each). Writes runs.csv
(every run), mapreduce_metrics.json (median per worker count, schema of the brief) and
mapreduce_metrics_<w>worker.json.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log", nargs="?", default=os.path.join("..", "log.txt"))
    ap.add_argument("--master", default="spark://127.0.0.1:7077")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    os.chdir(HERE)
    rows = []
    for r in range(1, a.rounds + 1):
        for w in (1, 2):
            out = subprocess.run([sys.executable, "spark_topk.py", a.roll, a.log, a.master, str(w)],
                                 capture_output=True, text=True).stdout
            m = json.loads(next(l for l in out.splitlines() if l.startswith("{")))
            ex = json.load(open(f"executors_{w}worker.json"))
            rows.append({"workers": w, "round": r, "elapsed_seconds": m["elapsed_seconds"],
                         "executors": ";".join(f"{e['executor']}:{e['tasks']}" for e in ex)})
            print(rows[-1], flush=True)
    with open("runs.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["workers", "round", "elapsed_seconds", "executors"])
        wr.writeheader()
        wr.writerows(rows)
    top = open("top20_2worker.txt").read().split("\n")[0].split("\t")
    res = []
    for w in (1, 2):
        el = statistics.median(x["elapsed_seconds"] for x in rows if x["workers"] == w)
        o = {"roll": a.roll, "workers": w, "elapsed_seconds": round(el, 2), "top_path": top[0],
             "top_count": int(top[1])}
        res.append(o)
        json.dump(o, open(f"mapreduce_metrics_{w}worker.json", "w"), indent=2)
    json.dump(res, open("mapreduce_metrics.json", "w"), indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
