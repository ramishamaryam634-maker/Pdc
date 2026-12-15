"""Part-V: top-20 requested paths with the MapReduce model on Apache Spark (PySpark RDDs).

    map    : every log line          -> (path, 1)          (same regex as mapper.py)
    shuffle: group pairs by path across the workers
    reduce : reduceByKey(+)          -> (path, total)       (same as reducer.py)
    top-20 : takeOrdered(20, by -count, then path)

Usage:
    spark-submit spark_topk.py <roll> <log.txt> <master> <workers> [--hold S]
      master  = spark://127.0.0.1:7077 (standalone cluster) or local[N]
      workers = executors to use (spark.cores.max with 1 core per executor)
Writes mapreduce_metrics_<workers>worker.json and top20_<workers>worker.txt.
"""
import argparse
import json
import os
import re
import time
import urllib.request

from pyspark import SparkConf, SparkContext

PATTERN = re.compile(r'"[A-Z]+ (\S+) HTTP/[\d.]+"')


def map_line(line):
    m = PATTERN.search(line)
    return [(m.group(1), 1)] if m else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("log")
    ap.add_argument("master")
    ap.add_argument("workers", type=int)
    ap.add_argument("--partitions", type=int, default=8)
    ap.add_argument("--hold", type=float, default=0,
                    help="seconds to keep the application alive after the job (for UI screenshots)")
    a = ap.parse_args()

    conf = (SparkConf().setMaster(a.master).setAppName(f"top20-paths-{a.roll}-{a.workers}w")
            .set("spark.cores.max", str(a.workers))
            .set("spark.executor.cores", "1")
            .set("spark.executor.memory", "1g")
            .set("spark.ui.showConsoleProgress", "false"))
    t_app = time.perf_counter()
    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")
    # wait until the requested executors have registered, so the job really uses them
    if a.master.startswith("spark://"):
        tracker = sc._jsc.sc().getExecutorMemoryStatus()
        deadline = time.time() + 60
        while tracker.size() - 1 < a.workers and time.time() < deadline:
            time.sleep(0.5)
            tracker = sc._jsc.sc().getExecutorMemoryStatus()

    path = "file:///" + os.path.abspath(a.log).replace("\\", "/").lstrip("/")
    t0 = time.perf_counter()
    counts = (sc.textFile(path, a.partitions)        # input split into partitions
                .flatMap(map_line)                     # MAP     : (path, 1)
                .reduceByKey(lambda x, y: x + y))      # REDUCE  : sum per path
    top = counts.takeOrdered(20, key=lambda kv: (-kv[1], kv[0]))
    elapsed = time.perf_counter() - t0

    # per-executor task counts from Spark's REST API = evidence the work was distributed
    executors = []
    try:
        url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/executors"
        for e in json.load(urllib.request.urlopen(url, timeout=10)):
            if e["id"] != "driver":
                executors.append({"executor": e["id"], "host": e["hostPort"],
                                  "tasks": e["totalTasks"]})
    except OSError as exc:
        print("could not read executor list:", exc)

    metrics = {"roll": a.roll, "workers": a.workers, "elapsed_seconds": round(elapsed, 2),
               "top_path": top[0][0], "top_count": top[0][1]}
    with open(f"mapreduce_metrics_{a.workers}worker.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"executors_{a.workers}worker.json", "w") as f:
        json.dump(executors, f, indent=2)
    with open(f"top20_{a.workers}worker.txt", "w") as f:
        f.writelines(f"{p}\t{c}\n" for p, c in top)
    print(json.dumps(metrics))
    print("executors (tasks run):", executors)
    print(f"app start-up + job: {time.perf_counter() - t_app:.1f}s ; job only: {elapsed:.2f}s")
    if a.hold:
        print(f"holding the application open for {a.hold}s (Spark UI at http://localhost:4040)")
        time.sleep(a.hold)
    sc.stop()


if __name__ == "__main__":
    main()
