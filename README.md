# pdc-a234-sp23-bcs-077 - CSC334 Assignment 3 & 4

SP23-BCS-077. Every input is generated from the roll number:

```bash
python gen_log.py SP23-BCS-077 log.txt        # 500,000-line access log (Parts I and V)
python gen_image.py SP23-BCS-077 image.raw    # 4096x4096 8-bit image (Parts III and IV)
```

| Path | Part | What it is |
|---|---|---|
| `pipeline/common.py` | I | Parse / Filter-Transform / Aggregate stage functions shared by all versions |
| `pipeline/data_parallel.py` | I | data parallelism: `multiprocessing.Pool`, N byte-range chunks, merge on root |
| `pipeline/pipeline.py` | I | task parallelism: 3 stage processes joined by queues, writes `pipeline_timeline.csv` |
| `pipeline/threaded.py` | I | the data-parallel version with threads (GIL comparison) |
| `pipeline/bench.py` | I | runs every configuration round-robin, writes `results.csv` + `summary_<mode>.json` |
| `election/node.py` | II | Bully leader election over XML-RPC, heartbeats, `election_log.txt` |
| `election/failover_test.py` | II | starts 5 nodes, kills the leader twice, checks re-election within 10 s |
| `gpu/naive.cu`, `optimized.cu`, `async.cu` | III | CUDA 5x5 box blur: global memory / shared memory / 4 streams |
| `gpu/run_gpu.py`, `gpu/kaggle_part3.ipynb` | III | compile + run + verify on a Kaggle T4, writes `kernel_metrics_<version>.json` |
| `cloud_edge/blur_omp.c` | IV | the CPU (OpenMP) blur run on the edge device and on the cloud VM (Kaggle notebook) |
| `cloud_edge/run_timing.py`, `kaggle_cloud.py` | IV | compute timing (`timing_<label>.json`); upload timing + cloud run on Kaggle |
| `mapreduce/mapper.py`, `reducer.py` | V | Hadoop Streaming pair (adapted from Appendix C) |
| `mapreduce/spark_topk.py` | V | the same MapReduce job on a Spark standalone cluster, writes `mapreduce_metrics.json` |

## Running

```bash
# Part I  (writes results.csv, summary_*.json, pipeline_timeline.csv)
python pipeline/bench.py SP23-BCS-077 log.txt --rounds 5
python pipeline/data_parallel.py SP23-BCS-077 log.txt 1 2 4 8     # or each version on its own

# Part II (from election/)
cd election && python failover_test.py --kills 2                   # or: python node.py --id 3

# Part III: upload gpu/kaggle_part3.ipynb to Kaggle, Accelerator = GPU T4, Run All
#   or on any CUDA machine:  cd gpu && python run_gpu.py SP23-BCS-077

# Part IV
python cloud_edge/run_timing.py edge image.raw                     # on the laptop
python cloud_edge/kaggle_cloud.py . <kaggle-username>              # times the image upload (HTTPS), then runs
                                                                   # run_timing.py cloud on a Kaggle CPU VM

# Part V  (Spark standalone: 1 master + 2 workers with 1 core each)
spark-class org.apache.spark.deploy.master.Master --host 127.0.0.1
spark-class org.apache.spark.deploy.worker.Worker spark://127.0.0.1:7077 --cores 1 --memory 1g --webui-port 8081
spark-class org.apache.spark.deploy.worker.Worker spark://127.0.0.1:7077 --cores 1 --memory 1g --webui-port 8082
cd mapreduce && python spark_topk.py SP23-BCS-077 ../log.txt spark://127.0.0.1:7077 2
python mapper.py < ../log.txt | sort | python reducer.py           # Hadoop Streaming pair, local check
```

Measured on an Intel Core i5-1235U (2P + 8E cores, 12 threads), Windows 11, Python 3.13.5, Spark 4.3.0.
