"""Part-III driver - run on a Kaggle notebook with a T4 GPU (Settings -> Accelerator -> GPU T4).

    python run_gpu.py <roll>

1. generates ../image.raw with gen_image.py (4096x4096) if it is not there yet
2. compiles naive.cu / optimized.cu / async.cu with  nvcc -O3 -arch=sm_75 -Xptxas -v
   and saves the compiler diagnostics to ptxas_info.txt  (shows "... bytes smem" for the
   shared-memory kernel = the profiler/compiler evidence asked for in the brief)
3. runs the three versions, checks every output image pixel-for-pixel against a NumPy
   reference blur, and writes kernel_metrics_<version>.json in the exact schema
4. if Nsight Systems (nsys) is available, profiles async to show copy/compute overlap
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 4096
ITERS = 20


def sh(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def reference_blur(img):
    p = np.pad(img.astype(np.int32), 2, mode="edge")
    s = sum(p[dy:dy + SIZE, dx:dx + SIZE] for dy in range(5) for dx in range(5))
    return ((s + 12) // 25).astype(np.uint8)


def gpu_name():
    r = sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    name = r.stdout.strip().splitlines()[0] if r.returncode == 0 else "unknown"
    return "T4" if "T4" in name else name


def main():
    roll = sys.argv[1]
    os.chdir(HERE)
    img_path = os.path.join("..", "image.raw")
    if not os.path.exists(img_path):
        r = sh([sys.executable, os.path.join("..", "gen_image.py"), roll, img_path])
        print(r.stdout, r.stderr)
    img = np.fromfile(img_path, dtype=np.uint8).reshape(SIZE, SIZE)
    ref = reference_blur(img)
    gpu = gpu_name()
    print("GPU:", gpu)

    diag = []
    for v in ("naive", "optimized", "async"):
        r = sh(["nvcc", "-O3", "-arch=sm_75", "-Xptxas", "-v", f"{v}.cu", "-o", v])
        diag.append(f"===== nvcc -O3 -arch=sm_75 -Xptxas -v {v}.cu\n{r.stdout}{r.stderr}")
        if r.returncode != 0:
            print(r.stderr)
            sys.exit(f"compile failed: {v}.cu")
    with open("ptxas_info.txt", "w") as f:
        f.write("\n".join(diag))
    print("\n".join(diag))

    res = {}
    for v in ("naive", "optimized", "async"):
        r = sh([f"./{v}", img_path, str(SIZE), f"out_{v}.raw", str(ITERS)])
        print(r.stdout, r.stderr)
        if r.returncode != 0:
            sys.exit(f"run failed: {v}")
        vals = dict(re.findall(r"^(\w+)=([\d.]+)$", r.stdout, re.M))
        out = np.fromfile(f"out_{v}.raw", dtype=np.uint8).reshape(SIZE, SIZE)
        diff = int(np.abs(out.astype(int) - ref.astype(int)).max())
        print(f"{v}: max |gpu - numpy reference| = {diff}  ->  {'CORRECT' if diff == 0 else 'WRONG'}")
        vals["max_diff"] = diff
        res[v] = vals

    naive_ms = float(res["naive"]["KERNEL_MS"])
    for v in ("naive", "optimized", "async"):
        k = float(res[v]["KERNEL_MS"])
        m = {"roll": roll, "version": v, "image_size": f"{SIZE}x{SIZE}", "gpu": gpu,
             "kernel_ms": round(k, 3), "speedup_vs_naive": round(naive_ms / k, 2)}
        if v == "async":
            m["async_ms"] = round(float(res[v]["ASYNC_MS"]), 3)
        with open(f"kernel_metrics_{v}.json", "w") as f:
            json.dump(m, f, indent=2)
        print(json.dumps(m))

    extra = {v: res[v] for v in res}
    with open("gpu_timings_all.json", "w") as f:
        json.dump(extra, f, indent=2)

    # Optional: Nsight Systems timeline of the async version (copy/compute overlap evidence)
    if shutil.which("nsys"):
        r = sh(["nsys", "profile", "-f", "true", "-o", "async_profile", "--trace=cuda",
                f"./async", img_path, str(SIZE), "out_async.raw", "3"])
        print(r.stdout[-2000:], r.stderr[-2000:])
        r = sh(["nsys", "stats", "--report", "cuda_gpu_trace", "async_profile.nsys-rep"])
        with open("async_nsys_trace.txt", "w") as f:
            f.write(r.stdout)
        print(r.stdout[:6000])
    else:
        print("nsys not found - overlap evidence = ASYNC_MS (4 streams) < SERIAL_MS (1 stream)")

    print("\nSUMMARY")
    for v in res:
        print(v, res[v])


if __name__ == "__main__":
    main()
