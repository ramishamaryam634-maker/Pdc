"""Part-IV timing runner - the SAME script runs on the edge device and on the cloud VM.

    python run_timing.py <label> [image.raw]          label = edge | cloud

Compiles blur_omp.c with gcc -O2 -fopenmp, runs it with 1 thread and with every core
(best of 3 each), and writes timing_<label>.json with the machine details.
"""
import json
import os
import platform
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def cpu_name():
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True).stdout
            return out.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    label = sys.argv[1]
    image = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "image.raw")
    exe = os.path.join(HERE, "blur_omp.exe" if os.name == "nt" else "blur_omp")
    # GCC_EXTRA lets an old MinGW without libpthread.a link against the pthread DLL, e.g.
    # GCC_EXTRA="-L<dir holding libpthread.dll>"; not needed on Linux.
    extra = os.environ.get("GCC_EXTRA", "").split()
    subprocess.run(["gcc", "-O2", "-fopenmp", os.path.join(HERE, "blur_omp.c"), "-o", exe, *extra], check=True)
    cores = os.cpu_count() or 1
    runs = {}
    for t in sorted({1, cores}):
        out = subprocess.run([exe, image, "4096", os.path.join(HERE, f"out_{label}.raw"), str(t), "3"],
                             capture_output=True, text=True, check=True).stdout
        vals = dict(re.findall(r"^(\w+)=([\d.]+)", out, re.M))
        runs[t] = vals
        print(f"{label}: {t} thread(s) -> {vals['COMPUTE_S']} s  (checksum {vals['CHECKSUM']})")
    res = {"label": label, "host": platform.node(), "os": platform.platform(), "cpu": cpu_name(),
           "logical_cpus": cores,
           "compute_s_1_thread": float(runs[1]["COMPUTE_S"]),
           "compute_s_all_threads": float(runs[cores]["COMPUTE_S"]),
           "checksum": int(runs[cores]["CHECKSUM"])}
    with open(os.path.join(HERE, f"timing_{label}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
