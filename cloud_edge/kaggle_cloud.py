"""Part-IV cloud run on Kaggle (a Google Cloud VM behind a Kaggle notebook), driven from the edge laptop.

    python kaggle_cloud.py <repo_dir> <kaggle_username> [--skip-upload]

1. Transfer cost: uploads the 16 MiB input image (image.raw) from this laptop to Kaggle as a
   PRIVATE dataset over HTTPS, 3 times (create + 2 new versions), and times each upload
   end to end (best and mean) -> cloud_edge/upload_timing.json.
2. Cloud compute: pushes a CPU-only notebook that mounts that dataset, writes the SAME
   blur_omp.c and run_timing.py, and runs `python3 run_timing.py cloud <image>` on the VM.
3. Downloads timing_cloud.json into cloud_edge/ and checks its checksum against the edge run.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


def kaggle(*args, check=True):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def wait(kind, ref, done=("ready", "complete"), bad=("error", "cancel", "fail"), limit=1800):
    t0 = time.time()
    while True:
        st = kaggle(kind, "status", ref, check=False).strip()
        print(f"  [{time.time() - t0:5.0f}s] {st}", flush=True)
        low = st.lower()
        if any(w in low for w in bad):
            return st
        if any(w in low for w in done):
            return st
        if time.time() - t0 > limit:
            sys.exit(f"timed out waiting for {ref}")
        time.sleep(15)


def upload(repo, user, roll):
    slug = f"pdc-a234-img-{roll}"
    ds = f"{user}/{slug}"
    image = os.path.join(repo, "image.raw")
    work = tempfile.mkdtemp(prefix="pdc_ds_")
    shutil.copy(image, os.path.join(work, "image.raw"))
    json.dump({"title": slug, "id": ds, "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(work, "dataset-metadata.json"), "w"), indent=2)
    exists = "ready" in kaggle("datasets", "status", ds, check=False).lower()
    times = []
    for i in range(3):
        t0 = time.perf_counter()
        if not exists and i == 0:
            kaggle("datasets", "create", "-p", work, "-q")   # private by default
        else:
            kaggle("datasets", "version", "-p", work, "-m", f"upload {i + 1}", "-q")
        times.append(time.perf_counter() - t0)
        print(f"upload {i + 1}: image.raw -> Kaggle dataset {ds}: {times[-1]:.2f} s", flush=True)
        wait("datasets", ds, done=("ready",))
    size = os.path.getsize(image)
    res = {"target": "kaggle", "method": "Kaggle dataset upload over HTTPS (kaggle CLI)",
           "dataset": ds, "bytes": size,
           "upload_s_best": round(min(times), 2), "upload_s_mean": round(sum(times) / len(times), 2),
           "mb_per_s": round(size / 1e6 / min(times), 2)}
    json.dump(res, open(os.path.join(repo, "cloud_edge", "upload_timing.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return ds


def notebook(repo):
    ce = os.path.join(repo, "cloud_edge")
    src = {n: open(os.path.join(ce, n), encoding="utf-8").read() for n in ("blur_omp.c", "run_timing.py")}
    cells = [
        "# Part IV - cloud run: same program, same script as on the edge device\n"
        "import os, glob, subprocess\n"
        "os.makedirs('/kaggle/working/cloud_edge', exist_ok=True)\n"
        f"FILES = {json.dumps(src)}\n"
        "for name, text in FILES.items():\n"
        "    open('/kaggle/working/cloud_edge/' + name, 'w').write(text)\n"
        "img = glob.glob('/kaggle/input/**/image.raw', recursive=True)[0]\n"
        "print('input:', img, os.path.getsize(img), 'bytes')\n"
        "print(subprocess.run(['bash', '-c', 'gcc --version | head -1; nproc; lscpu | head -20'],"
        " capture_output=True, text=True).stdout)",
        "!cd /kaggle/working/cloud_edge && python3 run_timing.py cloud \"$(python3 -c \"import glob;print(glob.glob('/kaggle/input/**/image.raw', recursive=True)[0])\")\"\n"
        "!rm -f /kaggle/working/cloud_edge/out_cloud.raw /kaggle/working/cloud_edge/blur_omp",
    ]
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": c} for c in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def run_cloud(repo, user, roll, ds):
    kid = f"{user}/pdc-a234-part4-cloud-{roll}"
    work = tempfile.mkdtemp(prefix="pdc_k_")
    json.dump(notebook(repo), open(os.path.join(work, "cloud_run.ipynb"), "w"), indent=1)
    json.dump({"id": kid, "title": f"pdc-a234-part4-cloud-{roll}", "code_file": "cloud_run.ipynb",
               "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": False, "enable_internet": False, "dataset_sources": [ds],
               "competition_sources": [], "kernel_sources": []},
              open(os.path.join(work, "kernel-metadata.json"), "w"), indent=2)
    print(kaggle("kernels", "push", "-p", work))
    st = wait("kernels", kid, done=("complete",))
    out = os.path.join(work, "output")
    os.makedirs(out)
    kaggle("kernels", "output", kid, "-p", out, check=False)
    found = [os.path.join(d, f) for d, _, fs in os.walk(out) for f in fs if f == "timing_cloud.json"]
    if not found:
        sys.exit(f"no timing_cloud.json (status: {st}) - read the log in {out}")
    shutil.copy(found[0], os.path.join(repo, "cloud_edge", "timing_cloud.json"))
    return json.load(open(found[0]))


def main():
    repo, user = os.path.abspath(sys.argv[1]), sys.argv[2]
    roll = os.path.basename(repo).replace("pdc-a234-", "")
    if "--skip-upload" in sys.argv:
        ds = json.load(open(os.path.join(repo, "cloud_edge", "upload_timing.json")))["dataset"]
    else:
        ds = upload(repo, user, roll)
    cloud = run_cloud(repo, user, roll, ds)
    edge = json.load(open(os.path.join(repo, "cloud_edge", "timing_edge.json")))
    print(json.dumps(cloud, indent=2))
    ok = cloud["checksum"] == edge["checksum"]
    print("checksum", "MATCHES the edge run" if ok else f"DIFFERS from edge ({edge['checksum']})")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
