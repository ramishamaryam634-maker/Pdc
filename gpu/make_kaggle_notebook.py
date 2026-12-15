"""Builds kaggle_part3.ipynb: one notebook that writes all Part-III sources with %%writefile,
then compiles, runs, verifies and profiles them on the Kaggle T4.

    python gpu/make_kaggle_notebook.py <roll>

On Kaggle: New Notebook -> File -> Import Notebook -> kaggle_part3.ipynb,
Settings -> Accelerator -> "GPU T4 x2" (only one GPU is used), then Run All.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def src(text):
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(text)}


def writefile(rel):
    with open(os.path.join(ROOT, rel), encoding="utf8") as f:
        body = f.read()
    return code(f"%%writefile {rel}\n{body}")


def main():
    roll = sys.argv[1]
    cells = [
        md(f"# CSC334 Assignment 3 & 4 - Part III: GPU 5x5 box blur ({roll})\n"
           "Accelerator: **GPU T4**. Run All. Screenshot the `ptxas_info.txt` cell (shared-memory "
           "evidence) and download `part3_results.zip` from the Output panel."),
        code("!nvidia-smi\n!nvcc --version\n!mkdir -p gpu"),
        writefile("gen_image.py"),
        writefile("gpu/blur_common.h"),
        writefile("gpu/blur_tiled.cuh"),
        writefile("gpu/naive.cu"),
        writefile("gpu/optimized.cu"),
        writefile("gpu/async.cu"),
        writefile("gpu/run_gpu.py"),
        code(f"!cd gpu && python run_gpu.py {roll}"),
        md("## Compiler diagnostics (screenshot this cell for the report)\n"
           "`blur_tiled` must show **1440 bytes smem** (36 x 40 shared tile); `blur_naive` shows none."),
        code("!grep -E \"Compiling|Function properties|registers|smem\" gpu/ptxas_info.txt"),
        code("!cat gpu/kernel_metrics_naive.json gpu/kernel_metrics_optimized.json gpu/kernel_metrics_async.json\n"
             "!cat gpu/gpu_timings_all.json"),
        code("!cd gpu && zip -q ../part3_results.zip *.json *.txt *.cu *.cuh *.h *.py && ls -la ../part3_results.zip"),
        md("Clean-up: remove the 16 MB images and binaries so only the results remain as outputs."),
        code("!rm -f image.raw gpu/*.raw gpu/naive gpu/optimized gpu/async gpu/*.nsys-rep gpu/*.sqlite && ls -la . gpu"),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, "kaggle_part3.ipynb")
    with open(out, "w", encoding="utf8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
