#!/usr/bin/env python3
"""
celloracle_worker.py — Background worker for the CellOracle GRN build (get_links)

Usage: python3 celloracle_worker.py /path/to/job_dir

config.json:
    co_py: path to the celloracle_env python
    script: path to scripts/run_celloracle.py
    adata: input.h5ad inside job_dir
    cluster_col, embedding, raw_layer, species, base_grn,
    hvg_mode, n_top_genes, n_pcs, knn_frac, alpha, p, top_edges, n_jobs
    force_genes: [str]

Status transitions: queued → processing → done / error
Outputs: build/ (oracle.celloracle.oracle, links.celloracle.links, build.json)
"""

import sys
import os
import json
import logging
import traceback
import subprocess
from datetime import datetime

_NOISE = ("it/s]", "cell/s]", "%|", "pkg_resources", "UserWarning",
          "DeprecationWarning", "get_distribution")


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("celloracle")
    logger.info("Worker started: %s", job_dir)

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            c = json.load(f)

        co_py = c["co_py"]
        if not os.path.isfile(co_py):
            raise FileNotFoundError(f"celloracle_env python not found: {co_py}")

        outdir = os.path.join(job_dir, "build")
        cmd = [co_py, c["script"], "build",
               "--adata", c["adata"],
               "--cluster-col", c["cluster_col"],
               "--embedding", c["embedding"],
               "--raw-layer", c.get("raw_layer", ""),
               "--species", c["species"],
               "--base-grn", c["base_grn"],
               "--hvg-mode", c["hvg_mode"],
               "--n-top-genes", str(c["n_top_genes"]),
               "--n-pcs", str(c["n_pcs"]),
               "--knn-frac", str(c["knn_frac"]),
               "--alpha", str(c["alpha"]),
               "--p", str(c["p"]),
               "--top-edges", str(c["top_edges"]),
               "--n-jobs", str(c["n_jobs"]),
               "--outdir", outdir]
        if c.get("force_genes"):
            cmd += ["--force-genes", *c["force_genes"]]

        update_status(job_dir, status="processing",
                      step="Running CellOracle GRN build (get_links)...",
                      started_at=now_iso(), progress_pct=5,
                      command=" ".join(cmd))
        logger.info("Running: %s", " ".join(cmd))

        stdout_log = os.path.join(job_dir, "build_stdout.log")
        with open(stdout_log, "w") as out:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    bufsize=1)
            n_lines = 0
            for line in proc.stdout:
                out.write(line)
                out.flush()
                s = line.strip()
                if s and not any(k in s for k in _NOISE):
                    n_lines += 1
                    # Reflect the latest meaningful line in step as a rough progress indicator
                    update_status(job_dir,
                                  progress_pct=min(5 + n_lines, 90),
                                  step=f"GRN build: {s[:110]}")
            proc.wait()
        if proc.returncode != 0:
            with open(stdout_log) as f:
                tail = f.read()[-2000:]
            raise RuntimeError(f"CellOracle build exit {proc.returncode}:\n{tail}")

        build_json = os.path.join(outdir, "build.json")
        if not os.path.isfile(build_json):
            raise RuntimeError("build.json was not produced.")
        with open(build_json) as f:
            build = json.load(f)

        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(),
                      step=(f"Complete: {build.get('n_tfs', '?')} TFs, "
                            f"{build.get('n_genes', '?')} genes, "
                            f"{build.get('n_cells', '?')} cells"),
                      build_json=build_json)
        logger.info("Done: %s", build_json)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 celloracle_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
