#!/usr/bin/env python3
"""
super_enhancer_worker.py — background worker for ROSE2 super-enhancer detection

Usage: python3 super_enhancer_worker.py /path/to/job_dir

config.json:
    genome: "HG38" | "MM10" etc.
    peak_file: path to the peak file saved inside job_dir
    bam_path: absolute path to the signal BAM
    control_bam_path: absolute path to the control BAM | null
    stitch: int
    tss_excl: int

Status transitions: queued → processing → done / error
"""

import sys
import os
import re
import json
import glob
import logging
import zipfile
import traceback
import subprocess
from datetime import datetime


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
    logger = logging.getLogger("rose2")
    logger.info("Worker started: %s", job_dir)

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        # rose2 lives in the bin of the same conda env as this worker
        # (derived from sys.executable so it works on any host)
        rose2_bin = os.path.join(os.path.dirname(sys.executable), "rose2")
        if not os.path.isfile(rose2_bin):
            raise FileNotFoundError(f"rose2 not found: {rose2_bin}")

        out_dir = os.path.join(job_dir, "rose2_out")
        os.makedirs(out_dir, exist_ok=True)

        cmd = [
            rose2_bin,
            "-g", config["genome"],
            "-i", config["peak_file"],
            "-r", config["bam_path"],
            "-o", out_dir,
            "-s", str(int(config.get("stitch", 12500))),
            "-t", str(int(config.get("tss_excl", 2500))),
        ]
        if config.get("control_bam_path"):
            cmd.extend(["-c", config["control_bam_path"]])

        update_status(job_dir, status="processing",
                      step="Running ROSE2 (stitching → signal → ranking)...",
                      started_at=now_iso(), progress_pct=10,
                      command=" ".join(cmd))
        logger.info("Running: %s", " ".join(cmd))

        with open(os.path.join(job_dir, "rose2_stdout.log"), "w") as out:
            proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                                  text=True)
        if proc.returncode != 0:
            with open(os.path.join(job_dir, "rose2_stdout.log")) as f:
                tail = re.sub(r"\x1b\[[0-9;]*m", "", f.read())[-2000:]
            raise RuntimeError(f"ROSE2 exit {proc.returncode}:\n{tail}")

        # --- Collect result files ---
        update_status(job_dir, step="Collecting results...", progress_pct=85)

        def _find(pattern):
            return sorted(glob.glob(os.path.join(out_dir, "**", pattern),
                                    recursive=True))

        se_files = _find("*_SuperEnhancers.table.txt")
        all_files = _find("*_AllEnhancers.table.txt")
        png_files = _find("*Plot_points.png") + _find("*Plot.png")

        if not se_files:
            raise RuntimeError(
                "No SuperEnhancers table was produced. "
                "Check peak/BAM consistency and the stitch value.")

        # Zip everything
        zip_path = os.path.join(job_dir, "rose2_output.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, fns in os.walk(out_dir):
                for fn in fns:
                    p = os.path.join(root, fn)
                    z.write(p, os.path.relpath(p, out_dir))

        n_se = max(0, sum(1 for ln in open(se_files[0])
                          if not ln.startswith(("#", "REGION_ID"))))
        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(),
                      step=f"Complete: {n_se} super-enhancers",
                      se_table=se_files[0],
                      all_table=all_files[0] if all_files else None,
                      plot_png=png_files[0] if png_files else None,
                      zip_path=zip_path)
        logger.info("Done: %d super-enhancers", n_se)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 super_enhancer_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
