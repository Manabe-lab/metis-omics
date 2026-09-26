#!/usr/bin/env python3
"""
nosplicevelo_worker.py - Background worker for noSpliceVelo analysis

Usage: python3 nosplicevelo_worker.py /path/to/job_dir

Reads config.json from job_dir, runs scripts/run_nosplicevelo.py via subprocess
in the nosplicevelo_env, monitors stdout for progress keywords, and updates
status.json for UI polling.

Designed to run detached from Streamlit via start_new_session=True.
"""

import sys
import os
import json
import time
import shutil
import logging
import traceback
import subprocess
from datetime import datetime


# ---------------------------------------------------------------------------
#  Globals
# ---------------------------------------------------------------------------

_JOB_DIR = None
_LOGGER = None

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
NOSPLICEVELO_SCRIPT = os.path.join(_STREAMLIT_DIR, "scripts", "run_nosplicevelo.py")


# ---------------------------------------------------------------------------
#  Status helpers
# ---------------------------------------------------------------------------

def _update_status(**kwargs):
    """Atomically update status.json in the job directory."""
    status_path = os.path.join(_JOB_DIR, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as f:
            status = json.load(f)
    else:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
#  Logging setup
# ---------------------------------------------------------------------------

def setup_logging(job_dir):
    global _LOGGER
    log_path = os.path.join(job_dir, "pipeline.log")
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                           datefmt="%Y-%m-%d %H:%M:%S"))
    logger = logging.getLogger("nosplicevelo_worker")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    _LOGGER = logger
    return logger


# ---------------------------------------------------------------------------
#  Progress detection from stdout
# ---------------------------------------------------------------------------

# Each entry: (keyword_in_lowercase, step_label, progress_pct)
PROGRESS_STAGES = [
    ("=== stage 0",              "Preprocessing",                10),
    ("stage 1: scvimodified",    "Training SCVIModified (VAE)",   20),
    ("=== stage 1",              "Training SCVIModified (VAE)",   20),
    ("scvimodified training complete", "Extracting parameters...", 40),
    ("smoothing with knn",       "KNN smoothing...",              45),
    ("stage 1 complete",         "Stage 1 complete",              50),
    ("=== stage 2",              "Training noSpliceVelo",         55),
    ("nosplicevelo training complete", "Extracting velocity",     75),
    ("=== stage 3",              "Post-processing",               80),
    ("velocity graph",           "Computing velocity graph",      85),
    ("saving output",            "Saving results",                95),
]


def detect_progress(line_lower):
    """Return (step, progress_pct) if the line matches a known stage, else None."""
    for keyword, step, pct in PROGRESS_STAGES:
        if keyword in line_lower:
            return step, pct
    return None


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(job_dir, config, logger):
    """Launch run_nosplicevelo.py and monitor its progress."""

    # --- 1. Mark processing ---
    _update_status(status="processing", step="Loading data...",
                   progress_pct=2, started_at=now_iso())

    # --- 2. Build subprocess command ---
    nosplicevelo_python = config["nosplicevelo_python"]
    input_file = os.path.join(job_dir, "input.h5ad")
    output_file = os.path.join(job_dir, "output.h5ad")

    if not os.path.exists(nosplicevelo_python):
        raise FileNotFoundError(f"noSpliceVelo Python not found: {nosplicevelo_python}")
    if not os.path.exists(NOSPLICEVELO_SCRIPT):
        raise FileNotFoundError(f"Script not found: {NOSPLICEVELO_SCRIPT}")
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    cmd = [
        nosplicevelo_python,
        NOSPLICEVELO_SCRIPT,
        input_file,
        output_file,
        "--label", config.get("label", "celltype"),
        "--n-top-genes", str(config.get("n_top_genes", 2000)),
        "--gpu", str(config.get("gpu", -1)),
        "--n-hidden", str(config.get("n_hidden", 128)),
        "--n-latent", str(config.get("n_latent", 10)),
        "--tmax", str(config.get("tmax", 24.0)),
        "--batch-size", str(config.get("batch_size", 512)),
        "--scvi-epochs", str(config.get("scvi_epochs", 10000)),
        "--velo-epochs", str(config.get("velo_epochs", 100000)),
        "--early-stopping-patience", str(config.get("early_patience", 100)),
        "--velo-patience", str(config.get("velo_patience", 1500)),
    ]

    logger.info(f"Command: {' '.join(cmd)}")

    # --- 3. Run subprocess, monitor stdout ---
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in iter(process.stdout.readline, ''):
        line_stripped = line.rstrip()
        if line_stripped:
            logger.info(line_stripped)

        result = detect_progress(line.lower())
        if result:
            step, pct = result
            _update_status(step=step, progress_pct=pct)

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"run_nosplicevelo.py exited with code {process.returncode}")

    # --- 4. Copy output to save_dir if specified ---
    save_dir = config.get("save_dir")
    output_filename = config.get("output_filename", "output.noSpliceVelo.h5ad")

    if save_dir and os.path.isdir(save_dir) and os.path.exists(output_file):
        dest = os.path.join(save_dir, output_filename)
        logger.info(f"Copying output to {dest}")
        shutil.copy2(output_file, dest)

    # --- 5. Done ---
    _update_status(status="done", step="Completed",
                   progress_pct=100, finished_at=now_iso(), error=None)
    logger.info("Pipeline completed successfully.")


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main():
    global _JOB_DIR

    if len(sys.argv) < 2:
        print("Usage: python3 nosplicevelo_worker.py /path/to/job_dir")
        sys.exit(1)

    _JOB_DIR = sys.argv[1]
    logger = setup_logging(_JOB_DIR)
    logger.info(f"Worker started for job: {_JOB_DIR}")

    # Load config
    config_path = os.path.join(_JOB_DIR, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    try:
        run_pipeline(_JOB_DIR, config, logger)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        logger.error(traceback.format_exc())
        _update_status(status="error", step=f"Error: {str(e)}",
                       finished_at=now_iso(), error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
