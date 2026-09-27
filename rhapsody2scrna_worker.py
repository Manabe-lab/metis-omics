#!/usr/bin/env python3
"""BD Rhapsody FASTQ -> scRNA count matrix pipeline worker (rhapsody2scRNA)

Runs the official BD Rhapsody Sequence Analysis Pipeline v3.0 (CWL + docker) locally.
  cwltool -> rhapsody_pipeline_3.0.cwl -> bdgenomics/rhapsody (docker)

usage: rhapsody2scrna_worker.py <job_dir>
Reads job_dir/config.json and runs the pipeline while updating status.json.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

import logging

CWLTOOL = os.path.expanduser("~/venv_cwltool/bin/cwltool")
CWL_GLOB = os.path.expanduser("~/Programs/rhapsody_cwl/CRSwDev-cwl-*/v3.0/rhapsody_pipeline_3.0.cwl")

# Rough number of pipeline steps, used to estimate progress from the count of
# "completed success" lines in the cwltool log.
EXPECTED_STEPS = 30


def find_pipeline_cwl():
    hits = glob.glob(CWL_GLOB)
    return hits[0] if hits else None


def setup_logger(job_dir):
    logger = logging.getLogger("rhapsody2scrna")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(job_dir, "pipeline.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return logger


def update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    status = {}
    if os.path.exists(status_path):
        try:
            with open(status_path) as f:
                status = json.load(f)
        except Exception:
            status = {}
    status.update(kwargs)
    tmp = status_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp, status_path)


def yml_quote(s):
    return '"' + str(s).replace('"', '\\"') + '"'


def build_inputs_yml(config, work_dir):
    """Generate a YML input file following the v3.0 pipeline_inputs_template"""
    lines = ["cwl:tool: rhapsody", "Reads:"]
    for fq in config["fastq_files"]:
        lines.append(" - class: File")
        lines.append(f"   location: {yml_quote(fq)}")
    lines.append("Reference_Archive:")
    lines.append(" class: File")
    lines.append(f" location: {yml_quote(config['reference'])}")

    if config.get("sample_tags_version"):
        lines.append(f"Sample_Tags_Version: {config['sample_tags_version']}")
        tag_names = config.get("tag_names") or []
        if tag_names:
            lines.append("Tag_Names: [" + ", ".join(tag_names) + "]")
    if config.get("exact_cell_count"):
        lines.append(f"Exact_Cell_Count: {int(config['exact_cell_count'])}")
    if config.get("expected_cell_count"):
        lines.append(f"Expected_Cell_Count: {int(config['expected_cell_count'])}")
    if config.get("exclude_intronic_reads"):
        lines.append("Exclude_Intronic_Reads: true")
    if config.get("generate_bam"):
        lines.append("Generate_Bam: true")
    if config.get("run_name"):
        # Normalize to letters/digits/hyphens only (matches BD's naming constraints)
        safe = re.sub(r"[^A-Za-z0-9-]+", "-", str(config["run_name"])).strip("-")
        if safe:
            lines.append(f"Run_Name: {safe}")
    lines.append(f"Maximum_Threads: {int(config.get('threads', 16))}")

    yml_path = os.path.join(work_dir, "pipeline_inputs.yml")
    with open(yml_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return yml_path


def run_pipeline(config, job_dir, work_dir, logger):
    cwl = find_pipeline_cwl()
    if cwl is None:
        raise RuntimeError(f"rhapsody_pipeline_3.0.cwl not found: {CWL_GLOB}")
    if not os.path.exists(CWLTOOL):
        raise RuntimeError(f"cwltool not found: {CWLTOOL}")
    if not os.path.exists(config["reference"]):
        raise RuntimeError(f"Reference not found: {config['reference']}")

    yml_path = build_inputs_yml(config, work_dir)
    results_dir = os.path.join(work_dir, "results")
    tmp_prefix = os.path.join(work_dir, "cwl_tmp") + "/"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(tmp_prefix, exist_ok=True)

    cmd = [CWLTOOL, "--parallel",
           "--outdir", results_dir,
           "--tmpdir-prefix", tmp_prefix,
           cwl, yml_path]
    logger.info("Running: %s", " ".join(cmd))
    update_status(job_dir, status="running",
                  step="Running BD Rhapsody pipeline (QualCLAlign -> STAR -> AnnotateReads ...)",
                  progress_pct=10)

    cwl_log = os.path.join(job_dir, "cwltool.log")
    done_steps = 0
    with open(cwl_log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
        while proc.poll() is None:
            time.sleep(30)
            try:
                with open(cwl_log) as f:
                    txt = f.read()
                n = txt.count("completed success")
                if n != done_steps:
                    done_steps = n
                    pct = min(90, 10 + int(80 * n / EXPECTED_STEPS))
                    m = re.findall(r"\[step ([^\]]+)\] start", txt)
                    step_name = m[-1] if m else "processing"
                    update_status(job_dir, progress_pct=pct,
                                  step=f"BD Rhapsody: {step_name} ({n} steps done)")
            except Exception:
                pass
    if proc.returncode != 0:
        tail = ""
        try:
            with open(cwl_log) as f:
                tail = "".join(f.readlines()[-30:])
        except Exception:
            pass
        logger.error("cwltool failed (exit %s)\n%s", proc.returncode, tail)
        raise RuntimeError(f"BD Rhapsody pipeline failed (exit {proc.returncode}). Check cwltool.log for details.")

    logger.info("Pipeline finished")
    return results_dir


def copy_results(config, job_dir, results_dir, logger):
    dest_base = config.get("scala_dest")
    if not dest_base:
        return None
    run_name = config.get("run_name") or f"rhapsody_{config.get('job_id', '')}"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(run_name)).strip("-")
    dest = os.path.join(dest_base, safe)
    os.makedirs(dest, exist_ok=True)
    logger.info("Copying results: %s -> %s", results_dir, dest)
    update_status(job_dir, step="Copying results to the SCALA folder...", progress_pct=92)
    for entry in os.listdir(results_dir):
        s = os.path.join(results_dir, entry)
        d = os.path.join(dest, entry)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)
    return dest


def collect_reports(dest_or_results):
    """Collect report file paths to surface in the UI after completion"""
    reports = []
    if dest_or_results and os.path.isdir(dest_or_results):
        for pat in ("*Pipeline_Report.html", "*Metrics_Summary.csv"):
            reports.extend(sorted(glob.glob(os.path.join(dest_or_results, "**", pat),
                                            recursive=True)))
    return reports


def main():
    job_dir = sys.argv[1]
    logger = setup_logger(job_dir)
    with open(os.path.join(job_dir, "config.json")) as f:
        config = json.load(f)

    work_dir = config["work_dir"]
    os.makedirs(work_dir, exist_ok=True)

    try:
        update_status(job_dir, status="running", started_at=datetime.now().isoformat(timespec="seconds"),
                      step="Preparing...", progress_pct=5, error=None)
        results_dir = run_pipeline(config, job_dir, work_dir, logger)
        dest = copy_results(config, job_dir, results_dir, logger)
        reports = collect_reports(dest or results_dir)
        update_status(job_dir, status="done", progress_pct=100,
                      step="Done", finished_at=datetime.now().isoformat(timespec="seconds"),
                      results_dir=dest or results_dir, reports=reports)
        if config.get("cleanup", True) and dest:
            # Results have been copied out, so it's safe to remove the work
            # dir (a job-specific subdirectory).
            logger.info("cleanup: %s", work_dir)
            shutil.rmtree(work_dir, ignore_errors=True)
    except Exception as e:
        logger.exception("Error")
        update_status(job_dir, status="error", error=str(e),
                      finished_at=datetime.now().isoformat(timespec="seconds"))
        sys.exit(1)


if __name__ == "__main__":
    main()
