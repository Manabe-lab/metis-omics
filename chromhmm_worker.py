#!/usr/bin/env python3
"""
chromhmm_worker.py -- ChromHMM BinarizeBam + LearnModel background worker

Usage: python3 chromhmm_worker.py /path/to/job_dir

config.json:
    genome: "mm10" | "mm39" | "hg38" | "hg19"
    chromhmm_jar: "/path/to/ChromHMM.jar"
    chromsizes_file: "/path/to/mm10.txt"
    cell_mark_table: [{cell, mark, chip_bam, control_bam}, ...]
    num_states: 15
    bin_size: 200
    binarize_opts: {fold_thresh, poisson_thresh, center, paired}
    learn_opts: {max_processors, init_method, java_memory}
    save_dir: "/path/to/output"

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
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


def find_common_bamdir(config):
    """Return the common parent directory of all BAM files."""
    all_paths = []
    for entry in config["cell_mark_table"]:
        all_paths.append(entry["chip_bam"])
        ctrl = entry.get("control_bam", "")
        if ctrl:
            all_paths.append(ctrl)
    return os.path.commonpath([os.path.dirname(p) for p in all_paths])


def write_cellmarkfiletable(config, work_dir, bam_dir):
    """Generate cellmarkfiletable.txt for ChromHMM.
    BAM paths are converted to relative paths from bam_dir."""
    table_path = os.path.join(work_dir, "cellmarkfiletable.txt")
    with open(table_path, "w") as f:
        for entry in config["cell_mark_table"]:
            chip_rel = os.path.relpath(entry["chip_bam"], bam_dir)
            row = [entry["cell"], entry["mark"], chip_rel]
            ctrl = entry.get("control_bam", "")
            if ctrl:
                row.append(os.path.relpath(ctrl, bam_dir))
            f.write("\t".join(row) + "\n")
    return table_path


def run_binarize_bam(config, job_dir, work_dir, bam_dir, logger):
    """BinarizeBam: BAM -> binarized chromatin mark presence/absence."""
    jar = config["chromhmm_jar"]
    java_mem = config["learn_opts"].get("java_memory", "4000M")
    chromsizes = config["chromsizes_file"]
    bin_size = str(config.get("bin_size", 200))

    binarized_dir = os.path.join(work_dir, "binarized")
    os.makedirs(binarized_dir, exist_ok=True)

    cellmark_file = write_cellmarkfiletable(config, work_dir, bam_dir)
    logger.info(f"Cell-mark file table written: {cellmark_file}")
    logger.info(f"BAM input directory: {bam_dir}")

    cmd = [
        "java", f"-mx{java_mem}", "-Djava.awt.headless=true",
        "-jar", jar, "BinarizeBam",
        "-b", bin_size,
    ]

    opts = config.get("binarize_opts", {})
    ft = opts.get("fold_thresh")
    if ft is not None and ft > 0:
        cmd += ["-f", str(ft)]
    pt = opts.get("poisson_thresh")
    if pt is not None:
        cmd += ["-p", str(pt)]
    if opts.get("center"):
        cmd.append("-center")
    if opts.get("paired"):
        cmd.append("-paired")

    cmd += [chromsizes, bam_dir, cellmark_file, binarized_dir]

    update_status(job_dir, step="Running BinarizeBam...", progress_pct=10)
    logger.info(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    logger.info(f"BinarizeBam stdout: {result.stdout[-3000:]}")
    if result.stderr:
        logger.info(f"BinarizeBam stderr: {result.stderr[-3000:]}")

    if result.returncode != 0:
        raise RuntimeError(
            f"BinarizeBam failed (exit {result.returncode}): "
            f"{result.stderr[-2000:]}")

    # Verify output
    bin_files = [f for f in os.listdir(binarized_dir)
                 if f.endswith("_binary.txt")]
    if not bin_files:
        raise RuntimeError("BinarizeBam produced no output files")

    logger.info(f"Binarized files created: {len(bin_files)}")
    return binarized_dir


def run_learn_model(config, job_dir, binarized_dir, output_dir, logger):
    """LearnModel: HMM training -> chromatin state segmentation."""
    jar = config["chromhmm_jar"]
    java_mem = config["learn_opts"].get("java_memory", "4000M")
    num_states = config.get("num_states", 15)
    genome = config["genome"]
    bin_size = str(config.get("bin_size", 200))

    cmd = [
        "java", f"-mx{java_mem}", "-Djava.awt.headless=true",
        "-jar", jar, "LearnModel",
        "-b", bin_size,
    ]

    opts = config.get("learn_opts", {})
    processors = opts.get("max_processors", 4)
    cmd += ["-p", str(processors)]

    init_method = opts.get("init_method", "information")
    if init_method != "information":
        cmd += ["-init", init_method]

    cmd += [binarized_dir, output_dir, str(num_states), genome]

    update_status(job_dir,
                  step=f"Running LearnModel ({num_states} states)...",
                  progress_pct=45)
    logger.info(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=43200)
    logger.info(f"LearnModel stdout: {result.stdout[-3000:]}")
    if result.stderr:
        logger.info(f"LearnModel stderr: {result.stderr[-3000:]}")

    # Auto-fallback: INFORMATION init fails when data supports fewer states
    if (result.returncode != 0
            and init_method == "information"
            and "INFORMATION initialization" in (result.stderr or "")):
        logger.info("INFORMATION init failed -- retrying with RANDOM init")
        update_status(
            job_dir,
            step="LearnModel: INFORMATION init failed, retrying with RANDOM...",
            progress_pct=47)
        cmd_random = [c for c in cmd if c != "-init" and c != "information"]
        # Insert -init random before binarized_dir
        idx = cmd_random.index(binarized_dir)
        cmd_random[idx:idx] = ["-init", "random"]
        logger.info(f"Running: {' '.join(cmd_random)}")
        result = subprocess.run(cmd_random, capture_output=True, text=True,
                                timeout=43200)
        logger.info(f"LearnModel (random) stdout: {result.stdout[-3000:]}")
        if result.stderr:
            logger.info(f"LearnModel (random) stderr: {result.stderr[-3000:]}")

    if result.returncode != 0:
        raise RuntimeError(
            f"LearnModel failed (exit {result.returncode}): "
            f"{result.stderr[-2000:]}")

    return result


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("chromhmm")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        update_status(job_dir, status="processing",
                      step="Checking input files...",
                      started_at=now_iso(), progress_pct=5)

        # Verify ChromHMM JAR
        jar = config["chromhmm_jar"]
        if not os.path.isfile(jar):
            raise FileNotFoundError(f"ChromHMM.jar not found: {jar}")

        # Verify chromsizes
        chromsizes = config["chromsizes_file"]
        if not os.path.isfile(chromsizes):
            raise FileNotFoundError(
                f"Chromosome sizes file not found: {chromsizes}")

        # Verify BAM files
        for entry in config["cell_mark_table"]:
            chip = entry["chip_bam"]
            if not os.path.isfile(chip):
                raise FileNotFoundError(f"ChIP BAM not found: {chip}")
            ctrl = entry.get("control_bam", "")
            if ctrl and not os.path.isfile(ctrl):
                raise FileNotFoundError(f"Control BAM not found: {ctrl}")

        # Work directory for intermediate files
        work_dir = os.path.join(save_dir, "work")
        os.makedirs(work_dir, exist_ok=True)

        # Step 1: BinarizeBam
        bam_dir = find_common_bamdir(config)
        binarized_dir = run_binarize_bam(config, job_dir, work_dir, bam_dir,
                                         logger)
        update_status(job_dir, step="BinarizeBam complete",
                      progress_pct=40)

        # Step 2: LearnModel
        output_dir = os.path.join(save_dir, "model_output")
        os.makedirs(output_dir, exist_ok=True)
        run_learn_model(config, job_dir, binarized_dir, output_dir, logger)
        update_status(job_dir, step="LearnModel complete",
                      progress_pct=85)

        # Collect output files
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=90)
        num_states = config.get("num_states", 15)
        output_files = []
        for root, dirs, files in os.walk(output_dir):
            for fname in files:
                fp = os.path.join(root, fname)
                if os.path.getsize(fp) > 0:
                    output_files.append(fp)

        logger.info(f"Output files: {len(output_files)}")

        # Check for key outputs
        emissions_png = os.path.join(output_dir,
                                     f"emissions_{num_states}.png")
        transitions_png = os.path.join(output_dir,
                                       f"transitions_{num_states}.png")
        overlap_png = os.path.join(output_dir,
                                   f"overlap_{num_states}.png")
        has_emissions = os.path.isfile(emissions_png)
        has_transitions = os.path.isfile(transitions_png)
        has_overlap = os.path.isfile(overlap_png)

        # Count segment BED files
        segment_beds = [f for f in output_files
                        if f.endswith("_segments.bed")]

        # Create ZIP
        output_name = config.get("output_name",
                                 f"ChromHMM_{num_states}state")
        zip_name = f"{output_name}.zip"
        zip_path = os.path.join(save_dir, zip_name)
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in output_files:
                arcname = os.path.relpath(fp, output_dir)
                zf.write(fp, arcname)

        step_msg = (f"Complete: {num_states} states, "
                    f"{len(segment_beds)} segmentation file(s)")

        update_status(job_dir, status="done",
                      step=step_msg,
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files,
                      zip_path=zip_path,
                      output_dir=output_dir,
                      has_emissions=has_emissions,
                      has_transitions=has_transitions,
                      has_overlap=has_overlap,
                      num_segment_beds=len(segment_beds))
        logger.info(f"Done -> {save_dir} ({num_states} states, "
                    f"emissions={has_emissions}, "
                    f"transitions={has_transitions})")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 chromhmm_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
