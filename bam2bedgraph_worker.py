#!/usr/bin/env python3
"""
bam2bedgraph_worker.py -- BAM to bigWig/bedgraph conversion background worker

Usage: python3 bam2bedgraph_worker.py /path/to/job_dir

Uses deepTools bamCoverage for:
  - Smoothing (--smoothLength)
  - Normalization (CPM / RPGC / greenlist / none)
  - Blacklist exclusion
  - bigWig output (+ optional bedgraph)

config.json:
    input_files: ["/abs/path/to/file.bam", ...]
    save_dir: "/abs/path/to/output/"
    genome: "mm10" | "mm39" | "hg38"
    options: {
        bin_size: 25,
        smooth_length: 75,
        normalize: "CPM" | "RPGC" | "greenlist" | "none",
        extend_reads: null | int,  (null=auto, 0=no extension)
        blacklist: true,
        output_bedgraph: false,
        threads: 4,
    }

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import shutil
from datetime import datetime

# =====================================================================
#  Constants
# =====================================================================

GENOME_SIZES = {
    "mm10": 2652783500,
    "mm39": 2654621783,
    "hg38": 2913022398,
}

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))

BLACKLIST_FILES = {
    "mm10": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm10-blacklist.v2.bed"),
    "mm39": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm39-blacklist.v2.bed"),
    "hg38": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "hg38-blacklist.v2.bed"),
}

GREENLIST_FILES = {
    "mm10": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm10_CUTnRUN_greenlist.v1.bed"),
    "mm39": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "mm39_CUTnRUN_greenlist.v1.bed"),
    "hg38": os.path.join(_STREAMLIT_DIR, "db", "blacklist", "hg38_CUTnRUN_greenlist.v1.bed"),
}


# =====================================================================
#  Utilities
# =====================================================================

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


def run_cmd(cmd, logger):
    cmd_str = " ".join(str(c) for c in cmd)
    logger.info(f"Running: {cmd_str}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(f"stdout: {result.stdout[:2000]}")
    if result.stderr:
        logger.info(f"stderr: {result.stderr[:2000]}")
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {cmd_str}\n"
            f"{result.stderr[-2000:] if result.stderr else ''}")
    return result


# =====================================================================
#  Greenlist normalization
# =====================================================================

def count_reads_in_regions(bam_file, bed_file, logger):
    """Count reads within BED regions."""
    cmd = ["samtools", "view", "-c", "-L", bed_file, bam_file]
    result = run_cmd(cmd, logger)
    return int(result.stdout.strip())


def calculate_greenlist_scale_factors(bam_files, greenlist_bed, logger):
    """Calculate scale factors based on reads in greenlist regions.

    Uses the minimum greenlist read count across all samples as reference,
    returning scale_factor = min_count / sample_count for each sample.
    """
    counts = {}
    for bam in bam_files:
        name = os.path.basename(bam)
        c = count_reads_in_regions(bam, greenlist_bed, logger)
        counts[bam] = c
        logger.info(f"Greenlist reads: {name} = {c}")

    min_count = min(counts.values())
    if min_count == 0:
        logger.warning("Greenlist min count is 0, using 1.0 for all scale factors")
        return {bam: 1.0 for bam in bam_files}

    factors = {bam: min_count / c for bam, c in counts.items()}
    for bam, sf in factors.items():
        logger.info(f"Scale factor: {os.path.basename(bam)} = {sf:.6f}")
    return factors


# =====================================================================
#  Main
# =====================================================================

def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("bam2bigwig")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_files = config["input_files"]
        save_dir = config["save_dir"]
        genome = config["genome"]
        opts = config.get("options", {})

        bin_size = opts.get("bin_size", 25)
        smooth_length = opts.get("smooth_length", 75)
        normalize = opts.get("normalize", "CPM")
        extend_reads = opts.get("extend_reads")
        use_blacklist = opts.get("blacklist", True)
        output_bedgraph = opts.get("output_bedgraph", False)
        threads = opts.get("threads", 4)

        genome_size = GENOME_SIZES.get(genome, 2700000000)
        total = len(input_files)

        update_status(job_dir, status="processing", step="Starting...",
                      started_at=now_iso(), progress_pct=0)

        os.makedirs(save_dir, exist_ok=True)

        # Validate BAM files
        for bam in input_files:
            if not os.path.isfile(bam):
                raise FileNotFoundError(f"BAM file not found: {bam}")

        # Greenlist normalization: calculate scale factors first
        greenlist_factors = {}
        if normalize == "greenlist":
            greenlist_bed = GREENLIST_FILES.get(genome)
            if not greenlist_bed or not os.path.isfile(greenlist_bed):
                raise FileNotFoundError(
                    f"Greenlist file not found for {genome}")
            update_status(job_dir,
                          step="Calculating greenlist scale factors...",
                          progress_pct=5)
            greenlist_factors = calculate_greenlist_scale_factors(
                input_files, greenlist_bed, logger)

        output_files = []
        errors = []

        for i, bam_path in enumerate(input_files):
            fname = os.path.basename(bam_path)
            sample_name = os.path.splitext(fname)[0]
            pct = int(10 + 85 * i / max(total, 1))
            update_status(job_dir,
                          step=f"bamCoverage: {sample_name} ({i+1}/{total})...",
                          progress_pct=pct)

            try:
                # Build bamCoverage command
                bw_path = os.path.join(save_dir, f"{sample_name}.bw")
                cmd = [
                    "bamCoverage",
                    "-b", bam_path,
                    "-o", bw_path,
                    "--binSize", str(bin_size),
                    "--effectiveGenomeSize", str(genome_size),
                    "-p", str(threads),
                ]

                # Smoothing
                if smooth_length and smooth_length > bin_size:
                    cmd += ["--smoothLength", str(smooth_length)]

                # Normalization
                if normalize == "greenlist":
                    cmd += ["--normalizeUsing", "None"]
                    sf = greenlist_factors.get(bam_path, 1.0)
                    cmd += ["--scaleFactor", f"{sf:.6f}"]
                elif normalize == "none":
                    cmd += ["--normalizeUsing", "None"]
                elif normalize == "RPGC":
                    cmd += ["--normalizeUsing", "RPGC"]
                else:
                    cmd += ["--normalizeUsing", "CPM"]

                # Fragment extension
                if extend_reads is not None:
                    if extend_reads == 0:
                        pass  # No extension, use default PE behavior
                    else:
                        cmd += ["--extendReads", str(extend_reads)]

                # Blacklist
                if use_blacklist:
                    bl_file = BLACKLIST_FILES.get(genome)
                    if bl_file and os.path.isfile(bl_file):
                        cmd += ["--blackListFileName", bl_file]

                run_cmd(cmd, logger)

                if os.path.isfile(bw_path):
                    output_files.append(bw_path)
                    logger.info(f"Done: {bw_path}")

                    # Optional bedgraph output
                    if output_bedgraph:
                        bg_path = os.path.join(save_dir,
                                               f"{sample_name}.bedgraph.gz")
                        # bigWigToBedGraph -> gzip
                        bg_tmp = bg_path.replace(".gz", "")
                        run_cmd(["bigWigToBedGraph", bw_path, bg_tmp], logger)
                        run_cmd(["gzip", "-f", bg_tmp], logger)
                        if os.path.isfile(bg_path):
                            output_files.append(bg_path)
                            logger.info(f"Done: {bg_path}")

            except Exception as e:
                msg = f"Failed: {fname}: {e}"
                logger.error(msg)
                errors.append(msg)

        if output_files:
            update_status(job_dir, status="done",
                          step=f"Complete: {len(output_files)} files",
                          progress_pct=100, finished_at=now_iso(),
                          output_files=output_files,
                          errors=errors if errors else None)
            logger.info(f"Done: {len(output_files)} files -> {save_dir}")
        else:
            update_status(job_dir, status="error",
                          step="No files processed",
                          progress_pct=100, finished_at=now_iso(),
                          error="No files were processed. " + "; ".join(errors))

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bam2bedgraph_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
