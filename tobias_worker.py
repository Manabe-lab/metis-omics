#!/usr/bin/env python3
"""
tobias_worker.py -- TOBIAS Footprinting background worker

Usage: python3 tobias_worker.py /path/to/job_dir

config.json:
    bam_file: "/path/to/atac.bam"
    peak_file: "/path/to/peaks.bed"
    genome_fasta: "/path/to/genome.fa"
    motif_file: "/path/to/motifs.jaspar"
    save_dir: "/path/to/output/"
    blacklist_path: "/path/to/blacklist.bed" | null
    condition_name: "condition1"
    compare_bam: "/path/to/compare.bam" | null
    compare_condition_name: "condition2" | null
    tobias_opts: {
        "window": 100
    }
    input_mode: "server" | "upload"
    job_id: "1710123456"
    created_at: "2026-03-16T14:30:00"

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
import glob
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


def run_atacorrect(bam_file, genome_fasta, peak_file, outdir, blacklist_path,
                   window, logger):
    """Run TOBIAS ATACorrect. Returns path to corrected bigWig."""
    bam_stem = os.path.splitext(os.path.basename(bam_file))[0]
    cmd = [
        "TOBIAS", "ATACorrect",
        "-b", bam_file,
        "-g", genome_fasta,
        "-p", peak_file,
        "--outdir", outdir,
        "--cores", "4",
        "--window", str(window),
    ]
    if blacklist_path:
        cmd += ["--blacklist", blacklist_path]

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"ATACorrect failed: {result.stderr}")

    # ATACorrect outputs: {bam_stem}_corrected.bw
    corrected_bw = os.path.join(outdir, f"{bam_stem}_corrected.bw")
    if not os.path.isfile(corrected_bw):
        # Search for corrected bigWig file
        candidates = glob.glob(os.path.join(outdir, "*_corrected.bw"))
        if candidates:
            corrected_bw = candidates[0]
        else:
            raise FileNotFoundError(
                f"Corrected bigWig not found in {outdir}. "
                f"Files: {os.listdir(outdir)}")
    logger.info(f"ATACorrect output: {corrected_bw}")
    return corrected_bw


def run_footprint_scores(corrected_bw, peak_file, outdir, logger):
    """Run TOBIAS FootprintScores. Returns path to footprint bigWig."""
    bw_stem = os.path.splitext(os.path.basename(corrected_bw))[0]
    output_bw = os.path.join(outdir, f"{bw_stem}_footprints.bw")

    cmd = [
        "TOBIAS", "FootprintScores",
        "-s", corrected_bw,
        "-r", peak_file,
        "--output", output_bw,
        "--cores", "4",
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"FootprintScores failed: {result.stderr}")

    if not os.path.isfile(output_bw):
        raise FileNotFoundError(f"Footprint bigWig not found: {output_bw}")
    logger.info(f"FootprintScores output: {output_bw}")
    return output_bw


def run_bindetect(motif_file, signals, genome_fasta, peak_file, outdir,
                  condition_names, logger):
    """Run TOBIAS BINDetect. Returns path to results file."""
    cmd = [
        "TOBIAS", "BINDetect",
        "--motifs", motif_file,
        "--signals"] + signals + [
        "--genome", genome_fasta,
        "--peaks", peak_file,
        "--outdir", outdir,
        "--cores", "4",
    ]
    if condition_names:
        cmd += ["--cond_names"] + condition_names

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    logger.info(f"stdout: {result.stdout}")
    logger.info(f"stderr: {result.stderr}")

    if result.returncode != 0:
        raise RuntimeError(f"BINDetect failed: {result.stderr}")

    # BINDetect outputs: bindetect_results.txt
    results_file = os.path.join(outdir, "bindetect_results.txt")
    if not os.path.isfile(results_file):
        # Search for results file
        candidates = glob.glob(os.path.join(outdir, "*results*.txt"))
        if candidates:
            results_file = candidates[0]
    logger.info(f"BINDetect output: {results_file}")
    return results_file


def count_tf_results(results_file, logger):
    """Parse BINDetect results to count TFs."""
    total_tfs = 0
    if os.path.isfile(results_file):
        with open(results_file) as f:
            header = f.readline()  # skip header
            for line in f:
                if line.strip():
                    total_tfs += 1
    logger.info(f"BINDetect: {total_tfs} TFs analysed")
    return total_tfs


def run_tobias(config, job_dir, save_dir, logger):
    """Main TOBIAS pipeline execution."""
    bam_file = config["bam_file"]
    peak_file = config["peak_file"]
    genome_fasta = config["genome_fasta"]
    motif_file = config["motif_file"]
    blacklist_path = config.get("blacklist_path")
    condition_name = config.get("condition_name", "condition1")
    compare_bam = config.get("compare_bam")
    compare_condition_name = config.get("compare_condition_name", "condition2")
    tobias_opts = config.get("tobias_opts", {})
    window = tobias_opts.get("window", 100)

    update_status(job_dir, status="processing",
                  step="Starting TOBIAS pipeline...",
                  started_at=now_iso(), progress_pct=5)

    # Verify files
    for label, fp in [("BAM", bam_file), ("Peaks", peak_file),
                      ("Genome", genome_fasta), ("Motifs", motif_file)]:
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"{label} file not found: {fp}")
    if compare_bam and not os.path.isfile(compare_bam):
        raise FileNotFoundError(f"Compare BAM not found: {compare_bam}")
    if blacklist_path and not os.path.isfile(blacklist_path):
        logger.warning(f"Blacklist not found: {blacklist_path}, skipping")
        blacklist_path = None

    is_comparison = compare_bam is not None

    # --- Step 1: ATACorrect (condition 1) ---
    update_status(job_dir, step="ATACorrect (condition 1)...", progress_pct=10)
    atacorrect_dir = os.path.join(save_dir, "atacorrect")
    os.makedirs(atacorrect_dir, exist_ok=True)
    corrected_bw1 = run_atacorrect(
        bam_file, genome_fasta, peak_file, atacorrect_dir,
        blacklist_path, window, logger)

    # --- Step 1b: ATACorrect (condition 2, if comparison) ---
    corrected_bw2 = None
    if is_comparison:
        update_status(job_dir, step="ATACorrect (condition 2)...", progress_pct=20)
        atacorrect_dir2 = os.path.join(save_dir, "atacorrect_cond2")
        os.makedirs(atacorrect_dir2, exist_ok=True)
        corrected_bw2 = run_atacorrect(
            compare_bam, genome_fasta, peak_file, atacorrect_dir2,
            blacklist_path, window, logger)

    # --- Step 2: FootprintScores (condition 1) ---
    update_status(job_dir, step="FootprintScores (condition 1)...", progress_pct=30)
    footprint_dir = os.path.join(save_dir, "footprints")
    os.makedirs(footprint_dir, exist_ok=True)
    footprint_bw1 = run_footprint_scores(
        corrected_bw1, peak_file, footprint_dir, logger)

    # --- Step 2b: FootprintScores (condition 2, if comparison) ---
    footprint_bw2 = None
    if is_comparison:
        update_status(job_dir, step="FootprintScores (condition 2)...", progress_pct=45)
        footprint_bw2 = run_footprint_scores(
            corrected_bw2, peak_file, footprint_dir, logger)

    # --- Step 3: BINDetect ---
    update_status(job_dir, step="BINDetect...", progress_pct=55)
    bindetect_dir = os.path.join(save_dir, "bindetect")
    os.makedirs(bindetect_dir, exist_ok=True)

    if is_comparison:
        signals = [footprint_bw1, footprint_bw2]
        cond_names = [condition_name, compare_condition_name]
    else:
        signals = [footprint_bw1]
        cond_names = [condition_name]

    results_file = run_bindetect(
        motif_file, signals, genome_fasta, peak_file,
        bindetect_dir, cond_names, logger)

    # --- Results summary ---
    update_status(job_dir, step="Creating results summary...", progress_pct=85)
    total_tfs = count_tf_results(results_file, logger)

    # Collect all output files
    output_files = []
    for root, dirs, files in os.walk(save_dir):
        for fname in files:
            fp = os.path.join(root, fname)
            output_files.append(fp)

    # Create ZIP (exclude very large .bw files from ZIP)
    zip_path = os.path.join(save_dir, "tobias_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in output_files:
            if fp == zip_path:
                continue
            # Skip large bigWig files in ZIP (keep on disk)
            if fp.endswith('.bw') and os.path.getsize(fp) > 100 * 1024 * 1024:
                logger.info(f"Skipping large file from ZIP: {fp}")
                continue
            arcname = os.path.relpath(fp, save_dir)
            zf.write(fp, arcname)

    mode_label = "2-condition comparison" if is_comparison else "single condition"
    update_status(job_dir, status="done",
                  step=f"Complete: {total_tfs} TFs analysed ({mode_label})",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=output_files,
                  zip_path=zip_path,
                  total_tfs=total_tfs,
                  is_comparison=is_comparison,
                  results_file=results_file,
                  corrected_bw1=corrected_bw1,
                  corrected_bw2=corrected_bw2,
                  footprint_bw1=footprint_bw1,
                  footprint_bw2=footprint_bw2)
    logger.info(f"Done: {total_tfs} TFs -> {save_dir}")


def main(job_dir):
    # Prevent duplicate worker launch
    lock_path = os.path.join(job_dir, "worker.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        sys.exit(0)

    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("tobias")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        run_tobias(config, job_dir, save_dir, logger)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 tobias_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
