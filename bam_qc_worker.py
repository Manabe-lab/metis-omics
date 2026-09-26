#!/usr/bin/env python3
"""
bam_qc_worker.py -- BAM QC Dashboard background worker

Usage: python3 bam_qc_worker.py /path/to/job_dir

config.json:
    bam_files: ["/path/to/sample1.bam", ...]
    peak_file: "/path/to/peaks.bed"   (optional, for FRiP)
    save_dir: "/path/to/output/"
    genome: "mm10"
    modules: ["fragment_size", "fingerprint", "flagstat", "frip"]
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


def run_flagstat(bam_files, save_dir, logger):
    """Run samtools flagstat on each BAM file."""
    results = {}
    for bam in bam_files:
        stem = os.path.splitext(os.path.basename(bam))[0]
        out_path = os.path.join(save_dir, f"{stem}_flagstat.txt")
        cmd = ["samtools", "flagstat", bam]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"flagstat failed for {bam}: {result.stderr}")
            results[stem] = {"error": result.stderr}
            continue
        with open(out_path, "w") as f:
            f.write(result.stdout)
        # Parse key metrics
        metrics = {}
        for line in result.stdout.splitlines():
            if "in total" in line:
                metrics["total_reads"] = int(line.split()[0])
            elif "mapped (" in line:
                metrics["mapped_reads"] = int(line.split()[0])
            elif "duplicates" in line:
                metrics["duplicates"] = int(line.split()[0])
            elif "properly paired" in line:
                metrics["properly_paired"] = int(line.split()[0])
        results[stem] = metrics
        logger.info(f"flagstat {stem}: {metrics}")
    return results


def run_fragment_size(bam_files, save_dir, logger):
    """Run deepTools bamPEFragmentSize."""
    png_path = os.path.join(save_dir, "fragment_sizes.png")
    raw_path = os.path.join(save_dir, "fragment_sizes_raw.txt")
    table_path = os.path.join(save_dir, "fragment_sizes_table.txt")
    cmd = [
        "bamPEFragmentSize",
        "-b"] + bam_files + [
        "-o", png_path,
        "--outRawFragmentLengths", raw_path,
        "--table", table_path,
        "-p", "4",
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"bamPEFragmentSize failed: {result.stderr}")
        return {"error": result.stderr}
    logger.info("bamPEFragmentSize completed")
    return {"png": png_path, "raw": raw_path, "table": table_path}


def run_fingerprint(bam_files, save_dir, logger):
    """Run deepTools plotFingerprint."""
    png_path = os.path.join(save_dir, "fingerprint.png")
    raw_path = os.path.join(save_dir, "fingerprint_raw.txt")
    metrics_path = os.path.join(save_dir, "fingerprint_metrics.txt")
    cmd = [
        "plotFingerprint",
        "-b"] + bam_files + [
        "-o", png_path,
        "--outRawCounts", raw_path,
        "--outQualityMetrics", metrics_path,
        "-p", "4",
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"plotFingerprint failed: {result.stderr}")
        return {"error": result.stderr}
    logger.info("plotFingerprint completed")
    return {"png": png_path, "raw": raw_path, "metrics": metrics_path}


def run_frip(bam_files, peak_file, save_dir, logger):
    """Calculate FRiP (Fraction of Reads in Peaks) for each BAM."""
    results = {}
    for bam in bam_files:
        stem = os.path.splitext(os.path.basename(bam))[0]
        # Total reads (exclude unmapped and secondary/supplementary: -F 260)
        cmd_total = ["samtools", "view", "-c", "-F", "260", bam]
        logger.info(f"FRiP total: {' '.join(cmd_total)}")
        r_total = subprocess.run(cmd_total, capture_output=True, text=True)
        if r_total.returncode != 0:
            logger.warning(f"samtools view -c failed for {bam}: {r_total.stderr}")
            results[stem] = {"error": r_total.stderr}
            continue
        total_reads = int(r_total.stdout.strip())

        # Reads in peaks
        cmd_rip = (
            f"bedtools intersect -abam {bam} -b {peak_file} -u "
            f"| samtools view -c"
        )
        logger.info(f"FRiP intersect: {cmd_rip}")
        r_rip = subprocess.run(cmd_rip, shell=True, capture_output=True, text=True)
        if r_rip.returncode != 0:
            logger.warning(f"FRiP intersect failed for {bam}: {r_rip.stderr}")
            results[stem] = {"error": r_rip.stderr}
            continue
        reads_in_peaks = int(r_rip.stdout.strip())

        frip = reads_in_peaks / total_reads if total_reads > 0 else 0.0
        results[stem] = {
            "total_reads": total_reads,
            "reads_in_peaks": reads_in_peaks,
            "frip": round(frip, 4),
        }
        logger.info(f"FRiP {stem}: {reads_in_peaks}/{total_reads} = {frip:.4f}")
    return results


def run_bam_qc(config, job_dir, save_dir, logger):
    """Main BAM QC execution."""
    bam_files = config["bam_files"]
    peak_file = config.get("peak_file")
    modules = config.get("modules", ["fragment_size", "fingerprint", "flagstat", "frip"])
    n_bams = len(bam_files)

    update_status(job_dir, status="processing",
                  step=f"Starting BAM QC ({n_bams} files)...",
                  started_at=now_iso(), progress_pct=5)

    # Verify BAM files exist
    for bam in bam_files:
        if not os.path.isfile(bam):
            raise FileNotFoundError(f"BAM file not found: {bam}")
    if peak_file and not os.path.isfile(peak_file):
        raise FileNotFoundError(f"Peak file not found: {peak_file}")

    qc_summary = {"samples": n_bams, "modules": modules}

    # 1. Flagstat
    if "flagstat" in modules:
        update_status(job_dir, step="Running samtools flagstat...", progress_pct=10)
        flagstat_results = run_flagstat(bam_files, save_dir, logger)
        qc_summary["flagstat"] = flagstat_results
    else:
        flagstat_results = {}

    # 2. Fragment size distribution
    if "fragment_size" in modules:
        update_status(job_dir, step="Running bamPEFragmentSize...", progress_pct=30)
        frag_results = run_fragment_size(bam_files, save_dir, logger)
        qc_summary["fragment_size"] = frag_results
    else:
        frag_results = {}

    # 3. Fingerprint plot
    if "fingerprint" in modules:
        update_status(job_dir, step="Running plotFingerprint...", progress_pct=55)
        fp_results = run_fingerprint(bam_files, save_dir, logger)
        qc_summary["fingerprint"] = fp_results
    else:
        fp_results = {}

    # 4. FRiP
    frip_results = {}
    if "frip" in modules and peak_file:
        update_status(job_dir, step="Calculating FRiP scores...", progress_pct=75)
        frip_results = run_frip(bam_files, peak_file, save_dir, logger)
        qc_summary["frip"] = frip_results

    # 5. Write QC summary JSON
    update_status(job_dir, step="Creating QC summary...", progress_pct=90)
    summary_path = os.path.join(save_dir, "qc_summary.json")
    with open(summary_path, "w") as f:
        json.dump(qc_summary, f, indent=2, ensure_ascii=False)

    # 6. Create ZIP
    output_files = []
    for root, dirs, files in os.walk(save_dir):
        for fname in files:
            fp = os.path.join(root, fname)
            output_files.append(fp)

    zip_path = os.path.join(save_dir, "bam_qc_results.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fp in output_files:
            if fp != zip_path:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

    # Build per-sample summary for display
    per_sample = []
    for bam in bam_files:
        stem = os.path.splitext(os.path.basename(bam))[0]
        info = {"bam": stem}
        if stem in flagstat_results and "total_reads" in flagstat_results[stem]:
            info["total_reads"] = flagstat_results[stem]["total_reads"]
            info["mapped_reads"] = flagstat_results[stem].get("mapped_reads", 0)
        if stem in frip_results and "frip" in frip_results[stem]:
            info["frip"] = frip_results[stem]["frip"]
        per_sample.append(info)

    update_status(job_dir, status="done",
                  step=f"Complete: {n_bams} BAM files analysed",
                  progress_pct=100, finished_at=now_iso(),
                  output_files=output_files,
                  zip_path=zip_path,
                  per_sample=per_sample,
                  qc_summary=qc_summary)
    logger.info(f"Done: {n_bams} BAMs -> {save_dir}")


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
    logger = logging.getLogger("bam_qc")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        run_bam_qc(config, job_dir, save_dir, logger)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bam_qc_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
