#!/usr/bin/env python3
"""
omnipeak_worker.py -- Omnipeak background worker

Usage: python3 omnipeak_worker.py /path/to/job_dir

config.json:
    treatment_files: ["/path/to/file1.bam", ...]
    control_files: [] | ["/path/to/control.bam", ...]
    chrom_sizes: "/path/to/hg38.chrom.sizes"
    save_dir: "/path/to/output/"
    omnipeak_opts: { ... }

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import shutil
import zipfile
from datetime import datetime

_HOME = os.path.expanduser("~")
JAVA = os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin", "java")
JAR = os.path.join(_HOME, "Programs", "omnipeak", "build", "libs",
                    "omnipeak-1.3.build.jar")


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


def build_command(config):
    """Build Omnipeak analyze command."""
    treatment_files = config["treatment_files"]
    control_files = config.get("control_files", [])
    chrom_sizes = config["chrom_sizes"]
    save_dir = config["save_dir"]
    opts = config.get("omnipeak_opts", {})

    # Output peak file name
    first_name = os.path.basename(treatment_files[0]).split(".")[0]
    output_file = os.path.join(save_dir, f"{first_name}.broadPeak")

    mem = opts.get("xmx", 8)
    cmd = [
        JAVA,
        "--add-modules=jdk.incubator.vector",
        f"-Xmx{mem}G",
        "-jar", JAR, "analyze",
        "-t", ",".join(treatment_files),
        "--cs", chrom_sizes,
        "-p", output_file,
    ]

    # Control
    if control_files:
        cmd += ["-c", ",".join(control_files)]

    # FDR
    fdr = opts.get("fdr")
    if fdr is not None and fdr != 0.05:
        cmd += ["-f", str(fdr)]

    # Fragment
    fragment = opts.get("fragment", "auto")
    if fragment != "auto":
        cmd += ["--fr", str(fragment)]

    # Bin size
    bin_size = opts.get("bin")
    if bin_size is not None and bin_size != 100:
        cmd += ["-b", str(bin_size)]

    # Summits
    if opts.get("summits"):
        cmd.append("--sm")

    # Keep duplicates
    if opts.get("keep_duplicates"):
        cmd.append("--kd")

    # Blacklist
    blacklist = opts.get("blacklist")
    if blacklist:
        cmd += ["--bl", blacklist]

    # Multiple hypothesis testing
    multiple = opts.get("multiple")
    if multiple and multiple != "BH":
        cmd += ["--multiple", multiple]

    # Clip
    clip = opts.get("clip")
    if clip is not None and clip != 0.4:
        cmd += ["--clip", str(clip)]

    # HMM SNR
    hmm_snr = opts.get("hmm_snr")
    if hmm_snr is not None and hmm_snr != 0.1:
        cmd += ["--hmm-snr", str(hmm_snr)]

    # HMM low
    hmm_low = opts.get("hmm_low")
    if hmm_low is not None and hmm_low != 0.3:
        cmd += ["--hmm-low", str(hmm_low)]

    # Iterations
    iterations = opts.get("iterations")
    if iterations is not None and iterations != 10:
        cmd += ["--iterations", str(iterations)]

    # Threshold
    threshold = opts.get("threshold")
    if threshold is not None and threshold != 0.0001:
        cmd += ["--threshold", str(threshold)]

    # Gap
    gap = opts.get("gap")
    if gap is not None:
        cmd += ["--gap", str(gap)]

    # Fragmentation
    fragmentation = opts.get("fragmentation")
    if fragmentation is not None and fragmentation != 1000:
        cmd += ["--fragmentation", str(fragmentation)]

    # Sensitivity
    sensitivity = opts.get("sensitivity")
    if sensitivity is not None:
        cmd += ["--sensitivity", str(sensitivity)]

    # Threads
    threads = opts.get("threads")
    if threads is not None and threads != 4:
        cmd += ["--thr", str(threads)]
    else:
        cmd += ["--thr", "4"]

    # BigWig
    if opts.get("bigwig"):
        cmd.append("--bigwig")

    # Deep analysis
    if opts.get("deep_analysis"):
        cmd.append("--deep-analysis")

    # Keep cache
    if opts.get("keep_cache"):
        cmd.append("--keep-cache")

    # No control regression
    if opts.get("no_control_regression"):
        cmd.append("--ncr")

    # Working directory
    cmd += ["-w", save_dir]

    # Quiet mode
    cmd += ["-q"]

    # Extra args
    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    return cmd, output_file


def count_peaks(peak_file):
    """Count peaks in broadPeak file."""
    count = 0
    try:
        with open(peak_file) as f:
            for line in f:
                if not line.startswith('#') and line.strip():
                    count += 1
    except Exception:
        pass
    return count



def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("omnipeak")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        treatment_files = config["treatment_files"]
        control_files = config.get("control_files", [])
        chrom_sizes = config["chrom_sizes"]
        save_dir = config["save_dir"]

        update_status(job_dir, status="processing",
                      step="Validating input files...",
                      started_at=now_iso(), progress_pct=5)

        # Verify input files
        for tf in treatment_files:
            if not os.path.isfile(tf):
                raise FileNotFoundError(f"Treatment file not found: {tf}")
        for cf in control_files:
            if not os.path.isfile(cf):
                raise FileNotFoundError(f"Control file not found: {cf}")
        if not os.path.isfile(chrom_sizes):
            raise FileNotFoundError(
                f"Chromosome sizes file not found: {chrom_sizes}")

        os.makedirs(save_dir, exist_ok=True)

        total = len(treatment_files)
        all_output_files = []
        grand_total_peaks = 0

        for i, treat_file in enumerate(treatment_files):
            sample_name = os.path.basename(treat_file).split(".")[0]

            update_status(job_dir,
                          step=f"Running Omnipeak ({i+1}/{total}): "
                               f"{sample_name}...",
                          progress_pct=10 + int(70 * i / total))

            # Build per-sample config
            sample_cfg = dict(config)
            sample_cfg["treatment_files"] = [treat_file]

            if total > 1:
                sample_dir = os.path.join(save_dir, sample_name)
            else:
                sample_dir = save_dir
            os.makedirs(sample_dir, exist_ok=True)
            sample_cfg["save_dir"] = sample_dir

            cmd, output_file = build_command(sample_cfg)
            logger.info(f"Running: {' '.join(cmd)}")

            result = subprocess.run(cmd, capture_output=True, text=True)
            logger.info(f"stdout: {result.stdout}")
            if result.stderr:
                stderr_lines = [
                    line for line in result.stderr.splitlines()
                    if "incubator" not in line.lower()
                ]
                if stderr_lines:
                    logger.info(f"stderr: {chr(10).join(stderr_lines)}")

            if result.returncode != 0:
                raise RuntimeError(
                    f"Omnipeak failed for {sample_name} "
                    f"(exit {result.returncode}): "
                    f"{result.stderr[-2000:]}")

            if os.path.isfile(output_file):
                pk = count_peaks(output_file)
                grand_total_peaks += pk
                all_output_files.append(output_file)
                logger.info(f"Sample {sample_name}: {pk} peaks")
            else:
                logger.warning(f"Output not created: {output_file}")

            # Collect BigWig if generated
            for f in os.listdir(sample_dir):
                full = os.path.join(sample_dir, f)
                if (f.endswith(".bw") or f.endswith(".bigwig")) \
                        and full not in all_output_files:
                    all_output_files.append(full)

        # Create ZIP
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=95)
        zip_path = os.path.join(save_dir, "omnipeak_results.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in all_output_files:
                arcname = os.path.relpath(fp, save_dir)
                zf.write(fp, arcname)

        update_status(job_dir, status="done",
                      step=f"Complete: {grand_total_peaks} peaks "
                           f"({total} samples)",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=all_output_files,
                      zip_path=zip_path,
                      total_peaks=grand_total_peaks)
        logger.info(f"Done: {grand_total_peaks} peaks "
                    f"({total} samples) → {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 omnipeak_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
