#!/usr/bin/env python3
"""
lanceotron_worker.py -- Lanceotron peak calling background worker

Usage: python3 lanceotron_worker.py /path/to/job_dir

config.json:
    mode: "callPeaks" | "callPeaksInput" | "scoreBed"
    bigwig_files: [{"name": "sample.bw", "path": "/abs/path"}]
    control_bigwig: {"name": "ctrl.bw", "path": "/abs/path"} or null
    bed_file: {"name": "peaks.bed", "path": "/abs/path"} or null
    options:
        threshold: 4
        window: 400
        skipheader: false
    save_dir: "/abs/path/"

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


def _select_compatible_gpu():
    """Select TensorFlow-compatible GPU.
    Excludes GPUs with compute capability 12.0+ (unsupported by current TF).
    Falls back to CPU if no compatible GPU is found."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        if result.returncode != 0:
            return
        compatible = []
        for line in result.stdout.strip().splitlines():
            idx, cap = line.split(",")
            idx = idx.strip()
            cap = float(cap.strip())
            if cap < 12.0:
                compatible.append(idx)
        if compatible:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(compatible)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
    except Exception:
        pass


# Match nvidia-smi GPU indices with TF
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# Must be set before TF/CUDA import
_select_compatible_gpu()
# Preserve environment for subprocesses
_LANCEOTRON_ENV = os.environ.copy()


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


def filter_blacklist(peak_file, blacklist_file, out_dir, logger):
    """Remove blacklist regions using bedtools intersect -v.
    Results are saved to out_dir with _filtered suffix."""
    with open(peak_file) as f:
        before = sum(1 for line in f if line.strip())
    if before == 0:
        return None, 0

    cmd = ["bedtools", "intersect", "-v", "-a", peak_file, "-b", blacklist_file]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"Blacklist filter failed: {result.stderr}")
        return None, 0

    base, ext = os.path.splitext(os.path.basename(peak_file))
    filtered_path = os.path.join(out_dir, f"{base}_filtered{ext}")
    with open(filtered_path, "w") as f:
        f.write(result.stdout)

    after = sum(1 for line in result.stdout.splitlines() if line.strip())
    removed = before - after
    logger.info(f"Blacklist filtered {os.path.basename(peak_file)}: "
                f"{before} -> {after} peaks ({removed} removed)")
    return filtered_path, removed


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("lanceotron")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_mode = config.get("input_mode", "upload")
        mode = config["mode"]
        bigwig_files = config["bigwig_files"]
        control_bigwig = config.get("control_bigwig")
        bed_file = config.get("bed_file")
        options = config.get("options", {})
        save_dir = config["save_dir"]

        threshold = options.get("threshold", 4)
        window = options.get("window", 400)
        skipheader = options.get("skipheader", False)

        genome_file = config.get("genome_file")
        blacklist_path = config.get("blacklist_path")

        total = len(bigwig_files)
        update_status(job_dir, status="processing",
                      step="Starting Lanceotron...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)
        work_dir = os.path.join(job_dir, "work")
        os.makedirs(work_dir, exist_ok=True)

        output_files = []
        errors = []
        _converted_bw = []  # Temporary bigWig files from BAM conversion

        for i, bw in enumerate(bigwig_files):
            bw_name = bw["name"]
            bw_path = bw["path"]

            update_status(job_dir,
                          step=f"Processing ({i+1}/{total}): {bw_name}",
                          progress_pct=int(10 + i / total * 80))

            # Validate input file
            if not os.path.isfile(bw_path):
                msg = f"File not found: {bw_path}"
                logger.error(msg)
                errors.append(msg)
                continue

            # BAM -> bigWig conversion
            if bw_path.lower().endswith('.bam'):
                update_status(job_dir,
                              step=f"Converting BAM -> bigWig ({i+1}/{total}): "
                                   f"{bw_name}",
                              progress_pct=int(10 + i / total * 80))
                bw_out = os.path.join(work_dir,
                                      os.path.splitext(bw_name)[0] + ".bw")
                conv_cmd = ["bamCoverage", "-b", bw_path, "-o", bw_out,
                            "--binSize", "25", "-p", "4"]
                logger.info(f"BAM->bigWig: {' '.join(conv_cmd)}")
                conv_result = subprocess.run(conv_cmd, capture_output=True,
                                             text=True)
                if conv_result.returncode != 0:
                    msg = (f"bamCoverage failed for {bw_name}: "
                           f"{conv_result.stderr[-1000:]}")
                    logger.error(msg)
                    errors.append(msg)
                    continue
                bw_path = bw_out
                _converted_bw.append(bw_out)
                logger.info(f"Converted BAM -> bigWig: {bw_out}")

                # Server mode: save bigWig to save_dir/bigWig/
                if input_mode == "server":
                    bw_save_dir = os.path.join(save_dir, "bigWig")
                    os.makedirs(bw_save_dir, exist_ok=True)
                    bw_dst = os.path.join(bw_save_dir,
                                          os.path.basename(bw_out))
                    shutil.copy2(bw_out, bw_dst)
                    logger.info(f"Saved bigWig: {bw_dst}")

            # Build output dir per sample
            sample_out = os.path.join(work_dir, f"sample_{i}")
            os.makedirs(sample_out, exist_ok=True)

            # Build command
            cmd = ["lanceotron"]

            if mode == "callPeaks":
                cmd += ["callPeaks", bw_path]
            elif mode == "callPeaksInput":
                if not control_bigwig or not os.path.isfile(control_bigwig["path"]):
                    msg = f"Control bigWig not found for {bw_name}"
                    logger.error(msg)
                    errors.append(msg)
                    continue
                ctrl_path = control_bigwig["path"]
                # Convert control BAM -> bigWig if needed (once)
                if ctrl_path.lower().endswith('.bam'):
                    ctrl_bw_out = os.path.join(
                        work_dir,
                        os.path.splitext(control_bigwig["name"])[0] + ".bw")
                    if not os.path.isfile(ctrl_bw_out):
                        update_status(
                            job_dir,
                            step=f"Converting control BAM -> bigWig...")
                        conv_cmd = ["bamCoverage", "-b", ctrl_path,
                                    "-o", ctrl_bw_out,
                                    "--binSize", "25", "-p", "4"]
                        logger.info(f"Control BAM->bigWig: {' '.join(conv_cmd)}")
                        conv_result = subprocess.run(
                            conv_cmd, capture_output=True, text=True)
                        if conv_result.returncode != 0:
                            msg = (f"bamCoverage failed for control: "
                                   f"{conv_result.stderr[-1000:]}")
                            logger.error(msg)
                            errors.append(msg)
                            continue
                        _converted_bw.append(ctrl_bw_out)
                        # Server mode: also save control bigWig
                        if input_mode == "server":
                            bw_save_dir = os.path.join(save_dir, "bigWig")
                            os.makedirs(bw_save_dir, exist_ok=True)
                            bw_dst = os.path.join(bw_save_dir,
                                                  os.path.basename(ctrl_bw_out))
                            shutil.copy2(ctrl_bw_out, bw_dst)
                            logger.info(f"Saved control bigWig: {bw_dst}")
                    ctrl_path = ctrl_bw_out
                cmd += ["callPeaksInput", bw_path,
                        "--input", ctrl_path]
            elif mode == "scoreBed":
                if not bed_file or not os.path.isfile(bed_file["path"]):
                    msg = f"BED file not found for {bw_name}"
                    logger.error(msg)
                    errors.append(msg)
                    continue
                cmd += ["scoreBed", bw_path,
                        "--bed", bed_file["path"]]

            cmd += ["-t", str(threshold),
                    "-w", str(window),
                    "-f", sample_out]

            if skipheader:
                cmd.append("--skipheader")

            logger.info(f"Running: {' '.join(cmd)}")

            try:
                result = subprocess.run(cmd, capture_output=True, text=True,
                                        check=True, env=_LANCEOTRON_ENV)
                logger.info(f"stdout: {result.stdout}")
                if result.stderr:
                    logger.info(f"stderr: {result.stderr}")

                # Collect output files
                for fname in os.listdir(sample_out):
                    if fname.endswith(('.bed', '.tsv', '.txt')):
                        src = os.path.join(sample_out, fname)
                        # Prefix with sample name to avoid collisions
                        base = os.path.splitext(bw_name)[0]
                        dst_name = f"{base}_{fname}" if total > 1 else fname
                        dst = os.path.join(save_dir, dst_name)
                        shutil.copy2(src, dst)
                        output_files.append(dst)
                        logger.info(f"Output: {dst}")

            except subprocess.CalledProcessError as e:
                msg = f"Lanceotron failed for {bw_name}: {e.stderr}"
                logger.error(msg)
                errors.append(msg)

        # Blacklist filtering (.bed files only)
        filtered_files = []
        if output_files and blacklist_path:
            bl_dir = os.path.join(save_dir, "blacklist_filtered")
            os.makedirs(bl_dir, exist_ok=True)
            update_status(job_dir,
                          step="Filtering blacklist regions...",
                          progress_pct=92)
            total_removed = 0
            for fp in output_files:
                if fp.endswith('.bed'):
                    fpath, removed = filter_blacklist(
                        fp, blacklist_path, bl_dir, logger)
                    total_removed += removed
                    if fpath:
                        filtered_files.append(fpath)
            logger.info(f"Blacklist filtering complete: "
                        f"{total_removed} peaks removed total")

        if output_files:
            # Create ZIP (include both original and filtered)
            zip_entries = list(output_files) + filtered_files
            zip_path = os.path.join(save_dir, "lanceotron_results.zip")
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                for fp in zip_entries:
                    zf.write(fp, os.path.basename(fp))

            update_status(job_dir, status="done",
                          step=f"Complete: {len(output_files)} output files "
                               f"from {total} samples",
                          progress_pct=100, finished_at=now_iso(),
                          output_files=output_files,
                          zip_path=zip_path,
                          errors=errors if errors else None)
            logger.info(f"Done: {len(output_files)} results -> {save_dir}")
        else:
            update_status(job_dir, status="error",
                          step="No results produced",
                          progress_pct=100, finished_at=now_iso(),
                          error="; ".join(errors) if errors else "Unknown error")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 lanceotron_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
