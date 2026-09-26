#!/usr/bin/env python3
"""
seacr_worker.py -- SEACR peak calling background worker

Usage: python3 seacr_worker.py /path/to/job_dir

config.json:
    target_files: [{"name": "sample.bedgraph", "path": "/abs/path"}]
    control_file: {"name": "ctrl.bedgraph", "path": "/abs/path"} or null
    numeric_threshold: 0.01
    normalization_method: "None" | "To mean signal" | "To number of reads"
    norm_params: {...}
    seacr_normalization: "norm" | "non"
    mode: "relaxed" | "stringent"
    peak_extension: 0.1
    remove_overlapping: "yes" | "no"
    save_dir: "/abs/path/"

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import gzip
import shutil
import zipfile
import re
import collections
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


def file_gzipped(f):
    return f.endswith('.gz')


def open_bedgraph(bedgraph_file):
    if file_gzipped(bedgraph_file):
        return gzip.open(bedgraph_file, 'rt')
    else:
        return open(bedgraph_file, 'r')


def decompress_if_gz(src_path, dest_path):
    """Decompress if gzipped, otherwise copy."""
    if file_gzipped(src_path):
        with gzip.open(src_path, 'rb') as f_in, open(dest_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        shutil.copy2(src_path, dest_path)


def is_bam(path):
    return path.lower().endswith('.bam')


def bam_to_bedgraph(bam_file, sample_name, genome_file, work_dir, logger):
    """Convert BAM to PE.bedgraph."""
    commands = [
        f"sambamba sort -n -t 16 -o {sample_name}_sorted_by_name.bam {bam_file}",
        f"bedtools bamtobed -bedpe -i {sample_name}_sorted_by_name.bam > {sample_name}.bed",
        f"awk '$1==$4 && $6-$2 < 1000 {{print $0}}' {sample_name}.bed > {sample_name}.clean.bed",
        f"cut -f 1,2,6 {sample_name}.clean.bed | sort -k1,1 -k2,2n -k3,3n > {sample_name}.fragments.bed",
        f"bedtools genomecov -bg -i {sample_name}.fragments.bed -g {genome_file} > {sample_name}.PE.bedgraph",
    ]
    for cmd in commands:
        logger.info(f"BAM convert: {cmd}")
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                cwd=work_dir)
        if result.returncode != 0:
            raise RuntimeError(f"BAM conversion failed: {cmd}\n{result.stderr}")
    return os.path.join(work_dir, f"{sample_name}.PE.bedgraph")


def normalize_bedgraph(input_file, output_file, method, params, logger):
    """Normalize bedgraph signal values."""
    total_signal = 0
    bases = 0

    with open_bedgraph(input_file) as b:
        for line in b:
            parts = line.rstrip().split('\t')
            start, end, signal = int(parts[1]), int(parts[2]), float(parts[3])
            total_signal += (end - start) * signal
            bases += (end - start)

    current_avg = float(total_signal) / bases if bases else 1
    logger.info(f"Current avg signal: {current_avg}")

    if method == 'to_mean_signal':
        factor = params.get('target_value', 1.0) / current_avg
    elif method == 'to_number_reads':
        read_length = params.get('read_length', 100)
        number_reads = round(total_signal / read_length) if read_length > 0 else 1
        factor = float(params.get('target_value', 10000000)) / number_reads
    else:
        return False

    logger.info(f"Normalization factor: {factor}")
    with open_bedgraph(input_file) as infile, open(output_file, 'w') as outfile:
        for line in infile:
            parts = line.rstrip().split('\t')
            signal = float(parts[3]) * factor
            outfile.write(f"{parts[0]}\t{parts[1]}\t{parts[2]}\t{signal}\n")
    return True


def remove_suffix(text):
    for suffix in ['bedgraph', 'bg']:
        if text.lower().endswith(suffix):
            return text[:-len(suffix)]
    return text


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
    logger = logging.getLogger("seacr")
    logger.info(f"Worker started: {job_dir}")

    # SEACR script location
    _streamlit_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        target_files = config["target_files"]
        control_info = config.get("control_file")
        numeric_threshold = config.get("numeric_threshold", 0.01)
        norm_method = config.get("normalization_method", "None")
        norm_params = config.get("norm_params", {})
        seacr_norm = config.get("seacr_normalization", "norm")
        mode = config.get("mode", "relaxed")
        peak_extension = config.get("peak_extension", 0.1)
        remove_overlapping = config.get("remove_overlapping", "yes")
        save_dir = config["save_dir"]
        genome_file = config.get("genome_file")
        blacklist_path = config.get("blacklist_path")

        total = len(target_files)
        update_status(job_dir, status="processing",
                      step="Starting SEACR...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)
        work_dir = os.path.join(job_dir, "work")
        os.makedirs(work_dir, exist_ok=True)

        # Prepare control
        control_path = None
        if control_info:
            ctrl_src = control_info["path"]
            if is_bam(ctrl_src):
                if not genome_file:
                    raise ValueError("Genome file required for BAM conversion")
                update_status(job_dir,
                              step="Converting control BAM -> bedgraph...",
                              progress_pct=5)
                control_path = bam_to_bedgraph(
                    ctrl_src, "control", genome_file, work_dir, logger)
            else:
                control_path = os.path.join(work_dir, "control.bedgraph")
                decompress_if_gz(ctrl_src, control_path)

            if norm_method != "None":
                norm_ctrl = os.path.join(work_dir, "normalized_control.bedgraph")
                method_key = ('to_mean_signal' if norm_method == "To mean signal"
                              else 'to_number_reads')
                if normalize_bedgraph(control_path, norm_ctrl, method_key,
                                      norm_params, logger):
                    control_path = norm_ctrl
                    logger.info("Control normalized")

        output_files = []
        errors = []

        for i, tgt in enumerate(target_files):
            tgt_name = tgt["name"]
            tgt_path = tgt["path"]
            output_prefix = remove_suffix(os.path.splitext(tgt_name)[0])

            update_status(job_dir,
                          step=f"Processing ({i+1}/{total}): {tgt_name}",
                          progress_pct=int(10 + i / total * 80))

            # Convert or copy target
            if is_bam(tgt_path):
                if not genome_file:
                    raise ValueError("Genome file required for BAM conversion")
                update_status(job_dir,
                              step=f"Converting BAM -> bedgraph ({i+1}/{total}): {tgt_name}",
                              progress_pct=int(10 + i / total * 40))
                target_path = bam_to_bedgraph(
                    tgt_path, f"target_{i}", genome_file, work_dir, logger)
            else:
                target_path = os.path.join(work_dir, f"target_{i}.bedgraph")
                decompress_if_gz(tgt_path, target_path)

            # Normalize target
            if norm_method != "None":
                norm_tgt = os.path.join(work_dir,
                                        f"normalized_target_{i}.bedgraph")
                method_key = ('to_mean_signal' if norm_method == "To mean signal"
                              else 'to_number_reads')
                if normalize_bedgraph(target_path, norm_tgt, method_key,
                                      norm_params, logger):
                    target_path = norm_tgt

            # Run SEACR
            cmd = [
                "bash", os.path.join(_streamlit_dir, "SEACR_1.4.sh"),
                "-b", target_path,
                "-c", control_path if control_path else str(numeric_threshold),
                "-n", seacr_norm,
                "-m", mode,
                "-o", os.path.join(work_dir, output_prefix),
                "-e", str(peak_extension),
                "-r", remove_overlapping,
            ]

            logger.info(f"Running: {' '.join(cmd)}")
            try:
                result = subprocess.run(cmd, capture_output=True, text=True,
                                        check=True)
                logger.info(f"stdout: {result.stdout}")
                # Copy result bed to save_dir
                for fname in os.listdir(work_dir):
                    if fname.startswith(output_prefix) and fname.endswith(
                            f".{mode}.bed"):
                        src = os.path.join(work_dir, fname)
                        dst = os.path.join(save_dir, fname)
                        shutil.copy2(src, dst)
                        output_files.append(dst)
            except subprocess.CalledProcessError as e:
                msg = f"SEACR failed for {tgt_name}: {e.stderr}"
                logger.error(msg)
                errors.append(msg)

        # Blacklist filtering
        filtered_files = []
        if output_files and blacklist_path:
            bl_dir = os.path.join(save_dir, "blacklist_filtered")
            os.makedirs(bl_dir, exist_ok=True)
            update_status(job_dir,
                          step="Filtering blacklist regions...",
                          progress_pct=92)
            total_removed = 0
            for fp in output_files:
                fpath, removed = filter_blacklist(
                    fp, blacklist_path, bl_dir, logger)
                total_removed += removed
                if fpath:
                    filtered_files.append(fpath)
            logger.info(f"Blacklist filtering complete: "
                        f"{total_removed} peaks removed total")

        if output_files:
            # Include both original and filtered files in ZIP
            zip_entries = list(output_files)
            zip_entries.extend(filtered_files)
            # Create ZIP
            zip_path = os.path.join(save_dir, "seacr_results.zip")
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                for fp in zip_entries:
                    zf.write(fp, os.path.basename(fp))

            update_status(job_dir, status="done",
                          step=f"Complete: {len(output_files)}/{total} files",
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
        print("Usage: python3 seacr_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
