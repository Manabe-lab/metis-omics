#!/usr/bin/env python3
"""
homer_peaks_worker.py -- Homer findPeaks background worker

Usage: python3 homer_peaks_worker.py /path/to/job_dir

config.json:
    tag_dirs: ["/path/to/tag_dir1", ...]
    input_tag_dir: null | "/path/to/input_tag_dir"
    save_dir: "/path/to/output/"
    homer_opts: { ... }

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


def build_command(tag_dir, output_file, input_tag_dir, opts):
    """Build findPeaks command."""
    cmd = ["findPeaks", tag_dir, "-o", output_file]

    # Style ("atac" is a UI preset, maps to "factor" for findPeaks)
    style = opts.get("style", "factor")
    if style == "atac":
        style = "factor"
    cmd += ["-style", style]

    # Input control
    if input_tag_dir:
        cmd += ["-i", input_tag_dir]

    # Size
    size_val = opts.get("size")
    if size_val is not None and size_val != "auto":
        cmd += ["-size", str(size_val)]

    # minDist
    min_dist = opts.get("minDist")
    if min_dist is not None:
        cmd += ["-minDist", str(min_dist)]

    # fragLength
    frag_len = opts.get("fragLength")
    if frag_len is not None and frag_len != "auto":
        cmd += ["-fragLength", str(frag_len)]

    # tbp
    tbp = opts.get("tbp")
    if tbp is not None:
        cmd += ["-tbp", str(tbp)]

    # norm
    norm = opts.get("norm")
    if norm is not None and norm != 10000000:
        cmd += ["-norm", str(norm)]

    # region
    if opts.get("region"):
        cmd.append("-region")

    # center
    if opts.get("center"):
        cmd.append("-center")

    # nfr
    if opts.get("nfr"):
        cmd.append("-nfr")

    # Peak filtering
    F_val = opts.get("F")
    if F_val is not None:
        cmd += ["-F", str(F_val)]

    L_val = opts.get("L")
    if L_val is not None:
        cmd += ["-L", str(L_val)]

    C_val = opts.get("C")
    if C_val is not None:
        cmd += ["-C", str(C_val)]

    P_val = opts.get("P")
    if P_val is not None:
        cmd += ["-P", str(P_val)]

    fdr_val = opts.get("fdr")
    if fdr_val is not None:
        cmd += ["-fdr", str(fdr_val)]

    local_size = opts.get("localSize")
    if local_size is not None:
        cmd += ["-localSize", str(local_size)]

    tag_thresh = opts.get("tagThreshold")
    if tag_thresh is not None:
        cmd += ["-tagThreshold", str(tag_thresh)]

    # Strand
    strand = opts.get("strand")
    if strand and strand != "both":
        cmd += ["-strand", strand]

    # Extra args
    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    return cmd


def count_peaks(peak_file):
    """Count lines in peak file (excluding comments and headers)."""
    count = 0
    try:
        with open(peak_file) as f:
            for line in f:
                if not line.startswith('#') and line.strip():
                    count += 1
        # findPeaks output has a header line starting with PeakID
        if count > 0:
            count -= 1
    except Exception:
        pass
    return max(count, 0)


def count_peaks_bed(filepath):
    """Count data lines in BED file."""
    count = 0
    try:
        with open(filepath) as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    count += 1
    except Exception:
        pass
    return count


def filter_blacklist_bed(peak_file, blacklist_file, out_dir, logger):
    """Blacklist filtering for BED files.
    Results are saved to out_dir with _filtered suffix."""
    before = count_peaks_bed(peak_file)
    if before == 0:
        return None, 0

    cmd = ["bedtools", "intersect", "-v",
           "-a", peak_file, "-b", blacklist_file]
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
    logger = logging.getLogger("homer_peaks")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_mode = config.get("input_mode", "Tag directory")
        tag_dirs = config.get("tag_dirs", [])
        input_tag_dir = config.get("input_tag_dir")
        bam_files = config.get("bam_files", [])
        ctrl_bam = config.get("ctrl_bam")
        save_dir = config["save_dir"]
        opts = config.get("homer_opts", {})
        blacklist_path = config.get("blacklist_path")

        update_status(job_dir, status="processing",
                      step="Checking input files...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)

        # BAM mode: convert BAM -> tag directories via makeTagDirectory
        if input_mode == "BAM files" and bam_files:
            tagdir_base = os.path.join(save_dir, "tag_directories")
            os.makedirs(tagdir_base, exist_ok=True)

            for bi, bam_path in enumerate(bam_files):
                if not os.path.isfile(bam_path):
                    raise FileNotFoundError(f"BAM not found: {bam_path}")
                sample_name = os.path.splitext(
                    os.path.basename(bam_path))[0]
                td_path = os.path.join(tagdir_base, sample_name)

                pct = int(5 + 30 * bi / len(bam_files))
                update_status(job_dir,
                              step=f"makeTagDirectory: {sample_name} "
                                   f"({bi+1}/{len(bam_files)})...",
                              progress_pct=pct)

                cmd = ["makeTagDirectory", td_path, bam_path]
                logger.info(f"Running: {' '.join(cmd)}")
                result = subprocess.run(cmd, capture_output=True, text=True)
                logger.info(f"stdout: {result.stdout[-2000:]}")
                if result.stderr:
                    logger.info(f"stderr: {result.stderr[-2000:]}")
                if result.returncode != 0:
                    raise RuntimeError(
                        f"makeTagDirectory failed for {sample_name}: "
                        f"{result.stderr[-2000:]}")
                tag_dirs.append(td_path)

            # Control BAM -> tag directory
            if ctrl_bam and os.path.isfile(ctrl_bam):
                ctrl_name = os.path.splitext(
                    os.path.basename(ctrl_bam))[0]
                ctrl_td = os.path.join(tagdir_base, ctrl_name + "_input")
                update_status(job_dir,
                              step=f"makeTagDirectory: {ctrl_name} (control)...",
                              progress_pct=35)
                cmd = ["makeTagDirectory", ctrl_td, ctrl_bam]
                logger.info(f"Running: {' '.join(cmd)}")
                result = subprocess.run(cmd, capture_output=True, text=True)
                logger.info(f"stdout: {result.stdout[-2000:]}")
                if result.stderr:
                    logger.info(f"stderr: {result.stderr[-2000:]}")
                if result.returncode != 0:
                    raise RuntimeError(
                        f"makeTagDirectory failed for control: "
                        f"{result.stderr[-2000:]}")
                input_tag_dir = ctrl_td

            update_status(job_dir,
                          step="Tag directories created. Starting findPeaks...",
                          progress_pct=40)

        # Verify tag directories
        for td in tag_dirs:
            tag_info = os.path.join(td, "tagInfo.txt")
            if not os.path.isdir(td):
                raise FileNotFoundError(f"Tag directory not found: {td}")
            if not os.path.isfile(tag_info):
                raise FileNotFoundError(
                    f"Not a valid Homer tag directory "
                    f"(tagInfo.txt missing): {td}")
        if input_tag_dir:
            if not os.path.isdir(input_tag_dir):
                raise FileNotFoundError(
                    f"Input tag directory not found: {input_tag_dir}")

        total = len(tag_dirs)
        all_output_files = []
        total_peaks = 0

        # Progress range: BAM mode starts at 40%, tag dir mode at 10%
        pct_start = 40 if (input_mode == "BAM files") else 10
        pct_range = 50 if (input_mode == "BAM files") else 80

        for idx, tag_dir in enumerate(tag_dirs):
            sample_name = os.path.basename(tag_dir.rstrip("/"))
            pct = int(pct_start + pct_range * idx / total)
            update_status(job_dir,
                          step=f"findPeaks: {sample_name} "
                               f"({idx+1}/{total})...",
                          progress_pct=pct)

            output_file = os.path.join(save_dir, f"{sample_name}.peaks.txt")
            cmd = build_command(tag_dir, output_file, input_tag_dir, opts)

            cmd_str = " ".join(cmd)
            logger.info(f"Running: {cmd_str}")

            result = subprocess.run(cmd, capture_output=True, text=True)
            logger.info(f"stdout: {result.stdout}")
            if result.stderr:
                logger.info(f"stderr: {result.stderr}")

            if result.returncode != 0:
                raise RuntimeError(
                    f"findPeaks failed for {sample_name}: "
                    f"{result.stderr[-2000:]}")

            if os.path.isfile(output_file):
                n_peaks = count_peaks(output_file)
                total_peaks += n_peaks
                all_output_files.append(output_file)
                logger.info(f"  {sample_name}: {n_peaks} peaks")
            else:
                logger.warning(f"  {sample_name}: output file not created")

        # Convert pos -> BED (bedtools requires BED format)
        update_status(job_dir, step="Converting to BED format...",
                      progress_pct=88)
        bed_files = []
        for fp in all_output_files:
            # .peaks.txt -> .bed
            base = fp
            for suffix in ('.txt', '.peaks'):
                if base.endswith(suffix):
                    base = base[:-len(suffix)]
            bed_path = base + '.bed'
            result = subprocess.run(
                f"pos2bed.pl {fp} > {bed_path}",
                shell=True, capture_output=True, text=True)
            if result.returncode == 0 and os.path.isfile(bed_path):
                bed_files.append(bed_path)
                logger.info(f"Converted to BED: {os.path.basename(bed_path)}")
            else:
                logger.warning(f"pos2bed.pl failed for {fp}, "
                               f"including pos file instead")
                bed_files.append(fp)

        # Blacklist filtering (on BED files)
        filtered_bed_files = []
        if bed_files and blacklist_path:
            bl_dir = os.path.join(save_dir, "blacklist_filtered")
            os.makedirs(bl_dir, exist_ok=True)
            update_status(job_dir,
                          step="Filtering blacklist regions...",
                          progress_pct=92)
            total_bl_removed = 0
            for fp in bed_files:
                fpath, removed = filter_blacklist_bed(
                    fp, blacklist_path, bl_dir, logger)
                total_bl_removed += removed
                if fpath:
                    filtered_bed_files.append(fpath)
            total_peaks = sum(count_peaks_bed(fp)
                              for fp in filtered_bed_files)
            logger.info(f"Blacklist filtering complete: "
                        f"{total_bl_removed} peaks removed total")

        # Use filtered files for ZIP if available, otherwise original BED
        zip_files = filtered_bed_files if filtered_bed_files else bed_files

        # Create ZIP (BED files)
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=95)
        zip_path = os.path.join(save_dir, "homer_peaks_results.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in zip_files:
                zf.write(fp, os.path.basename(fp))

        update_status(job_dir, status="done",
                      step=f"Complete: {total_peaks} peaks "
                           f"from {total} samples",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=all_output_files,
                      zip_path=zip_path,
                      total_peaks=total_peaks)
        logger.info(f"Done: {total_peaks} peaks -> {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 homer_peaks_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
