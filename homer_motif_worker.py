#!/usr/bin/env python3
"""
homer_motif_worker.py -- Homer findMotifsGenome.pl background worker

Usage: python3 homer_motif_worker.py /path/to/job_dir

config.json:
    peak_file: "/path/to/peaks.bed"
    genome: "mm10" | "mm39" | "hg38"
    bg_file: null | "/path/to/bg.bed"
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


def build_command(peak_file, genome, output_dir, bg_file, opts):
    """Build findMotifsGenome.pl command."""
    cmd = ["findMotifsGenome.pl", peak_file, genome, output_dir]

    # Basic options
    len_val = opts.get("len", "8,10,12")
    if len_val != "8,10,12":
        cmd += ["-len", len_val]

    size_val = str(opts.get("size", "200"))
    if size_val != "200":
        cmd += ["-size", size_val]

    S_val = opts.get("S", 25)
    if S_val != 25:
        cmd += ["-S", str(S_val)]

    mis_val = opts.get("mis", 2)
    if mis_val != 2:
        cmd += ["-mis", str(mis_val)]

    p_val = opts.get("p", 4)
    cmd += ["-p", str(p_val)]

    if opts.get("mask"):
        cmd.append("-mask")
    if opts.get("norevopp"):
        cmd.append("-norevopp")
    if opts.get("nomotif"):
        cmd.append("-nomotif")
    if opts.get("rna"):
        cmd.append("-rna")

    # Known motif options
    known_db = opts.get("known_db")
    if known_db:
        cmd += ["-mknown", known_db]
    else:
        mset = opts.get("mset", "auto")
        if mset != "auto":
            cmd += ["-mset", mset]
    if opts.get("noknown"):
        cmd.append("-noknown")
    if opts.get("nocheck"):
        cmd.append("-nocheck")
    if opts.get("bits"):
        cmd.append("-bits")

    # Normalization
    norm = opts.get("norm", "gc")
    if norm == "cpg":
        cmd.append("-cpg")
    elif norm == "noweight":
        cmd.append("-noweight")

    # Background
    if bg_file:
        cmd += ["-bg", bg_file]
        if opts.get("chopify"):
            cmd.append("-chopify")
    elif opts.get("useNewBg"):
        cmd.append("-useNewBg")

    # Advanced options
    if opts.get("h"):
        cmd.append("-h")

    N_val = opts.get("N")
    if N_val:
        cmd += ["-N", str(N_val)]

    local_val = opts.get("local", 0)
    if local_val > 0:
        cmd += ["-local", str(local_val)]

    redundant_val = opts.get("redundant")
    if redundant_val is not None:
        cmd += ["-redundant", str(redundant_val)]

    fdr_val = opts.get("fdr", 0)
    if fdr_val > 0:
        cmd += ["-fdr", str(fdr_val)]

    nlen_val = opts.get("nlen", 3)
    if nlen_val != 3:
        cmd += ["-nlen", str(nlen_val)]

    cache_val = opts.get("cache", 500)
    if cache_val != 500:
        cmd += ["-cache", str(cache_val)]

    minlp_val = opts.get("minlp", -10)
    if minlp_val != -10:
        cmd += ["-minlp", str(minlp_val)]

    if opts.get("dumpFasta"):
        cmd.append("-dumpFasta")

    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    return cmd


def preprocess_bed(input_bed, output_bed, max_len, use_summit, center_size, logger):
    """BED preprocessing: size filter + summit/center resize.

    Args:
        max_len: 0 = no filter. > 0 to exclude peaks exceeding this length.
        use_summit: True = use narrowPeak column 10 as center.
        center_size: 0 = no resize. > 0 to resize to center +/- N bp.
    """
    n_before = 0
    n_filtered = 0
    n_after = 0
    with open(input_bed) as fin, open(output_bed, "w") as fout:
        for line in fin:
            if line.startswith("#") or line.startswith("track") or not line.strip():
                fout.write(line)
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                fout.write(line)
                continue
            try:
                start = int(fields[1])
                end = int(fields[2])
            except ValueError:
                fout.write(line)  # header line
                continue
            n_before += 1
            peak_len = end - start
            # Size filter
            if max_len > 0 and peak_len > max_len:
                n_filtered += 1
                continue
            # Determine center point
            if use_summit and len(fields) >= 10:
                try:
                    summit_offset = int(fields[9])
                    center = start + summit_offset
                except (ValueError, IndexError):
                    center = (start + end) // 2
            else:
                center = (start + end) // 2
            # Resize around center
            if center_size > 0:
                new_start = max(0, center - center_size)
                new_end = center + center_size
                fields[1] = str(new_start)
                fields[2] = str(new_end)
            fout.write("\t".join(fields) + "\n")
            n_after += 1
    desc_parts = []
    if max_len > 0:
        desc_parts.append(f"filtered {n_filtered} by size (max {max_len} bp)")
    if use_summit:
        desc_parts.append("summit-centered")
    if center_size > 0:
        desc_parts.append(f"resized to +/-{center_size} bp")
    logger.info(f"BED preprocessing: {n_before} -> {n_after} peaks "
                f"({', '.join(desc_parts) if desc_parts else 'no changes'})")
    return n_before, n_after


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("homer_motif")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        peak_file = config["peak_file"]
        genome = config["genome"]
        bg_file = config.get("bg_file")
        save_dir = config["save_dir"]
        opts = config.get("homer_opts", {})

        update_status(job_dir, status="processing",
                      step="Checking input files...",
                      started_at=now_iso(), progress_pct=5)

        # Verify files
        if not os.path.isfile(peak_file):
            raise FileNotFoundError(f"Peak file not found: {peak_file}")
        if bg_file and not os.path.isfile(bg_file):
            raise FileNotFoundError(f"Background file not found: {bg_file}")

        os.makedirs(save_dir, exist_ok=True)

        # Homer doesn't recognize .broadPeak/.narrowPeak extensions
        # Symlink to .bed if needed
        _converted = []
        if peak_file.endswith(('.broadPeak', '.narrowPeak')):
            bed_link = os.path.join(save_dir,
                                    os.path.basename(peak_file) + ".bed")
            if os.path.exists(bed_link):
                os.remove(bed_link)
            os.symlink(os.path.abspath(peak_file), bed_link)
            peak_file = bed_link
            _converted.append(bed_link)
            logger.info(f"Symlinked to .bed for Homer: {bed_link}")
        if bg_file and bg_file.endswith(('.broadPeak', '.narrowPeak')):
            bg_link = os.path.join(save_dir,
                                   os.path.basename(bg_file) + ".bed")
            if os.path.exists(bg_link):
                os.remove(bg_link)
            os.symlink(os.path.abspath(bg_file), bg_link)
            bg_file = bg_link
            _converted.append(bg_link)

        # Peak preprocessing (size filter + summit/center resize)
        max_peak_len = opts.get("max_peak_len", 0)
        use_summit = opts.get("use_summit", False)
        size_option = opts.get("size_option", "given")
        # Summit mode: size_val contains +/- N bp
        center_size = int(opts.get("size", 0)) if (use_summit and size_option == "summit") else 0

        if max_peak_len > 0 or use_summit:
            update_status(job_dir, step="Preprocessing peaks...",
                          progress_pct=8)
            filtered_bed = os.path.join(save_dir, "filtered_peaks.bed")
            n_before, n_after = preprocess_bed(
                peak_file, filtered_bed,
                max_peak_len, use_summit, center_size, logger)
            if n_after == 0:
                raise RuntimeError(
                    f"No peaks remaining after preprocessing "
                    f"({n_before} peaks removed)")
            peak_file = filtered_bed
            # Summit-resized -> pass -size given to Homer
            if use_summit and center_size > 0:
                opts["size"] = "given"

        # Homer output goes into a subdirectory
        homer_output_dir = os.path.join(save_dir, "homer_results")

        # Build and run command
        update_status(job_dir, step="Running findMotifsGenome.pl...",
                      progress_pct=10)
        cmd = build_command(peak_file, genome, homer_output_dir,
                            bg_file, opts)
        cmd_str = " ".join(cmd)
        logger.info(f"Running: {cmd_str}")

        result = subprocess.run(cmd, capture_output=True, text=True)
        logger.info(f"stdout: {result.stdout}")
        if result.stderr:
            logger.info(f"stderr: {result.stderr}")

        if result.returncode != 0:
            raise RuntimeError(
                f"findMotifsGenome.pl failed (exit {result.returncode}): "
                f"{result.stderr[-2000:]}")

        # Check for known/de novo results
        known_html = os.path.join(homer_output_dir, "knownResults.html")
        denovo_html = os.path.join(homer_output_dir, "homerResults.html")
        has_known = os.path.isfile(known_html)
        has_denovo = os.path.isfile(denovo_html)

        if not has_known and not has_denovo:
            # Homer completed but didn't produce HTML results
            logger.warning("No HTML results generated by Homer")
            logger.warning("This may indicate insufficient peaks or "
                           "motif finding failure")
            # Check stderr for clues
            if result.stderr:
                logger.warning(f"Homer stderr: {result.stderr[-2000:]}")

        # Collect output files (skip empty files and tmp files)
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=90)
        output_files = []
        for root, dirs, files in os.walk(homer_output_dir):
            for fname in files:
                fp = os.path.join(root, fname)
                size = os.path.getsize(fp)
                if size > 0 and not fname.endswith('.tmp'):
                    output_files.append(fp)

        logger.info(f"Output files: {len(output_files)}")

        # Create ZIP
        peak_stem = os.path.splitext(os.path.basename(peak_file))[0]
        zip_name = f"homer_motif_{peak_stem}.zip"
        zip_path = os.path.join(save_dir, zip_name)
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in output_files:
                arcname = os.path.relpath(fp, homer_output_dir)
                zf.write(fp, arcname)

        step_msg = "Complete"
        if has_known and has_denovo:
            step_msg = "Complete (de novo + known motifs)"
        elif has_known:
            step_msg = "Complete (known motifs only)"
        elif has_denovo:
            step_msg = "Complete (de novo motifs only)"
        else:
            step_msg = ("Warning: No HTML results generated. "
                        "Check log for details.")

        update_status(job_dir, status="done",
                      step=step_msg,
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files,
                      zip_path=zip_path,
                      homer_output_dir=homer_output_dir,
                      has_known_html=has_known,
                      has_denovo_html=has_denovo)
        logger.info(f"Done -> {save_dir} "
                    f"(known={has_known}, denovo={has_denovo})")

        # Cleanup symlinks
        for lnk in _converted:
            try:
                os.remove(lnk)
            except Exception:
                pass

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 homer_motif_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
