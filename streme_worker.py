#!/usr/bin/env python3
"""
streme_worker.py -- STREME (MEME Suite) background worker

Usage: python3 streme_worker.py /path/to/job_dir

config.json:
    input_file: "/path/to/peaks.bed" or "/path/to/sequences.fa"
    input_type: "bed" | "fasta"
    genome: "mm10" | "mm39" | "hg38"
    genome_fasta: "/path/to/genome.fa"
    control_file: null | "/path/to/control.bed" | "/path/to/control.fa"
    control_type: null | "bed" | "fasta"
    save_dir: "/path/to/output/"
    streme_opts: { ... }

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

STREME = "streme"
BEDTOOLS = "bedtools"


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


def preprocess_bed(input_bed, output_bed, center_size, max_peak_len,
                    use_summit, logger):
    """BED preprocessing: size filter + summit/center resize.

    Args:
        center_size: 0 = no resize. > 0 to resize to center +/- N bp.
        max_peak_len: 0 = no filter. > 0 to exclude peaks exceeding this length.
        use_summit: True = use narrowPeak col.10 as center.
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
            if max_peak_len > 0 and peak_len > max_peak_len:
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
    if max_peak_len > 0:
        desc_parts.append(f"filtered {n_filtered} by size (max {max_peak_len} bp)")
    if use_summit:
        desc_parts.append("summit-centered")
    if center_size > 0:
        desc_parts.append(f"resized to +/-{center_size} bp")
    logger.info(f"BED preprocessing: {n_before} -> {n_after} peaks "
                f"({', '.join(desc_parts) if desc_parts else 'no changes'})")
    return n_before, n_after


def bed_to_fasta(bed_file, genome_fasta, output_fasta, logger):
    """Convert BED to FASTA using bedtools getfasta."""
    cmd = [BEDTOOLS, "getfasta",
           "-fi", genome_fasta,
           "-bed", bed_file,
           "-fo", output_fasta]
    logger.info(f"BED->FASTA: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"bedtools getfasta failed (exit {result.returncode}): "
            f"{result.stderr[-2000:]}")
    logger.info(f"FASTA created: {output_fasta}")
    return output_fasta


def build_command(input_fasta, output_dir, control_fasta, opts):
    """Build STREME command."""
    cmd = [STREME, "--p", input_fasta, "--oc", output_dir]

    if control_fasta:
        cmd += ["--n", control_fasta]

    # Motif width
    minw = opts.get("minw", 8)
    if minw != 8:
        cmd += ["--minw", str(minw)]
    maxw = opts.get("maxw", 15)
    if maxw != 15:
        cmd += ["--maxw", str(maxw)]

    # Significance threshold
    thresh = opts.get("thresh", 0.05)
    if thresh != 0.05:
        cmd += ["--thresh", str(thresh)]

    # Use E-value
    if opts.get("evalue"):
        cmd.append("--evalue")

    # Number of motifs
    nmotifs = opts.get("nmotifs", 0)
    if nmotifs > 0:
        cmd += ["--nmotifs", str(nmotifs)]

    # Background order
    order = opts.get("order", 2)
    if order != 2:
        cmd += ["--order", str(order)]

    # Objective function
    objfun = opts.get("objfun", "de")
    if objfun != "de":
        cmd += ["--objfun", objfun]

    # Alignment
    align = opts.get("align", "center")
    if align != "center":
        cmd += ["--align", align]

    # Alphabet
    if opts.get("rna"):
        cmd.append("--rna")
    else:
        cmd.append("--dna")

    # Patience
    patience = opts.get("patience", 3)
    if patience != 3:
        cmd += ["--patience", str(patience)]

    # Evaluation seeds
    neval = opts.get("neval", 25)
    if neval != 25:
        cmd += ["--neval", str(neval)]

    # Refinement seeds
    nref = opts.get("nref", 4)
    if nref != 4:
        cmd += ["--nref", str(nref)]

    # Refinement iterations
    niter = opts.get("niter", 20)
    if niter != 20:
        cmd += ["--niter", str(niter)]

    # Random seed
    seed = opts.get("seed", 0)
    if seed != 0:
        cmd += ["--seed", str(seed)]

    # Hold-out fraction
    hofract = opts.get("hofract", 0.1)
    if hofract != 0.1:
        cmd += ["--hofract", str(hofract)]

    # Extra args
    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    return cmd


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("streme")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_file = config["input_file"]
        input_type = config.get("input_type", "bed")
        genome_fasta = config.get("genome_fasta", "")
        control_file = config.get("control_file")
        control_type = config.get("control_type")
        save_dir = config["save_dir"]
        opts = config.get("streme_opts", {})

        update_status(job_dir, status="processing",
                      step="Checking input files...",
                      started_at=now_iso(), progress_pct=5)

        # Verify files
        if not os.path.isfile(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")
        if control_file and not os.path.isfile(control_file):
            raise FileNotFoundError(f"Control file not found: {control_file}")

        os.makedirs(save_dir, exist_ok=True)

        # BED -> FASTA conversion (with optional preprocessing)
        input_fasta = input_file
        if input_type == "bed":
            if not genome_fasta or not os.path.isfile(genome_fasta):
                raise FileNotFoundError(
                    f"Genome FASTA not found: {genome_fasta}")

            center_size = config.get("center_size", 0)
            max_peak_len = config.get("max_peak_len", 0)
            use_summit = config.get("use_summit", False)
            bed_for_fasta = input_file

            if center_size > 0 or max_peak_len > 0 or use_summit:
                update_status(job_dir, step="Preprocessing BED file...",
                              progress_pct=8)
                processed_bed = os.path.join(save_dir, "processed_peaks.bed")
                n_before, n_after = preprocess_bed(
                    input_file, processed_bed,
                    center_size, max_peak_len, use_summit, logger)
                if n_after == 0:
                    raise RuntimeError(
                        f"No peaks remaining after preprocessing "
                        f"({n_before} peaks removed)")
                bed_for_fasta = processed_bed

            update_status(job_dir, step="Converting BED to FASTA...",
                          progress_pct=10)
            input_fasta = os.path.join(save_dir, "input_sequences.fa")
            bed_to_fasta(bed_for_fasta, genome_fasta, input_fasta, logger)

        control_fasta = control_file
        if control_file and control_type == "bed":
            if not genome_fasta or not os.path.isfile(genome_fasta):
                raise FileNotFoundError(
                    f"Genome FASTA not found: {genome_fasta}")
            update_status(job_dir, step="Converting control BED to FASTA...",
                          progress_pct=15)
            control_fasta = os.path.join(save_dir, "control_sequences.fa")
            bed_to_fasta(control_file, genome_fasta, control_fasta, logger)

        # STREME output directory
        streme_output_dir = os.path.join(save_dir, "streme_results")

        # Build and run command
        update_status(job_dir, step="Running STREME...", progress_pct=20)
        cmd = build_command(input_fasta, streme_output_dir,
                            control_fasta, opts)
        cmd_str = " ".join(cmd)
        logger.info(f"Running: {cmd_str}")

        result = subprocess.run(cmd, capture_output=True, text=True)
        logger.info(f"stdout: {result.stdout}")
        if result.stderr:
            logger.info(f"stderr: {result.stderr}")

        if result.returncode != 0:
            raise RuntimeError(
                f"STREME failed (exit {result.returncode}): "
                f"{result.stderr[-2000:]}")

        # Check results
        streme_html = os.path.join(streme_output_dir, "streme.html")
        streme_tsv = os.path.join(streme_output_dir, "streme.tsv")
        has_html = os.path.isfile(streme_html)
        has_tsv = os.path.isfile(streme_tsv)

        # Count motifs from TSV
        num_motifs = 0
        if has_tsv:
            with open(streme_tsv) as f:
                for line in f:
                    if not line.startswith('#') and line.strip():
                        num_motifs += 1
            # Subtract header line
            if num_motifs > 0:
                num_motifs -= 1

        if not has_html:
            logger.warning("No HTML results generated by STREME")

        # Collect output files
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=90)
        output_files = []
        if os.path.isdir(streme_output_dir):
            for root, dirs, files in os.walk(streme_output_dir):
                for fname in files:
                    fp = os.path.join(root, fname)
                    if os.path.getsize(fp) > 0:
                        output_files.append(fp)

        logger.info(f"Output files: {len(output_files)}")

        # Create ZIP
        zip_path = os.path.join(save_dir, "streme_results.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in output_files:
                arcname = os.path.relpath(fp, streme_output_dir)
                zf.write(fp, arcname)

        step_msg = f"Complete: {num_motifs} motifs found"
        if not has_html:
            step_msg = "Warning: No HTML results. Check log."

        update_status(job_dir, status="done",
                      step=step_msg,
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files,
                      zip_path=zip_path,
                      streme_output_dir=streme_output_dir,
                      has_html=has_html,
                      num_motifs=num_motifs)
        logger.info(f"Done -> {save_dir} ({num_motifs} motifs)")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 streme_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
