#!/usr/bin/env python3
"""
homer_quantification_worker.py -- Homer Quantification background worker

Usage: python3 homer_quantification_worker.py /path/to/job_dir

config.json:
    input_type: "homer" | "bam"
    peak_source: "file" | "tss" | "genebody"
    peak_file: "/path/to/peaks.txt" (when peak_source=="file")
    gene_list_file: "/path/to/genes.txt" | null (when peak_source=="tss")
    tag_dirs: ["/path/to/tag_dir1", ...]  (input_type=="homer")
    bam_files: ["/path/to/file1.bam", ...]  (input_type=="bam")
    genome: "mm10" | "mm39" | "hg38"
    analysis_mode: "histogram" | "heatmap" | "both"
    options: {
        size: 4000,
        bin_size: 25,
        fragLength: null | int,
        strand: "both" | "+" | "-",
        norm: "1e7" | "none" | "rlog",
        pc: false,
        nuc: false,
        di: false,
        histNorm: null,
        center_motif: false,
        extra_args: "",
    }
    motif_files: ["/path/to/motif1", ...]  (Homer mode only)
    save_dir: "/path/to/output/"
    threads: 4

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
import tempfile
import shutil
import re
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

# =====================================================================
#  Constants
# =====================================================================

GENOME_SIZES = {
    "mm10": 2652783500,
    "mm39": 2654621783,
    "hg38": 2913022398,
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


def generate_histogram_pdf(tsv_path, pdf_path, logger):
    """Generate PDF plot from histogram TSV."""
    try:
        df = pd.read_csv(tsv_path, sep="\t")
    except Exception as e:
        logger.warning(f"Failed to read histogram TSV: {e}")
        return False

    if df.empty or df.shape[1] < 2:
        logger.warning("Histogram TSV is empty or has insufficient columns")
        return False

    dist_col = df.columns[0]  # "Distance from center" or "Distance from start"
    sample_cols = [c for c in df.columns[1:] if "Tags" not in c]

    if not sample_cols:
        sample_cols = list(df.columns[1:])

    # Detect scale-regions mode from column name
    is_scale_regions = "start" in dist_col.lower()

    with PdfPages(pdf_path) as pdf:
        # All samples overlaid
        fig, ax = plt.subplots(figsize=(10, 6))
        for col in sample_cols:
            label = col.replace("Coverage ", "").replace("coverage ", "")
            ax.plot(df[dist_col], df[col], linewidth=1.2, label=label)
        if is_scale_regions:
            ax.set_xlabel("Position (bp, body scaled)")
            # Add start/end boundary lines
            ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
            max_dist = df[dist_col].max()
            if max_dist > 0:
                # Estimate body_length from data
                ax.axvline(x=max_dist * 0.55, color="gray",
                           linestyle="--", linewidth=0.5, alpha=0.5)
        else:
            ax.set_xlabel("Distance from center (bp)")
            ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_ylabel("Read density")
        ax.set_title("Tag Density Profile")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Individual sample plots (2 per page)
        if len(sample_cols) > 1:
            for i in range(0, len(sample_cols), 2):
                batch = sample_cols[i:i+2]
                fig, axes = plt.subplots(len(batch), 1,
                                         figsize=(10, 4 * len(batch)),
                                         squeeze=False)
                for j, col in enumerate(batch):
                    ax = axes[j, 0]
                    label = col.replace("Coverage ", "").replace("coverage ", "")
                    ax.plot(df[dist_col], df[col], linewidth=1.2, color=f"C{i+j}")
                    ax.fill_between(df[dist_col], df[col], alpha=0.2, color=f"C{i+j}")
                    ax.set_xlabel("Distance from center (bp)")
                    ax.set_ylabel("Read density")
                    ax.set_title(label)
                    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

    logger.info(f"Histogram PDF: {pdf_path}")
    return True


def run_cmd(cmd, logger, capture=True, stdout_file=None):
    """Run a command and log the output."""
    cmd_str = " ".join(str(c) for c in cmd)
    logger.info(f"Running: {cmd_str}")

    if stdout_file:
        with open(stdout_file, "w") as fout:
            result = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, text=True)
    elif capture:
        result = subprocess.run(cmd, capture_output=True, text=True)
    else:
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
#  Homer tag directory mode
# =====================================================================

def build_homer_histogram_cmd(config, ghist=False):
    """Build annotatePeaks.pl histogram/heatmap command."""
    opts = config.get("options", {})
    peak_source = config.get("peak_source", "file")
    genome = config["genome"]

    # Peak source: file / tss
    if peak_source == "tss":
        cmd = ["annotatePeaks.pl", "tss", genome]
        gene_list = config.get("gene_list_file")
        if gene_list:
            cmd += ["-list", gene_list]
    else:
        cmd = ["annotatePeaks.pl", config["peak_file"], genome]

    # Size
    size = opts.get("size", 4000)
    cmd += ["-size", str(size)]

    # Histogram bin
    bin_size = opts.get("bin_size", 25)
    cmd += ["-hist", str(bin_size)]

    # Heatmap mode
    if ghist:
        cmd.append("-ghist")

    # Tag directories
    for td in config["tag_dirs"]:
        cmd += ["-d", td]

    # Motif files
    for mf in config.get("motif_files", []):
        cmd += ["-m", mf]

    # Fragment length
    frag = opts.get("fragLength")
    if frag is not None:
        cmd += ["-fragLength", str(frag)]

    # Strand
    strand = opts.get("strand", "both")
    if strand != "both":
        cmd += ["-strand", strand]

    # Normalization
    norm = opts.get("norm", "1e7")
    if norm == "none":
        cmd.append("-noadj")
    elif norm == "rlog":
        cmd.append("-rlog")
    # Default (1e7) = Homer default normalization

    # Pseudo-count
    if opts.get("pc"):
        cmd.append("-pc")

    # Center on motif
    if opts.get("center_motif") and config.get("motif_files"):
        cmd.append("-center")

    # histNorm
    hist_norm = opts.get("histNorm")
    if hist_norm:
        cmd += ["-histNorm", str(hist_norm)]

    # Nucleotide content
    if opts.get("nuc"):
        cmd.append("-nuc")
    if opts.get("di"):
        cmd.append("-di")

    # Extra args
    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    return cmd


def run_homer_mode(config, job_dir, logger):
    """Generate histogram/heatmap using Homer tag directories."""
    save_dir = config["save_dir"]
    analysis_mode = config.get("analysis_mode", "histogram")
    output_files = []

    modes_to_run = []
    if analysis_mode in ("histogram", "both"):
        modes_to_run.append(("histogram", False))
    if analysis_mode in ("heatmap", "both"):
        modes_to_run.append(("heatmap", True))

    total_steps = len(modes_to_run)

    for step_idx, (mode_name, ghist) in enumerate(modes_to_run):
        pct = int(10 + 80 * step_idx / max(total_steps, 1))
        update_status(job_dir,
                      step=f"Running annotatePeaks.pl ({mode_name})...",
                      progress_pct=pct)

        cmd = build_homer_histogram_cmd(config, ghist=ghist)
        output_file = os.path.join(save_dir, f"{mode_name}.tsv")
        run_cmd(cmd, logger, stdout_file=output_file)

        if os.path.isfile(output_file) and os.path.getsize(output_file) > 0:
            output_files.append(output_file)
            logger.info(f"  {mode_name} output: {output_file}")
        else:
            logger.warning(f"  {mode_name}: output file empty or not created")

    return output_files


# =====================================================================
#  Homer makeMetaGeneProfile mode
# =====================================================================

def run_homer_metagene(config, job_dir, logger):
    """Generate gene body metaprofile using Homer makeMetaGeneProfile.pl."""
    save_dir = config["save_dir"]
    genome = config["genome"]
    opts = config.get("options", {})
    output_files = []

    update_status(job_dir,
                  step="Running makeMetaGeneProfile.pl...",
                  progress_pct=30)

    cmd = ["makeMetaGeneProfile.pl", config["peak_file"], genome]

    for td in config["tag_dirs"]:
        cmd += ["-d", td]

    size = opts.get("size", 4000)
    cmd += ["-size", str(size)]

    bin_size = opts.get("bin_size", 25)
    cmd += ["-hist", str(bin_size)]

    frag = opts.get("fragLength")
    if frag is not None:
        cmd += ["-fragLength", str(frag)]

    norm = opts.get("norm", "1e7")
    if norm == "none":
        cmd.append("-noadj")

    extra = opts.get("extra_args", "")
    if extra:
        cmd += extra.split()

    output_file = os.path.join(save_dir, "metagene.tsv")
    run_cmd(cmd, logger, stdout_file=output_file)

    if os.path.isfile(output_file) and os.path.getsize(output_file) > 0:
        output_files.append(output_file)

    return output_files


# =====================================================================
#  BAM mode (deepTools)
# =====================================================================

def strip_bed_header(peak_file, tmp_dir, logger):
    """Remove header lines from BED/peak file (for deepTools compatibility)."""
    with open(peak_file) as f:
        first_line = f.readline()

    # Check if first line is a header (non-BED content)
    fields = first_line.strip().split("\t")
    if len(fields) >= 3:
        try:
            int(fields[1])
            int(fields[2])
            return peak_file  # Already valid BED
        except ValueError:
            pass

    # Has header -- strip it
    clean_file = os.path.join(tmp_dir, "peaks_no_header.bed")
    with open(peak_file) as fin, open(clean_file, "w") as fout:
        for line in fin:
            if line.startswith("#") or line.startswith("track"):
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                try:
                    int(parts[1])
                    int(parts[2])
                    fout.write(line)
                except ValueError:
                    continue
    logger.info(f"Stripped header from peak file: {peak_file} -> {clean_file}")
    return clean_file


def run_bam_mode(config, job_dir, logger):
    """BAM -> deepTools -> Homer-compatible TSV."""
    save_dir = config["save_dir"]
    bam_files = config["bam_files"]
    peak_file = config["peak_file"]
    genome = config["genome"]
    opts = config.get("options", {})
    analysis_mode = config.get("analysis_mode", "histogram")
    threads = config.get("threads", 4)

    size = opts.get("size", 4000)
    half_size = size // 2
    bin_size = opts.get("bin_size", 25)
    genome_size = GENOME_SIZES.get(genome, 2700000000)
    ref_mode = opts.get("reference_mode", "reference-point")

    tmp_dir = tempfile.mkdtemp(prefix="hq_bam_", dir=save_dir)
    bigwig_files = []
    sample_names = []

    try:
        # Step 0: Strip header from peak/BED file if present
        peak_file = strip_bed_header(peak_file, tmp_dir, logger)

        # Step 1: BAM -> bigWig
        total_bam = len(bam_files)
        for i, bam in enumerate(bam_files):
            sample_name = os.path.splitext(os.path.basename(bam))[0]
            # Remove .sorted etc. suffixes for cleaner names
            sample_name = re.sub(r'\.(sorted|rmdup|filtered|dedup)$', '', sample_name)
            sample_names.append(sample_name)

            bw = os.path.join(tmp_dir, f"{sample_name}.bw")
            bigwig_files.append(bw)

            pct = int(10 + 30 * i / max(total_bam, 1))
            update_status(job_dir,
                          step=f"bamCoverage: {sample_name} ({i+1}/{total_bam})...",
                          progress_pct=pct)

            cmd = [
                "bamCoverage",
                "-b", bam,
                "-o", bw,
                "--normalizeUsing", "CPM",
                "--binSize", str(bin_size),
                "--effectiveGenomeSize", str(genome_size),
                "-p", str(threads),
            ]

            # Fragment length
            frag = opts.get("fragLength")
            if frag is not None:
                if frag == 0:
                    # ATAC/RNA: no extension
                    cmd += ["--extendReads"]
                else:
                    cmd += ["--extendReads", str(frag)]

            # Strand filtering
            strand = opts.get("strand", "both")
            if strand == "+":
                cmd += ["--filterRNAstrand", "forward"]
            elif strand == "-":
                cmd += ["--filterRNAstrand", "reverse"]

            run_cmd(cmd, logger)

        # Step 2: computeMatrix
        matrix_gz = os.path.join(tmp_dir, "matrix.mat.gz")
        matrix_tab = os.path.join(tmp_dir, "matrix.tab")

        if ref_mode == "scale-regions":
            # scale-regions: scale the entire peak region
            body_length = opts.get("body_length", 5000)
            upstream = opts.get("upstream", 2000)
            downstream = opts.get("downstream", 2000)

            update_status(job_dir,
                          step="computeMatrix scale-regions...",
                          progress_pct=50)

            cmd = [
                "computeMatrix", "scale-regions",
                "-S"] + bigwig_files + [
                "-R", peak_file,
                "--regionBodyLength", str(body_length),
                "-b", str(upstream),
                "-a", str(downstream),
                "--binSize", str(bin_size),
                "-o", matrix_gz,
                "--outFileNameMatrix", matrix_tab,
                "-p", str(threads),
                "--missingDataAsZero",
            ]

            run_cmd(cmd, logger)

            # Convert scale-regions matrix
            update_status(job_dir,
                          step="Converting to Homer TSV...",
                          progress_pct=75)

            output_files = convert_deeptools_scale_regions_to_homer(
                matrix_gz, save_dir, sample_names,
                upstream, body_length, downstream,
                bin_size, analysis_mode, logger)

        else:
            # reference-point (default)
            update_status(job_dir,
                          step="computeMatrix reference-point...",
                          progress_pct=50)

            cmd = [
                "computeMatrix", "reference-point",
                "-S"] + bigwig_files + [
                "-R", peak_file,
                "--referencePoint", "center",
                "-a", str(half_size),
                "-b", str(half_size),
                "--binSize", str(bin_size),
                "-o", matrix_gz,
                "--outFileNameMatrix", matrix_tab,
                "-p", str(threads),
                "--missingDataAsZero",
            ]

            run_cmd(cmd, logger)

            update_status(job_dir,
                          step="Converting to Homer TSV...",
                          progress_pct=75)

            output_files = convert_deeptools_to_homer(
                matrix_tab, matrix_gz, save_dir, sample_names,
                half_size, bin_size, analysis_mode, logger)

        return output_files

    finally:
        # Cleanup temp bigwigs
        shutil.rmtree(tmp_dir, ignore_errors=True)


def convert_deeptools_to_homer(matrix_tab, matrix_gz, save_dir, sample_names,
                                half_size, bin_size, analysis_mode, logger):
    """Convert deepTools matrix to Homer-compatible TSV.

    The .mat.gz contains region info (chr, start, end, name, score, strand)
    plus data columns. The .tab contains numeric data only.
    Peak IDs are extracted from .mat.gz.
    """
    import gzip

    output_files = []
    n_bins = (half_size * 2) // bin_size
    distances = np.arange(-half_size, half_size, bin_size)

    # Parse deepTools .mat.gz (contains region info + data)
    matrix_rows = []
    peak_ids = []
    with gzip.open(matrix_gz, 'rt') as f:
        for line in f:
            if line.startswith("@"):
                continue
            parts = line.strip().split("\t")
            if len(parts) <= 6:
                continue
            # Columns: chr, start, end, name, score, strand, val1, val2, ...
            name = parts[3]
            if name == "." or not name:
                peak_ids.append(f"{parts[0]}:{parts[1]}-{parts[2]}")
            else:
                peak_ids.append(name)
            vals = []
            for v in parts[6:]:
                try:
                    fv = float(v)
                    vals.append(0.0 if np.isnan(fv) else fv)
                except (ValueError, IndexError):
                    vals.append(0.0)
            matrix_rows.append(vals)

    if not matrix_rows:
        logger.warning("No data rows in deepTools matrix")
        return output_files

    # Normalize row lengths (some rows may have different column counts)
    n_samples = len(sample_names)
    expected_cols = n_bins * n_samples
    col_counts = [len(r) for r in matrix_rows]
    most_common_cols = max(set(col_counts), key=col_counts.count)
    target_cols = most_common_cols

    normalized_rows = []
    for row in matrix_rows:
        if len(row) == target_cols:
            normalized_rows.append(row)
        elif len(row) > target_cols:
            normalized_rows.append(row[:target_cols])
        else:
            normalized_rows.append(row + [0.0] * (target_cols - len(row)))

    matrix = np.array(normalized_rows, dtype=np.float64)

    # Adjust n_bins if needed
    actual_cols = matrix.shape[1]
    if actual_cols != expected_cols:
        logger.warning(f"Matrix cols {actual_cols} != expected {expected_cols} "
                       f"({n_samples} samples x {n_bins} bins). Adjusting n_bins.")
        n_bins = actual_cols // max(n_samples, 1)
        distances = np.arange(-half_size, -half_size + n_bins * bin_size, bin_size)[:n_bins]

    # Histogram mode: average across all peaks per bin
    if analysis_mode in ("histogram", "both"):
        hist_file = os.path.join(save_dir, "histogram.tsv")
        with open(hist_file, "w") as f:
            # Header
            header = ["Distance from center"]
            for sname in sample_names:
                header.append(f"Coverage {sname}")
            f.write("\t".join(header) + "\n")

            # Data rows
            for bin_idx in range(n_bins):
                row = [str(int(distances[bin_idx]))]
                for si in range(n_samples):
                    col_idx = si * n_bins + bin_idx
                    if col_idx < matrix.shape[1]:
                        avg = float(np.nanmean(matrix[:, col_idx]))
                    else:
                        avg = 0.0
                    row.append(f"{avg:.6f}")
                f.write("\t".join(row) + "\n")

        output_files.append(hist_file)
        logger.info(f"Histogram TSV: {hist_file}")

    # Heatmap mode: per-peak matrix
    if analysis_mode in ("heatmap", "both"):
        heatmap_file = os.path.join(save_dir, "heatmap.tsv")
        with open(heatmap_file, "w") as f:
            # Header: PeakID, then dist|sample columns
            header = ["PeakID"]
            for si, sname in enumerate(sample_names):
                for bin_idx in range(n_bins):
                    header.append(f"{int(distances[bin_idx])}|{sname}")
            f.write("\t".join(header) + "\n")

            # Data rows
            for peak_idx in range(matrix.shape[0]):
                pid = peak_ids[peak_idx] if peak_idx < len(peak_ids) else f"peak{peak_idx+1}"
                row = [pid]
                for col_idx in range(matrix.shape[1]):
                    row.append(f"{matrix[peak_idx, col_idx]:.6f}")
                f.write("\t".join(row) + "\n")

        output_files.append(heatmap_file)
        logger.info(f"Heatmap TSV: {heatmap_file}")

    return output_files


def convert_deeptools_scale_regions_to_homer(matrix_gz, save_dir, sample_names,
                                              upstream, body_length, downstream,
                                              bin_size, analysis_mode, logger):
    """Convert deepTools scale-regions matrix to Homer-compatible TSV.

    Distance axis for scale-regions:
      -upstream ~ 0 (upstream)
      0 ~ body_length (scaled peak region)
      body_length ~ body_length+downstream (downstream)
    """
    import gzip

    output_files = []
    total_length = upstream + body_length + downstream
    n_bins = total_length // bin_size

    # Distance axis: from -upstream to body_length+downstream
    distances = np.arange(-upstream, body_length + downstream, bin_size)[:n_bins]

    # Parse deepTools .mat.gz
    matrix_rows = []
    peak_ids = []
    with gzip.open(matrix_gz, 'rt') as f:
        for line in f:
            if line.startswith("@"):
                continue
            parts = line.strip().split("\t")
            if len(parts) <= 6:
                continue
            name = parts[3]
            if name == "." or not name:
                peak_ids.append(f"{parts[0]}:{parts[1]}-{parts[2]}")
            else:
                peak_ids.append(name)
            vals = []
            for v in parts[6:]:
                try:
                    fv = float(v)
                    vals.append(0.0 if np.isnan(fv) else fv)
                except (ValueError, IndexError):
                    vals.append(0.0)
            matrix_rows.append(vals)

    if not matrix_rows:
        logger.warning("No data rows in deepTools matrix")
        return output_files

    # Normalize row lengths
    n_samples = len(sample_names)
    expected_cols = n_bins * n_samples
    col_counts = [len(r) for r in matrix_rows]
    most_common_cols = max(set(col_counts), key=col_counts.count)
    target_cols = most_common_cols

    normalized_rows = []
    for row in matrix_rows:
        if len(row) == target_cols:
            normalized_rows.append(row)
        elif len(row) > target_cols:
            normalized_rows.append(row[:target_cols])
        else:
            normalized_rows.append(row + [0.0] * (target_cols - len(row)))

    matrix = np.array(normalized_rows, dtype=np.float64)

    actual_cols = matrix.shape[1]
    if actual_cols != expected_cols:
        logger.warning(f"Matrix cols {actual_cols} != expected {expected_cols}. Adjusting.")
        n_bins = actual_cols // max(n_samples, 1)
        distances = np.arange(-upstream, -upstream + n_bins * bin_size, bin_size)[:n_bins]

    # Histogram mode
    if analysis_mode in ("histogram", "both"):
        hist_file = os.path.join(save_dir, "histogram.tsv")
        with open(hist_file, "w") as f:
            header = ["Distance from start"]
            for sname in sample_names:
                header.append(f"Coverage {sname}")
            f.write("\t".join(header) + "\n")

            for bin_idx in range(n_bins):
                row = [str(int(distances[bin_idx]))]
                for si in range(n_samples):
                    col_idx = si * n_bins + bin_idx
                    if col_idx < matrix.shape[1]:
                        avg = float(np.nanmean(matrix[:, col_idx]))
                    else:
                        avg = 0.0
                    row.append(f"{avg:.6f}")
                f.write("\t".join(row) + "\n")

        output_files.append(hist_file)
        logger.info(f"Histogram TSV (scale-regions): {hist_file}")

    # Heatmap mode
    if analysis_mode in ("heatmap", "both"):
        heatmap_file = os.path.join(save_dir, "heatmap.tsv")
        with open(heatmap_file, "w") as f:
            header = ["PeakID"]
            for si, sname in enumerate(sample_names):
                for bin_idx in range(n_bins):
                    header.append(f"{int(distances[bin_idx])}|{sname}")
            f.write("\t".join(header) + "\n")

            for peak_idx in range(matrix.shape[0]):
                pid = peak_ids[peak_idx] if peak_idx < len(peak_ids) else f"peak{peak_idx+1}"
                row = [pid]
                for col_idx in range(matrix.shape[1]):
                    row.append(f"{matrix[peak_idx, col_idx]:.6f}")
                f.write("\t".join(row) + "\n")

        output_files.append(heatmap_file)
        logger.info(f"Heatmap TSV (scale-regions): {heatmap_file}")

    return output_files


# =====================================================================
#  Main
# =====================================================================

def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("homer_quant")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_type = config["input_type"]
        save_dir = config["save_dir"]
        peak_source = config.get("peak_source", "file")

        update_status(job_dir, status="processing",
                      step="Validating inputs...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)

        # Validate peak file (if file mode)
        if peak_source == "file":
            pf = config.get("peak_file")
            if not pf or not os.path.isfile(pf):
                raise FileNotFoundError(f"Peak file not found: {pf}")

        # Run appropriate mode
        if input_type == "homer":
            # Validate tag directories
            for td in config.get("tag_dirs", []):
                if not os.path.isdir(td):
                    raise FileNotFoundError(f"Tag directory not found: {td}")
                if not os.path.isfile(os.path.join(td, "tagInfo.txt")):
                    raise FileNotFoundError(
                        f"Not a valid Homer tag directory: {td}")

            if peak_source == "genebody":
                output_files = run_homer_metagene(config, job_dir, logger)
            else:
                output_files = run_homer_mode(config, job_dir, logger)

        elif input_type == "bam":
            # Validate BAM files
            for bam in config.get("bam_files", []):
                if not os.path.isfile(bam):
                    raise FileNotFoundError(f"BAM file not found: {bam}")

            output_files = run_bam_mode(config, job_dir, logger)

        else:
            raise ValueError(f"Unknown input_type: {input_type}")

        # Generate histogram PDF
        hist_tsv = os.path.join(save_dir, "histogram.tsv")
        pdf_path = os.path.join(save_dir, "histogram.pdf")
        if os.path.isfile(hist_tsv):
            update_status(job_dir, step="Generating histogram PDF...",
                          progress_pct=90)
            if generate_histogram_pdf(hist_tsv, pdf_path, logger):
                output_files.append(pdf_path)

        # Create ZIP
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=95)
        zip_path = os.path.join(save_dir, "homer_quant_results.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for fp in output_files:
                zf.write(fp, os.path.basename(fp))

        update_status(job_dir, status="done",
                      step=f"Complete: {len(output_files)} output files",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files,
                      zip_path=zip_path)
        logger.info(f"Done: {len(output_files)} files -> {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 homer_quantification_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
