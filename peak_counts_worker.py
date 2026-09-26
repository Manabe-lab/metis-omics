#!/usr/bin/env python3
"""
peak_counts_worker.py -- Peak counts with featureCounts

CUT&RUN: greenlist normalization + peak counts (DESeq2 size factors)
ChIP-seq: peak counts + DESeq2 size factors from peak counts

Usage: python3 peak_counts_worker.py /path/to/job_dir

config.json:
    assay_type: "cutnrun" | "chipseq"
    bam_files: ["/path/to/file.bam", ...]
    peak_file: "/path/to/peaks.bed"
    genome: "mm10" | "mm39" | "hg38"   (CUT&RUN only, for greenlist)
    save_dir: "/path/to/output/"
    featurecounts_opts: {
        "allow_multi_overlap": true,   # -O
        "frac_overlap": 0.2,           # --fracOverlap
        "count_read_pairs": true,      # --countReadPairs (PE only)
        "threads": 16,                 # -T
        "extra_args": ""               # additional args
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
import zipfile
import numpy as np
import pandas as pd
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


def detect_paired_end(bam_file, logger):
    """Auto-detect PE/SE from BAM file."""
    cmd = f"samtools view -c -f 1 {bam_file}"
    logger.info(f"Detecting PE/SE: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"samtools failed, assuming PE: {result.stderr}")
        return True
    count = int(result.stdout.strip())
    is_pe = count > 0
    logger.info(f"{os.path.basename(bam_file)}: {'PE' if is_pe else 'SE'} "
                f"(paired reads: {count})")
    return is_pe


def index_bam(bam_file, logger):
    """samtools index"""
    bai_path1 = bam_file + '.bai'
    bai_path2 = os.path.splitext(bam_file)[0] + '.bai'
    if os.path.exists(bai_path1) or os.path.exists(bai_path2):
        logger.info(f"Index exists: {bam_file}")
        return True
    cmd = f"samtools index {bam_file}"
    logger.info(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Index failed: {result.stderr}")
        return False
    return True


def bed_to_saf(bed_file, saf_file, logger):
    """Convert BED to SAF format (0-based)."""
    logger.info(f"Converting BED -> SAF: {bed_file} -> {saf_file}")
    with open(bed_file) as fin, open(saf_file, 'w') as fout:
        fout.write("GeneID\tChr\tStart\tEnd\tStrand\n")
        for line in fin:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('track'):
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            chrom, start, end = parts[0], parts[1], parts[2]
            gene_id = f"{chrom}_{start}_{end}"
            fout.write(f"{gene_id}\t{chrom}\t{start}\t{end}\t.\n")
    logger.info(f"SAF created: {saf_file}")


def run_featurecounts(bam_files, saf_file, output_file, is_paired,
                      fc_opts, logger):
    """Run featureCounts for read counting."""
    threads = fc_opts.get("threads", 16)
    allow_multi = fc_opts.get("allow_multi_overlap", True)
    frac_overlap = fc_opts.get("frac_overlap", 0.2)
    count_read_pairs = fc_opts.get("count_read_pairs", True)
    extra_args = fc_opts.get("extra_args", "")

    cmd_parts = ["featureCounts", "-F", "SAF", "-a", saf_file,
                 "-T", str(threads), "-o", output_file]

    if is_paired:
        cmd_parts.append("-p")
        if count_read_pairs:
            cmd_parts.append("--countReadPairs")

    if allow_multi:
        cmd_parts.append("-O")

    if frac_overlap > 0:
        cmd_parts.extend(["--fracOverlap", str(frac_overlap)])

    if extra_args:
        cmd_parts.extend(extra_args.split())

    cmd_parts.extend(bam_files)

    cmd = " ".join(cmd_parts)
    logger.info(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(f"featureCounts failed: {result.stderr}")

    if not os.path.exists(output_file):
        raise FileNotFoundError(f"Output not created: {output_file}")

    # Parse featureCounts output -> simple counts matrix
    quant_file = output_file + ".counts.tsv"
    df = pd.read_csv(output_file, sep='\t', comment='#')
    # Columns: Geneid, Chr, Start, End, Strand, Length, bam1, bam2, ...
    count_cols = df.columns[6:]
    # Use BAM basename (without .bam) as sample name
    sample_names = [os.path.splitext(os.path.basename(c))[0] for c in count_cols]
    out_df = df[['Geneid']].copy()
    out_df.columns = ['Chr_Start_End']
    for orig, name in zip(count_cols, sample_names):
        out_df[name] = df[orig]
    out_df.to_csv(quant_file, sep='\t', index=False)
    logger.info(f"Counts matrix: {quant_file} "
                f"({len(out_df)} regions x {len(sample_names)} samples)")
    return quant_file


def calculate_normalization_factors(input_file, output_file, logger,
                                    source_label=""):
    """DESeq2 style size factors (median-of-ratios).

    Follows DESeq2::estimateSizeFactors:
    1. Compute geometric mean per row (region)
    2. Exclude rows where geometric mean is 0 (any sample has 0 counts)
    3. Divide each count by its row geometric mean
    4. Size factor = median of ratios per sample
    """
    counts = pd.read_csv(input_file, sep='\t', index_col=0)

    # DESeq2 R implementation:
    #   loggeomeans <- rowMeans(log(counts))   # -Inf if any 0
    #   filter: is.finite(loggeomeans)         # exclude rows with any 0
    # Equivalent: keep only rows where ALL samples have counts > 0
    valid = (counts > 0).all(axis=1)
    log_counts = np.log(counts.loc[valid])
    log_geo_means = log_counts.mean(axis=1)
    src = f" ({source_label})" if source_label else ""
    logger.info(f"Size factor calculation{src}: {valid.sum()}/{len(valid)} "
                f"regions with non-zero counts in all samples")

    if valid.sum() == 0:
        logger.warning("No regions with non-zero counts in all samples. "
                        "Using total count ratio as fallback.")
        total = counts.sum()
        ref = total.iloc[0]
        size_factors = total / ref
    else:
        log_ratios = log_counts.sub(log_geo_means, axis=0)
        size_factors = np.exp(log_ratios.median(axis=0))

    sf_df = pd.DataFrame({'SF': size_factors, 'normalizer': 1 / size_factors})
    sf_df.to_csv(output_file, sep='\t', index=True, index_label='sample')
    logger.info(f"Size factors:\n{sf_df}")
    return True


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("peak_counts")
    logger.info(f"Worker started: {job_dir}")

    _streamlit_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        assay_type = config.get("assay_type", "cutnrun")
        bam_files = config["bam_files"]
        peak_file = config["peak_file"]
        save_dir = config["save_dir"]
        fc_opts = config.get("featurecounts_opts", {})

        logger.info(f"Assay type: {assay_type}")

        update_status(job_dir, status="processing",
                      step="Checking BAM files...",
                      started_at=now_iso(), progress_pct=5)

        os.makedirs(save_dir, exist_ok=True)

        # Verify files
        for fp in bam_files:
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"BAM not found: {fp}")
        if not os.path.isfile(peak_file):
            raise FileNotFoundError(f"Peak file not found: {peak_file}")

        # Auto-detect PE/SE from first BAM
        is_paired = detect_paired_end(bam_files[0], logger)
        logger.info(f"Read type: {'Paired-end' if is_paired else 'Single-end'}")

        # Index BAM files
        update_status(job_dir, step="Indexing BAM files...", progress_pct=10)
        for bam in bam_files:
            if not index_bam(bam, logger):
                raise RuntimeError(f"Failed to index: {bam}")

        # Convert BED -> SAF
        update_status(job_dir, step="Converting peak file to SAF...",
                      progress_pct=15)
        peak_saf = os.path.join(save_dir, "peaks.saf")
        bed_to_saf(peak_file, peak_saf, logger)

        # --- CUT&RUN: greenlist normalization ---
        glist_quant = None
        if assay_type == "cutnrun":
            genome = config["genome"]
            greenlist_bed = os.path.join(
                _streamlit_dir, "db", "blacklist",
                f"{genome}_CUTnRUN_greenlist.v1.bed")
            if not os.path.isfile(greenlist_bed):
                raise FileNotFoundError(
                    f"Greenlist not found: {greenlist_bed}")

            greenlist_saf = os.path.join(save_dir, "greenlist.saf")
            bed_to_saf(greenlist_bed, greenlist_saf, logger)

            update_status(job_dir, step="featureCounts: greenlist...",
                          progress_pct=20)
            glist_raw = os.path.join(save_dir,
                                     "greenlist_featureCounts.tsv")
            glist_quant = run_featurecounts(
                bam_files, greenlist_saf, glist_raw,
                is_paired, fc_opts, logger)

        # Peak counts
        pct_peak = 30 if assay_type == "cutnrun" else 20
        update_status(job_dir, step="featureCounts: peaks...",
                      progress_pct=pct_peak)
        peak_raw = os.path.join(save_dir, "peaks_featureCounts.tsv")
        peak_quant = run_featurecounts(
            bam_files, peak_saf, peak_raw, is_paired, fc_opts, logger)

        # Size factors
        update_status(job_dir, step="Calculating size factors...",
                      progress_pct=80)
        sf_file = os.path.join(save_dir, "size_factors.tsv")

        if assay_type == "cutnrun":
            # Size factors from greenlist counts
            calculate_normalization_factors(
                glist_quant, sf_file, logger,
                source_label="greenlist")
        else:
            # ChIP-seq: size factors from peak counts
            calculate_normalization_factors(
                peak_quant, sf_file, logger,
                source_label="peak counts")

        # Create ZIP
        zip_path = os.path.join(save_dir, "peak_counts_results.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.write(peak_quant, "peak_counts.tsv")
            if glist_quant:
                zf.write(glist_quant, "greenlist_counts.tsv")
            zf.write(sf_file, "size_factors.tsv")

        output_files = [peak_quant, sf_file]
        if glist_quant:
            output_files.insert(1, glist_quant)

        update_status(job_dir, status="done",
                      step=f"Complete ({assay_type.upper()}, "
                           f"{'PE' if is_paired else 'SE'})",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files,
                      zip_path=zip_path,
                      is_paired=is_paired,
                      assay_type=assay_type)
        logger.info(f"Done -> {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 peak_counts_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
