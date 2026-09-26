#!/usr/bin/env python3
"""
diff_peaks_replicated_worker.py -- Differential Binding (with replicates) worker

Usage: python3 diff_peaks_replicated_worker.py /path/to/job_dir

2 modes:
  1. csaw       -- sliding window + edgeR QL (Lun & Smyth 2016)
  2. manorm2    -- MAnorm2 ChIP-seq normalization + group comparison (Tu et al. 2021)

Input: BAM files + group assignments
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
    return datetime.now().isoformat(timespec="seconds")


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


def create_zip(output_dir, zip_name, logger):
    zip_path = os.path.join(output_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in os.listdir(output_dir):
            fp = os.path.join(output_dir, fname)
            if os.path.isfile(fp) and fp != zip_path:
                zf.write(fp, fname)
    logger.info(f"ZIP created: {zip_path}")
    return zip_path


def write_r_script(script_path, r_code):
    with open(script_path, "w") as f:
        f.write(r_code)


def run_rscript(script_path, logger, description="Rscript"):
    """Run an R script via Rscript command."""
    cmd = ["Rscript", "--vanilla", script_path]
    logger.info(f"Running {description}: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(f"R stdout:\n{result.stdout[-5000:]}")
    if result.stderr:
        logger.info(f"R stderr:\n{result.stderr[-3000:]}")
    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed (rc={result.returncode}):\n{result.stderr[-2000:]}"
        )
    return result


# =========================================================================
#  Mode 1: csaw (sliding window + edgeR QL)
# =========================================================================


def run_csaw(config, job_dir, logger):
    save_dir = config["save_dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    bam_files = config["bam_files"]  # list of paths
    groups = config["groups"]  # list of group labels (same order as bam_files)
    sample_names = config.get("sample_names", [os.path.basename(b).replace(".bam", "") for b in bam_files])

    # Parameters
    window_width = config.get("window_width", 150)
    window_spacing = config.get("window_spacing", 50)
    filter_count = config.get("filter_count", 20)
    fdr_threshold = config.get("fdr_threshold", 0.05)
    merge_tol = config.get("merge_tol", 500)
    norm_method = config.get("norm_method", "TMM")  # TMM, loess, or none
    pe_mode = config.get("pe_mode", "both")  # "both" for PE, "none" for SE
    blacklist_path = config.get("blacklist_path")

    # Build R script
    update_status(job_dir, step="Running csaw analysis...", progress_pct=10)

    bam_vec = 'c(' + ', '.join(f'"{b}"' for b in bam_files) + ')'
    group_vec = 'c(' + ', '.join(f'"{g}"' for g in groups) + ')'
    name_vec = 'c(' + ', '.join(f'"{n}"' for n in sample_names) + ')'

    r_code = f'''
suppressMessages({{
    library(csaw)
    library(edgeR)
    library(GenomicRanges)
}})

# --- Input ---
bam.files <- {bam_vec}
groups <- factor({group_vec})
sample.names <- {name_vec}

cat("BAM files:", bam.files, "\\n")
cat("Groups:", as.character(groups), "\\n")

# --- Read parameters ---
pe <- "{pe_mode}"
param <- readParam(pe=pe)
'''

    if blacklist_path and os.path.isfile(blacklist_path):
        r_code += f'''
# Blacklist
bl <- import("{blacklist_path}")
param <- readParam(pe=pe, discard=bl)
'''

    r_code += f'''
# --- Count windows ---
cat("Counting reads in sliding windows...\\n")
data <- windowCounts(bam.files, width={window_width}, spacing={window_spacing},
                     param=param)

# --- Filter low-abundance windows ---
cat("Filtering low-abundance windows...\\n")
abundances <- aveLogCPM(asDGEList(data))
keep <- abundances > aveLogCPM({filter_count}, lib.size=mean(data$totals))
data.filt <- data[keep,]
cat("Windows retained:", sum(keep), "out of", length(keep), "\\n")

# --- Normalization ---
cat("Normalizing ({norm_method})...\\n")
'''

    if norm_method == "TMM":
        r_code += '''
# TMM on large bins for composition bias
binned <- windowCounts(bam.files, bin=TRUE, width=10000, param=param)
data.filt <- normFactors(binned, se.out=data.filt)
'''
    elif norm_method == "loess":
        r_code += '''
data.filt <- normOffsets(data.filt, type="loess")
'''
    # else: no normalization (library size only)

    r_code += f'''
# --- Design matrix ---
design <- model.matrix(~0 + groups)
colnames(design) <- levels(groups)
cat("Design matrix:\\n")
print(design)

# --- edgeR QL pipeline ---
cat("Running edgeR QL pipeline...\\n")
y <- asDGEList(data.filt)
y <- estimateDisp(y, design)
fit <- glmQLFit(y, design, robust=TRUE)

# --- All pairwise comparisons ---
group_levels <- levels(groups)
n_groups <- length(group_levels)
all_results <- list()

for (i in 1:(n_groups-1)) {{
    for (j in (i+1):n_groups) {{
        comp_name <- paste0(group_levels[j], "_vs_", group_levels[i])
        cat("\\nTesting:", comp_name, "\\n")

        contrast_vec <- rep(0, n_groups)
        contrast_vec[i] <- -1
        contrast_vec[j] <- 1

        qlf <- glmQLFTest(fit, contrast=contrast_vec)

        # Merge nearby windows
        merged <- mergeResults(data.filt, qlf$table,
                               tol={merge_tol}, merge.args=list(max.width=5000L))

        # Get merged results
        tab <- merged$combined
        tab$FDR <- p.adjust(tab$PValue, method="BH")

        # Best window per merged region
        best <- merged$best

        # Add region coordinates
        regions <- merged$regions
        out <- data.frame(
            chr = as.character(seqnames(regions)),
            start = start(regions),
            end = end(regions),
            width = width(regions),
            n_windows = tab$nWindows,
            direction = tab$direction,
            logFC_best = best$rep.logFC,
            logCPM = tab$logCPM,
            PValue = tab$PValue,
            FDR = tab$FDR,
            stringsAsFactors = FALSE
        )

        # Sort by FDR
        out <- out[order(out$FDR),]

        # Save
        out_path <- file.path("{save_dir}", paste0("csaw_", comp_name, ".tsv"))
        write.table(out, out_path, sep="\\t", row.names=FALSE, quote=FALSE)

        sig <- sum(out$FDR < {fdr_threshold})
        up <- sum(out$FDR < {fdr_threshold} & out$direction == "up")
        down <- sum(out$FDR < {fdr_threshold} & out$direction == "down")
        cat("  Significant regions (FDR <", {fdr_threshold}, "):", sig,
            "(up:", up, ", down:", down, ")\\n")

        all_results[[comp_name]] <- list(
            total_regions = nrow(out),
            significant = sig,
            up = up,
            down = down
        )
    }}
}}

# Save summary
summary_json <- jsonlite::toJSON(all_results, auto_unbox=TRUE, pretty=TRUE)
writeLines(summary_json, file.path("{save_dir}", "summary.json"))
cat("\\nDone.\\n")
'''

    script_path = os.path.join(work_dir, "csaw_analysis.R")
    write_r_script(script_path, r_code)

    update_status(job_dir, step="Running csaw edgeR QL analysis...", progress_pct=20)
    run_rscript(script_path, logger, "csaw analysis")

    # Read summary
    update_status(job_dir, step="Creating results archive...", progress_pct=85)

    summary_path = os.path.join(save_dir, "summary.json")
    results = {}
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            results = json.load(f)

    zip_path = create_zip(save_dir, "csaw_results.zip", logger)

    # Build summary string
    parts = []
    for comp, vals in results.items():
        parts.append(f"{comp}: {vals.get('significant', 0)} sig "
                     f"(up:{vals.get('up', 0)}, down:{vals.get('down', 0)})")
    summary = "; ".join(parts) if parts else "Complete"

    update_status(
        job_dir,
        status="done",
        step=f"Complete: {summary}",
        progress_pct=100,
        finished_at=now_iso(),
        zip_path=zip_path,
        results=results,
    )
    logger.info(f"Done: {summary}")


# =========================================================================
#  Mode 2: MAnorm2
# =========================================================================


def run_manorm2(config, job_dir, logger):
    save_dir = config["save_dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    bam_files = config["bam_files"]
    groups = config["groups"]
    peak_files = config["peak_files"]  # per-sample peak files
    sample_names = config.get("sample_names", [os.path.basename(b).replace(".bam", "") for b in bam_files])

    # Parameters
    fdr_threshold = config.get("fdr_threshold", 0.05)
    count_method = config.get("count_method", "featureCounts")  # featureCounts or bedtools
    norm_method = config.get("manorm2_norm", "MAfit")  # MAfit, quantile, or none

    update_status(job_dir, step="Preparing peak union and counting reads...", progress_pct=10)

    # Step 1: Create union peak set using bedtools
    peak_list_path = os.path.join(work_dir, "peak_list.txt")
    with open(peak_list_path, "w") as f:
        for pf in peak_files:
            f.write(pf + "\n")

    # Merge all peaks into union set
    union_peak_path = os.path.join(work_dir, "union_peaks.bed")
    cat_cmd = ["cat"] + peak_files
    sort_cmd = ["sort", "-k1,1", "-k2,2n"]
    merge_cmd = ["bedtools", "merge"]

    import subprocess as sp
    p1 = sp.Popen(cat_cmd, stdout=sp.PIPE)
    # Extract first 3 columns (BED3)
    p_cut = sp.Popen(["cut", "-f1-3"], stdin=p1.stdout, stdout=sp.PIPE)
    p2 = sp.Popen(sort_cmd, stdin=p_cut.stdout, stdout=sp.PIPE)
    p3 = sp.Popen(merge_cmd, stdin=p2.stdout, stdout=sp.PIPE)
    union_out, _ = p3.communicate()
    with open(union_peak_path, "wb") as f:
        f.write(union_out)

    n_union = sum(1 for line in union_out.decode().splitlines() if line.strip())
    logger.info(f"Union peaks: {n_union}")

    # Step 2: Count reads in union peaks
    update_status(job_dir, step=f"Counting reads in {n_union} union peaks...", progress_pct=25)

    count_matrix_path = os.path.join(work_dir, "count_matrix.tsv")

    # Use bedtools multicov
    multicov_cmd = ["bedtools", "multicov", "-bams"] + bam_files + ["-bed", union_peak_path]
    result = subprocess.run(multicov_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bedtools multicov failed: {result.stderr}")

    with open(count_matrix_path, "w") as f:
        # Header
        f.write("chr\tstart\tend\t" + "\t".join(sample_names) + "\n")
        f.write(result.stdout)

    # Step 3: Determine per-sample peak occupancy (for MAnorm2)
    update_status(job_dir, step="Determining peak occupancy...", progress_pct=35)

    # For each sample, check which union peaks overlap with its called peaks
    occupancy_paths = []
    for i, pf in enumerate(peak_files):
        occ_path = os.path.join(work_dir, f"occupancy_{i}.bed")
        intersect_cmd = [
            "bedtools", "intersect",
            "-a", union_peak_path,
            "-b", pf,
            "-c",
        ]
        res = subprocess.run(intersect_cmd, capture_output=True, text=True)
        with open(occ_path, "w") as f:
            f.write(res.stdout)
        occupancy_paths.append(occ_path)

    # Step 4: Run MAnorm2 in R
    update_status(job_dir, step="Running MAnorm2 analysis...", progress_pct=45)

    bam_vec = 'c(' + ', '.join(f'"{b}"' for b in bam_files) + ')'
    group_vec = 'c(' + ', '.join(f'"{g}"' for g in groups) + ')'
    name_vec = 'c(' + ', '.join(f'"{n}"' for n in sample_names) + ')'
    occ_vec = 'c(' + ', '.join(f'"{o}"' for o in occupancy_paths) + ')'

    r_code = f'''
suppressMessages({{
    library(MAnorm2)
    library(jsonlite)
}})

# --- Read count matrix ---
counts_raw <- read.table("{count_matrix_path}", header=TRUE, sep="\\t",
                         stringsAsFactors=FALSE)
peak_info <- counts_raw[, 1:3]
counts <- as.matrix(counts_raw[, 4:ncol(counts_raw)])
colnames(counts) <- {name_vec}

cat("Count matrix:", nrow(counts), "peaks x", ncol(counts), "samples\\n")

# --- Read occupancy ---
occ_files <- {occ_vec}
occupancy <- matrix(0, nrow=nrow(counts), ncol=length(occ_files))
for (i in seq_along(occ_files)) {{
    occ_data <- read.table(occ_files[i], sep="\\t")
    occupancy[, i] <- as.integer(occ_data[, ncol(occ_data)] > 0)
}}
colnames(occupancy) <- {name_vec}

cat("Occupancy matrix prepared\\n")

# --- Set up MAnorm2 ---
groups <- factor({group_vec})
group_levels <- levels(groups)
n_groups <- length(group_levels)

# Create bioCond objects for each group
conditions <- list()
for (g in group_levels) {{
    idx <- which(groups == g)
    cat("Group", g, ": samples", paste(colnames(counts)[idx], collapse=", "), "\\n")

    # Get counts and occupancy for this group
    group_counts <- counts[, idx, drop=FALSE]
    group_occ <- occupancy[, idx, drop=FALSE]

    conditions[[g]] <- bioCond(group_counts, group_occ, name=g)
}}

# --- Normalization ---
cat("Normalizing...\\n")
'''

    if norm_method == "MAfit":
        r_code += '''
# MA normalization using common peaks
conditions <- normalize(conditions, common.peak.regions=NULL)
'''
    elif norm_method == "quantile":
        r_code += '''
conditions <- normalize(conditions, method="quantile")
'''

    r_code += f'''
# --- Fit mean-variance curve ---
cat("Fitting mean-variance curve...\\n")
conditions <- fitMeanVarCurve(conditions, method="parametric", occupy.only=TRUE)

# --- Differential analysis (all pairwise) ---
all_results <- list()

for (i in 1:(n_groups-1)) {{
    for (j in (i+1):n_groups) {{
        g1 <- group_levels[i]
        g2 <- group_levels[j]
        comp_name <- paste0(g2, "_vs_", g1)
        cat("\\nTesting:", comp_name, "\\n")

        res <- diffTest(conditions[[g2]], conditions[[g1]])

        # Build output table
        out <- data.frame(
            chr = peak_info$chr,
            start = peak_info$start,
            end = peak_info$end,
            Mval = res$Mval,
            Aval = res$Aval,
            pval = res$pval,
            padj = res$padj,
            stringsAsFactors = FALSE
        )

        # Sort by padj
        out <- out[order(out$padj),]

        # Save
        out_path <- file.path("{save_dir}", paste0("manorm2_", comp_name, ".tsv"))
        write.table(out, out_path, sep="\\t", row.names=FALSE, quote=FALSE)

        sig <- sum(out$padj < {fdr_threshold}, na.rm=TRUE)
        up <- sum(out$padj < {fdr_threshold} & out$Mval > 0, na.rm=TRUE)
        down <- sum(out$padj < {fdr_threshold} & out$Mval < 0, na.rm=TRUE)
        cat("  Significant regions (FDR <", {fdr_threshold}, "):", sig,
            "(up:", up, ", down:", down, ")\\n")

        all_results[[comp_name]] <- list(
            total_regions = nrow(out),
            significant = sig,
            up = up,
            down = down
        )
    }}
}}

# Save summary
summary_json <- toJSON(all_results, auto_unbox=TRUE, pretty=TRUE)
writeLines(summary_json, file.path("{save_dir}", "summary.json"))
cat("\\nDone.\\n")
'''

    script_path = os.path.join(work_dir, "manorm2_analysis.R")
    write_r_script(script_path, r_code)

    run_rscript(script_path, logger, "MAnorm2 analysis")

    # Read summary
    update_status(job_dir, step="Creating results archive...", progress_pct=85)

    summary_path = os.path.join(save_dir, "summary.json")
    results = {}
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            results = json.load(f)

    zip_path = create_zip(save_dir, "manorm2_results.zip", logger)

    parts = []
    for comp, vals in results.items():
        parts.append(f"{comp}: {vals.get('significant', 0)} sig "
                     f"(up:{vals.get('up', 0)}, down:{vals.get('down', 0)})")
    summary = "; ".join(parts) if parts else "Complete"

    update_status(
        job_dir,
        status="done",
        step=f"Complete: {summary}",
        progress_pct=100,
        finished_at=now_iso(),
        zip_path=zip_path,
        results=results,
    )
    logger.info(f"Done: {summary}")


# =========================================================================
#  Main
# =========================================================================


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("diff_peaks_rep")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        update_status(
            job_dir,
            status="processing",
            started_at=now_iso(),
            progress_pct=5,
        )

        mode = config.get("analysis_mode", "csaw")

        if mode == "csaw":
            run_csaw(config, job_dir, logger)
        elif mode == "manorm2":
            run_manorm2(config, job_dir, logger)
        else:
            raise ValueError(f"Unknown analysis mode: {mode}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(
            job_dir,
            status="error",
            step="Error",
            progress_pct=0,
            finished_at=now_iso(),
            error=str(e),
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 diff_peaks_replicated_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
