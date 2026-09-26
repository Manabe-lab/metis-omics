#!/usr/bin/env python3
"""
diff_peaks_worker.py -- Differential Peak Analysis background worker

Usage: python3 diff_peaks_worker.py /path/to/job_dir

4 modes:
  1. macs3_bdgdiff   -- MACS3 callpeak + bdgdiff (BAM input)
  2. homer_diff      -- Homer getDifferentialPeaks (tag dir / BAM input)
  3. manorm          -- MAnorm pairwise comparison (BAM + peak input)
  4. union_count     -- Union peak + normalized count + FC (BAM / tag dir)

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
import math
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


def run_cmd(cmd, logger, description="command"):
    """Run a shell command, log output, raise on failure."""
    logger.info(f"Running {description}: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(f"stdout: {result.stdout[-3000:]}")
    if result.stderr:
        logger.info(f"stderr: {result.stderr[-3000:]}")
    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed (rc={result.returncode}): {result.stderr[-2000:]}"
        )
    return result


def make_tag_dir_from_bam(bam_path, work_dir, logger, name_hint="sample"):
    """BAM -> Homer tag directory (makeTagDirectory)."""
    tag_dir = os.path.join(work_dir, f"tagdir_{name_hint}")
    cmd = ["makeTagDirectory", tag_dir, bam_path]
    run_cmd(cmd, logger, f"makeTagDirectory ({name_hint})")
    return tag_dir


def create_zip(output_dir, zip_name, logger):
    """Create ZIP archive of all files in output_dir."""
    zip_path = os.path.join(output_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in os.listdir(output_dir):
            fp = os.path.join(output_dir, fname)
            if os.path.isfile(fp) and fp != zip_path:
                zf.write(fp, fname)
    logger.info(f"ZIP created: {zip_path}")
    return zip_path


def count_bed_lines(filepath):
    """Count non-comment, non-empty lines in a BED-like file."""
    count = 0
    try:
        with open(filepath) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    count += 1
    except Exception:
        pass
    return count


# =========================================================================
#  Mode 1: MACS3 bdgdiff
# =========================================================================


def run_macs3_bdgdiff(config, job_dir, logger):
    save_dir = config["save_dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    target1 = config["target1_bam"]
    control1 = config.get("control1_bam")
    target2 = config["target2_bam"]
    control2 = config.get("control2_bam")
    genome_size = config.get("genome_size", "mm")
    bam_format = config.get("bam_format", "BAMPE")
    cutoff = config.get("bdgdiff_cutoff", 3.0)
    min_len = config.get("bdgdiff_min_len", 200)
    max_gap = config.get("bdgdiff_max_gap", 100)

    # Step 1: callpeak condition 1
    update_status(job_dir, step="MACS3 callpeak: condition 1...", progress_pct=10)
    cmd1 = [
        "macs3", "callpeak",
        "-t", target1,
        "-n", "cond1", "--outdir", work_dir,
        "-B", "--SPMR", "-f", bam_format, "-g", genome_size,
    ]
    if control1:
        cmd1 += ["-c", control1]
    run_cmd(cmd1, logger, "callpeak cond1")

    # Step 2: callpeak condition 2
    update_status(job_dir, step="MACS3 callpeak: condition 2...", progress_pct=30)
    cmd2 = [
        "macs3", "callpeak",
        "-t", target2,
        "-n", "cond2", "--outdir", work_dir,
        "-B", "--SPMR", "-f", bam_format, "-g", genome_size,
    ]
    if control2:
        cmd2 += ["-c", control2]
    run_cmd(cmd2, logger, "callpeak cond2")

    # Step 3: bdgdiff
    update_status(job_dir, step="MACS3 bdgdiff...", progress_pct=55)
    t1_bdg = os.path.join(work_dir, "cond1_treat_pileup.bdg")
    c1_bdg = os.path.join(work_dir, "cond1_control_lambda.bdg")
    t2_bdg = os.path.join(work_dir, "cond2_treat_pileup.bdg")
    c2_bdg = os.path.join(work_dir, "cond2_control_lambda.bdg")

    for bdg in [t1_bdg, c1_bdg, t2_bdg, c2_bdg]:
        if not os.path.isfile(bdg):
            raise FileNotFoundError(f"Expected bedGraph not found: {bdg}")

    # Read depth from xls for -d1/-d2
    d1 = _read_macs3_depth(os.path.join(work_dir, "cond1_peaks.xls"))
    d2 = _read_macs3_depth(os.path.join(work_dir, "cond2_peaks.xls"))

    cmd3 = [
        "macs3", "bdgdiff",
        "--t1", t1_bdg, "--c1", c1_bdg,
        "--t2", t2_bdg, "--c2", c2_bdg,
        "-C", str(cutoff),
        "-l", str(min_len),
        "-g", str(max_gap),
        "--o-prefix", os.path.join(save_dir, "diff"),
    ]
    if d1 and d2:
        cmd3 += ["-d1", str(d1), "-d2", str(d2)]
    run_cmd(cmd3, logger, "bdgdiff")

    # Step 4: count results and ZIP
    update_status(job_dir, step="Creating results archive...", progress_pct=85)

    results = {}
    for suffix, label in [
        ("_c3.0_cond1.bed", "cond1_higher"),
        ("_c3.0_cond2.bed", "cond2_higher"),
        ("_c3.0_common.bed", "common"),
    ]:
        fp = os.path.join(save_dir, f"diff{suffix}")
        # bdgdiff output naming uses cutoff value
        if not os.path.isfile(fp):
            # Try to find the actual file with the correct cutoff
            for f in os.listdir(save_dir):
                if label.replace("_higher", "") in f.lower() or (
                    label == "common" and "common" in f.lower()
                ):
                    fp = os.path.join(save_dir, f)
                    break
        if os.path.isfile(fp):
            results[label] = count_bed_lines(fp)

    zip_path = create_zip(save_dir, "diff_peaks_results.zip", logger)

    total = sum(results.values())
    summary = ", ".join(f"{k}: {v}" for k, v in results.items())
    update_status(
        job_dir,
        status="done",
        step=f"Complete: {total} differential regions ({summary})",
        progress_pct=100,
        finished_at=now_iso(),
        zip_path=zip_path,
        results=results,
    )
    logger.info(f"Done: {summary}")


def _read_macs3_depth(xls_path):
    """Read total tags from MACS3 peaks.xls header."""
    try:
        with open(xls_path) as f:
            for line in f:
                if line.startswith("# tags after filtering in treatment:"):
                    return int(line.split(":")[-1].strip())
    except Exception:
        pass
    return None


# =========================================================================
#  Mode 2: Homer getDifferentialPeaks
# =========================================================================


def run_homer_diff(config, job_dir, logger):
    save_dir = config["save_dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    peak_file = config["peak_file"]
    # Input type: "tag_dir" or "bam"
    input_type = config.get("input_type", "tag_dir")

    if input_type == "bam":
        # Convert BAMs to tag directories
        update_status(
            job_dir,
            step="makeTagDirectory: target BAM...",
            progress_pct=5,
        )
        target_dir = make_tag_dir_from_bam(
            config["target_bam"], work_dir, logger, "target"
        )
        update_status(
            job_dir,
            step="makeTagDirectory: background BAM...",
            progress_pct=15,
        )
        bg_dir = make_tag_dir_from_bam(
            config["background_bam"], work_dir, logger, "background"
        )
    else:
        target_dir = config["target_tag_dir"]
        bg_dir = config["background_tag_dir"]

    fold_change = config.get("fold_change", 2.0)
    pvalue = config.get("pvalue", 0.0001)
    size_opt = config.get("size")
    do_reverse = config.get("reverse", False)

    # Step 1: getDifferentialPeaks (forward)
    update_status(
        job_dir,
        step="getDifferentialPeaks (target enriched)...",
        progress_pct=25,
    )
    out_fwd = os.path.join(save_dir, "diff_peaks_target_enriched.txt")
    cmd = [
        "getDifferentialPeaks",
        peak_file,
        target_dir,
        bg_dir,
        "-F", str(fold_change),
        "-P", str(pvalue),
    ]
    if size_opt and str(size_opt) != "given":
        cmd += ["-size", str(size_opt)]
    result = run_cmd(cmd, logger, "getDifferentialPeaks (forward)")
    with open(out_fwd, "w") as f:
        f.write(result.stdout)

    fwd_count = sum(
        1 for line in result.stdout.splitlines()
        if line.strip() and not line.startswith("#")
    )

    # Step 2: getDifferentialPeaks (reverse, optional)
    rev_count = 0
    if do_reverse:
        update_status(
            job_dir,
            step="getDifferentialPeaks (background enriched)...",
            progress_pct=60,
        )
        out_rev = os.path.join(save_dir, "diff_peaks_background_enriched.txt")
        cmd_rev = cmd + ["-rev"]
        result_rev = run_cmd(cmd_rev, logger, "getDifferentialPeaks (reverse)")
        with open(out_rev, "w") as f:
            f.write(result_rev.stdout)
        rev_count = sum(
            1 for line in result_rev.stdout.splitlines()
            if line.strip() and not line.startswith("#")
        )

    # Step 3: ZIP
    update_status(job_dir, step="Creating results archive...", progress_pct=85)
    zip_path = create_zip(save_dir, "homer_diff_results.zip", logger)

    summary = f"target enriched: {fwd_count}"
    if do_reverse:
        summary += f", background enriched: {rev_count}"
    update_status(
        job_dir,
        status="done",
        step=f"Complete: {summary}",
        progress_pct=100,
        finished_at=now_iso(),
        zip_path=zip_path,
        results={
            "target_enriched": fwd_count,
            "background_enriched": rev_count,
        },
    )
    logger.info(f"Done: {summary}")


# =========================================================================
#  Mode 3: MAnorm
# =========================================================================


def run_manorm(config, job_dir, logger):
    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    peak1 = config["peak1"]
    peak2 = config["peak2"]
    read1 = config["read1_bam"]
    read2 = config["read2_bam"]
    read_type = config.get("read_type", "BAM")
    m_cutoff = config.get("m_cutoff", 1.0)
    p_cutoff = config.get("p_cutoff", 0.01)

    update_status(job_dir, step="Running MAnorm...", progress_pct=10)

    cmd = [
        "manorm",
        "--p1", peak1,
        "--p2", peak2,
        "--r1", read1,
        "--r2", read2,
        "--rf", read_type,
        "-o", save_dir,
    ]
    if config.get("window_size"):
        cmd += ["-w", str(config["window_size"])]

    run_cmd(cmd, logger, "MAnorm")

    update_status(job_dir, step="Filtering results...", progress_pct=70)

    # Find output file
    manorm_out = None
    for f in os.listdir(save_dir):
        if f.endswith("_all_MAvalues.xls") or f.endswith("_all_MAvalues.csv"):
            manorm_out = os.path.join(save_dir, f)
            break

    peak_counts = {"total": 0, "cond1_higher": 0, "cond2_higher": 0}
    if manorm_out:
        try:
            import csv
            sep = "\t"
            with open(manorm_out) as f:
                first_line = f.readline()
                if "," in first_line and "\t" not in first_line:
                    sep = ","
            with open(manorm_out) as f:
                reader = csv.DictReader(f, delimiter=sep)
                filtered_rows = []
                for row in reader:
                    peak_counts["total"] += 1
                    try:
                        m_val = float(row.get("M_value", row.get("M_value_normalized", 0)))
                        p_val = float(row.get("P_value", row.get("p_value", 1)))
                    except (ValueError, TypeError):
                        continue
                    if abs(m_val) >= m_cutoff and p_val <= p_cutoff:
                        filtered_rows.append(row)
                        if m_val > 0:
                            peak_counts["cond1_higher"] += 1
                        else:
                            peak_counts["cond2_higher"] += 1

                # Write filtered results
                if filtered_rows:
                    filtered_path = os.path.join(save_dir, "manorm_significant.tsv")
                    with open(filtered_path, "w", newline="") as fout:
                        writer = csv.DictWriter(
                            fout,
                            fieldnames=filtered_rows[0].keys(),
                            delimiter="\t",
                        )
                        writer.writeheader()
                        writer.writerows(filtered_rows)
        except Exception as e:
            logger.warning(f"Error parsing MAnorm output: {e}")

    update_status(job_dir, step="Creating results archive...", progress_pct=90)
    zip_path = create_zip(save_dir, "manorm_results.zip", logger)

    sig = peak_counts["cond1_higher"] + peak_counts["cond2_higher"]
    summary = (
        f"Total peaks: {peak_counts['total']}, "
        f"significant: {sig} "
        f"(cond1 up: {peak_counts['cond1_higher']}, "
        f"cond2 up: {peak_counts['cond2_higher']})"
    )
    update_status(
        job_dir,
        status="done",
        step=f"Complete: {summary}",
        progress_pct=100,
        finished_at=now_iso(),
        zip_path=zip_path,
        results=peak_counts,
    )
    logger.info(f"Done: {summary}")


# =========================================================================
#  Mode 4: Union peak + normalized count + FC
# =========================================================================


def run_union_count(config, job_dir, logger):
    save_dir = config["save_dir"]
    work_dir = os.path.join(job_dir, "work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    peak_file = config["peak_file"]
    input_type = config.get("input_type", "bam")  # "bam" or "tag_dir"
    fc_cutoff = config.get("fc_cutoff", 2.0)
    log2fc_cutoff = math.log2(fc_cutoff) if fc_cutoff > 0 else 1.0
    min_count = config.get("min_count", 10)

    if input_type == "bam":
        bam1 = config["bam1"]
        bam2 = config["bam2"]

        update_status(
            job_dir,
            step="bedtools multicov: counting reads in peaks...",
            progress_pct=10,
        )
        count_file = os.path.join(work_dir, "multicov.txt")
        cmd = [
            "bedtools", "multicov",
            "-bams", bam1, bam2,
            "-bed", peak_file,
        ]
        result = run_cmd(cmd, logger, "bedtools multicov")
        with open(count_file, "w") as f:
            f.write(result.stdout)

        # Parse multicov output
        update_status(
            job_dir, step="Calculating log2FC...", progress_pct=60
        )
        _process_count_table_multicov(
            count_file, save_dir, config, logger,
            log2fc_cutoff, min_count,
        )

    else:
        # tag_dir input -> annotatePeaks.pl
        tag_dir1 = config["tag_dir1"]
        tag_dir2 = config["tag_dir2"]

        update_status(
            job_dir,
            step="annotatePeaks.pl: counting reads in peaks...",
            progress_pct=10,
        )
        count_file = os.path.join(work_dir, "annotate_counts.txt")
        cmd = [
            "annotatePeaks.pl",
            peak_file, "none",
            "-d", tag_dir1, tag_dir2,
            "-raw",
        ]
        result = run_cmd(cmd, logger, "annotatePeaks.pl")
        with open(count_file, "w") as f:
            f.write(result.stdout)

        update_status(
            job_dir, step="Calculating log2FC...", progress_pct=60
        )
        _process_count_table_homer(
            count_file, save_dir, config, logger,
            log2fc_cutoff, min_count,
        )

    # ZIP
    update_status(job_dir, step="Creating results archive...", progress_pct=90)
    zip_path = create_zip(save_dir, "union_count_results.zip", logger)

    # Read summary from saved results
    summary_path = os.path.join(save_dir, "summary.json")
    results = {}
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            results = json.load(f)

    total = results.get("total_peaks", 0)
    up = results.get("cond1_higher", 0)
    down = results.get("cond2_higher", 0)
    summary = f"Total: {total}, cond1 up: {up}, cond2 up: {down} (FC>={fc_cutoff})"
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


def _cpm_normalize(count1, count2, total1, total2):
    """CPM normalize counts."""
    cpm1 = (count1 / total1) * 1e6 if total1 > 0 else 0
    cpm2 = (count2 / total2) * 1e6 if total2 > 0 else 0
    return cpm1, cpm2


def _safe_log2fc(cpm1, cpm2, pseudo=1.0):
    """Calculate log2FC with pseudocount."""
    return math.log2((cpm1 + pseudo) / (cpm2 + pseudo))


def _process_count_table_multicov(
    count_file, save_dir, config, logger, log2fc_cutoff, min_count
):
    """Process bedtools multicov output -> log2FC table."""
    rows = []
    total1, total2 = 0, 0

    # First pass: get totals
    with open(count_file) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            c1 = int(parts[-2])
            c2 = int(parts[-1])
            total1 += c1
            total2 += c2

    # Second pass: calculate log2FC
    with open(count_file) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            chrom = parts[0]
            start = parts[1]
            end = parts[2]
            c1 = int(parts[-2])
            c2 = int(parts[-1])
            peak_info = "\t".join(parts[3:-2]) if len(parts) > 5 else ""

            cpm1, cpm2 = _cpm_normalize(c1, c2, total1, total2)
            lfc = _safe_log2fc(cpm1, cpm2)
            fc = 2 ** lfc
            rows.append({
                "chr": chrom, "start": start, "end": end,
                "peak_info": peak_info,
                "count1": c1, "count2": c2,
                "cpm1": round(cpm1, 2), "cpm2": round(cpm2, 2),
                "FC": round(fc, 4),
                "log2FC": round(lfc, 4),
            })

    fc_cutoff = config.get("fc_cutoff", 2.0)
    _write_union_results(rows, save_dir, config, logger, fc_cutoff, log2fc_cutoff, min_count)


def _process_count_table_homer(
    count_file, save_dir, config, logger, log2fc_cutoff, min_count
):
    """Process annotatePeaks.pl -raw output -> log2FC table."""
    rows = []
    header_parts = []
    data_lines = []

    with open(count_file) as f:
        for line in f:
            if not line.strip():
                continue
            if line.startswith("PeakID") or line.startswith("#"):
                header_parts = line.strip().split("\t")
                continue
            data_lines.append(line.strip().split("\t"))

    if not data_lines:
        logger.warning("No data rows in annotatePeaks output")
        fc_cutoff = config.get("fc_cutoff", 2.0)
        _write_union_results([], save_dir, config, logger, log2fc_cutoff, min_count)
        return

    # Count columns are the last 2
    total1, total2 = 0, 0
    for parts in data_lines:
        try:
            c1 = float(parts[-2])
            c2 = float(parts[-1])
            total1 += c1
            total2 += c2
        except (ValueError, IndexError):
            continue

    for parts in data_lines:
        try:
            peak_id = parts[0]
            chrom = parts[1]
            start = parts[2]
            end = parts[3]
            c1 = float(parts[-2])
            c2 = float(parts[-1])
        except (ValueError, IndexError):
            continue

        cpm1, cpm2 = _cpm_normalize(c1, c2, total1, total2)
        lfc = _safe_log2fc(cpm1, cpm2)
        fc = 2 ** lfc
        rows.append({
            "chr": chrom, "start": start, "end": end,
            "peak_info": peak_id,
            "count1": int(c1), "count2": int(c2),
            "cpm1": round(cpm1, 2), "cpm2": round(cpm2, 2),
            "FC": round(fc, 4),
            "log2FC": round(lfc, 4),
        })

    fc_cutoff = config.get("fc_cutoff", 2.0)
    _write_union_results(rows, save_dir, config, logger, fc_cutoff, log2fc_cutoff, min_count)


def _write_union_results(rows, save_dir, config, logger, fc_cutoff, log2fc_cutoff, min_count):
    """Write union count results to TSV files."""
    # Filter low-count peaks
    filtered = [r for r in rows if r["count1"] + r["count2"] >= min_count]

    # Sort by abs(log2FC) descending
    filtered.sort(key=lambda x: abs(x["log2FC"]), reverse=True)

    cond1_name = config.get("cond1_name", "cond1")
    cond2_name = config.get("cond2_name", "cond2")

    # Write all peaks
    all_path = os.path.join(save_dir, "all_peaks_FC.tsv")
    header = (
        f"chr\tstart\tend\tpeak_info\t"
        f"count_{cond1_name}\tcount_{cond2_name}\t"
        f"CPM_{cond1_name}\tCPM_{cond2_name}\tFC\tlog2FC\n"
    )
    with open(all_path, "w") as f:
        f.write(header)
        for r in filtered:
            f.write(
                f"{r['chr']}\t{r['start']}\t{r['end']}\t{r['peak_info']}\t"
                f"{r['count1']}\t{r['count2']}\t"
                f"{r['cpm1']}\t{r['cpm2']}\t{r['FC']}\t{r['log2FC']}\n"
            )

    # Write significant peaks
    up = [r for r in filtered if r["log2FC"] >= log2fc_cutoff]
    down = [r for r in filtered if r["log2FC"] <= -log2fc_cutoff]

    up_path = os.path.join(save_dir, f"{cond1_name}_higher.tsv")
    with open(up_path, "w") as f:
        f.write(header)
        for r in up:
            f.write(
                f"{r['chr']}\t{r['start']}\t{r['end']}\t{r['peak_info']}\t"
                f"{r['count1']}\t{r['count2']}\t"
                f"{r['cpm1']}\t{r['cpm2']}\t{r['FC']}\t{r['log2FC']}\n"
            )

    down_path = os.path.join(save_dir, f"{cond2_name}_higher.tsv")
    with open(down_path, "w") as f:
        f.write(header)
        for r in down:
            f.write(
                f"{r['chr']}\t{r['start']}\t{r['end']}\t{r['peak_info']}\t"
                f"{r['count1']}\t{r['count2']}\t"
                f"{r['cpm1']}\t{r['cpm2']}\t{r['FC']}\t{r['log2FC']}\n"
            )

    summary = {
        "total_peaks": len(filtered),
        "cond1_higher": len(up),
        "cond2_higher": len(down),
        "fc_cutoff": fc_cutoff,
        "log2fc_cutoff": round(log2fc_cutoff, 4),
        "min_count": min_count,
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"Union count: {len(filtered)} peaks, "
        f"{cond1_name} up: {len(up)}, {cond2_name} up: {len(down)}"
    )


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
    logger = logging.getLogger("diff_peaks")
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

        mode = config.get("analysis_mode", "macs3_bdgdiff")

        if mode == "macs3_bdgdiff":
            run_macs3_bdgdiff(config, job_dir, logger)
        elif mode == "homer_diff":
            run_homer_diff(config, job_dir, logger)
        elif mode == "manorm":
            run_manorm(config, job_dir, logger)
        elif mode == "union_count":
            run_union_count(config, job_dir, logger)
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
        print("Usage: python3 diff_peaks_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
