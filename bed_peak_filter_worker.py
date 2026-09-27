#!/usr/bin/env python3
"""
bed_peak_filter_worker.py -- Peak annotation background worker

Usage: python3 bed_peak_filter_worker.py /path/to/job_dir

config.json:
    input_files: ["/abs/path/to/file.bed", ...]
    file_names:  ["original_name.bed", ...]
    genome:      "mm10" | "mm39" | "hg38"
    annot_source: "both" | "gencode" | "refseq"
    gtf_path:    "/path/to/gencode.gtf" | null
    output_dir:  "/abs/path/to/output/"

Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

_HOME = str(Path.home())
_EXTRA_PATHS = [
    os.path.join(_HOME, "Programs", "homer", "bin"),
    os.path.join(_HOME, "Programs", "NGStools"),
    os.path.join(_HOME, "Programs", "scripts"),
    os.path.join(_HOME, "bin"),
]
_ENV = os.environ.copy()
_ENV["PATH"] = os.pathsep.join(_EXTRA_PATHS) + os.pathsep + _ENV.get("PATH", "")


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


def run_cmd(command, logger):
    logger.info(f"Running: {command}")
    result = subprocess.run(command, shell=True, capture_output=True,
                            text=True, env=_ENV)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {command}\n{result.stderr}")
    if result.stderr:
        logger.warning(f"stderr: {result.stderr[:2000]}")
    return result


def annotate_single(bed_path, genome, annot_source, gtf_path,
                    output_dir, logger):
    """Annotate a single BED file. Returns path to annotated file."""
    base = os.path.basename(bed_path)
    annotated_out = os.path.join(output_dir,
                                 base.replace('.bed', '.annotated.bed'))

    if annot_source == "both" and gtf_path:
        # Both: GENCODE + Homer built-in, then merge
        gencode_out = os.path.join(output_dir,
                                   base.replace('.bed', '.gencode_annot.bed'))
        homer_out = os.path.join(output_dir,
                                 base.replace('.bed', '.homer_annot.bed'))

        # GENCODE annotation
        cmd_gc = (f"annotatePeaks.pl {bed_path} {genome} "
                  f"-gtf {gtf_path} > {gencode_out}")
        run_cmd(cmd_gc, logger)

        # Homer built-in (RefSeq)
        cmd_hm = f"annotatePeaks.pl {bed_path} {genome} > {homer_out}"
        run_cmd(cmd_hm, logger)

        # Merge
        df_gc = pd.read_csv(gencode_out, sep='\t')
        df_hm = pd.read_csv(homer_out, sep='\t')

        gc_peak_col = df_gc.columns[0]
        hm_peak_col = df_hm.columns[0]

        skip_cols = {hm_peak_col, 'Chr', 'Start', 'End', 'Strand',
                     'Peak Score', 'Focus Ratio/Region Size'}
        homer_add_cols = [c for c in df_hm.columns if c not in skip_cols]

        df_hm_subset = df_hm[[hm_peak_col] + homer_add_cols].copy()
        df_hm_subset = df_hm_subset.rename(
            columns={c: f"{c} (RefSeq)" for c in homer_add_cols})
        df_hm_subset = df_hm_subset.rename(
            columns={hm_peak_col: gc_peak_col})

        df_merged = df_gc.merge(df_hm_subset, on=gc_peak_col, how='left')
        df_merged.to_csv(annotated_out, sep='\t', index=False)

        # Cleanup intermediates
        for tmp in (gencode_out, homer_out):
            if os.path.exists(tmp):
                os.remove(tmp)
    else:
        gtf_opt = f" -gtf {gtf_path}" if gtf_path else ""
        cmd = (f"annotatePeaks.pl {bed_path} {genome}"
               f"{gtf_opt} > {annotated_out}")
        run_cmd(cmd, logger)

    return annotated_out


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("bed_peak_filter")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        input_files = config["input_files"]
        file_names = config["file_names"]
        genome = config["genome"]
        annot_source = config.get("annot_source", "gencode")
        gtf_path = config.get("gtf_path")
        output_dir = config["output_dir"]

        os.makedirs(output_dir, exist_ok=True)

        update_status(job_dir, status="processing",
                      step="Starting annotation...",
                      started_at=now_iso(), progress_pct=5)

        total = len(input_files)
        output_files = []

        for i, (file_path, orig_name) in enumerate(
                zip(input_files, file_names)):
            step_label = f"Processing {orig_name} ({i+1}/{total})"
            pct = int((i / total) * 90) + 5  # 5% - 95%
            update_status(job_dir, step=step_label, progress_pct=pct)
            logger.info(step_label)

            # Check file exists
            if not os.path.isfile(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

            # Copy to output_dir as working copy
            work_file = os.path.join(output_dir, orig_name)
            if file_path != work_file:
                shutil.copy2(file_path, work_file)

            # Convert to BED if needed
            if orig_name.endswith('.txt'):
                bed_file = os.path.join(output_dir,
                                        orig_name.replace('.txt', '.bed'))
                run_cmd(f"pos2bed.pl {work_file} > {bed_file}", logger)
                bed_input = bed_file
            elif orig_name.endswith('Peak'):
                bed_file = work_file + ".bed"
                shutil.copy2(work_file, bed_file)
                bed_input = bed_file
            else:
                bed_input = work_file

            # Annotate
            if annot_source == "both":
                update_status(
                    job_dir,
                    step=f"Annotating {orig_name} (GENCODE + RefSeq) "
                         f"({i+1}/{total})")

            annotated = annotate_single(bed_input, genome, annot_source,
                                        gtf_path, output_dir, logger)

            if os.path.isfile(annotated) and os.path.getsize(annotated) > 0:
                output_files.append(annotated)
                # Generate .txt version for Homer-format inputs
                if orig_name.endswith('.txt'):
                    pos_file = annotated.replace('.bed', '.txt')
                    run_cmd(f"bed2pos.pl {annotated} > {pos_file}", logger)
                    if os.path.isfile(pos_file):
                        output_files.append(pos_file)
            else:
                logger.warning(f"Annotation produced empty output: {orig_name}")

            # Cleanup working copies (keep only annotated output)
            for tmp in (work_file, bed_input):
                if (os.path.isfile(tmp)
                        and tmp not in output_files
                        and tmp != annotated):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

        # Done
        update_status(job_dir, status="done",
                      step=f"Complete: {total} file(s) annotated",
                      progress_pct=100, finished_at=now_iso(),
                      output_files=output_files)
        logger.info(f"Done: {len(output_files)} output files")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bed_peak_filter_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
