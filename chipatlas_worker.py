#!/usr/bin/env python3
"""
chipatlas_worker.py — ChIP-Atlas overlap enrichment background worker

Usage: python3 chipatlas_worker.py /path/to/job_dir

config.json:
    fg_bed: "/path/to/foreground.bed"
    bg_bed: "/path/to/background.bed"
    genome: "mm10" | "hg38"
    save_dir: "/path/to/output/"
    exclude_fg_from_bg: true
"""

import sys
import os
import json
import logging
import traceback
import zipfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from motif_lib.chipatlas import enrich, db_available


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


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("chipatlas")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        fg_bed = config["fg_bed"]
        bg_bed = config["bg_bed"]
        genome = config["genome"]
        save_dir = config["save_dir"]

        update_status(job_dir, status="processing",
                      step="Checking inputs...", started_at=now_iso(),
                      progress_pct=5)

        for label, p in [("Foreground", fg_bed), ("Background", bg_bed)]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"{label} BED not found: {p}")
        if not db_available(genome):
            raise RuntimeError(
                f"ChIP-Atlas peak DB for {genome} is not prepared. "
                f"Run: python3 -c \"from motif_lib.chipatlas import "
                f"preprocess_allpeaks; preprocess_allpeaks('{genome}')\"")

        os.makedirs(save_dir, exist_ok=True)

        update_status(job_dir,
                      step="Overlap counting + Fisher exact test "
                           "(this may take several to tens of minutes)...",
                      progress_pct=20)
        srx_df, tf_df, stats = enrich(
            fg_bed, bg_bed, genome, save_dir, logger=logger,
            exclude_fg_from_bg=config.get("exclude_fg_from_bg", True))

        if srx_df.empty:
            raise RuntimeError(
                "No overlaps found between input peaks and ChIP-Atlas "
                "experiments. Check genome assembly and chrom naming "
                "(chr1 style required).")

        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=90)
        zip_path = os.path.join(save_dir, "chipatlas_enrichment.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in ("chipatlas_srx_results.tsv",
                          "chipatlas_tf_results.tsv"):
                fp = os.path.join(save_dir, fname)
                if os.path.isfile(fp):
                    zf.write(fp, fname)

        n_sig = int((srx_df["q"] < 0.05).sum())
        update_status(job_dir, status="done",
                      step=f"Complete ({stats['n_srx_tested']} SRX tested, "
                           f"{n_sig} significant)",
                      progress_pct=100, finished_at=now_iso(),
                      zip_path=zip_path, stats=stats,
                      srx_results=os.path.join(save_dir,
                                               "chipatlas_srx_results.tsv"),
                      tf_results=os.path.join(save_dir,
                                              "chipatlas_tf_results.tsv"))
        logger.info(f"Done → {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 chipatlas_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
