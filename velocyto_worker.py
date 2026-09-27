#!/usr/bin/env python3
"""
velocyto_worker.py — background worker for velocyto run (BAM -> loom)

Usage: python3 velocyto_worker.py /path/to/job_dir

config.json:
    bams: ["/abs/path/possorted_genome_bam.bam", ...]
    gtf: absolute path to the GTF annotation
    mask_gtf: absolute path to the repeat mask GTF | null
    threads: int (samtools sort threads)
    save_dir: destination folder for the loom (created if missing)
    sample_names: {bam_path: name} | null (rename for the loom; defaults to
                  the BAM's parent folder name if omitted)

velocyto requires numpy<2, so the dedicated env (velocyto_env) bin directory
is prepended to PATH.
Status transitions: queued -> processing -> done / error
"""

import sys
import os
import json
import glob
import shutil
import logging
import traceback
import subprocess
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


def tool_path_prefix():
    """Prepend the velocyto_env (numpy<2) and shiny env bin dirs to PATH."""
    home = os.path.expanduser("~")
    cands = [
        os.environ.get("METIS_VELOCYTO_BIN", ""),
        os.path.join(home, "anaconda3", "envs", "velocyto_env", "bin"),
        os.path.join(home, "anaconda3", "envs", "shiny", "bin"),
    ]
    dirs = [d for d in cands if d and os.path.isdir(d)]
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
    velocyto = next((os.path.join(d, "velocyto") for d in dirs
                     if os.path.isfile(os.path.join(d, "velocyto"))), None)
    return env, velocyto


def default_sample_name(bam_path):
    """possorted_genome_bam.bam -> parent folder name; otherwise the BAM's stem"""
    stem = os.path.splitext(os.path.basename(bam_path))[0]
    if stem in ("possorted_genome_bam", "sample_alignments"):
        return os.path.basename(os.path.dirname(bam_path)) or stem
    return stem


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("velocyto")
    logger.info("Worker started: %s", job_dir)

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        bams = config["bams"]
        gtf = config["gtf"]
        mask_gtf = config.get("mask_gtf")
        threads = int(config.get("threads", 8))
        save_dir = config["save_dir"]
        sample_names = config.get("sample_names") or {}

        env, velocyto_bin = tool_path_prefix()
        if velocyto_bin is None:
            raise FileNotFoundError(
                "velocyto not found. Please create the conda env 'velocyto_env' "
                "(python3.10, numpy<2, velocyto.py, samtools).")

        for fp in [gtf] + bams + ([mask_gtf] if mask_gtf else []):
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"File not found: {fp}")

        os.makedirs(save_dir, exist_ok=True)
        update_status(job_dir, status="processing", started_at=now_iso(),
                      step="Starting velocyto...", progress_pct=3)

        looms = []
        n = len(bams)
        for i, bam in enumerate(bams):
            name = sample_names.get(bam) or default_sample_name(bam)
            base = 5 + int(90 * i / n)
            update_status(job_dir, progress_pct=base,
                          step=f"[{i + 1}/{n}] {name}: running velocyto "
                               "(sorting BAM by CB -> counting. This can take several hours)")

            out_i = os.path.join(job_dir, f"out_{i}")
            os.makedirs(out_i, exist_ok=True)
            cmd = [velocyto_bin, "run", "-vv", "-o", out_i,
                   "-@", str(threads)]
            if mask_gtf:
                cmd += ["-m", mask_gtf]
            cmd += [bam, gtf]
            logger.info("Running: %s", " ".join(cmd))
            vlog = os.path.join(job_dir, f"velocyto_{i}.log")
            with open(vlog, "w") as out:
                proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                                      env=env, text=True)
            if proc.returncode != 0:
                with open(vlog) as f:
                    tail = f.read()[-2000:]
                raise RuntimeError(
                    f"velocyto failed for {name} (exit {proc.returncode}):\n{tail}")

            produced = glob.glob(os.path.join(out_i, "*.loom"))
            if not produced:
                raise RuntimeError(f"{name}: no loom was produced. "
                                   f"Check velocyto_{i}.log.")
            dest = os.path.join(save_dir, f"{name}.loom")
            if os.path.exists(dest):
                dest = os.path.join(save_dir, f"{name}_{config['job_id']}.loom")
            shutil.move(produced[0], dest)
            looms.append(dest)
            logger.info("Loom: %s", dest)
            shutil.rmtree(out_i, ignore_errors=True)

        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(),
                      step=f"Complete: {len(looms)} loom file(s) → {save_dir}",
                      looms=looms)
        logger.info("Done: %d looms", len(looms))

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 velocyto_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
