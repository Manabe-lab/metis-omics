#!/usr/bin/env python3
"""
motif_tf_pipeline_worker.py — Motif → TF Inference batch pipeline

Stages:
    1. HOMER findMotifsGenome (de novo + known)
    2. Tomtom re-annotation (JASPAR 2026 / HOCOMOCO v14 / CisBP 3.1)
    3. ChIP-Atlas overlap enrichment (Fisher + BH)
    4. TOBIAS footprinting (only when a BAM is given)
    5. TF expression cross-check (only when an RNA table is given)
    6. Integrated evidence table

Usage: python3 motif_tf_pipeline_worker.py /path/to/job_dir

config.json:
    genome ("mm10"|"hg38"), save_dir
    fg_bed, bg_bed: peak BEDs. Optional when skip_homer_dir is given
        (without fg, the ChIP-Atlas / TOBIAS stages are skipped
         automatically and only Tomtom + known analysis + integration run)
    auto_random_bg: if true and bg_bed is not given, generate a random
        genome background with bedtools shuffle (same approach as the
        ChIP-Atlas web service; note that TFs ubiquitous in open
        chromatin tend to rank high).
        If false (default), no bg = ChIP-Atlas skipped
    homer_opts: {len, size, p, mask, known_db, ...}  (optional)
    skip_homer_dir: existing HOMER output dir (skips stage 1 when set)
    tobias: {bam_file, compare_bam, condition_name, compare_condition_name,
             blacklist_path, window} | null
    rna_table: "/path/to/table.tsv" | null
    rna_gene_col: null (= first column)
    resume: true  (skip stages whose output already exists)

Each stage writes into a subdirectory of save_dir, so results of
completed stages survive a mid-run failure.
"""

import sys
import os
import json
import logging
import traceback
import subprocess
import zipfile
import glob as globmod
from datetime import datetime

_STREAMLIT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _STREAMLIT_DIR)

import pandas as pd

from homer_motif_worker import build_command as homer_build_command
from motif_lib.tomtom import reannotate
from motif_lib.chipatlas import enrich, db_available
from motif_lib import integrate as integ

_HOME = os.path.expanduser("~")
DB_DIR = os.path.join(_STREAMLIT_DIR, "db")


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


def set_stage(job_dir, stage_key, state):
    """Record a stage state (pending/running/done/skipped/error)."""
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    stages = status.get("stages", {})
    stages[stage_key] = state
    update_status(job_dir, stages=stages)


def species_of(genome):
    return "mouse" if genome.startswith("mm") else "human"


# =============================================================================
#  Stage implementations
# =============================================================================

def stage_homer(config, save_dir, logger):
    """→ returns the path of the homerResults directory"""
    if config.get("skip_homer_dir"):
        d = config["skip_homer_dir"]
        if os.path.basename(d) != "homerResults":
            cand = os.path.join(d, "homerResults")
            d = cand if os.path.isdir(cand) else d
        if not os.path.isdir(d):
            raise FileNotFoundError(f"homerResults not found: {d}")
        logger.info(f"HOMER stage skipped, using {d}")
        return d, os.path.dirname(d)

    homer_out = os.path.join(save_dir, "homer_results")
    denovo_dir = os.path.join(homer_out, "homerResults")
    known_txt = os.path.join(homer_out, "knownResults.txt")
    if config.get("resume", True) and (os.path.isdir(denovo_dir)
                                       or os.path.isfile(known_txt)):
        logger.info("HOMER stage: existing output found, skipping")
        return denovo_dir, homer_out

    opts = dict(config.get("homer_opts", {}))
    genome = config["genome"]
    species = species_of(genome)
    # known DB default: HOCOMOCO v14
    if "known_db" not in opts:
        fname = ("H14CORE_MOUSE_homer_0.0001.motif" if species == "mouse"
                 else "H14CORE_HUMAN_homer_0.0001.motif")
        kdb = os.path.join(DB_DIR, "hocomoco14", fname)
        if os.path.isfile(kdb):
            opts["known_db"] = kdb
    opts.setdefault("size", "given")
    opts.setdefault("mask", True)
    opts.setdefault("p", 8)

    # HOMER does not recognize .narrowPeak etc., so symlink to .bed
    peak_file = config["fg_bed"]
    if peak_file.endswith((".narrowPeak", ".broadPeak")):
        link = os.path.join(save_dir, os.path.basename(peak_file) + ".bed")
        if not os.path.exists(link):
            os.symlink(os.path.abspath(peak_file), link)
        peak_file = link

    cmd = homer_build_command(peak_file, genome, homer_out,
                              config.get("bg_bed"), opts)
    logger.info("Running: " + " ".join(cmd))
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([
        os.path.join(_HOME, "Programs", "homer", "bin"),
        os.path.join(_HOME, "anaconda3", "envs", "shiny", "bin"),
    ]) + os.pathsep + env.get("PATH", "")
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"findMotifsGenome.pl failed: "
                           f"{res.stderr[-2000:]}")
    return denovo_dir, homer_out


def stage_tomtom(denovo_dir, save_dir, species, logger):
    out_dir = os.path.join(save_dir, "tomtom")
    out_tsv = os.path.join(out_dir, "tomtom_reannotation.tsv")
    if os.path.isfile(out_tsv):
        logger.info("Tomtom stage: existing output found, skipping")
        return pd.read_csv(out_tsv, sep="\t")
    if not os.path.isdir(denovo_dir):
        logger.warning("No homerResults dir — Tomtom stage skipped")
        return None
    df, _ = reannotate(denovo_dir, out_dir, species=species, logger=logger)
    return df


def make_random_background(fg_bed, genome, out_dir, logger, n_fold=8):
    """Generate a random genome background with bedtools shuffle (n_fold x fg).

    Same approach as the ChIP-Atlas web service default (random permutation).
    Note that TFs ubiquitous in open chromatin tend to rank high.
    """
    chrom_sizes = os.path.join(DB_DIR, "genome_size", f"{genome}.chrom.sizes")
    if not os.path.isfile(chrom_sizes):
        raise FileNotFoundError(f"chrom.sizes not found: {chrom_sizes}")
    os.makedirs(out_dir, exist_ok=True)
    bg_path = os.path.join(out_dir, "random_background.bed")
    parts = [f"cat '{fg_bed}'"] * n_fold
    cmd = (f"({'; '.join(parts)}) | "
           f"bedtools shuffle -i - -g '{chrom_sizes}' -noOverlapping "
           f"-seed 42 -maxTries 1000 2>/dev/null | cut -f1-3 > '{bg_path}'")
    subprocess.run(["bash", "-c", cmd], check=True)
    n = sum(1 for _ in open(bg_path))
    if n == 0:
        raise RuntimeError("bedtools shuffle produced no regions")
    # Include fg itself in the background set (fg overlaps are removed in enrich)
    with open(bg_path, "a") as out, open(fg_bed) as f:
        for line in f:
            fs = line.rstrip("\n").split("\t")
            if len(fs) >= 3 and not line.startswith(("#", "track")):
                out.write("\t".join(fs[:3]) + "\n")
    logger.info(f"Random background generated: {n} shuffled regions "
                f"({n_fold}x fg) — NOTE: random-genome background favors "
                f"TFs ubiquitous in open chromatin (PU.1/CTCF/AP-1)")
    return bg_path


def stage_chipatlas(config, save_dir, logger):
    out_dir = os.path.join(save_dir, "chipatlas")
    tf_tsv = os.path.join(out_dir, "chipatlas_tf_results.tsv")
    if os.path.isfile(tf_tsv):
        logger.info("ChIP-Atlas stage: existing output found, skipping")
        return pd.read_csv(tf_tsv, sep="\t")
    fg_bed = config.get("fg_bed")
    bg_bed = config.get("bg_bed")
    if not fg_bed:
        logger.warning("No foreground BED — ChIP-Atlas stage skipped")
        return None
    genome = config["genome"]
    if not db_available(genome):
        logger.warning(f"ChIP-Atlas DB for {genome} not prepared — skipped")
        return None
    if not bg_bed:
        if config.get("auto_random_bg"):
            bg_bed = make_random_background(fg_bed, genome, out_dir, logger)
        else:
            logger.warning("No background BED — ChIP-Atlas stage skipped "
                           "(set auto_random_bg to use a random-genome "
                           "background instead)")
            return None
    _, tf_df, _ = enrich(fg_bed, bg_bed, genome, out_dir, logger=logger)
    return tf_df


def stage_tobias(config, save_dir, logger):
    tob = config.get("tobias")
    if not tob or not tob.get("bam_file"):
        return None
    if not config.get("fg_bed"):
        logger.warning("No foreground BED — TOBIAS stage skipped")
        return None
    out_dir = os.path.join(save_dir, "tobias")
    existing = os.path.join(out_dir, "bindetect", "bindetect_results.txt")
    if os.path.isfile(existing):
        logger.info("TOBIAS stage: existing output found, skipping")
        return existing

    genome = config["genome"]
    genome_fasta = os.path.join(DB_DIR, "genome", f"{genome}.fa")
    if not os.path.isfile(genome_fasta):
        logger.warning(f"Genome FASTA not found ({genome_fasta}) — "
                       "TOBIAS stage skipped")
        return None

    # motif file: JASPAR 2026 combined
    os.makedirs(out_dir, exist_ok=True)
    combined = os.path.join(out_dir, "combined_jaspar.jaspar")
    if not os.path.isfile(combined):
        jaspar_files = sorted(globmod.glob(
            os.path.join(DB_DIR, "jaspar2026", "pfms_jaspar", "*.jaspar")))
        with open(combined, "w") as out:
            for jf in jaspar_files:
                with open(jf) as f:
                    out.write(f.read().rstrip("\n") + "\n")

    import tobias_worker
    sub_job_dir = os.path.join(out_dir, "job")
    os.makedirs(sub_job_dir, exist_ok=True)
    tob_config = {
        "bam_file": tob["bam_file"],
        "peak_file": config["fg_bed"],
        "genome_fasta": genome_fasta,
        "motif_file": combined,
        "blacklist_path": tob.get("blacklist_path"),
        "condition_name": tob.get("condition_name", "condition1"),
        "compare_bam": tob.get("compare_bam"),
        "compare_condition_name": tob.get("compare_condition_name",
                                          "condition2"),
        "tobias_opts": {"window": tob.get("window", 100)},
        "save_dir": out_dir,
    }
    tobias_worker.run_tobias(tob_config, sub_job_dir, out_dir, logger)
    results = os.path.join(out_dir, "bindetect", "bindetect_results.txt")
    return results if os.path.isfile(results) else None


# =============================================================================
#  Main
# =============================================================================

STAGES = [("homer", "HOMER motif discovery", 5, 45),
          ("tomtom", "Tomtom re-annotation", 45, 55),
          ("chipatlas", "ChIP-Atlas enrichment", 55, 75),
          ("tobias", "TOBIAS footprinting", 75, 90),
          ("integrate", "Evidence integration", 90, 100)]


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("motif_pipeline")
    logger.info(f"Worker started: {job_dir}")

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        save_dir = config["save_dir"]
        genome = config["genome"]
        species = species_of(genome)
        os.makedirs(save_dir, exist_ok=True)

        update_status(job_dir, status="processing", started_at=now_iso(),
                      progress_pct=2, step="Checking inputs...")
        if not config.get("fg_bed") and not config.get("skip_homer_dir"):
            raise RuntimeError(
                "Either a foreground BED or an existing HOMER output "
                "directory (skip_homer_dir) is required")
        for label, p in [("Foreground", config.get("fg_bed")),
                         ("Background", config.get("bg_bed"))]:
            if p and not os.path.isfile(p):
                raise FileNotFoundError(f"{label} BED not found: {p}")

        # --- Stage 1: HOMER ---
        update_status(job_dir, step="[1/6] HOMER findMotifsGenome "
                      "(this takes a while)...", progress_pct=5)
        set_stage(job_dir, "homer", "running")
        denovo_dir, homer_out = stage_homer(config, save_dir, logger)
        set_stage(job_dir, "homer", "done")

        # --- Stage 2: Tomtom ---
        update_status(job_dir, step="[2/6] Tomtom re-annotation...",
                      progress_pct=45)
        set_stage(job_dir, "tomtom", "running")
        try:
            tomtom_df = stage_tomtom(denovo_dir, save_dir, species, logger)
            set_stage(job_dir, "tomtom",
                      "done" if tomtom_df is not None else "skipped")
        except Exception as e:
            logger.error(f"Tomtom stage failed (continuing): {e}")
            tomtom_df = None
            set_stage(job_dir, "tomtom", "error")

        # --- Stage 3: ChIP-Atlas ---
        update_status(job_dir, step="[3/6] ChIP-Atlas enrichment...",
                      progress_pct=55)
        set_stage(job_dir, "chipatlas", "running")
        try:
            chipatlas_tf = stage_chipatlas(config, save_dir, logger)
            set_stage(job_dir, "chipatlas",
                      "done" if chipatlas_tf is not None else "skipped")
        except Exception as e:
            logger.error(f"ChIP-Atlas stage failed (continuing): {e}")
            chipatlas_tf = None
            set_stage(job_dir, "chipatlas", "error")

        # --- Stage 4: TOBIAS (optional) ---
        update_status(job_dir, step="[4/6] TOBIAS footprinting...",
                      progress_pct=75)
        set_stage(job_dir, "tobias", "running")
        try:
            bindetect_txt = stage_tobias(config, save_dir, logger)
            set_stage(job_dir, "tobias",
                      "done" if bindetect_txt else "skipped")
        except Exception as e:
            logger.error(f"TOBIAS stage failed (continuing): {e}")
            bindetect_txt = None
            set_stage(job_dir, "tobias", "error")

        # --- Stage 5+6: RNA + integration ---
        update_status(job_dir, step="[5-6/6] Evidence integration...",
                      progress_pct=90)
        set_stage(job_dir, "integrate", "running")

        homer_ev = None
        known_txt = os.path.join(homer_out, "knownResults.txt")
        if os.path.isfile(known_txt):
            homer_ev = integ.parse_homer_known(known_txt, species)
        tomtom_ev = (integ.parse_tomtom(tomtom_df, species)
                     if tomtom_df is not None else None)
        chip_ev = (integ.parse_chipatlas(chipatlas_tf, species)
                   if chipatlas_tf is not None else None)
        tobias_ev = (integ.parse_bindetect(bindetect_txt, species)
                     if bindetect_txt else None)
        rna_ev = None
        if config.get("rna_table") and os.path.isfile(config["rna_table"]):
            rna_ev = integ.parse_rna(config["rna_table"],
                                     gene_col=config.get("rna_gene_col"),
                                     species=species)

        merged = integ.integrate(homer=homer_ev, tomtom=tomtom_ev,
                                 chipatlas=chip_ev, tobias=tobias_ev,
                                 rna=rna_ev)
        integrated_tsv = os.path.join(save_dir,
                                      "integrated_tf_evidence.tsv")
        merged.to_csv(integrated_tsv, sep="\t", index=False)
        set_stage(job_dir, "integrate", "done")
        logger.info(f"Integrated table: {len(merged)} TFs")

        # --- ZIP (large files such as bigWig are excluded) ---
        update_status(job_dir, step="Creating ZIP archive...",
                      progress_pct=97)
        zip_path = os.path.join(save_dir, "motif_tf_pipeline.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(save_dir):
                for fname in files:
                    fp = os.path.join(root, fname)
                    if fp == zip_path or fname.endswith((".tmp", ".bw")):
                        continue
                    if os.path.getsize(fp) > 100 * 1024 * 1024:
                        continue
                    zf.write(fp, os.path.relpath(fp, save_dir))

        update_status(job_dir, status="done",
                      step=f"Complete — {len(merged)} TFs in evidence table",
                      progress_pct=100, finished_at=now_iso(),
                      zip_path=zip_path,
                      integrated_tsv=integrated_tsv,
                      homer_out=homer_out)
        logger.info(f"Done → {save_dir}")

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Fatal error: {tb}")
        update_status(job_dir, status="error", step="Error",
                      progress_pct=0, finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 motif_tf_pipeline_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
