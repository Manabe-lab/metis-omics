#!/usr/bin/env python3
"""
compass_worker.py — Background worker for COMPASS (metabolic flux)

Usage: python3 compass_worker.py /path/to/job_dir

config.json:
    input_h5ad: input h5ad inside job_dir (hardlinked/copied at submit time)
    selected_layer: UI string such as "adata.X → CPM normalize"
    species: "mouse" | "human"
    metabolic_model: "Human1 (recommended)" | "RECON2 (legacy)" | "Mouse1"
    num_processes: int
    use_micropooling: bool
    microcluster_size: int | null
    lambda_value: float
    select_subsystems: str (comma-separated, may be empty)
    calc_metabolites: bool
    test_mode: bool
    output_prefix: str

Status transitions: queued → processing → done / error
Outputs: prepared_for_compass.h5ad, qc_distribution.png, qc_summary.json,
         output/reactions.tsv (+metabolites.tsv), scores.tsv
"""

import sys
import os
import re
import json
import logging
import traceback
import subprocess
from datetime import datetime

import numpy as np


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


def convert_penalty_to_score(penalty_df, min_range=1e-3):
    """Convert COMPASS penalties to scores (following the official
    postprocessing): score = -log(penalty + 1) → subtract the minimum to
    make non-negative → drop reactions with range < min_range.
    """
    score_df = -np.log(penalty_df + 1)
    score_df = score_df - score_df.min().min()
    reaction_range = score_df.max(axis=1) - score_df.min(axis=1)
    return score_df.loc[reaction_range >= min_range]


def _detect_groups(cell_names):
    groups = {}
    for i, name in enumerate(cell_names):
        u = name.upper()
        if "CTRL" in u or "CONTROL" in u:
            g = "CTRL"
        elif "HFD" in u:
            g = "HFD"
        elif "WT" in u:
            g = "WT"
        elif "KO" in u:
            g = "KO"
        else:
            g = "Other"
        groups.setdefault(g, []).append(i)
    return groups


def write_qc(job_dir, adata, total_counts_before, logger):
    """Write the library-size QC PNG and summary JSON."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        groups = _detect_groups(adata.obs_names.tolist())
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        ax1 = axes[0]
        if len(groups) > 1 and "Other" not in groups:
            for gname, idx in groups.items():
                ax1.hist(total_counts_before[idx], bins=30, alpha=0.6, label=gname)
            ax1.legend()
        else:
            ax1.hist(total_counts_before, bins=30, alpha=0.7, color="steelblue")
        ax1.set_xlabel("Total counts")
        ax1.set_ylabel("Number of cells")
        ax1.set_title("Before CPM normalization")
        ax1.ticklabel_format(style="scientific", axis="x", scilimits=(0, 0))

        ax2 = axes[1]
        X = adata.X[:, :1000]
        X = X.toarray() if hasattr(X, "toarray") else X
        Xn = X.flatten()
        Xn = Xn[Xn > 0]
        ax2.hist(np.log10(Xn + 1), bins=50, alpha=0.7, color="forestgreen")
        ax2.set_xlabel("log10(CPM + 1)")
        ax2.set_title("After CPM normalization")

        ax3 = axes[2]
        if len(groups) > 1 and "Other" not in groups:
            data = [total_counts_before[idx] for _, idx in sorted(groups.items())]
            labels = [f"{g}\n(n={len(idx)})" for g, idx in sorted(groups.items())]
            ax3.boxplot(data, labels=labels)
            ax3.set_ylabel("Total counts (before)")
            ax3.set_title("Library size by group")
            ax3.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
        else:
            ax3.axis("off")
        plt.tight_layout()
        png = os.path.join(job_dir, "qc_distribution.png")
        plt.savefig(png, dpi=110)
        plt.close(fig)

        summary = {"n_cells": int(len(total_counts_before)),
                   "mean": float(total_counts_before.mean()),
                   "groups": {}}
        if len(groups) > 1 and "Other" not in groups:
            means = {}
            for g, idx in groups.items():
                means[g] = float(total_counts_before[idx].mean())
                summary["groups"][g] = {"n": len(idx), "mean": means[g]}
            mn, mx = min(means.values()), max(means.values())
            summary["libsize_ratio"] = float(mx / mn) if mn > 0 else None
        with open(os.path.join(job_dir, "qc_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
    except Exception as e:
        logger.warning("QC plot failed: %s", e)


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("compass")
    logger.info("Worker started: %s", job_dir)

    try:
        import scanpy as sc
        import pandas as pd

        with open(os.path.join(job_dir, "config.json")) as f:
            config = json.load(f)

        update_status(job_dir, status="processing", step="Preparing data...",
                      started_at=now_iso(), progress_pct=3)

        # --- Layer selection + CPM normalization ---
        adata = sc.read_h5ad(config["input_h5ad"])
        selected_layer = config.get("selected_layer",
                                    "adata.X → CPM normalize")
        apply_cpm = "CPM normalize" in selected_layer

        if apply_cpm:
            if "adata.raw.X" in selected_layer:
                if adata.raw is None:
                    raise ValueError("adata.raw.X is not available")
                adata.X = adata.raw.X.copy()
            elif "adata.layers['" in selected_layer:
                layer_name = selected_layer.split("'")[1]
                if layer_name not in adata.layers:
                    raise ValueError(f"Layer '{layer_name}' not found")
                adata.X = adata.layers[layer_name].copy()
            total_before = np.array(adata.X.sum(axis=1)).flatten()
            sc.pp.normalize_total(adata, target_sum=1e6)
            update_status(job_dir, step="CPM normalized; writing QC...",
                          progress_pct=8)
            write_qc(job_dir, adata, total_before, logger)
        else:
            logger.info("CPM normalization skipped (use as-is)")

        prepared = os.path.join(job_dir, "prepared_for_compass.h5ad")
        adata.write_h5ad(prepared)
        n_cells = adata.n_obs
        del adata

        # --- COMPASS CLI ---
        output_dir = os.path.join(job_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        compass_bin = os.path.join(os.path.dirname(sys.executable), "compass")
        if not os.path.isfile(compass_bin):
            compass_bin = "compass"

        species_map = {"mouse": "mus_musculus", "human": "homo_sapiens"}
        cmd = [compass_bin,
               "--data", prepared,
               "--num-processes", str(config.get("num_processes", 8)),
               "--species", species_map[config["species"]],
               "--output-dir", output_dir]
        model = config.get("metabolic_model", "")
        for key in ("Human1", "Mouse1", "RECON2"):
            if key in model:
                cmd.extend(["--model", key])
                break
        if config.get("use_micropooling") and config.get("microcluster_size"):
            cmd.extend(["--microcluster-size",
                        str(config["microcluster_size"]),
                        "--microcluster-file",
                        os.path.join(output_dir, "microcluster_assignments.tsv")])
        if config.get("lambda_value", 0) > 0:
            cmd.extend(["--lambda", str(config["lambda_value"])])
        subsystems = (config.get("select_subsystems") or "").strip()
        if subsystems:
            subs = [s.strip() for s in subsystems.split(",") if s.strip()]
            if subs:
                sf = os.path.join(job_dir, "subsystems.txt")
                with open(sf, "w") as f:
                    f.write("\n".join(subs))
                cmd.extend(["--select-subsystems", sf])
        if config.get("calc_metabolites"):
            cmd.append("--calc-metabolites")
        if config.get("test_mode"):
            cmd.append("--test-mode")

        update_status(job_dir, step=f"Running COMPASS ({n_cells} cells)...",
                      progress_pct=10, command=" ".join(cmd))
        logger.info("Running: %s", " ".join(cmd))

        stdout_log = os.path.join(job_dir, "compass_stdout.log")
        pct_re = re.compile(r"(\d{1,3})%")
        with open(stdout_log, "w") as out:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    bufsize=1)
            last_pct = 10
            for line in proc.stdout:
                out.write(line)
                out.flush()
                m = pct_re.search(line)
                if m:
                    p = 10 + int(int(m.group(1)) * 0.75)  # map to 10-85
                    if p > last_pct:
                        last_pct = p
                        update_status(job_dir, progress_pct=p,
                                      step=f"COMPASS: {line.strip()[:100]}")
            proc.wait()
        if proc.returncode != 0:
            with open(stdout_log) as f:
                tail = f.read()[-2000:]
            raise RuntimeError(f"COMPASS exit {proc.returncode}:\n{tail}")

        # --- Convert penalties to scores ---
        update_status(job_dir, step="Converting penalties to scores...",
                      progress_pct=90)
        reactions_file = os.path.join(output_dir, "reactions.tsv")
        if not os.path.isfile(reactions_file):
            raise RuntimeError(f"Output not found: {reactions_file} "
                               f"(files: {os.listdir(output_dir)})")
        penalties = pd.read_csv(reactions_file, sep="\t", index_col=0)
        scores = convert_penalty_to_score(penalties)
        scores_file = os.path.join(job_dir, "scores.tsv")
        scores.to_csv(scores_file, sep="\t")

        metabolites_file = os.path.join(output_dir, "metabolites.tsv")
        update_status(
            job_dir, status="done", progress_pct=100, finished_at=now_iso(),
            step=(f"Complete: {len(scores)} reactions "
                  f"(raw {len(penalties)}) × {scores.shape[1]} cells"),
            reactions_tsv=reactions_file,
            scores_tsv=scores_file,
            metabolites_tsv=metabolites_file
            if os.path.isfile(metabolites_file) else None,
            output_dir=output_dir,
            prepared_h5ad=prepared,
            qc_png=os.path.join(job_dir, "qc_distribution.png")
            if os.path.isfile(os.path.join(job_dir, "qc_distribution.png"))
            else None,
        )
        logger.info("Done: %d reactions x %d cells", len(scores),
                    scores.shape[1])

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=str(e))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 compass_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
