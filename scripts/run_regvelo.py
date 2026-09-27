#!/usr/bin/env python
"""
RegVelo runner script
This script is called from the main Streamlit app via subprocess.
It should be run in a conda environment where RegVelo is installed.

RegVelo (theislab/regvelo) estimates gene-regulatory-informed RNA velocity.
Unlike other velocity methods, it requires a *prior gene regulatory network*
(GRN): a TF -> target skeleton that constrains the dynamics.

Reference:
    Wang et al. (2024) "RegVelo: gene-regulatory-informed dynamics of single cells"
    bioRxiv. https://doi.org/10.1101/2024.12.11.627935

Usage:
    python run_regvelo.py input.h5ad output.h5ad --grn grn.csv [options]
"""

import os
import sys
import argparse


def load_prior_grn(grn_path):
    """Load a prior GRN and return it as a target x TF DataFrame.

    Accepts two formats (auto-detected):

    1. Edge list (e.g. pySCENIC adjacencies): a table with one row per
       TF->target edge. Columns are matched case-insensitively:
         - regulator: 'TF', 'regulator', 'source', 'from'
         - target:    'target', 'gene', 'to'
         - weight:    'importance', 'weight', 'score' (optional, default 1.0)
       Returned as a pivoted matrix (rows = targets, columns = TFs).

    2. Adjacency matrix: a square-ish table whose first column is the row
       index (gene names) and whose header is gene names. It is returned as
       a (targets x TFs) DataFrame as given. The orientation is determined
       upstream via --grn-orientation.
    """
    import pandas as pd

    sep = "\t" if grn_path.lower().endswith((".tsv", ".txt")) else ","
    if grn_path.lower().endswith((".parquet", ".pq")):
        df = pd.read_parquet(grn_path)
    else:
        # Read without forcing an index so we can detect the format
        df = pd.read_csv(grn_path, sep=sep)

    cols_lower = {c.lower(): c for c in df.columns}

    reg_aliases = ["tf", "regulator", "regulators", "source", "from"]
    tgt_aliases = ["target", "targets", "gene", "to"]
    wt_aliases = ["importance", "weight", "weights", "score", "coef"]

    reg_col = next((cols_lower[a] for a in reg_aliases if a in cols_lower), None)
    tgt_col = next((cols_lower[a] for a in tgt_aliases if a in cols_lower), None)

    if reg_col is not None and tgt_col is not None:
        # ---- Edge-list format ----
        wt_col = next((cols_lower[a] for a in wt_aliases if a in cols_lower), None)
        edges = df[[reg_col, tgt_col]].copy()
        edges.columns = ["TF", "target"]
        edges["weight"] = df[wt_col].values if wt_col is not None else 1.0
        # Pivot to targets (rows) x TFs (cols)
        gt_net = (
            edges.groupby(["target", "TF"])["weight"].max()
            .unstack(fill_value=0.0)
        )
        gt_net.index.name = None
        gt_net.columns.name = None
        print(f"[RegVelo] Loaded edge-list GRN: {edges.shape[0]} edges, "
              f"{gt_net.shape[1]} TFs, {gt_net.shape[0]} targets")
        return gt_net

    # ---- Matrix format ----
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    df.index.name = None
    df.columns = df.columns.astype(str)
    print(f"[RegVelo] Loaded matrix GRN: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run RegVelo analysis")
    parser.add_argument("input_file", help="Input h5ad file path")
    parser.add_argument("output_file", help="Output h5ad file path")
    parser.add_argument("--grn", required=True,
                        help="Prior GRN file (edge list or adjacency matrix)")
    parser.add_argument("--grn-orientation", choices=["target_x_tf", "tf_x_target"],
                        default="target_x_tf",
                        help="For matrix GRNs: are rows targets (default) or TFs?")
    parser.add_argument("--tf-source", choices=["grn", "is_tf"], default="grn",
                        help="Where to get the TF list: GRN regulators (default) "
                             "or adata.var['is_tf']")
    parser.add_argument("--soft-constraint", action="store_true", default=False,
                        help="Use soft GRN constraint (default: hard constraint, "
                             "matching the RegVelo tutorials)")
    parser.add_argument("--lam", type=float, default=1.0,
                        help="lam (lambda1): weight of the prior GRN term")
    parser.add_argument("--lam2", type=float, default=0.0,
                        help="lam2 (lambda2): sparsity (L1) regularization on the GRN")

    parser.add_argument("--n-pcs", type=int, default=50, help="Number of PCs")
    parser.add_argument("--n-neighbors", type=int, default=30, help="Number of neighbors")
    parser.add_argument("--max-epochs", type=int, default=0,
                        help="Max training epochs (0 = RegVelo default of 1500)")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="Learning rate (RegVelo default 0.01)")
    parser.add_argument("--n-samples", type=int, default=30,
                        help="Posterior samples for set_output")
    parser.add_argument("--gpu", type=int, default=-1,
                        help="GPU device ID (-1 for CPU)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--save-model", default=None,
                        help="Directory to save the trained REGVELOVI model "
                             "(required for downstream in silico perturbation)")

    args = parser.parse_args()

    # GPU selection must happen before torch is imported
    if args.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    print(f"[RegVelo] Loading input file: {args.input_file}")

    try:
        import numpy as np
        import scanpy as sc
        import scvelo as scv
        import torch
        import scvi
        import regvelo as rgv
        from regvelo import REGVELOVI
    except ImportError as e:
        print(f"[RegVelo] ERROR: Failed to import required packages: {e}")
        print("[RegVelo] Make sure you're running this in the RegVelo conda environment")
        print("[RegVelo] Required packages: regvelo, scvi-tools, scvelo, scanpy, torch")
        sys.exit(1)

    scvi.settings.seed = args.seed

    # Load data
    try:
        adata = sc.read_h5ad(args.input_file)
        print(f"[RegVelo] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[RegVelo] ERROR: Failed to load input file: {e}")
        sys.exit(1)

    # Check required layers
    if "spliced" not in adata.layers or "unspliced" not in adata.layers:
        print("[RegVelo] ERROR: Missing spliced/unspliced layers")
        sys.exit(1)

    # Compute moments (Ms / Mu) if not already present
    if "Ms" not in adata.layers or "Mu" not in adata.layers:
        print("[RegVelo] Computing neighbors and moments (Ms/Mu)...")
        try:
            sc.pp.neighbors(adata, n_neighbors=args.n_neighbors, n_pcs=args.n_pcs)
            scv.pp.moments(adata, n_pcs=args.n_pcs, n_neighbors=args.n_neighbors)
            print("[RegVelo] Moments computed")
        except Exception as e:
            print(f"[RegVelo] ERROR computing moments: {e}")
            sys.exit(1)
    else:
        print("[RegVelo] Using existing Ms/Mu moments")

    # Preserve original scVelo velocity if it exists
    if "velocity" in adata.layers and "velocity_scvelo" not in adata.layers:
        adata.layers["velocity_scvelo"] = adata.layers["velocity"].copy()
        print("[RegVelo] Saved original velocity to 'velocity_scvelo' layer")

    # Load prior GRN
    print("[RegVelo] Loading prior GRN...")
    try:
        gt_net = load_prior_grn(args.grn)
        if args.grn_orientation == "tf_x_target":
            # set_prior_grn expects rows=targets, cols=TFs
            gt_net = gt_net.T
            print("[RegVelo] Transposed matrix GRN to target x TF orientation")
    except Exception as e:
        print(f"[RegVelo] ERROR loading prior GRN: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # RegVelo preprocessing (min-max scaling + R2 filtering)
    print("[RegVelo] Running RegVelo preprocessing (preprocess_data)...")
    try:
        adata = rgv.pp.preprocess_data(adata)
        print(f"[RegVelo] After preprocessing: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[RegVelo] ERROR during preprocess_data: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Incorporate the prior GRN
    print("[RegVelo] Setting prior GRN (set_prior_grn)...")
    try:
        adata = rgv.pp.set_prior_grn(adata, gt_net)
        print(f"[RegVelo] After set_prior_grn: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[RegVelo] ERROR during set_prior_grn: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    if "skeleton" not in adata.uns:
        print("[RegVelo] ERROR: 'skeleton' not found in adata.uns after set_prior_grn")
        sys.exit(1)

    # Build the regulator (TF) list
    if args.tf_source == "is_tf" and "is_tf" in adata.var.columns:
        TF = adata.var_names[adata.var["is_tf"].astype(bool)].tolist()
        print(f"[RegVelo] TF list from adata.var['is_tf']: {len(TF)} TFs")
    else:
        if "regulators" in adata.uns:
            TF = list(adata.uns["regulators"])
        else:
            TF = list(gt_net.columns)
        print(f"[RegVelo] TF list from GRN regulators: {len(TF)} TFs")

    TF = list(set(TF).intersection(set(adata.var_names)))
    print(f"[RegVelo] TFs present in data: {len(TF)}")
    if len(TF) == 0:
        print("[RegVelo] ERROR: No TFs from the prior GRN are present in the data. "
              "Check that GRN gene names match adata.var_names.")
        sys.exit(1)

    # Skeleton -> torch tensor
    W = adata.uns["skeleton"].copy()
    W = torch.tensor(np.array(W))

    # Set up and train the model
    print("[RegVelo] Setting up AnnData for REGVELOVI...")
    try:
        REGVELOVI.setup_anndata(adata, spliced_layer="Ms", unspliced_layer="Mu")
        reg_vae = REGVELOVI(
            adata,
            W=W.T,
            regulators=TF,
            soft_constraint=args.soft_constraint,
            lam=args.lam,
            lam2=args.lam2,
        )
        print(f"[RegVelo] Model created (soft_constraint={args.soft_constraint}, "
              f"lam={args.lam}, lam2={args.lam2})")
    except Exception as e:
        print(f"[RegVelo] ERROR creating REGVELOVI model: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("[RegVelo] Training model (this may take several minutes)...")
    accelerator = "gpu" if args.gpu >= 0 else "cpu"
    train_kwargs = {"accelerator": accelerator, "lr": args.lr}
    if args.gpu >= 0:
        train_kwargs["devices"] = [0]  # CUDA_VISIBLE_DEVICES already remaps
    if args.max_epochs > 0:
        train_kwargs["max_epochs"] = args.max_epochs
    print(f"[RegVelo] Training on {accelerator}, kwargs: {train_kwargs}")

    try:
        reg_vae.train(**train_kwargs)
        print("[RegVelo] Training complete")
    except Exception as e:
        print(f"[RegVelo] ERROR during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Write inference results back into adata
    print("[RegVelo] Writing model outputs (set_output)...")
    try:
        rgv.tl.set_output(adata, reg_vae, n_samples=args.n_samples,
                          batch_size=adata.n_obs)
        print("[RegVelo] velocity / latent time / kinetic params added")
    except Exception as e:
        print(f"[RegVelo] ERROR during set_output: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Keep a labelled copy of the RegVelo velocity
    if "velocity" in adata.layers:
        adata.layers["velocity_regvelo"] = adata.layers["velocity"].copy()
        print("[RegVelo] Saved velocity to 'velocity_regvelo' layer")
    else:
        print("[RegVelo] WARNING: velocity layer not found after set_output")

    # Save the trained model (needed for in silico perturbation downstream)
    if args.save_model:
        print(f"[RegVelo] Saving trained model to: {args.save_model}")
        try:
            reg_vae.save(args.save_model, overwrite=True, save_anndata=True)
            print("[RegVelo] Model saved (model.pt + adata.h5ad)")
        except Exception as e:
            print(f"[RegVelo] WARNING: Failed to save model: {e}")

    # Downstream velocity graph / confidence / pseudotime (scVelo helpers)
    print("[RegVelo] Computing velocity graph...")
    try:
        scv.tl.velocity_graph(adata)
        print("[RegVelo] Velocity graph computed")
    except Exception as e:
        print(f"[RegVelo] WARNING: Failed to compute velocity graph: {e}")

    print("[RegVelo] Computing velocity confidence...")
    try:
        scv.tl.velocity_confidence(adata)
        print("[RegVelo] Velocity confidence computed")
    except Exception as e:
        print(f"[RegVelo] WARNING: Failed to compute velocity confidence: {e}")

    print("[RegVelo] Computing velocity pseudotime...")
    try:
        scv.tl.velocity_pseudotime(adata)
        print("[RegVelo] Velocity pseudotime computed")
    except Exception as e:
        print(f"[RegVelo] WARNING: Failed to compute velocity pseudotime: {e}")

    # Save output
    print(f"[RegVelo] Saving output to: {args.output_file}")
    try:
        adata.write(args.output_file)
        print("[RegVelo] Output saved successfully")
    except Exception as e:
        print(f"[RegVelo] ERROR: Failed to save output: {e}")
        sys.exit(1)

    print("[RegVelo] Analysis complete!")
    sys.exit(0)


if __name__ == "__main__":
    main()
