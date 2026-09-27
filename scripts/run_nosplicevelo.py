#!/usr/bin/env python
"""
noSpliceVelo runner script
This script is called from the main Streamlit app via subprocess.
It should be run in a conda environment where noSpliceVelo is installed.

noSpliceVelo infers RNA velocity without separating unspliced and spliced transcripts.
Reference: https://github.com/Tarun-Mahajan/noSpliceVelo

Usage:
    python run_nosplicevelo.py input.h5ad output.h5ad --label celltype [options]
"""

import sys
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description='Run noSpliceVelo analysis')
    parser.add_argument('input_file', help='Input h5ad file path')
    parser.add_argument('output_file', help='Output h5ad file path')
    parser.add_argument('--label', required=True, help='Column name for cell type/cluster labels')

    # Preprocessing parameters
    parser.add_argument('--n-top-genes', type=int, default=2000,
                        help='Number of highly variable genes')
    parser.add_argument('--n-lvg', type=int, default=5000,
                        help='Number of lowly variable genes for capture efficiency')
    parser.add_argument('--n-pcs', type=int, default=30,
                        help='Number of PCs')
    parser.add_argument('--n-neighbors', type=int, default=30,
                        help='Number of neighbors')

    # Model parameters
    parser.add_argument('--gpu', type=int, default=-1,
                        help='GPU device ID (-1 for CPU)')
    parser.add_argument('--n-hidden', type=int, default=128,
                        help='Hidden layer dimension')
    parser.add_argument('--n-latent', type=int, default=10,
                        help='Latent space dimension')
    parser.add_argument('--tmax', type=float, default=24,
                        help='Maximum time for velocity model')
    parser.add_argument('--n-states', type=int, default=2,
                        help='Number of states')

    # Training parameters
    parser.add_argument('--scvi-epochs', type=int, default=10000,
                        help='Maximum epochs for SCVIModified (Stage 1)')
    parser.add_argument('--velo-epochs', type=int, default=100000,
                        help='Maximum epochs for noSpliceVelo (Stage 2)')
    parser.add_argument('--batch-size', type=int, default=512,
                        help='Batch size for training')
    parser.add_argument('--early-stopping-patience', type=int, default=100,
                        help='Early stopping patience for SCVIModified')
    parser.add_argument('--velo-patience', type=int, default=1500,
                        help='Early stopping patience for noSpliceVelo')

    # Quality filtering
    parser.add_argument('--rmse-thresh', type=float, default=0.1,
                        help='RMSE threshold for gene filtering')
    parser.add_argument('--burst-thresh', type=float, default=2.0,
                        help='Burst threshold for gene filtering')

    args = parser.parse_args()

    print(f"[noSpliceVelo] Loading input file: {args.input_file}")

    # Set GPU device
    if args.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[noSpliceVelo] Using GPU: {args.gpu}")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print("[noSpliceVelo] Using CPU mode")

    try:
        import anndata as ad
        import scanpy as sc
        import scvelo as scv
        import numpy as np
        import torch
        import torch.nn.functional as F

        # Import noSpliceVelo modules
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

        # Try to import from noSpliceVelo package
        try:
            from nosplicevelo_model import noSpliceVelo
            from scvi_modified_capture_efficiency_model import SCVIModified
            from utils_RNA_velocity import get_nosplicevelo_ll_params
            import new_velocity_graph
        except ImportError:
            # Try alternative import paths
            from src.nosplicevelo_model import noSpliceVelo
            from src.scvi_modified_capture_efficiency_model import SCVIModified
            from src.utils_RNA_velocity import get_nosplicevelo_ll_params
            from src import new_velocity_graph

    except ImportError as e:
        print(f"[noSpliceVelo] ERROR: Failed to import required packages: {e}")
        print("[noSpliceVelo] Make sure you're running this in the noSpliceVelo conda environment")
        print("[noSpliceVelo] Required: scanpy, scvelo, torch, scvi-tools, noSpliceVelo")
        sys.exit(1)

    # Determine device
    device_ = "cuda" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    print(f"[noSpliceVelo] Device: {device_}")

    # Load data
    try:
        adata = sc.read_h5ad(args.input_file)
        print(f"[noSpliceVelo] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[noSpliceVelo] ERROR: Failed to load input file: {e}")
        sys.exit(1)

    # Check label column
    if args.label not in adata.obs.columns:
        print(f"[noSpliceVelo] ERROR: Label column '{args.label}' not found")
        print(f"[noSpliceVelo] Available: {list(adata.obs.columns)}")
        sys.exit(1)

    # Create working copy
    adata_pan = adata.copy()

    # ================================================================
    # STAGE 0: Preprocessing
    # ================================================================
    print("[noSpliceVelo] === STAGE 0: Preprocessing ===")

    try:
        # Filter genes
        sc.pp.filter_genes(adata_pan, min_counts=3)
        print(f"[noSpliceVelo] After gene filtering: {adata_pan.n_vars} genes")

        # Store raw counts
        adata_pan.layers['counts'] = adata_pan.X.copy()

        # Normalize and log transform
        sc.pp.normalize_total(adata_pan, target_sum=1e4)
        sc.pp.log1p(adata_pan)
        adata_pan.layers['log_counts'] = adata_pan.X.copy()

        # Select highly variable genes
        sc.pp.highly_variable_genes(
            adata_pan,
            n_top_genes=args.n_top_genes,
            subset=False,
            layer="log_counts",
            flavor="seurat"
        )
        print(f"[noSpliceVelo] Selected {args.n_top_genes} highly variable genes")

        # Calculate capture efficiency from lowly variable genes
        print("[noSpliceVelo] Computing capture efficiency from lowly variable genes...")
        id_order_LVG = np.argsort(adata_pan.var['dispersions'].values)[:args.n_lvg]
        capture_eff = np.array(
            adata_pan.layers['counts'][:, id_order_LVG].sum(axis=1)
        ).flatten()
        capture_eff = capture_eff / np.mean(capture_eff) * 0.1
        adata_pan.obs['capture_efficiency'] = capture_eff
        print(f"[noSpliceVelo] Capture efficiency range: {capture_eff.min():.4f} - {capture_eff.max():.4f}")

    except Exception as e:
        print(f"[noSpliceVelo] ERROR during preprocessing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # STAGE 1: SCVIModified (Variational Autoencoder)
    # ================================================================
    print("[noSpliceVelo] === STAGE 1: SCVIModified Training ===")

    try:
        # Setup data for SCVIModified
        SCVIModified.setup_anndata(
            adata_pan,
            layer="counts",
            size_factor_key='capture_efficiency'
        )

        # Create model
        model_scvi = SCVIModified(
            adata_pan,
            burst_B_gene=False,
            var_activation=F.softplus,
            device_=device_,
            n_hidden=args.n_hidden,
            n_latent=args.n_latent,
            log_variational=True,
            fac_loss_noise=1e-5
        )

        print(f"[noSpliceVelo] Training SCVIModified (max {args.scvi_epochs} epochs)...")
        model_scvi.train(
            max_epochs=args.scvi_epochs,
            batch_size=args.batch_size,
            train_size=0.9,
            validation_size=0.1,
            early_stopping=True,
            early_stopping_patience=args.early_stopping_patience
        )
        print("[noSpliceVelo] SCVIModified training complete")

        # Extract posterior parameters (with multiple repeats for stability)
        print("[noSpliceVelo] Extracting posterior parameters...")
        nrepeats = 10
        for n_ in range(nrepeats):
            params_scvi = model_scvi.get_likelihood_parameters_new()
            mu_tmp = params_scvi['mu'].copy()
            var_tmp = params_scvi['var'].copy()
            if n_ == 0:
                mu_scvi = mu_tmp.copy()
                var_scvi = var_tmp.copy()
            else:
                mu_scvi += mu_tmp.copy()
                var_scvi += var_tmp.copy()
        mu_scvi /= nrepeats
        var_scvi /= nrepeats

        # Smooth estimates using KNN in latent space
        print("[noSpliceVelo] Smoothing with KNN in latent space...")
        z_latent = model_scvi.get_latent_representation()
        n_nbers = args.n_neighbors
        mu_scvi_smooth = np.zeros_like(mu_scvi)
        var_scvi_smooth = np.zeros_like(var_scvi)

        for cell_ in range(adata_pan.shape[0]):
            dist_z = ((z_latent[cell_, :] - z_latent)**2.0).sum(1)
            id_cells = np.argsort(dist_z)[:(n_nbers + 1)]
            mu_scvi_smooth[cell_, :] = np.mean(mu_scvi[id_cells, :], axis=0)
            var_scvi_smooth[cell_, :] = np.mean(var_scvi[id_cells, :], axis=0)

        print("[noSpliceVelo] Stage 1 complete")

    except Exception as e:
        print(f"[noSpliceVelo] ERROR during Stage 1: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # STAGE 2: noSpliceVelo (Velocity Inference)
    # ================================================================
    print("[noSpliceVelo] === STAGE 2: noSpliceVelo Training ===")

    try:
        # Prepare data with smoothed estimates
        adata_pan_velo = adata_pan.copy()
        adata_pan_velo.layers['mu'] = mu_scvi_smooth.copy()
        adata_pan_velo.layers['std'] = np.sqrt(var_scvi_smooth.copy())

        # Calculate scaling parameters
        fac_multiply = 5.0
        mu_max = np.max(mu_scvi_smooth, axis=0) * fac_multiply + 1
        var_max = np.max(var_scvi_smooth, axis=0) * fac_multiply + 1
        mu_max_torch = torch.tensor(mu_max).float()
        var_max_torch = torch.tensor(var_max).float()

        if device_ == "cuda":
            mu_max_torch = mu_max_torch.cuda()
            var_max_torch = var_max_torch.cuda()

        # Setup data for noSpliceVelo
        noSpliceVelo.setup_anndata(
            adata_pan_velo,
            layer='counts',
            continuous_covariate_keys=['capture_efficiency'],
            mean_layer='mu',
            std_layer='std'
        )

        # Create model
        model_nosplicevelo = noSpliceVelo(
            adata_pan_velo,
            dispersion='gene-cell',
            gene_likelihood='nb',
            tmax=args.tmax,
            var_activation=F.softplus,
            n_states=args.n_states,
            n_hidden=args.n_hidden,
            n_latent=args.n_latent,
            burst_B_gene=True,
            burst_f_gene=True,
            mu_max=mu_max_torch,
            var_max=var_max_torch
        )

        print(f"[noSpliceVelo] Training noSpliceVelo (max {args.velo_epochs} epochs)...")
        model_nosplicevelo.train(
            max_epochs=args.velo_epochs,
            batch_size=args.batch_size,
            train_size=0.9,
            validation_size=0.1,
            early_stopping=True,
            early_stopping_patience=args.velo_patience
        )
        print("[noSpliceVelo] noSpliceVelo training complete")

        # Extract velocity parameters
        print("[noSpliceVelo] Extracting velocity parameters...")
        params_all = get_nosplicevelo_ll_params(
            model_nosplicevelo,
            nboot=10,
            prob_thresh=0.5
        )

        mu_nosplicevelo = params_all['mu_all'].copy()
        var_nosplicevelo = params_all['var_all'].copy()
        velo_mu_nosplicevelo = params_all['velo_mu_all'].copy()
        velo_var_nosplicevelo = params_all['velo_var_all'].copy()

        print("[noSpliceVelo] Stage 2 complete")

    except Exception as e:
        print(f"[noSpliceVelo] ERROR during Stage 2: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # STAGE 3: Post-processing and Visualization Prep
    # ================================================================
    print("[noSpliceVelo] === STAGE 3: Post-processing ===")

    try:
        # Get latent representation for neighbor computation
        z_latent_velo = model_nosplicevelo.get_latent_representation()
        adata_pan_velo.obsm['X_latent'] = z_latent_velo

        # Compute neighbors in latent space
        scv.pp.neighbors(adata_pan_velo, n_pcs=args.n_pcs, n_neighbors=100, use_rep="X_latent")

        # Compute UMAP if not present
        if 'X_umap' not in adata_pan_velo.obsm:
            print("[noSpliceVelo] Computing UMAP...")
            sc.tl.umap(adata_pan_velo)

        # Store velocity in layers
        adata_pan_velo.layers['velocity'] = velo_mu_nosplicevelo
        adata_pan_velo.layers['velocity_nosplicevelo'] = velo_mu_nosplicevelo.copy()
        adata_pan_velo.layers['mu_nosplicevelo'] = mu_nosplicevelo

        # Compute velocity graph
        print("[noSpliceVelo] Computing velocity graph...")
        try:
            new_velocity_graph.velocity_graph(
                adata_pan_velo,
                xkey="mu_nosplicevelo",
                vkey="velocity_nosplicevelo"
            )
        except Exception as vg_error:
            print(f"[noSpliceVelo] Custom velocity_graph failed: {vg_error}")
            print("[noSpliceVelo] Falling back to scVelo velocity_graph...")
            scv.tl.velocity_graph(adata_pan_velo)

        # Compute velocity pseudotime
        print("[noSpliceVelo] Computing velocity pseudotime...")
        try:
            scv.tl.velocity_pseudotime(adata_pan_velo)
        except Exception as pt_error:
            print(f"[noSpliceVelo] WARNING: Could not compute pseudotime: {pt_error}")

        # Compute velocity confidence
        print("[noSpliceVelo] Computing velocity confidence...")
        try:
            scv.tl.velocity_confidence(adata_pan_velo)
        except Exception as conf_error:
            print(f"[noSpliceVelo] WARNING: Could not compute confidence: {conf_error}")

        print("[noSpliceVelo] Stage 3 complete")

    except Exception as e:
        print(f"[noSpliceVelo] ERROR during Stage 3: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # Save output
    # ================================================================
    print(f"[noSpliceVelo] Saving output to: {args.output_file}")
    try:
        # Clean up for saving
        adata_out = adata_pan_velo.copy()

        # Remove any non-serializable objects
        if 'neighbors' in adata_out.uns:
            # Keep only essential neighbor info
            pass

        adata_out.write(args.output_file)
        print("[noSpliceVelo] Output saved successfully")
    except Exception as e:
        print(f"[noSpliceVelo] ERROR: Failed to save output: {e}")
        sys.exit(1)

    print("[noSpliceVelo] Analysis complete!")
    sys.exit(0)


if __name__ == "__main__":
    main()
