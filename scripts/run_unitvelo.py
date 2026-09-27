#!/usr/bin/env python
"""
UniTVelo runner script
This script is called from the main Streamlit app via subprocess.
It should be run in a conda environment where UniTVelo is installed.

Usage:
    python run_unitvelo.py input.h5ad output.h5ad --label celltype [options]
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description='Run UniTVelo analysis')
    parser.add_argument('input_file', help='Input h5ad file path')
    parser.add_argument('output_file', help='Output h5ad file path')
    parser.add_argument('--label', required=True, help='Column name for cell type/cluster labels')
    parser.add_argument('--preprocess', action='store_true',
                        help='Run scVelo preprocessing before UniTVelo')
    parser.add_argument('--min-shared-counts', type=int, default=20,
                        help='Minimum shared counts for filtering')
    parser.add_argument('--n-top-genes', type=int, default=2000,
                        help='Number of top genes')
    parser.add_argument('--n-pcs', type=int, default=30,
                        help='Number of PCs')
    parser.add_argument('--n-neighbors', type=int, default=30,
                        help='Number of neighbors')

    # UniTVelo specific parameters
    parser.add_argument('--fit-option', type=str, default='1',
                        choices=['1', '2'],
                        help='Fitting mode: 1=Unified-time, 2=Independent')
    parser.add_argument('--gpu', type=int, default=-1,
                        help='GPU device ID (-1 for CPU)')
    parser.add_argument('--r2-adjust', action='store_true', default=True,
                        help='Use R2 adjustment')
    parser.add_argument('--no-r2-adjust', dest='r2_adjust', action='store_false',
                        help='Disable R2 adjustment')
    parser.add_argument('--learning-rate', type=float, default=0.01,
                        help='Learning rate for optimization')
    parser.add_argument('--max-iter', type=int, default=12000,
                        help='Maximum iterations')
    parser.add_argument('--iroot', type=str, default=None,
                        help='Root cell cluster for time initialization')

    args = parser.parse_args()

    print(f"[UniTVelo] Loading input file: {args.input_file}")

    try:
        import scanpy as sc
        import scvelo as scv
        import unitvelo as utv
        import numpy as np
    except ImportError as e:
        print(f"[UniTVelo] ERROR: Failed to import required packages: {e}")
        print("[UniTVelo] Make sure you're running this in the UniTVelo conda environment")
        print("[UniTVelo] Required packages: scanpy, scvelo, unitvelo, tensorflow")
        sys.exit(1)

    # Load data
    try:
        adata = sc.read_h5ad(args.input_file)
        print(f"[UniTVelo] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[UniTVelo] ERROR: Failed to load input file: {e}")
        sys.exit(1)

    # Check required layers
    if 'spliced' not in adata.layers or 'unspliced' not in adata.layers:
        print("[UniTVelo] ERROR: Missing spliced/unspliced layers")
        sys.exit(1)

    # Check label column
    if args.label not in adata.obs.columns:
        print(f"[UniTVelo] ERROR: Label column '{args.label}' not found in adata.obs")
        print(f"[UniTVelo] Available columns: {list(adata.obs.columns)}")
        sys.exit(1)

    # Preprocessing if needed
    if args.preprocess:
        print("[UniTVelo] Running preprocessing...")

        try:
            scv.pp.filter_and_normalize(
                adata,
                min_shared_counts=args.min_shared_counts,
                n_top_genes=args.n_top_genes
            )
            print(f"[UniTVelo] Filtered to {adata.n_vars} genes")

            scv.pp.moments(adata, n_pcs=args.n_pcs, n_neighbors=args.n_neighbors)
            print("[UniTVelo] Computed moments")
        except Exception as e:
            print(f"[UniTVelo] ERROR during preprocessing: {e}")
            sys.exit(1)

    # Preserve original scVelo velocity if it exists
    if 'velocity' in adata.layers and 'velocity_scvelo' not in adata.layers:
        adata.layers['velocity_scvelo'] = adata.layers['velocity'].copy()
        print("[UniTVelo] Saved original velocity to 'velocity_scvelo' layer")

    # Configure UniTVelo
    print("[UniTVelo] Configuring UniTVelo...")
    try:
        velo_config = utv.config.Configuration()

        # Set parameters from arguments
        velo_config.FIT_OPTION = args.fit_option
        velo_config.GPU = args.gpu
        velo_config.R2_ADJUST = args.r2_adjust
        velo_config.LEARNING_RATE = args.learning_rate
        velo_config.MAX_ITER = args.max_iter

        # Optional: set root cell for time initialization
        if args.iroot:
            velo_config.IROOT = args.iroot
            print(f"[UniTVelo] Using root cluster: {args.iroot}")

        # Additional recommended settings
        velo_config.N_TOP_GENES = args.n_top_genes
        velo_config.N_PCS = args.n_pcs
        velo_config.N_NEIGHBORS = args.n_neighbors

        fit_mode = "Unified-time" if args.fit_option == '1' else "Independent"
        device = "CPU" if args.gpu == -1 else f"GPU:{args.gpu}"
        print(f"[UniTVelo] Mode: {fit_mode}, Device: {device}")
        print(f"[UniTVelo] Learning rate: {args.learning_rate}, Max iterations: {args.max_iter}")

    except Exception as e:
        print(f"[UniTVelo] ERROR configuring UniTVelo: {e}")
        sys.exit(1)

    # Run UniTVelo
    print("[UniTVelo] Running UniTVelo velocity estimation...")
    print("[UniTVelo] This may take several minutes depending on dataset size and device...")

    try:
        # UniTVelo's run_model can accept adata object directly
        # Use normalize=False if data is already preprocessed
        normalize = args.preprocess  # Only normalize if we didn't preprocess

        adata = utv.run_model(
            adata,
            args.label,
            config_file=velo_config,
            normalize=not args.preprocess  # Don't double-normalize
        )

        print("[UniTVelo] UniTVelo velocity computed successfully")

        # Save UniTVelo velocity to a separate layer
        if 'velocity' in adata.layers:
            adata.layers['velocity_unitvelo'] = adata.layers['velocity'].copy()
            print("[UniTVelo] Saved velocity to 'velocity_unitvelo' layer")
        else:
            print("[UniTVelo] WARNING: velocity layer not found after UniTVelo")

    except Exception as e:
        print(f"[UniTVelo] ERROR during UniTVelo computation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Compute velocity graph
    print("[UniTVelo] Computing velocity graph...")
    try:
        scv.tl.velocity_graph(adata)
        print("[UniTVelo] Velocity graph computed")
    except Exception as e:
        print(f"[UniTVelo] WARNING: Failed to compute velocity graph: {e}")

    # Compute velocity confidence
    print("[UniTVelo] Computing velocity confidence...")
    try:
        scv.tl.velocity_confidence(adata)
        print("[UniTVelo] Velocity confidence computed")
    except Exception as e:
        print(f"[UniTVelo] WARNING: Failed to compute velocity confidence: {e}")

    # Compute velocity pseudotime
    print("[UniTVelo] Computing velocity pseudotime...")
    try:
        scv.tl.velocity_pseudotime(adata)
        print("[UniTVelo] Velocity pseudotime computed")
    except Exception as e:
        print(f"[UniTVelo] WARNING: Failed to compute velocity pseudotime: {e}")

    # Save output
    print(f"[UniTVelo] Saving output to: {args.output_file}")
    try:
        adata.write(args.output_file)
        print("[UniTVelo] Output saved successfully")
    except Exception as e:
        print(f"[UniTVelo] ERROR: Failed to save output: {e}")
        sys.exit(1)

    print("[UniTVelo] Analysis complete!")
    sys.exit(0)


if __name__ == "__main__":
    main()
