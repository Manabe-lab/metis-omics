#!/usr/bin/env python
"""
DeepVelo runner script
This script is called from the main Streamlit app via subprocess.
It should be run in a conda environment where DeepVelo is installed.

Usage:
    python run_deepvelo.py input.h5ad output.h5ad [--preprocess]
"""

import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description='Run DeepVelo analysis')
    parser.add_argument('input_file', help='Input h5ad file path')
    parser.add_argument('output_file', help='Output h5ad file path')
    parser.add_argument('--preprocess', action='store_true',
                        help='Run scVelo preprocessing before DeepVelo')
    parser.add_argument('--min-shared-counts', type=int, default=20,
                        help='Minimum shared counts for filtering')
    parser.add_argument('--n-top-genes', type=int, default=2000,
                        help='Number of top genes')
    parser.add_argument('--n-pcs', type=int, default=30,
                        help='Number of PCs for moments')
    parser.add_argument('--n-neighbors', type=int, default=30,
                        help='Number of neighbors for moments')

    args = parser.parse_args()

    print(f"[DeepVelo] Loading input file: {args.input_file}")

    try:
        import scanpy as sc
        import scvelo as scv
        import deepvelo as dv
        import numpy as np
    except ImportError as e:
        print(f"[DeepVelo] ERROR: Failed to import required packages: {e}")
        print("[DeepVelo] Make sure you're running this in the DeepVelo conda environment")
        sys.exit(1)

    # Load data
    try:
        adata = sc.read_h5ad(args.input_file)
        print(f"[DeepVelo] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[DeepVelo] ERROR: Failed to load input file: {e}")
        sys.exit(1)

    # Check required layers
    if 'spliced' not in adata.layers or 'unspliced' not in adata.layers:
        print("[DeepVelo] ERROR: Missing spliced/unspliced layers")
        sys.exit(1)

    # Preprocessing if needed
    if args.preprocess:
        print("[DeepVelo] Running preprocessing...")

        try:
            scv.pp.filter_and_normalize(
                adata,
                min_shared_counts=args.min_shared_counts,
                n_top_genes=args.n_top_genes
            )
            print(f"[DeepVelo] Filtered to {adata.n_vars} genes")

            scv.pp.moments(adata, n_pcs=args.n_pcs, n_neighbors=args.n_neighbors)
            print("[DeepVelo] Computed moments")
        except Exception as e:
            print(f"[DeepVelo] ERROR during preprocessing: {e}")
            sys.exit(1)
    else:
        # Check if moments exist
        if 'Ms' not in adata.layers or 'Mu' not in adata.layers:
            print("[DeepVelo] WARNING: Moments not found, computing...")
            try:
                scv.pp.moments(adata, n_pcs=args.n_pcs, n_neighbors=args.n_neighbors)
                print("[DeepVelo] Computed moments")
            except Exception as e:
                print(f"[DeepVelo] ERROR computing moments: {e}")
                sys.exit(1)

    # Preserve original scVelo velocity if it exists
    if 'velocity' in adata.layers and 'velocity_scvelo' not in adata.layers:
        adata.layers['velocity_scvelo'] = adata.layers['velocity'].copy()
        print("[DeepVelo] Saved original velocity to 'velocity_scvelo' layer")

    # Run DeepVelo
    print("[DeepVelo] Running DeepVelo velocity estimation...")
    try:
        from deepvelo import train, Constants
        from deepvelo.utils import velocity, update_dict
        from deepvelo.utils.preprocess import autoset_coeff_s

        # Step 1: Compute initial velocity (required before training)
        print("[DeepVelo] Computing initial velocity...")
        velocity(adata, mask_zero=False)
        print("[DeepVelo] Initial velocity computed")

        # Step 2: Configure DeepVelo
        # Auto-set coeff_s based on spliced/unspliced ratio (recommended by tutorial)
        try:
            coeff_s = autoset_coeff_s(adata)
            print(f"[DeepVelo] Auto-set coeff_s = {coeff_s}")
        except Exception as e:
            coeff_s = 1.0
            print(f"[DeepVelo] Could not auto-set coeff_s: {e}, using default {coeff_s}")

        # Build configs using update_dict (as shown in tutorial)
        configs = {
            "name": "DeepVelo",
            "loss": {"args": {"coeff_s": coeff_s}},
            "trainer": {
                "epochs": 100,
                "verbosity": 1,
                "tensorboard": False,
            }
        }
        configs = update_dict(Constants.default_configs, configs)

        # Step 3: Run training
        print("[DeepVelo] Starting training...")
        train(adata, configs, verbose=False)

        print("[DeepVelo] DeepVelo velocity computed successfully")

        # Save DeepVelo velocity to a separate layer
        if 'velocity' in adata.layers:
            adata.layers['velocity_deepvelo'] = adata.layers['velocity'].copy()
            print("[DeepVelo] Saved velocity to 'velocity_deepvelo' layer")
        else:
            print("[DeepVelo] WARNING: velocity layer not found after training")

    except Exception as e:
        print(f"[DeepVelo] ERROR during DeepVelo computation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Compute velocity graph
    print("[DeepVelo] Computing velocity graph...")
    try:
        scv.tl.velocity_graph(adata)
        print("[DeepVelo] Velocity graph computed")
    except Exception as e:
        print(f"[DeepVelo] WARNING: Failed to compute velocity graph: {e}")

    # Compute velocity confidence
    print("[DeepVelo] Computing velocity confidence...")
    try:
        scv.tl.velocity_confidence(adata)
        print("[DeepVelo] Velocity confidence computed")
    except Exception as e:
        print(f"[DeepVelo] WARNING: Failed to compute velocity confidence: {e}")

    # Save output
    print(f"[DeepVelo] Saving output to: {args.output_file}")
    try:
        adata.write(args.output_file)
        print("[DeepVelo] Output saved successfully")
    except Exception as e:
        print(f"[DeepVelo] ERROR: Failed to save output: {e}")
        sys.exit(1)

    print("[DeepVelo] Analysis complete!")
    sys.exit(0)

if __name__ == "__main__":
    main()
