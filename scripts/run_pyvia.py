#!/usr/bin/env python
"""
PyVIA runner script
This script is called from the main Streamlit app via subprocess.
It should be run in the pyvia_env conda environment.

Usage:
    python run_pyvia.py input.h5ad output.h5ad --root-cluster "Stem" \
        --cluster-key seurat_clusters --knn 30 \
        --data-key X_rna.scvi --n-dims 10 \
        --embedding-key X_umap
"""

import sys
import argparse
import os
import pickle


def generate_plots(args, v_final, embedding, cluster_labels,
                   terminal_clusters, terminal_labels, color_dict):
    """Generate all PyVIA plots. Called from both full analysis and replot mode."""
    import numpy as np
    from pyVIA import plotting_via as pv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(args.plot_dir, exist_ok=True)
    print(f"[PyVIA] Saving plots to {args.plot_dir}")

    figsize = (args.fig_width, args.fig_height)
    dpi = args.fig_dpi
    plt.rcParams['figure.figsize'] = figsize
    plt.rcParams['figure.dpi'] = dpi

    # Filter which plots to generate
    plot_types = getattr(args, 'plot_types', None)
    if plot_types:
        plot_types = set(plot_types.split(','))
    else:
        plot_types = None  # None means generate all

    def should_plot(name):
        return plot_types is None or name in plot_types

    # Set embedding on VIA object (needed for streamplot, atlas_view, etc.)
    v_final.embedding = embedding

    # 1. Pseudotime scatter
    if should_plot('pseudotime'):
        try:
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            scatter = ax.scatter(embedding[:, 0], embedding[:, 1],
                                 c=v_final.single_cell_pt_markov, cmap='plasma',
                                 s=5, alpha=0.7)
            plt.colorbar(scatter, ax=ax, label='Pseudotime')
            ax.set_title('PyVIA Pseudotime')
            ax.set_xlabel(args.embedding_key.replace('X_', '').upper() + ' 1')
            ax.set_ylabel(args.embedding_key.replace('X_', '').upper() + ' 2')
            fig.savefig(os.path.join(args.plot_dir, 'pseudotime.png'), dpi=dpi, bbox_inches='tight')
            plt.close(fig)
            print("[PyVIA] Saved pseudotime.png")
        except Exception as e:
            print(f"[PyVIA] WARNING: Failed to save pseudotime plot: {e}")

    # 2. Terminal states scatter
    if should_plot('terminal_states'):
        try:
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            color_map = plt.cm.Set1(np.linspace(0, 1, max(len(terminal_clusters), 1)))
            ax.scatter(embedding[:, 0], embedding[:, 1], c='lightgray', s=3, alpha=0.3)
            for i, tc in enumerate(terminal_clusters):
                cells_in_cluster = [j for j, c in enumerate(v_final.labels) if c == tc]
                label = terminal_labels[i] if i < len(terminal_labels) else f"Terminal_{tc}"
                ax.scatter(embedding[cells_in_cluster, 0], embedding[cells_in_cluster, 1],
                           c=[color_map[i]], s=10, label=label, alpha=0.8)
            ax.legend(fontsize=8, markerscale=3)
            ax.set_title('PyVIA Terminal States')
            fig.savefig(os.path.join(args.plot_dir, 'terminal_states.png'), dpi=dpi, bbox_inches='tight')
            plt.close(fig)
            print("[PyVIA] Saved terminal_states.png")
        except Exception as e:
            print(f"[PyVIA] WARNING: Failed to save terminal states plot: {e}")

    # 3. VIA streamplot
    if should_plot('streamplot'):
        try:
            pv.via_streamplot(v_final, embedding,
                              scatter_size=50, scatter_alpha=0.5,
                              linewidth=1, density_grid=0.5,
                              color_dict=color_dict,
                              title='PyVIA Stream Plot', dpi=dpi)
            plt.savefig(os.path.join(args.plot_dir, 'streamplot.png'), dpi=dpi, bbox_inches='tight')
            plt.close('all')
            print("[PyVIA] Saved streamplot.png")
        except Exception as e:
            print(f"[PyVIA] WARNING: Failed to save streamplot: {e}")

    # 4. Trajectory curves
    if should_plot('trajectory_curves'):
        try:
            pv.plot_trajectory_curves(v_final, embedding,
                                      scatter_size=50, scatter_alpha=0.5,
                                      linewidth=1.5,
                                      title_str='PyVIA Trajectory', dpi=dpi)
            plt.savefig(os.path.join(args.plot_dir, 'trajectory_curves.png'), dpi=dpi, bbox_inches='tight')
            plt.close('all')
            print("[PyVIA] Saved trajectory_curves.png")
        except Exception as e:
            print(f"[PyVIA] WARNING: Failed to save trajectory curves plot: {e}")

    # 5. Lineage probability
    if should_plot('lineage_probability'):
        try:
            pv.plot_sc_lineage_probability(v_final, embedding,
                                           cmap_name='plasma', dpi=dpi)
            plt.tight_layout()
            plt.savefig(os.path.join(args.plot_dir, 'lineage_probability.png'), dpi=dpi, bbox_inches='tight')
            plt.close('all')
            print("[PyVIA] Saved lineage_probability.png")
        except Exception as e:
            print(f"[PyVIA] WARNING: Failed to save lineage probability plot: {e}")

    # 6. Cluster graph — split into separate plots
    if should_plot('cluster_graph'):
      cg_kwargs = dict(
          fontsize=args.cg_fontsize,
          pie_size_scale=args.cg_pie_scale,
          linewidth_edge=args.cg_linewidth,
          alpha_edge=args.cg_alpha_edge,
          edge_color=args.cg_edge_color,
          show_legend=not args.cg_no_legend,
          ax_text=not args.cg_no_text,
      )
      try:
          # Set figsize for the 2-panel figure (2x width for side-by-side)
          plt.rcParams['figure.figsize'] = (figsize[0] * 2, figsize[1])
          f_cg, ax_cg, ax1_cg = pv.plot_piechart_viagraph(
              v_final, type_data='pt', title='', dpi=dpi, **cg_kwargs)
          # Restore original figsize
          plt.rcParams['figure.figsize'] = figsize

          # Save each panel separately using tight bounding box
          renderer = f_cg.canvas.get_renderer()
          for ax_panel, fname in [(ax_cg, 'piechart_composition.png'),
                                   (ax1_cg, 'piechart_pseudotime.png')]:
              extent = ax_panel.get_tightbbox(renderer).transformed(
                  f_cg.dpi_scale_trans.inverted())
              extent = extent.expanded(1.2, 1.15)
              f_cg.savefig(os.path.join(args.plot_dir, fname),
                           dpi=dpi, bbox_inches=extent)
              print(f"[PyVIA] Saved {fname}")

          plt.close('all')
      except Exception as e:
          print(f"[PyVIA] WARNING: Failed to save cluster graph plots: {e}")
          import traceback
          traceback.print_exc()

    # 7. Atlas view
    if should_plot('atlas_view'):
      try:
          atlas_edge = getattr(args, 'atlas_edge_color', 'pseudotime')
          atlas_bg = getattr(args, 'atlas_bg_color', 'pseudotime')
          atlas_show_bg = not getattr(args, 'atlas_no_bg', False)
          atlas_n_ms = getattr(args, 'atlas_n_milestones', 150)
          atlas_prune = getattr(args, 'atlas_pruning', 0.5)
          # Clear cached hammerbundle so it's recomputed with new params
          v_final.hammerbundle_milestone_dict = None

          def _build_cluster_cmap():
              from matplotlib.colors import ListedColormap, hex2color
              sorted_labels = sorted(set(cluster_labels), reverse=True)
              cmap_colors = []
              for lab in sorted_labels:
                  if color_dict and lab in color_dict:
                      cmap_colors.append(hex2color(color_dict[lab]))
                  else:
                      cmap_colors.append((0.5, 0.5, 0.5))
              return ListedColormap(cmap_colors)

          # Edge coloring
          if atlas_edge == 'cluster':
              edge_expr = list(cluster_labels)
              edge_cmap = _build_cluster_cmap() if color_dict else 'tab20'
              edge_colorbar = 'cluster'
          else:
              edge_expr = list(v_final.single_cell_pt_markov)
              edge_cmap = 'plasma'
              edge_colorbar = 'pseudotime'

          atlas_view_kwargs = dict(
              via_object=v_final,
              sc_labels_sequential=v_final.single_cell_pt_markov,
              sc_labels=cluster_labels,
              sc_labels_expression=edge_expr,
              text_labels=False, dpi=dpi,
              cmap=edge_cmap,
              colorbar_legend=edge_colorbar,
              sc_scatter_size=5, sc_scatter_alpha=args.sc_scatter_alpha,
              n_milestones=atlas_n_ms,
              global_visual_pruning=atlas_prune,
          )

          if not atlas_show_bg or atlas_edge == atlas_bg:
              # Same coloring for both — use standard plot_atlas_view
              pv.plot_atlas_view(**atlas_view_kwargs, add_sc_embedding=atlas_show_bg)
          else:
              # Different coloring: draw edges without BG, then add BG scatter manually
              pv.plot_atlas_view(**atlas_view_kwargs, add_sc_embedding=False)
              # Get axes from current figure
              fig = plt.gcf()
              ax = fig.axes[0]

              # Draw background scatter behind edges (zorder=0)
              emb = v_final.embedding
              sc_alpha = args.sc_scatter_alpha
              if atlas_bg == 'cluster' and color_dict:
                  # Per-cell color from color_dict
                  cell_colors = [color_dict.get(cl, '#808080') for cl in cluster_labels]
                  ax.scatter(emb[:, 0], emb[:, 1], c=cell_colors,
                             s=5, alpha=sc_alpha, zorder=0, edgecolors='none')
              else:
                  # Pseudotime
                  ax.scatter(emb[:, 0], emb[:, 1], c=v_final.single_cell_pt_markov,
                             cmap='plasma', s=5, alpha=sc_alpha, zorder=0, edgecolors='none')

          plt.savefig(os.path.join(args.plot_dir, 'atlas_view.png'), dpi=dpi, bbox_inches='tight')
          plt.close('all')
          print("[PyVIA] Saved atlas_view.png")
      except Exception as e:
          print(f"[PyVIA] WARNING: Failed to save atlas view plot: {e}")


def main():
    parser = argparse.ArgumentParser(description='Run PyVIA trajectory analysis')
    parser.add_argument('input_file', help='Input h5ad file path')
    parser.add_argument('output_file', help='Output h5ad file path')
    parser.add_argument('--root-cluster', required=True,
                        help='Root cluster name (starting point for trajectory)')
    parser.add_argument('--cluster-key', default='seurat_clusters',
                        help='obs column for cluster labels')
    parser.add_argument('--knn', type=int, default=30,
                        help='Number of nearest neighbors')
    parser.add_argument('--data-key', default='X_pca',
                        help='obsm key for input data space (e.g. X_pca, X_rna.scvi, X_rna.mnn, X_rna.harmony)')
    parser.add_argument('--n-dims', type=int, default=0,
                        help='Number of dimensions to use (0 = use all)')
    parser.add_argument('--embedding-key', default='X_umap',
                        help='obsm key for 2D embedding (for visualization)')
    parser.add_argument('--too-big-factor', type=float, default=0.3,
                        help='VIA too_big_factor parameter (controls cluster granularity)')
    parser.add_argument('--resolution', type=float, default=1.0,
                        help='Leiden resolution for VIA clustering')
    parser.add_argument('--x-lazy', type=float, default=0.95,
                        help='Lazy-teleporting random walk parameter (0.8-0.99)')
    parser.add_argument('--alpha-teleport', type=float, default=0.99,
                        help='Teleportation probability (0.8-0.99)')
    parser.add_argument('--velocity-key', default=None,
                        help='Layer key for velocity matrix (optional)')
    parser.add_argument('--velo-weight', type=float, default=0.5,
                        help='Weight for velocity contribution (0-1)')
    parser.add_argument('--do-fine-iteration', action='store_true',
                        help='Run two-iteration VIA (coarse + fine) for refined results')
    parser.add_argument('--fine-too-big-factor', type=float, default=0.05,
                        help='too_big_factor for fine iteration')
    parser.add_argument('--plot-dir', default=None,
                        help='Directory to save plot images')
    parser.add_argument('--replot', action='store_true',
                        help='Regenerate plots only (skip VIA computation)')
    parser.add_argument('--color-dict', default=None,
                        help='JSON string of cluster_name:hex_color mapping')
    # Figure size
    parser.add_argument('--fig-width', type=float, default=8,
                        help='Figure width in inches')
    parser.add_argument('--fig-height', type=float, default=6,
                        help='Figure height in inches')
    parser.add_argument('--fig-dpi', type=int, default=150,
                        help='Figure DPI')
    # Cluster graph settings
    parser.add_argument('--cg-fontsize', type=float, default=8,
                        help='Cluster graph node label fontsize')
    parser.add_argument('--cg-pie-scale', type=float, default=0.8,
                        help='Cluster graph pie chart node scale')
    parser.add_argument('--cg-linewidth', type=float, default=2.0,
                        help='Cluster graph edge linewidth')
    parser.add_argument('--cg-alpha-edge', type=float, default=0.4,
                        help='Cluster graph edge alpha')
    parser.add_argument('--cg-edge-color', default='darkblue',
                        help='Cluster graph edge color')
    parser.add_argument('--cg-no-legend', action='store_true',
                        help='Hide legend in cluster graph')
    parser.add_argument('--cg-no-text', action='store_true',
                        help='Hide node labels in cluster graph')
    parser.add_argument('--sc-scatter-alpha', type=float, default=0.7,
                        help='Background scatter alpha (higher=more visible, internally inverted)')
    parser.add_argument('--atlas-edge-color', default='pseudotime',
                        choices=['pseudotime', 'cluster'],
                        help='Atlas view edge coloring mode')
    parser.add_argument('--atlas-bg-color', default='pseudotime',
                        choices=['pseudotime', 'cluster'],
                        help='Atlas view background scatter coloring mode')
    parser.add_argument('--atlas-no-bg', action='store_true',
                        help='Hide background scatter in atlas view')
    parser.add_argument('--atlas-n-milestones', type=int, default=150,
                        help='Number of milestones for atlas view edge bundling')
    parser.add_argument('--atlas-pruning', type=float, default=0.5,
                        help='Global visual pruning for atlas view (lower=more edges)')
    parser.add_argument('--plot-types', default=None,
                        help='Comma-separated plot types to generate (default: all)')

    args = parser.parse_args()

    # Parse color_dict
    color_dict = None
    if args.color_dict:
        import json
        try:
            color_dict = json.loads(args.color_dict)
            print(f"[PyVIA] Color dict: {len(color_dict)} clusters")
        except json.JSONDecodeError as e:
            print(f"[PyVIA] WARNING: Failed to parse color dict: {e}")

    try:
        import scanpy as sc
        import numpy as np
        import anndata as ad
        from pyVIA.core import VIA
        from pyVIA import plotting_via as pv
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"[PyVIA] ERROR: Failed to import required packages: {e}")
        print("[PyVIA] Make sure you're running this in the pyvia_env conda environment")
        sys.exit(1)

    # ========== Replot mode ==========
    if args.replot:
        via_pickle = os.path.join(args.plot_dir, 'via_object.pkl')
        if not os.path.exists(via_pickle):
            print(f"[PyVIA] ERROR: VIA object not found: {via_pickle}")
            sys.exit(1)
        print("[PyVIA] Replot mode: loading saved VIA object...")
        data = pickle.load(open(via_pickle, 'rb'))
        v_final = data['v_final']
        embedding = data['embedding']
        cluster_labels = data['cluster_labels']
        terminal_clusters = data['terminal_clusters']
        terminal_labels = data['terminal_labels']
        args.embedding_key = data.get('embedding_key', args.embedding_key)
        print(f"[PyVIA] Loaded VIA object. Regenerating plots...")
        generate_plots(args, v_final, embedding, cluster_labels,
                       terminal_clusters, terminal_labels, color_dict)
        print("[PyVIA] Replot complete!")
        sys.exit(0)

    # ========== Full analysis mode ==========
    print(f"[PyVIA] Loading input file: {args.input_file}")

    # Load data
    try:
        adata = sc.read_h5ad(args.input_file)
        print(f"[PyVIA] Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
    except Exception as e:
        print(f"[PyVIA] ERROR: Failed to load input file: {e}")
        sys.exit(1)

    # Check cluster key
    if args.cluster_key not in adata.obs.columns:
        print(f"[PyVIA] ERROR: Cluster key '{args.cluster_key}' not found in obs")
        print(f"[PyVIA] Available columns: {list(adata.obs.columns)}")
        sys.exit(1)

    # Get input data space
    data_key = args.data_key
    if data_key not in adata.obsm:
        print(f"[PyVIA] ERROR: Data key '{data_key}' not found in obsm")
        print(f"[PyVIA] Available obsm keys: {list(adata.obsm.keys())}")
        sys.exit(1)

    input_data = adata.obsm[data_key]
    # Convert sparse to dense if needed
    from scipy.sparse import issparse
    if issparse(input_data):
        input_data = np.array(input_data.todense())

    # Ensure C-contiguous float array
    input_data = np.ascontiguousarray(input_data, dtype=np.float64)

    # Limit dimensions if specified
    n_dims = args.n_dims
    if n_dims > 0 and n_dims < input_data.shape[1]:
        input_data = input_data[:, :n_dims]

    print(f"[PyVIA] Data space: {data_key}, shape: {input_data.shape}")

    # Check embedding for visualization
    if args.embedding_key not in adata.obsm:
        print(f"[PyVIA] WARNING: Embedding '{args.embedding_key}' not found")
        available = [k for k in adata.obsm if adata.obsm[k].shape[1] == 2]
        if available:
            args.embedding_key = available[0]
            print(f"[PyVIA] Using '{args.embedding_key}' instead")
        else:
            print("[PyVIA] No 2D embedding found. Plots will be limited.")
            args.embedding_key = None

    embedding = adata.obsm[args.embedding_key] if args.embedding_key else None

    # Get cluster labels
    cluster_labels = list(adata.obs[args.cluster_key].astype(str))
    print(f"[PyVIA] Cluster key: {args.cluster_key}")
    print(f"[PyVIA] Unique clusters: {sorted(set(cluster_labels))}")

    # Determine root
    root_user = [args.root_cluster]
    print(f"[PyVIA] Root cluster: {root_user}")

    # Check if root cluster exists
    if args.root_cluster not in set(cluster_labels):
        print(f"[PyVIA] ERROR: Root cluster '{args.root_cluster}' not found")
        print(f"[PyVIA] Available clusters: {sorted(set(cluster_labels))}")
        sys.exit(1)

    # Velocity matrix (optional) — requires gene_matrix too
    velocity_matrix = None
    gene_matrix = None
    if args.velocity_key and args.velocity_key in adata.layers:
        velocity_matrix = adata.layers[args.velocity_key]
        if hasattr(velocity_matrix, 'toarray'):
            velocity_matrix = velocity_matrix.toarray()
        # gene_matrix: the gene expression matrix (required when velocity is used)
        gene_matrix = adata.X
        if issparse(gene_matrix):
            gene_matrix = np.array(gene_matrix.todense())
        gene_matrix = np.ascontiguousarray(gene_matrix, dtype=np.float64)
        print(f"[PyVIA] Using velocity: {args.velocity_key}, shape: {velocity_matrix.shape}")
        print(f"[PyVIA] Gene matrix: shape: {gene_matrix.shape}")
    elif args.velocity_key:
        print(f"[PyVIA] WARNING: Velocity key '{args.velocity_key}' not found. Running without velocity.")

    # Run VIA
    print("[PyVIA] Initializing VIA...")
    print(f"[PyVIA] Parameters: knn={args.knn}, data_key={data_key}, dims={input_data.shape[1]}, "
          f"too_big_factor={args.too_big_factor}, resolution={args.resolution}, "
          f"x_lazy={args.x_lazy}, alpha_teleport={args.alpha_teleport}")

    try:
        via_kwargs = dict(
            data=input_data,
            true_label=cluster_labels,
            knn=args.knn,
            too_big_factor=args.too_big_factor,
            root_user=root_user,
            dataset='group',
            resolution_parameter=args.resolution,
            x_lazy=args.x_lazy,
            alpha_teleport=args.alpha_teleport,
            random_seed=42,
            is_coarse=True,
        )

        if velocity_matrix is not None:
            via_kwargs['velocity_matrix'] = velocity_matrix
            via_kwargs['velo_weight'] = args.velo_weight
            via_kwargs['gene_matrix'] = gene_matrix

        if embedding is not None:
            via_kwargs['embedding'] = embedding

        v0 = VIA(**via_kwargs)

        print("[PyVIA] Running VIA (coarse iteration)...")
        v0.run_VIA()
        print("[PyVIA] Coarse iteration complete")

        # Fine iteration (two-iteration pattern from tutorials)
        if args.do_fine_iteration:
            print(f"[PyVIA] Running fine iteration (too_big_factor={args.fine_too_big_factor})...")
            fine_kwargs = dict(
                data=input_data,
                true_label=cluster_labels,
                knn=args.knn,
                too_big_factor=args.fine_too_big_factor,
                root_user=root_user,
                dataset='group',
                resolution_parameter=args.resolution,
                x_lazy=args.x_lazy,
                alpha_teleport=args.alpha_teleport,
                random_seed=42,
                is_coarse=False,
                via_coarse=v0,
                super_terminal_clusters=v0.terminal_clusters,
                # Pass graph structures from coarse iteration
                full_neighbor_array=v0.full_neighbor_array,
                full_distance_array=v0.full_distance_array,
                csr_array_locally_pruned=v0.csr_array_locally_pruned,
                csr_full_graph=v0.csr_full_graph,
                ig_full_graph=v0.ig_full_graph,
            )
            if velocity_matrix is not None:
                fine_kwargs['velocity_matrix'] = velocity_matrix
                fine_kwargs['velo_weight'] = args.velo_weight
                fine_kwargs['gene_matrix'] = gene_matrix
            if embedding is not None:
                fine_kwargs['embedding'] = embedding

            v1 = VIA(**fine_kwargs)
            v1.run_VIA()
            print("[PyVIA] Fine iteration complete")
            # Use fine iteration results
            v_final = v1
        else:
            v_final = v0

        print("[PyVIA] VIA computation complete")

        # Extract results
        print("[PyVIA] Extracting results...")

        # Pseudotime
        adata.obs['via_pseudotime'] = v_final.single_cell_pt_markov
        print(f"[PyVIA] Pseudotime range: {min(v_final.single_cell_pt_markov):.3f} - {max(v_final.single_cell_pt_markov):.3f}")

        # Terminal states
        terminal_clusters = v_final.terminal_clusters
        print(f"[PyVIA] Terminal clusters (VIA internal): {terminal_clusters}")

        # Map terminal cluster indices to labels
        terminal_labels = []
        for tc in terminal_clusters:
            cells_in_cluster = [i for i, c in enumerate(v_final.labels) if c == tc]
            if cells_in_cluster:
                true_labels_in_cluster = [cluster_labels[i] for i in cells_in_cluster]
                from collections import Counter
                most_common = Counter(true_labels_in_cluster).most_common(1)[0][0]
                terminal_labels.append(most_common)
        print(f"[PyVIA] Terminal state labels: {terminal_labels}")

        # Terminal state assignment for each cell
        import pandas as pd
        terminal_assignment = [''] * adata.n_obs
        for i, tc in enumerate(terminal_clusters):
            cells_in_cluster = [j for j, c in enumerate(v_final.labels) if c == tc]
            label = terminal_labels[i] if i < len(terminal_labels) else f"Terminal_{tc}"
            for j in cells_in_cluster:
                terminal_assignment[j] = label
        adata.obs['via_terminal_states'] = pd.Categorical(terminal_assignment)

        # VIA cluster labels
        adata.obs['via_clusters'] = pd.Categorical([str(x) for x in v_final.labels])

        # Normalized pseudotime (0-1)
        pt_raw = np.array(v_final.single_cell_pt_markov)
        adata.obs['via_pseudotime_norm'] = (pt_raw - pt_raw.min()) / (pt_raw.max() - pt_raw.min() + 1e-10)

        # Lineage probabilities — use single_cell_bp (n_cells x n_terminal_states)
        if hasattr(v_final, 'single_cell_bp') and v_final.single_cell_bp is not None:
            bp = v_final.single_cell_bp  # [n_cells x n_terminal_states]
            bp_norm = v_final.single_cell_bp_rownormed
            print(f"[PyVIA] Lineage probability matrix shape: {bp.shape}")

            # Use unique column names: include VIA cluster index to avoid collisions
            # when multiple terminal clusters map to the same user-label
            label_count = {}
            lineage_col_names = []
            for i, tc in enumerate(terminal_clusters):
                label = terminal_labels[i] if i < len(terminal_labels) else f"Terminal_{tc}"
                # Track duplicates
                if label in label_count:
                    label_count[label] += 1
                    col_label = f"{label}_tc{tc}"
                else:
                    label_count[label] = 1
                    col_label = label
                lineage_col_names.append(col_label)

            # If any label was duplicated, retroactively rename the first occurrence too
            first_seen = {}
            for i, tc in enumerate(terminal_clusters):
                label = terminal_labels[i] if i < len(terminal_labels) else f"Terminal_{tc}"
                if label_count[label] > 1 and label not in first_seen:
                    lineage_col_names[i] = f"{label}_tc{tc}"
                    first_seen[label] = True

            for i, col_label in enumerate(lineage_col_names):
                if i < bp.shape[1]:
                    adata.obs[f'via_lineage_prob_{col_label}'] = bp[:, i]
                    adata.obs[f'via_lineage_prob_norm_{col_label}'] = bp_norm[:, i]

            # Verify row-normalized sum
            norm_sum = bp_norm.sum(axis=1)
            print(f"[PyVIA] Lineage prob norm row sum: mean={norm_sum.mean():.4f}, "
                  f"range=[{norm_sum.min():.4f}, {norm_sum.max():.4f}]")

            # ---- Lineage classification ----
            print("[PyVIA] Computing lineage classification...")

            # 1. Argmax classification: assign to highest probability TS
            lineage_idx = np.argmax(bp_norm, axis=1)
            via_lineage_argmax = []
            for i in range(len(lineage_idx)):
                idx = lineage_idx[i]
                label = lineage_col_names[idx] if idx < len(lineage_col_names) else f"TS_{idx}"
                via_lineage_argmax.append(label)
            adata.obs['via_lineage'] = via_lineage_argmax

            # 2. Confidence: max probability (how committed the cell is)
            via_lineage_confidence = np.max(bp_norm, axis=1)
            adata.obs['via_lineage_confidence'] = via_lineage_confidence

            # 3. Threshold classification: uncommitted if max prob < 0.5
            threshold = 0.5
            via_lineage_thresh = []
            for i in range(len(lineage_idx)):
                if via_lineage_confidence[i] >= threshold:
                    idx = lineage_idx[i]
                    label = lineage_col_names[idx] if idx < len(lineage_col_names) else f"TS_{idx}"
                    via_lineage_thresh.append(label)
                else:
                    via_lineage_thresh.append("Uncommitted")
            adata.obs['via_lineage_threshold'] = via_lineage_thresh

            # 4. Pseudotime × Lineage stage classification
            pt = np.array(v_final.single_cell_pt_markov)
            pt_norm = (pt - pt.min()) / (pt.max() - pt.min() + 1e-10)
            via_lineage_stage = []
            for i in range(len(lineage_idx)):
                if via_lineage_confidence[i] < threshold:
                    via_lineage_stage.append("Uncommitted")
                else:
                    idx = lineage_idx[i]
                    label = lineage_col_names[idx] if idx < len(lineage_col_names) else f"TS_{idx}"
                    if pt_norm[i] < 0.33:
                        via_lineage_stage.append(f"{label}_early")
                    elif pt_norm[i] < 0.66:
                        via_lineage_stage.append(f"{label}_mid")
                    else:
                        via_lineage_stage.append(f"{label}_late")
            adata.obs['via_lineage_stage'] = via_lineage_stage

            # Summary
            from collections import Counter
            lineage_counts = Counter(via_lineage_thresh)
            print(f"[PyVIA] Lineage classification (threshold={threshold}):")
            for lin, cnt in sorted(lineage_counts.items(), key=lambda x: -x[1]):
                print(f"[PyVIA]   {lin}: {cnt} cells ({cnt/len(via_lineage_thresh)*100:.1f}%)")

            stage_counts = Counter(via_lineage_stage)
            print(f"[PyVIA] Lineage stage classification:")
            for stage, cnt in sorted(stage_counts.items()):
                print(f"[PyVIA]   {stage}: {cnt} cells")

            # Convert categorical columns for SCALA compatibility
            adata.obs['via_lineage'] = pd.Categorical(adata.obs['via_lineage'])
            adata.obs['via_lineage_threshold'] = pd.Categorical(adata.obs['via_lineage_threshold'])
            adata.obs['via_lineage_stage'] = pd.Categorical(adata.obs['via_lineage_stage'])

        else:
            print("[PyVIA] WARNING: single_cell_bp not available")

        # Save VIA object for replotting
        if args.plot_dir:
            via_pickle = os.path.join(args.plot_dir, 'via_object.pkl')
            try:
                pickle.dump({
                    'v_final': v_final,
                    'embedding': embedding,
                    'cluster_labels': cluster_labels,
                    'terminal_clusters': [int(x) for x in terminal_clusters],
                    'terminal_labels': terminal_labels,
                    'embedding_key': args.embedding_key,
                }, open(via_pickle, 'wb'))
                print(f"[PyVIA] Saved VIA object for replotting")
            except Exception as e:
                print(f"[PyVIA] WARNING: Failed to pickle VIA object: {e}")

        # Store metadata
        adata.uns['pyvia_params'] = {
            'root_cluster': args.root_cluster,
            'cluster_key': args.cluster_key,
            'knn': args.knn,
            'data_key': data_key,
            'n_dims': input_data.shape[1],
            'too_big_factor': args.too_big_factor,
            'resolution': args.resolution,
            'x_lazy': args.x_lazy,
            'alpha_teleport': args.alpha_teleport,
            'terminal_clusters': [int(x) for x in terminal_clusters],
            'terminal_labels': terminal_labels,
            'embedding_key': args.embedding_key,
            'fine_iteration': args.do_fine_iteration,
        }

        # Generate plots
        if args.plot_dir and embedding is not None:
            generate_plots(args, v_final, embedding, cluster_labels,
                           terminal_clusters, terminal_labels, color_dict)

        # Save result
        print(f"[PyVIA] Saving result to {args.output_file}")
        adata.write_h5ad(args.output_file, compression='gzip')
        print("[PyVIA] Done!")

        # Print summary
        print("\n[PyVIA] === Summary ===")
        print(f"[PyVIA] Cells: {adata.n_obs}")
        print(f"[PyVIA] Data space: {data_key} ({input_data.shape[1]} dims)")
        print(f"[PyVIA] Root: {args.root_cluster}")
        print(f"[PyVIA] Terminal states: {terminal_labels}")
        print(f"[PyVIA] VIA clusters: {len(set(v_final.labels))}")
        iteration_str = "coarse + fine" if args.do_fine_iteration else "coarse only"
        print(f"[PyVIA] Iteration: {iteration_str}")
        print(f"[PyVIA] Added obs columns: via_pseudotime, via_terminal_states, via_clusters")
        lineage_cols = [c for c in adata.obs.columns if c.startswith('via_lineage_prob_')]
        if lineage_cols:
            print(f"[PyVIA] Lineage probability columns: {lineage_cols}")

    except Exception as e:
        print(f"[PyVIA] ERROR: VIA analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
