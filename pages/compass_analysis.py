"""
COMPASS - Metabolic Flux Analysis
Characterizing metabolic pathway activity states in single cells
"""

import streamlit as st
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import os
import tempfile
import time
import subprocess
import shutil
import zipfile
from io import BytesIO
from helper_func import clear_old_directories, clear_old_files, check_species_index


def convert_penalty_to_score(penalty_df, min_range=1e-3):
    """
    Convert COMPASS penalties to scores.

    Based on official COMPASS postprocessing:
    score = -log(penalty + 1)
    Then subtract minimum to make non-negative.
    Remove reactions with max-min < min_range (not informative).

    Reference: https://yoseflab.github.io/Compass/Compass-Postprocessing-Tutorial.html

    Parameters
    ----------
    penalty_df : pd.DataFrame
        Reaction penalties (reactions x cells)
    min_range : float
        Minimum range threshold for filtering reactions

    Returns
    -------
    score_df : pd.DataFrame
        Converted scores (higher = more active)
    """
    # Convert: score = -log(penalty + 1)
    score_df = -np.log(penalty_df + 1)

    # Subtract minimum to make non-negative
    score_df = score_df - score_df.min().min()

    # Filter reactions with low variance (max - min < min_range)
    reaction_range = score_df.max(axis=1) - score_df.min(axis=1)
    informative_reactions = reaction_range >= min_range
    score_df = score_df.loc[informative_reactions]

    return score_df

st.set_page_config(page_title="COMPASS Analysis", page_icon="🧬", layout="wide")

st.title("🧬 COMPASS - Metabolic Flux Analysis")
st.markdown("""
[COMPASS](https://github.com/wagnerlab-berkeley/Compass) is an algorithm to characterize
the metabolic state of cells based on single-cell RNA-seq and flux balance analysis (FBA).

### Features
- Estimates metabolic reaction activity from gene expression
- Supports both human and mouse data
- Uses genome-scale metabolic models (RECON2, Human1, Mouse1)

### Computation Time
- COMPASS solves an FBA optimization problem for each cell, so computation time increases proportionally with the number of cells
- **Estimate**: Several hundred cells take tens of minutes to hours; several thousand cells take hours to over a day

### Speed Optimization Options
1. **Micropooling (recommended)**: Groups similar cells to reduce computation time by 10x or more
2. **Subsystem selection**: Compute only specific pathways
3. **Parallel processing**: Set `Number of processes` to match your CPU core count
4. **SEACells**: For large datasets, create metacells first, then run COMPASS

### Requirements
- **Gurobi License**: COMPASS requires a Gurobi WLS license (free for academic use)
- Install: `pip install git+https://github.com/wagnerlab-berkeley/Compass.git`

### References
- Wagner et al. (2021) "Metabolic modeling of single Th17 cells reveals regulators of autoimmunity" Cell
""")

# Check if COMPASS is installed
def check_compass_installed():
    """Check if COMPASS is available in PATH"""
    result = subprocess.run(['which', 'compass'], capture_output=True, text=True)
    return result.returncode == 0

# Initialize session state
if "compass_temp_dir" not in st.session_state:
    compass_temp_dir = os.path.join("temp", f"compass_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(compass_temp_dir, exist_ok=True)
    st.session_state.compass_temp_dir = compass_temp_dir
else:
    compass_temp_dir = st.session_state.compass_temp_dir

if "compass_complete" not in st.session_state:
    st.session_state.compass_complete = False

# Check COMPASS installation
compass_available = check_compass_installed()

if not compass_available:
    st.error("""
    **COMPASS is not installed or not in PATH**

    Please install COMPASS:
    ```bash
    pip install git+https://github.com/wagnerlab-berkeley/Compass.git
    ```

    And set up Gurobi license:
    ```bash
    compass --set-license <PATH_TO_LICENSE>
    ```

    Academic licenses are available free at: https://www.gurobi.com/academia/academic-program-and-licenses/
    """)

# ========================================
# Step 1: Upload file
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file (single-cell RNA-seq data)",
    type=['h5ad'],
    key="compass_h5ad_upload",
    help="AnnData h5ad file. Raw counts in layers/raw.X are automatically CPM normalized"
)

if uploaded_h5ad is not None:
    st.success("File uploaded")

    # Load and preview data
    if ("compass_adata_info" not in st.session_state or
        st.session_state.get("compass_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Reading file..."):
            # Save uploaded file
            temp_h5ad_path = os.path.join(compass_temp_dir, "input.h5ad")
            with open(temp_h5ad_path, "wb") as f:
                f.write(uploaded_h5ad.read())

            # Read metadata
            adata = sc.read_h5ad(temp_h5ad_path)

            # Detect species from gene names
            gene_list = adata.var_names.tolist()
            detected_species_idx = check_species_index(gene_list)

            st.session_state.compass_adata_info = {
                'n_cells': adata.n_obs,
                'n_genes': adata.n_vars,
                'obs_columns': list(adata.obs.columns),
                'gene_sample': gene_list[:10],
                'detected_species_idx': detected_species_idx
            }
            st.session_state.compass_uploaded_file = uploaded_h5ad.name
            st.session_state.compass_h5ad_path = temp_h5ad_path

    info = st.session_state.compass_adata_info

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cells", info['n_cells'])
    with col2:
        st.metric("Genes", info['n_genes'])
    with col3:
        detected = "Human" if info['detected_species_idx'] == 1 else "Mouse"
        st.metric("Detected Species", detected)

    # Show data matrix information
    with st.expander("Data matrix info (COMPASS uses .X)", expanded=True):
        adata_check = sc.read_h5ad(st.session_state.compass_h5ad_path)

        # Get X matrix stats
        if hasattr(adata_check.X, 'toarray'):
            X_sample = adata_check.X[:100, :100].toarray()
        else:
            X_sample = adata_check.X[:100, :100]

        x_max = float(X_sample.max())
        x_min = float(X_sample.min())
        x_mean = float(X_sample.mean())

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("X max", f"{x_max:.2f}")
        with col2:
            st.metric("X min", f"{x_min:.2f}")
        with col3:
            st.metric("X mean", f"{x_mean:.2f}")

        # Detect data type
        if x_max > 100:
            data_type = "Raw counts (not normalized)"
            data_warning = True
        elif x_max > 50:
            data_type = "Normalized (log not applied)"
            data_warning = False
        else:
            data_type = "Normalized + log transformed"
            data_warning = False

        st.write(f"**Detected data type:** {data_type}")

        if data_warning:
            st.info("""
            **Raw counts detected**

            Select the layer containing raw counts in the "Raw Counts Layer Selection" below,
            and **CPM normalization** will be applied automatically.
            """)
        else:
            st.success("Data appears to be already normalized (can be used as-is)")

        # Show available layers
        available_layers = list(adata_check.layers.keys()) if adata_check.layers else []
        has_raw = hasattr(adata_check, 'raw') and adata_check.raw is not None

        if available_layers:
            st.write(f"**Available layers:** {available_layers}")
        if has_raw:
            st.write("**adata.raw.X:** available")

        # Show available reductions
        obsm_keys = list(adata_check.obsm.keys())
        if obsm_keys:
            st.write(f"**Available reductions (obsm):** {obsm_keys}")

        # Store for layer selection
        st.session_state.compass_available_layers = available_layers
        st.session_state.compass_has_raw = has_raw
        st.session_state.compass_x_max = x_max
        st.session_state.compass_x_has_decimals = not np.allclose(
            X_sample[X_sample != 0],
            np.round(X_sample[X_sample != 0])
        ) if X_sample[X_sample != 0].size > 0 else False

        del adata_check

    with st.expander("Sample genes"):
        st.write(info['gene_sample'])

    # ========================================
    # Raw Counts Layer Selection & CPM Normalization
    # ========================================
    st.subheader("Raw Counts Layer Selection")
    st.markdown("""
    **COMPASS recommends CPM-normalized data.**

    1. **Select the layer** containing raw counts
    2. The selected layer will be automatically **CPM normalized** (no log transform)
    """)

    # Build layer options
    layer_options = [
        "adata.X -> CPM normalize (if raw counts)",
        "adata.X (use as-is, already CPM/TPM normalized)"
    ]
    if st.session_state.get('compass_has_raw', False):
        layer_options.insert(0, "adata.raw.X -> CPM normalize")
    for layer_name in st.session_state.get('compass_available_layers', []):
        layer_options.insert(0, f"adata.layers['{layer_name}'] -> CPM normalize")

    # Show info about each layer
    with st.expander("Layer information", expanded=False):
        x_max = st.session_state.get('compass_x_max', 0)
        x_has_decimals = st.session_state.get('compass_x_has_decimals', False)

        st.markdown("**adata.X:**")
        if x_max > 100:
            st.text(f"  Max value: {x_max:.2f} -> likely raw counts")
        elif x_has_decimals:
            st.text(f"  Max value: {x_max:.2f}, has decimals -> likely normalized")
        else:
            st.text(f"  Max value: {x_max:.2f}")

        st.markdown("""
        **Criteria:**
        - Max > 100 and integers -> Raw counts (CPM normalization needed)
        - Max < 50 and has decimals -> Already normalized
        - Max approx. 10,000-1,000,000 -> CPM/TPM normalized
        """)

    selected_raw_layer = st.selectbox(
        "Select data source:",
        options=layer_options,
        index=0,
        key="compass_raw_layer_selection",
        help="Selecting raw counts will apply CPM normalization. If already CPM/TPM normalized, select 'adata.X (use as-is)'"
    )

    # Store selection
    st.session_state.compass_selected_layer = selected_raw_layer

    # Show warning/info based on selection
    if "use as-is" in selected_raw_layer:
        x_max = st.session_state.get('compass_x_max', 0)
        if x_max > 100:
            st.warning("""
            **Warning:** adata.X may contain raw counts (max > 100).

            If this is raw counts, please select "adata.X -> CPM normalize" instead.
            """)
        else:
            st.info("Using adata.X as-is (CPM normalization will not be applied)")
    elif "CPM normalize" in selected_raw_layer:
        st.success(f"""
        **{selected_raw_layer.split(' ->')[0]}** -> **CPM normalization**

        CPM normalization (target_sum=1,000,000, no log transform) will be applied automatically before COMPASS execution.
        """)

    # ========================================
    # Step 2: Configure analysis parameters
    # ========================================
    st.header("Step 2: Configure analysis")

    with st.expander("Parameter Guide", expanded=False):
        st.markdown("""
        ### Species
        - **Human**: Uses RECON2 or Human1 metabolic model (HGNC gene symbols)
        - **Mouse**: Uses Mouse1 metabolic model (MGI gene symbols)

        ### Metabolic Model
        | Model | Species | Reactions | Features |
        |-------|---------|-----------|----------|
        | **RECON2** | Human | ~7,440 | Legacy model (2013). Extensive literature, suitable for comparison with past studies |
        | **Human1** | Human | ~13,000 | Latest integrated model (2020). High quality and comprehensive. Visualizable on [Metabolic Atlas](https://metabolicatlas.org/) |
        | **Mouse1** | Mouse | - | Derived from Human1. Shares reaction IDs for easy cross-species comparison |

        **Model differences:**
        - **RECON2**: Widely used with extensive literature, but has issues like non-standard IDs and duplicate components
        - **Human1**: Integrates multiple models (RECON3D, HMR2, iHsa, etc.). Achieves 100% stoichiometric consistency

        **Recommendation:**
        - New research -> **Human1** (higher quality, more comprehensive)
        - Comparison with past studies -> **RECON2** (consistency with literature)
        - Mouse data -> **Mouse1**

        ### Number of Processes
        - Parallel processing for faster computation
        - Recommended: number of CPU cores available

        ### Micropooling (key to speed optimization)
        **A critical feature that can reduce computation time by an order of magnitude or more**

        - Groups similar cells into microclusters
        - Computes per cluster (using mean values)
        - Example: 10,000 cells -> microcluster-size=10 reduces to ~1,000 clusters

        | Cells | Without Micropooling | With Micropooling (size=10) |
        |-------|---------------------|----------------------------|
        | 1,000 | Several hours | Tens of minutes |
        | 10,000 | Over a day | Several hours |

        **Recommended settings:**
        - Small (<500 cells): Micropooling not needed
        - Medium (500-5,000 cells): microcluster-size = 5-10
        - Large (>5,000 cells): microcluster-size = 10-20, or use SEACells

        ### Output
        - **reactions.tsv**: Reaction penalty scores (lower = more likely active)
        - **Compass score**: Alignment of cell's metabolic program with reaction flux
        """)

    with st.form("compass_params_form"):
        col1, col2 = st.columns(2)

        with col1:
            species = st.radio(
                "Species:",
                ('mouse', 'human'),
                index=info['detected_species_idx'],
                help="Species for metabolic model selection"
            )

            # Show gene symbol format hint
            if species == "human":
                st.caption("Gene symbols: HGNC format (e.g., GAPDH, ACTB)")
            else:
                st.caption("Gene symbols: MGI format (e.g., Gapdh, Actb)")

        with col2:
            cpu_count = os.cpu_count() or 8
            num_processes = st.number_input(
                "Number of processes",
                min_value=1,
                max_value=cpu_count,
                value=8,
                help=f"Number of parallel processes (this system: {cpu_count} cores)\n\n"
                     f"**Estimated memory usage:**\n"
                     f"- RECON2: ~400-500 MB/process\n"
                     f"- Human1: ~500-700 MB/process\n\n"
                     f"Example: 8 processes require ~4-6 GB"
            )

        col1, col2 = st.columns(2)

        with col1:
            metabolic_model = st.selectbox(
                "Metabolic model",
                options=["Human1 (recommended)", "RECON2 (legacy)", "Mouse1"],
                index=0 if species == "human" else 2,
                help="Human1: latest, high quality (2020), RECON2: legacy model, extensive literature (2013)"
            )

        with col2:
            # Get base name from uploaded file
            uploaded_filename = st.session_state.get("compass_uploaded_file", "compass_result.h5ad")
            base_name = os.path.splitext(uploaded_filename)[0]

            output_prefix = st.text_input(
                "Output prefix",
                value=f"{base_name}.COMPASS",
                help="Prefix for output files (based on uploaded filename)"
            )

        # Speed optimization options
        st.subheader("Speed Optimization")

        col1, col2 = st.columns(2)

        with col1:
            use_micropooling = st.checkbox(
                "Enable Micropooling",
                value=False,
                help="Group similar cells to significantly reduce computation time"
            )

        with col2:
            if use_micropooling:
                microcluster_size = st.number_input(
                    "Microcluster size",
                    min_value=2,
                    max_value=100,
                    value=10,
                    help="Target cluster size"
                )
            else:
                microcluster_size = None

        # Micropooling warning about UMAP
        if use_micropooling:
            st.info("""
            **Notes on Micropooling:**
            - Results are output at the **microcluster level** (not individual cells)
            - Direct overlay on UMAP is not possible
            - If cell-level visualization is needed, disable Micropooling
            - The output file `micropools.tsv` contains cell-to-microcluster mapping

            **Using SEACells instead:**
            - Use the **SEACells** tool in metis to create metacells beforehand
            - Input the metacell h5ad file to COMPASS (with Micropooling disabled)
            - Results are output at the metacell level and can be visualized on the SEACells UMAP
            """)

        # Advanced options
        st.subheader("Advanced options")

        col1, col2 = st.columns(2)

        with col1:
            calc_metabolites = st.checkbox(
                "Calculate metabolite scores",
                value=False,
                help="Also calculate metabolite uptake/secretion scores (slower)"
            )

        with col2:
            test_mode = st.checkbox(
                "Test mode (subset of reactions)",
                value=False,
                help="Run on subset of reactions for quick testing"
            )

        col1, col2 = st.columns(2)

        with col1:
            lambda_value = st.number_input(
                "Lambda (information sharing)",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
                help="0=independent processing (fast), >0=share information between cells (0 recommended with Micropooling)"
            )

        with col2:
            select_subsystems = st.text_input(
                "Select subsystems (optional)",
                value="",
                help="Compute only specific pathways (comma-separated, e.g., Glycolysis,TCA cycle)"
            )

        st.markdown("---")

        submit_analysis = st.form_submit_button(
            "Run COMPASS Analysis",
            type="primary",
            disabled=not compass_available
        )

    # ========================================
    # Step 3: Run analysis
    # ========================================
    if submit_analysis:
        st.header("Step 3: Running analysis")

        with st.spinner("Running COMPASS..."):

            try:
                st.text("Preparing data...")

                # Create output directory
                output_dir = os.path.join(compass_temp_dir, "output")
                os.makedirs(output_dir, exist_ok=True)

                # ========================================
                # Apply layer selection and CPM normalization
                # ========================================
                # Read directly from selectbox key, default to CPM normalize
                selected_layer = st.session_state.get(
                    'compass_raw_layer_selection',
                    st.session_state.get('compass_selected_layer', 'adata.X -> CPM normalize')
                )

                # Show which layer is being used
                st.info(f"**Data source:** {selected_layer}")

                # Load original h5ad
                adata_for_compass = sc.read_h5ad(st.session_state.compass_h5ad_path)

                # Check if CPM normalization is needed
                apply_cpm = "CPM normalize" in selected_layer

                if not apply_cpm:
                    st.warning("CPM normalization will not be applied ('use as-is' is selected)")

                if apply_cpm:
                    # Apply selected layer to .X if not using adata.X directly
                    if "adata.raw.X" in selected_layer:
                        if hasattr(adata_for_compass, 'raw') and adata_for_compass.raw is not None:
                            adata_for_compass.X = adata_for_compass.raw.X.copy()
                            st.info(f"Copied adata.raw.X to .X")
                        else:
                            st.error("adata.raw.X is not available")
                            st.stop()
                    elif "adata.layers['" in selected_layer:
                        layer_name = selected_layer.split("'")[1]
                        if layer_name in adata_for_compass.layers:
                            adata_for_compass.X = adata_for_compass.layers[layer_name].copy()
                            st.info(f"Copied adata.layers['{layer_name}'] to .X")
                        else:
                            st.error(f"Layer '{layer_name}' not found")
                            st.stop()
                    # else: "adata.X -> CPM normalize" - use adata.X as is, just apply CPM

                    # Store total counts before normalization for visualization
                    if hasattr(adata_for_compass.X, 'toarray'):
                        total_counts_before = np.array(adata_for_compass.X.sum(axis=1)).flatten()
                    else:
                        total_counts_before = np.array(adata_for_compass.X.sum(axis=1)).flatten()

                    # Apply CPM normalization (no log transform)
                    # Normalize to CPM (target_sum = 1,000,000)
                    sc.pp.normalize_total(adata_for_compass, target_sum=1e6)

                    st.success("""
                    **CPM normalization applied**

                    - target_sum = 1,000,000 (CPM)
                    - No log transform (COMPASS handles this internally)
                    """)

                    # ========================================
                    # Show data distribution after normalization
                    # ========================================
                    import matplotlib.pyplot as plt

                    with st.expander("Data distribution (before/after normalization)", expanded=True):
                        # Get cell names for grouping
                        cell_names = adata_for_compass.obs_names.tolist()

                        # Try to detect groups from cell names
                        groups = {}
                        for i, name in enumerate(cell_names):
                            name_upper = name.upper()
                            if 'CTRL' in name_upper or 'CONTROL' in name_upper:
                                group = 'CTRL'
                            elif 'HFD' in name_upper:
                                group = 'HFD'
                            elif 'WT' in name_upper:
                                group = 'WT'
                            elif 'KO' in name_upper:
                                group = 'KO'
                            else:
                                group = 'Other'
                            if group not in groups:
                                groups[group] = []
                            groups[group].append(i)

                        # Create figure
                        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

                        # Plot 1: Total counts distribution BEFORE normalization
                        ax1 = axes[0]
                        if len(groups) > 1 and 'Other' not in groups:
                            # Plot by group
                            for group_name, indices in groups.items():
                                ax1.hist(total_counts_before[indices], bins=30, alpha=0.6, label=group_name)
                            ax1.legend()
                        else:
                            ax1.hist(total_counts_before, bins=30, alpha=0.7, color='steelblue')
                        ax1.set_xlabel('Total counts')
                        ax1.set_ylabel('Number of cells')
                        ax1.set_title('Before CPM normalization\n(Total counts per cell)')
                        ax1.ticklabel_format(style='scientific', axis='x', scilimits=(0,0))

                        # Plot 2: Expression distribution AFTER normalization (sample of genes)
                        ax2 = axes[1]
                        if hasattr(adata_for_compass.X, 'toarray'):
                            X_sample = adata_for_compass.X[:, :1000].toarray().flatten()
                        else:
                            X_sample = adata_for_compass.X[:, :1000].flatten()
                        X_nonzero = X_sample[X_sample > 0]
                        ax2.hist(np.log10(X_nonzero + 1), bins=50, alpha=0.7, color='forestgreen')
                        ax2.set_xlabel('log10(CPM + 1)')
                        ax2.set_ylabel('Frequency')
                        ax2.set_title('After CPM normalization\n(Expression distribution, log scale)')

                        # Plot 3: Total counts by group (box plot) - BEFORE normalization
                        ax3 = axes[2]
                        if len(groups) > 1 and 'Other' not in groups:
                            group_data = []
                            group_labels = []
                            for group_name, indices in sorted(groups.items()):
                                group_data.append(total_counts_before[indices])
                                group_labels.append(f"{group_name}\n(n={len(indices)})")

                            bp = ax3.boxplot(group_data, labels=group_labels, patch_artist=True)
                            colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6'][:len(group_data)]
                            for patch, color in zip(bp['boxes'], colors):
                                patch.set_facecolor(color)
                                patch.set_alpha(0.6)
                            ax3.set_ylabel('Total counts (before normalization)')
                            ax3.set_title('Library size by group\n(Shows bias before CPM)')
                            ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
                        else:
                            # No groups detected, show simple stats
                            ax3.text(0.5, 0.5, f"Total cells: {len(total_counts_before)}\n"
                                               f"Mean: {total_counts_before.mean():.2e}\n"
                                               f"Std: {total_counts_before.std():.2e}\n"
                                               f"Min: {total_counts_before.min():.2e}\n"
                                               f"Max: {total_counts_before.max():.2e}",
                                     transform=ax3.transAxes, fontsize=12,
                                     verticalalignment='center', horizontalalignment='center',
                                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                            ax3.set_title('Summary statistics\n(before normalization)')
                            ax3.axis('off')

                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                        # Show summary table
                        if len(groups) > 1 and 'Other' not in groups:
                            st.markdown("**Library size statistics by group (before normalization):**")
                            summary_data = []
                            for group_name, indices in sorted(groups.items()):
                                counts = total_counts_before[indices]
                                summary_data.append({
                                    'Group': group_name,
                                    'N cells': len(indices),
                                    'Mean': f"{counts.mean():.2e}",
                                    'Std': f"{counts.std():.2e}",
                                    'Min': f"{counts.min():.2e}",
                                    'Max': f"{counts.max():.2e}"
                                })
                            st.dataframe(pd.DataFrame(summary_data), hide_index=True)

                            # Check for potential bias
                            group_means = {g: total_counts_before[idx].mean() for g, idx in groups.items()}
                            max_mean = max(group_means.values())
                            min_mean = min(group_means.values())
                            ratio = max_mean / min_mean if min_mean > 0 else float('inf')

                            if ratio > 1.5:
                                st.warning(f"""
                                **Library size bias detected** (ratio: {ratio:.2f}x)

                                There is a {ratio:.1f}x difference in total counts between groups.
                                CPM normalization will correct this difference.
                                """)
                            else:
                                st.success(f"Library size is balanced across groups (ratio: {ratio:.2f}x)")

                # Save prepared h5ad
                prepared_h5ad_path = os.path.join(compass_temp_dir, "prepared_for_compass.h5ad")
                adata_for_compass.write_h5ad(prepared_h5ad_path)
                del adata_for_compass

                # Create progress bar and log container AFTER normalization visualization
                st.markdown("---")
                progress_bar = st.progress(0)
                status_text = st.empty()
                log_container = st.empty()

                progress_bar.progress(10)

                # Build COMPASS command
                # Convert species to COMPASS format
                species_map = {"mouse": "mus_musculus", "human": "homo_sapiens"}
                compass_species = species_map[species]

                cmd = [
                    "compass",
                    "--data", prepared_h5ad_path,  # Use prepared h5ad
                    "--num-processes", str(num_processes),
                    "--species", compass_species,
                    "--output-dir", output_dir
                ]

                # Add model option
                if "Human1" in metabolic_model:
                    cmd.extend(["--model", "Human1"])
                elif "Mouse1" in metabolic_model:
                    cmd.extend(["--model", "Mouse1"])
                elif "RECON2" in metabolic_model:
                    cmd.extend(["--model", "RECON2"])

                # Add micropooling option (key for speed optimization)
                if use_micropooling and microcluster_size is not None:
                    cmd.extend(["--microcluster-size", str(microcluster_size)])
                    # Save microcluster assignments for reference
                    microcluster_file = os.path.join(output_dir, "microcluster_assignments.tsv")
                    cmd.extend(["--microcluster-file", microcluster_file])

                # Add lambda (information sharing)
                if lambda_value > 0:
                    cmd.extend(["--lambda", str(lambda_value)])

                # Add subsystem selection if specified
                if select_subsystems.strip():
                    # Create a temporary file with subsystem names
                    subsystems_list = [s.strip() for s in select_subsystems.split(",") if s.strip()]
                    if subsystems_list:
                        subsystems_file = os.path.join(compass_temp_dir, "subsystems.txt")
                        with open(subsystems_file, "w") as f:
                            f.write("\n".join(subsystems_list))
                        cmd.extend(["--select-subsystems", subsystems_file])

                # Add optional flags
                if calc_metabolites:
                    cmd.append("--calc-metabolites")

                if test_mode:
                    cmd.append("--test-mode")

                status_text.text(f"Running: {' '.join(cmd)}")
                progress_bar.progress(20)

                # Run COMPASS
                st.info(f"Command: `{' '.join(cmd)}`")

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1
                )

                log_lines = []
                for line in process.stdout:
                    log_lines.append(line.strip())
                    # Keep last 20 lines
                    if len(log_lines) > 20:
                        log_lines = log_lines[-20:]
                    log_container.code('\n'.join(log_lines), language='text')

                process.wait()

                if process.returncode != 0:
                    st.error(f"COMPASS failed with return code {process.returncode}")
                    st.stop()

                progress_bar.progress(80)
                status_text.text("Loading results...")

                # Check output files
                reactions_file = os.path.join(output_dir, "reactions.tsv")

                if not os.path.exists(reactions_file):
                    st.error(f"Output file not found: {reactions_file}")
                    st.write("Available files:", os.listdir(output_dir))
                    st.stop()

                # Load results (penalties)
                penalties_df = pd.read_csv(reactions_file, sep='\t', index_col=0)

                # Convert penalties to scores
                scores_df = convert_penalty_to_score(penalties_df)

                st.session_state.compass_penalties = penalties_df
                st.session_state.compass_scores = scores_df
                st.session_state.compass_output_dir = output_dir
                st.session_state.compass_output_prefix = output_prefix
                st.session_state.compass_complete = True
                st.session_state.compass_used_micropooling = use_micropooling
                st.session_state.compass_microcluster_size = microcluster_size if use_micropooling else None

                # Load metabolites if calculated
                metabolites_file = os.path.join(output_dir, "metabolites.tsv")
                if os.path.exists(metabolites_file):
                    metabolites_df = pd.read_csv(metabolites_file, sep='\t', index_col=0)
                    st.session_state.compass_metabolites = metabolites_df

                progress_bar.progress(100)
                status_text.text("Analysis complete!")

                st.success(f"""
                **COMPASS analysis completed!**

                - Reactions (raw): {len(penalties_df)}
                - Reactions (after filtering): {len(scores_df)}
                - Cells processed: {scores_df.shape[1]}
                """)

            except FileNotFoundError as e:
                st.error(f"COMPASS not found. Please install it first: {e}")
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
                st.exception(e)

    # ========================================
    # Step 4: Results and Download
    # ========================================
    if st.session_state.compass_complete:
        st.header("Step 4: Results")

        penalties_df = st.session_state.compass_penalties
        scores_df = st.session_state.compass_scores
        output_prefix = st.session_state.get("compass_output_prefix", "compass_result")

        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Raw reactions", len(penalties_df))
        with col2:
            st.metric("Filtered reactions", len(scores_df))
        with col3:
            st.metric("Cells", scores_df.shape[1])
        with col4:
            # Count reactions with high variation
            reaction_var = scores_df.var(axis=1)
            high_var_reactions = (reaction_var > reaction_var.median()).sum()
            st.metric("High variance", high_var_reactions)

        st.info("""
        **Score conversion**: `score = -log(penalty + 1)` has been applied
        - **Higher score** = more active reaction
        - **Lower score** = less active reaction
        - Uninformative reactions (max-min < 1e-3) have been removed
        """)

        # Show top variable reactions
        st.subheader("Top variable reactions (by score)")

        reaction_stats = pd.DataFrame({
            'mean': scores_df.mean(axis=1),
            'std': scores_df.std(axis=1),
            'min': scores_df.min(axis=1),
            'max': scores_df.max(axis=1)
        })
        reaction_stats = reaction_stats.sort_values('std', ascending=False)

        st.dataframe(reaction_stats.head(50))

        # Reaction score distribution
        st.subheader("Score distribution")

        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Mean scores histogram
        axes[0].hist(scores_df.mean(axis=1), bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Mean COMPASS score')
        axes[0].set_ylabel('Number of reactions')
        axes[0].set_title('Distribution of mean reaction scores (higher = more active)')

        # Variance histogram
        axes[1].hist(scores_df.var(axis=1), bins=50, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Variance')
        axes[1].set_ylabel('Number of reactions')
        axes[1].set_title('Distribution of reaction score variance')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Preview data
        with st.expander("Preview reaction scores (converted)"):
            st.dataframe(scores_df.head(100))

        with st.expander("Preview raw penalties (original COMPASS output)"):
            st.dataframe(penalties_df.head(100))

        # Metabolites if available
        if 'compass_metabolites' in st.session_state:
            st.subheader("Metabolite scores")
            metabolites_df = st.session_state.compass_metabolites
            st.write(f"Metabolites analyzed: {len(metabolites_df)}")

            with st.expander("Preview metabolite scores"):
                st.dataframe(metabolites_df.head(50))

        # Download section
        st.subheader("Download results")

        # Create h5ad with COMPASS scores for SCALA
        st.markdown("#### h5ad for SCALA")
        st.markdown("""
        Download h5ad file with COMPASS scores. This file can be loaded in SCALA
        and analyzed like gene expression data (FeaturePlot, FindMarkers, etc.)
        """)

        # Check if micropooling was used
        used_micropooling = st.session_state.get('compass_used_micropooling', False)

        if used_micropooling:
            st.warning("""
            **Micropooling was used**

            Output is at the microcluster level. The following settings are required for h5ad generation:
            - Selection of a reduction to aggregate (e.g., UMAP)
            - Selection of a cell type column (assigned by majority voting)
            """)

            st.info("""
            **Alternative: SEACells**

            For more precise metacell generation, the **SEACells** app is also available.
            You can also apply COMPASS to metacell data generated by SEACells.
            """)

            # Load original adata to get available options
            original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

            # Get available reductions
            available_reductions = [k for k in original_adata.obsm.keys() if k.startswith('X_')]

            # Get available obs columns for cell type
            obs_columns = list(original_adata.obs.columns)

            with st.form("micropooling_h5ad_options"):
                st.markdown("##### Aggregation settings")

                # Select reductions to aggregate
                selected_reductions = st.multiselect(
                    "Reductions to aggregate (average coordinates)",
                    available_reductions,
                    default=[k for k in available_reductions if 'umap' in k.lower()][:1],
                    help="Average the coordinates of the selected reductions per microcluster"
                )

                # Select cell type column
                celltype_col = st.selectbox(
                    "Cell type column (assigned by majority voting)",
                    obs_columns,
                    index=0,
                    help="Assign the most frequent cell type within each microcluster"
                )

                generate_h5ad = st.form_submit_button("Generate h5ad", type="primary")

            if generate_h5ad:
                with st.spinner("Creating h5ad file with aggregation..."):
                    try:
                        # Load microcluster assignments
                        microcluster_file = os.path.join(
                            st.session_state.compass_output_dir,
                            "microcluster_assignments.tsv"
                        )

                        if not os.path.exists(microcluster_file):
                            st.error("Microcluster assignments file not found.")
                            st.stop()

                        # Read microcluster assignments
                        microcluster_df = pd.read_csv(microcluster_file, sep='\t', index_col=0)

                        # Transpose scores_df: reactions x micropools -> micropools x reactions
                        compass_matrix = scores_df.T

                        # Create aggregated obs
                        microcluster_ids = compass_matrix.index.tolist()

                        # Aggregate cell type by majority voting
                        new_obs = pd.DataFrame(index=microcluster_ids)

                        # Get cell to microcluster mapping
                        cell_to_cluster = microcluster_df.iloc[:, 0].to_dict()

                        # Group cells by microcluster
                        cluster_to_cells = {}
                        for cell, cluster in cell_to_cluster.items():
                            if cluster not in cluster_to_cells:
                                cluster_to_cells[cluster] = []
                            cluster_to_cells[cluster].append(cell)

                        # Assign cell type by majority voting
                        celltype_assignments = []
                        n_cells_list = []
                        for cluster_id in microcluster_ids:
                            cells_in_cluster = cluster_to_cells.get(cluster_id, [])
                            n_cells_list.append(len(cells_in_cluster))

                            if cells_in_cluster:
                                # Get cell types for cells in this cluster
                                cluster_celltypes = original_adata.obs.loc[
                                    [c for c in cells_in_cluster if c in original_adata.obs_names],
                                    celltype_col
                                ]
                                if len(cluster_celltypes) > 0:
                                    # Majority voting
                                    majority_type = cluster_celltypes.value_counts().idxmax()
                                    celltype_assignments.append(majority_type)
                                else:
                                    celltype_assignments.append("Unknown")
                            else:
                                celltype_assignments.append("Unknown")

                        new_obs[celltype_col] = celltype_assignments
                        new_obs['n_cells'] = n_cells_list

                        # Create new AnnData
                        compass_adata = ad.AnnData(
                            X=compass_matrix.values,
                            obs=new_obs,
                            var=pd.DataFrame(index=compass_matrix.columns)
                        )

                        # Add reaction statistics to var
                        compass_adata.var['mean_score'] = scores_df.loc[compass_matrix.columns].mean(axis=1).values
                        compass_adata.var['std_score'] = scores_df.loc[compass_matrix.columns].std(axis=1).values

                        # Aggregate reductions
                        for reduction_key in selected_reductions:
                            if reduction_key in original_adata.obsm:
                                # Get reduction coordinates
                                reduction_coords = pd.DataFrame(
                                    original_adata.obsm[reduction_key],
                                    index=original_adata.obs_names
                                )

                                # Aggregate by microcluster (mean)
                                aggregated_coords = []
                                for cluster_id in microcluster_ids:
                                    cells_in_cluster = cluster_to_cells.get(cluster_id, [])
                                    valid_cells = [c for c in cells_in_cluster if c in reduction_coords.index]

                                    if valid_cells:
                                        mean_coord = reduction_coords.loc[valid_cells].mean().values
                                    else:
                                        mean_coord = np.zeros(reduction_coords.shape[1])

                                    aggregated_coords.append(mean_coord)

                                compass_adata.obsm[reduction_key] = np.array(aggregated_coords)

                        # Copy uns (unstructured annotations)
                        compass_adata.uns = original_adata.uns.copy()

                        # Save to temp file
                        compass_h5ad_path = os.path.join(compass_temp_dir, "compass_scores.h5ad")
                        compass_adata.write_h5ad(compass_h5ad_path)

                        st.session_state.compass_h5ad_result_path = compass_h5ad_path
                        st.success(f"""
                        **h5ad created (micropooled)**

                        - Microclusters: {len(microcluster_ids)}
                        - Reactions: {len(compass_matrix.columns)}
                        - Cell type column: {celltype_col}
                        - Aggregated reductions: {', '.join(selected_reductions) if selected_reductions else 'None'}
                        - uns: {len(compass_adata.uns)} items
                        """)

                    except Exception as e:
                        st.error(f"Error creating h5ad: {e}")
                        st.exception(e)

        else:
            # Non-micropooling case: direct cell-level output
            if st.button("Generate h5ad with COMPASS scores"):
                with st.spinner("Creating h5ad file..."):
                    try:
                        # Load original h5ad
                        original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

                        # Transpose scores_df: reactions x cells -> cells x reactions
                        compass_matrix = scores_df.T

                        # Align cell order
                        common_cells = compass_matrix.index.intersection(original_adata.obs_names)
                        if len(common_cells) < len(compass_matrix):
                            st.warning(f"Some cells not found in original h5ad. Using {len(common_cells)} cells.")
                        compass_matrix = compass_matrix.loc[common_cells]

                        # Create new AnnData with COMPASS scores
                        compass_adata = ad.AnnData(
                            X=compass_matrix.values,
                            obs=original_adata[common_cells].obs.copy(),
                            var=pd.DataFrame(index=compass_matrix.columns)
                        )

                        # Add reaction statistics to var
                        compass_adata.var['mean_score'] = scores_df.loc[compass_matrix.columns].mean(axis=1).values
                        compass_adata.var['std_score'] = scores_df.loc[compass_matrix.columns].std(axis=1).values

                        # Copy ALL obsm (reductions) from original
                        for key in original_adata.obsm.keys():
                            compass_adata.obsm[key] = original_adata[common_cells].obsm[key]

                        # Copy obsp (pairwise annotations) if available
                        for key in original_adata.obsp.keys():
                            # Need to subset the sparse matrix
                            cell_indices = [original_adata.obs_names.get_loc(c) for c in common_cells]
                            compass_adata.obsp[key] = original_adata.obsp[key][cell_indices, :][:, cell_indices]

                        # Copy uns (unstructured annotations)
                        compass_adata.uns = original_adata.uns.copy()

                        # Save to temp file
                        compass_h5ad_path = os.path.join(compass_temp_dir, "compass_scores.h5ad")
                        compass_adata.write_h5ad(compass_h5ad_path)

                        # Show what was copied
                        copied_obsm = list(compass_adata.obsm.keys())
                        st.session_state.compass_h5ad_result_path = compass_h5ad_path
                        st.success(f"""
                        h5ad created: {len(common_cells)} cells x {len(compass_matrix.columns)} reactions

                        **Copied from original:**
                        - obsm (reductions): {', '.join(copied_obsm) if copied_obsm else 'None'}
                        - uns: {len(compass_adata.uns)} items
                        """)

                    except Exception as e:
                        st.error(f"Error creating h5ad: {e}")
                        st.exception(e)

        # Download h5ad button
        if 'compass_h5ad_result_path' in st.session_state:
            with open(st.session_state.compass_h5ad_result_path, 'rb') as f:
                h5ad_bytes = f.read()
            st.download_button(
                label="Download COMPASS h5ad (for SCALA)",
                data=h5ad_bytes,
                file_name=f"{output_prefix}.h5ad",
                mime="application/octet-stream",
                type="primary"
            )

        st.markdown("---")
        st.markdown("#### TSV files (includes compassR input files)")

        # Create ZIP with all files including compassR inputs
        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            # Scores (converted)
            zf.writestr(f"{output_prefix}.scores.tsv", scores_df.to_csv(sep='\t'))
            # Penalties (raw)
            zf.writestr(f"{output_prefix}.penalties.tsv", penalties_df.to_csv(sep='\t'))
            # Statistics
            zf.writestr(f"{output_prefix}.statistics.tsv", reaction_stats.to_csv(sep='\t'))
            # Metabolites if available
            if 'compass_metabolites' in st.session_state:
                zf.writestr(f"{output_prefix}.metabolites.tsv",
                           st.session_state.compass_metabolites.to_csv(sep='\t'))

            # compassR input files
            try:
                # Load original h5ad for metadata
                original_adata = sc.read_h5ad(st.session_state.compass_h5ad_path)

                # Load CPM-normalized h5ad for expression matrix
                prepared_h5ad_path = os.path.join(compass_temp_dir, "prepared_for_compass.h5ad")
                if os.path.exists(prepared_h5ad_path):
                    prepared_adata = sc.read_h5ad(prepared_h5ad_path)
                    use_prepared = True
                else:
                    # Fallback to original if prepared doesn't exist
                    prepared_adata = original_adata
                    use_prepared = False

                # 1. cell_metadata.csv
                cell_metadata = original_adata.obs.copy()
                cell_metadata.index.name = 'cell_id'
                zf.writestr("compassR/cell_metadata.csv", cell_metadata.to_csv())

                # 2. reactions.tsv (scores aligned with cell IDs)
                common_cells = [c for c in cell_metadata.index if c in scores_df.columns]
                reactions_aligned = scores_df.loc[:, common_cells]
                zf.writestr("compassR/reactions.tsv", reactions_aligned.to_csv(sep='\t'))

                # 3. linear_gene_expression_matrix.tsv (genes x cells, CPM normalized)
                if hasattr(prepared_adata.X, 'toarray'):
                    expr_matrix = pd.DataFrame(
                        prepared_adata.X.toarray().T,
                        index=prepared_adata.var_names,
                        columns=prepared_adata.obs_names
                    )
                else:
                    expr_matrix = pd.DataFrame(
                        prepared_adata.X.T,
                        index=prepared_adata.var_names,
                        columns=prepared_adata.obs_names
                    )
                zf.writestr("compassR/linear_gene_expression_matrix.tsv", expr_matrix.to_csv(sep='\t'))

                compassr_included = True
                if use_prepared:
                    del prepared_adata
                del original_adata
            except Exception as e:
                st.warning(f"Error generating compassR files: {e}")
                compassr_included = False

        zip_buffer.seek(0)

        st.download_button(
            label="Download all files (ZIP)",
            data=zip_buffer.getvalue(),
            file_name=f"{output_prefix}.zip",
            mime="application/zip",
            type="primary"
        )

        st.markdown("**ZIP contains:**")
        st.markdown(f"""
        - `{output_prefix}.scores.tsv` - Converted scores (higher = more active)
        - `{output_prefix}.penalties.tsv` - Raw penalty values
        - `{output_prefix}.statistics.tsv` - Per-reaction statistics
        """ + (f"- `{output_prefix}.metabolites.tsv` - Metabolite scores\n" if 'compass_metabolites' in st.session_state else "") + """
        - `compassR/cell_metadata.csv` - Cell metadata (for compassR)
        - `compassR/reactions.tsv` - Reaction scores (for compassR)
        - `compassR/linear_gene_expression_matrix.tsv` - Gene expression matrix **CPM normalized** (for compassR)
        """)

        # Individual file downloads
        with st.expander("Individual file downloads"):
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.download_button(
                    label="scores.tsv",
                    data=scores_df.to_csv(sep='\t'),
                    file_name=f"{output_prefix}.scores.tsv",
                    mime="text/tab-separated-values"
                )

            with col2:
                st.download_button(
                    label="penalties.tsv",
                    data=penalties_df.to_csv(sep='\t'),
                    file_name=f"{output_prefix}.penalties.tsv",
                    mime="text/tab-separated-values"
                )

            with col3:
                st.download_button(
                    label="statistics.tsv",
                    data=reaction_stats.to_csv(sep='\t'),
                    file_name=f"{output_prefix}.statistics.tsv",
                    mime="text/tab-separated-values"
                )

            with col4:
                if 'compass_metabolites' in st.session_state:
                    st.download_button(
                        label="metabolites.tsv",
                        data=st.session_state.compass_metabolites.to_csv(sep='\t'),
                        file_name=f"{output_prefix}.metabolites.tsv",
                        mime="text/tab-separated-values"
                    )

        # Usage instructions
        st.markdown("""
        ---
        ### Interpreting Results

        **About score conversion:**
        - The original COMPASS output is "penalties" (lower = more active)
        - This tool converts them using `-log(penalty + 1)`
        - **Higher score** = more active reaction
        - **Lower score** = less active reaction

        ### Using COMPASS h5ad in SCALA

        **Step 1: Load h5ad**
        1. Go to SCALA -> FILE -> h5ad file (anndata) tab
        2. Upload or select the COMPASS h5ad file
        3. **Do NOT check "Load X as counts"** (scores are already normalized)
        4. Click "Load Anndata object"

        **Step 2: Visualize reaction activity**
        - **FeaturePlot**: Enter reaction name (e.g., "HEX1", "PFK") to visualize on UMAP
        - **VlnPlot**: Compare reaction scores across clusters
        - **DotPlot**: Overview of multiple reactions across clusters
        - **Higher score** = displayed in red = more active

        **Step 3: Find differentially active reactions**
        - **FindMarkers**: Identify reactions with different activity between clusters
        - **Positive log2FC** = reaction more active in that cluster
        - Results show reactions (not genes) with differential metabolic activity

        **Step 4: Downstream analysis**
        - **Heatmap**: Visualize reaction patterns across cells/clusters
        - **Correlation**: Correlate reaction scores with metadata
        - Export results for pathway mapping

        **Note:** Reactions are treated as "genes" in SCALA. Do NOT run NormalizeData
        on COMPASS data (already processed scores).

        ### Using COMPASS h5ad in cellxgene

        COMPASS h5ad files are compatible with cellxgene viewer:
        ```bash
        cellxgene launch compass_scores.h5ad
        ```
        - Reactions appear as "genes" in the gene search
        - UMAP/tSNE embeddings are preserved from original data
        - Color cells by reaction activity scores (higher = more active)

        ### Using compassR (R package)

        Files in the `compassR/` folder within the ZIP can be used for analysis in R.

        ```r
        library(compassR)

        # Initialize settings
        settings <- CompassSettings(
            user_data_directory = "path/to/compassR/",
            cell_id_col_name = "cell_id",
            gene_id_col_name = "HGNC.symbol"  # human
            # gene_id_col_name = "MGI.symbol"  # mouse
        )

        # Load data
        data <- CompassData(settings)

        # Create analyzer
        analyzer <- CompassAnalyzer(data)

        # Wilcoxon test between groups
        results <- analyzer$conduct_wilcoxon_test(
            group_column = "cond",  # group column name in metadata
            group1 = "CTRL",
            group2 = "HFD"
        )

        # View top differential reactions
        head(results[order(results$p_value), ])
        ```

        **Note:** compassR is planned for deprecation; Python-based analysis is recommended.

        ### Resources
        - [Virtual Metabolic Human](https://www.vmh.life/) - RECON2 reaction information
        - [Metabolic Atlas](https://metabolicatlas.org/) - Human1/Mouse1 models
        - [COMPASS Postprocessing](https://yoseflab.github.io/Compass/Compass-Postprocessing-Tutorial.html) - Score conversion
        - [compassR GitHub](https://github.com/YosefLab/compassR) - R package (deprecated)
        """)

else:
    st.info("Upload an h5ad file to begin COMPASS analysis")

    # Show installation instructions
    st.markdown("""
    ### Getting Started

    1. **Install COMPASS:**
    ```bash
    pip install numpy
    pip install git+https://github.com/wagnerlab-berkeley/Compass.git
    ```

    2. **Get Gurobi license** (free for academic use):
       - Visit: https://www.gurobi.com/academia/academic-program-and-licenses/
       - Download license file
       - Register: `compass --set-license <PATH_TO_LICENSE>`

    3. **Prepare data:**
       - h5ad file with normalized gene expression (CPM/TPM)
       - Gene symbols: HGNC (human) or MGI (mouse)

    4. **Run analysis** and download reaction scores
    """)

# Footer
st.markdown("---")
st.markdown("""
**Reference:** Wagner, A., et al. (2021). Metabolic modeling of single Th17 cells reveals
regulators of autoimmunity. Cell, 184(16), 4168-4185.

**Documentation:** [COMPASS Docs](https://compass-wagnerlab.readthedocs.io/)
""")
