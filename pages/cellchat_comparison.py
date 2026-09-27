import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import os
import pickle
import re
import time
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import io
import concurrent.futures
from joblib import Parallel, delayed
from streamlit_sortables import sort_items
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT

from pages.cellchat import (
    cellchat_analysis, get_cellchatdb_from_r, debug_cellchatdb, check_species_index, optimize_matrix_operations,
    compute_hill_outer_vectorized,precompute_complex_mapping, extractGene,identify_overexpressed_genes,
    calculate_mean_expression_optimized, computeExpr_LR, computeExpr_coreceptor, precompute_gene_expressions,
    computeExpr_agonist, computeExpr_antagonist, hill_function,
    netAnalysis_computeCentrality, create_cell_color_mapping)

from pages.cellchat_vis import (
    netVisual_circle, netVisual_circle_individual, netVisual_chord_by_pathway,
    plotGeneExpression, plot_lr_contribution,
    netVisual_heatmap, create_chord_diagram_pycirclize, netAnalysis_signalingRole_scatter,
    netAnalysis_signalingChanges_scatter,
    netVisual_bubble, netVisual_bubble_comparison, rankNet, netVisual_hierarchy, netAnalysis_pathway_similarity,
    compareInteractions, netVisual_diffInteraction)

# Configure logging first
import logging
import traceback
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("CellChat")

# Create temp directory for saving files
if "cellchat_temp_dir" not in st.session_state:
    st.session_state.cellchat_temp_dir = True
    cellchat_temp_dir = "temp/" + str(round(time.time()))
    if not os.path.exists('temp'):
        os.mkdir('temp')
    os.mkdir(cellchat_temp_dir)
    st.session_state.cellchat_temp_dir = cellchat_temp_dir
else:
    cellchat_temp_dir = st.session_state.cellchat_temp_dir

@st.cache_data
def adata_read(uploaded_file):
    adata = sc.read_h5ad(uploaded_file)
    return adata

def run_cellchat_for_group(
    adata,
    group_name,
    gene_use,
    complex_input,
    cofactor_input,
    resource,
    celltype_key,
    data_layer,
    min_cells,
    expr_prop,
    n_perms,
    n_cpus,
    features,
    r_patcher,
    population_size,
    fun_type,
    trim,
    de_thresh_pc=0,
    de_thresh_fc=0,
    de_thresh_p=0.05,
):
    """
    Encapsulate the CellChat analysis for a single group in a function.
    Raises RuntimeError if an error occurs.
    """

    st.write(f"funtype {fun_type}")

    result = cellchat_analysis(
        adata=adata,
        groupby=celltype_key,
#        db=cellchatdb,
        gene_use=gene_use,
        complex_input=complex_input,
        cofactor_input=cofactor_input,
        resource=resource,
        use_layer=data_layer,
        min_cells=min_cells,
        min_cells_expr=min_cells_expr,
        expr_prop=expr_prop,
        pseudocount=1.0,
        trim_threshold=0.05,
        k=0.5,
        n=1,
        fun_type=fun_type,
        raw_use=True,
        nboot=n_perms,
        seed=1,  # matches R's default
        n_jobs=n_cpus,
        key_added="cellchat_res",
        trim=trim,
        apply_pval_filter=True,
        features=features,
        r_patcher=r_patcher,
        population_size=population_size,
        do_de=do_de,
        de_thresh_pc=de_thresh_pc,
        de_thresh_fc=de_thresh_fc,
        de_thresh_p=de_thresh_p,
    )
    # If an error occurred, raise an Exception (instead of using st.error/st.stop here).
    if 'error' in result:
        raise RuntimeError(
            f"Error in {group_name} analysis: {result['error']}\n"
            f"{result.get('traceback','')}"
        )
    return result

# Function to sanitize filenames
def sanitize_filename(filename, max_length=20):
    """Sanitize and limit the length of a filename"""
    filename = re.sub(r'[\\/*?:"<>|]', "_", filename)
    if len(filename) > max_length:
        base, ext = os.path.splitext(filename)
        filename = base[:max_length] + ext
    return filename

# Function to infer species from gene names
def check_species_index(gene_list):
    """Infer species (human or mouse) from gene symbols case pattern"""
    if not gene_list:
        return 0  # Default to human if empty

    sample_genes = gene_list[:500] if len(gene_list) > 500 else gene_list
    uppercase_ratios = []
    for gene in sample_genes:
        if not gene or not isinstance(gene, str):
            continue
        uppercase_count = sum(1 for char in gene if char.isupper())
        ratio = uppercase_count / len(gene) if len(gene) > 0 else 0
        uppercase_ratios.append(ratio)

    avg_uppercase_ratio = sum(uppercase_ratios) / len(uppercase_ratios) if uppercase_ratios else 0
    return 1 if avg_uppercase_ratio > 0.5 else 0  # 0.5+ = human, less = mouse

# Function to split AnnData by a grouping variable
def split_anndata(adata, split_key, group1, group2):
    """Split AnnData object into two based on a grouping variable"""
    # Create masks for each group
    mask1 = adata.obs[split_key] == group1
    mask2 = adata.obs[split_key] == group2

    # Create subsets
    adata1 = adata[mask1].copy()
    adata2 = adata[mask2].copy()

    return adata1, adata2

# Function to save analysis results
def save_cellchat_results(result1, result2, group1_name, group2_name, uploaded_filename=None, selected_types=None):
    """Save the CellChat results to a pickle file"""
    try:
        # Create a filename based on the input
        if uploaded_filename:
            base_filename = sanitize_filename(uploaded_filename, 20)
        else:
            base_filename = "cellchat_comparison"

        # Create a signal types string if provided
        if selected_types:
            signal_str = "_".join([sig_type[:3] for sig_type in selected_types])
            filename = f"{base_filename}_{group1_name}_vs_{group2_name}_{signal_str}.pkl"
        else:
            filename = f"{base_filename}_{group1_name}_vs_{group2_name}.pkl"

        # Remove AnnData objects before pickling (they cause weakref errors)
        def strip_adata(result):
            r = result.copy()
            r.pop('adata', None)
            return r

        # Create a full results object
        combined_results = {
            'group1': {
                'name': group1_name,
                'result': strip_adata(result1)
            },
            'group2': {
                'name': group2_name,
                'result': strip_adata(result2)
            },
            'upload_filename': uploaded_filename,
            'selected_types': selected_types,
            'created_at': time.time()
        }

        # Serialize to bytes
        output = pickle.dumps(combined_results)

        return output, filename
    except Exception as e:
        st.error(f"Error saving results: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None

# Function to filter result by selected pathways
def filter_result_by_pathways(result, selected_pathways):
    """Filter CellChat result to include only selected pathways"""
    filtered_result = result.copy()

    # Check if netP exists
    if 'netP' not in result or 'pathways' not in result['netP']:
        return filtered_result

    # Get indices of selected pathways that exist in this result
    all_pathways = list(result['netP']['pathways'])
    pathway_indices = [i for i, p in enumerate(all_pathways) if p in selected_pathways]

    # If no selected pathways exist in this result, return empty matrices
    if not pathway_indices:
        # Create empty matrices with same structure
        if 'network' in filtered_result and 'strength_matrix' in filtered_result['network']:
            cell_names = filtered_result['network']['strength_matrix'].index
            filtered_result['network']['strength_matrix'] = pd.DataFrame(
                0, index=cell_names, columns=cell_names)
            filtered_result['network']['count_matrix'] = pd.DataFrame(
                0, index=cell_names, columns=cell_names)
        return filtered_result

    # Filter netP probability matrix (dim: sources x targets x pathways)
    if 'prob' in result['netP']:
        filtered_prob = result['netP']['prob'][:, :, pathway_indices]

        # Sum across selected pathways to get aggregated network
        aggregated_prob = np.sum(filtered_prob, axis=2)

        # Update network matrices
        if 'network' in filtered_result:
            cell_names = result['net']['dimnames'][0]

            # Create strength matrix from aggregated probabilities
            filtered_result['network']['strength_matrix'] = pd.DataFrame(
                aggregated_prob,
                index=cell_names,
                columns=cell_names
            )

            # Create count matrix (binary: 1 if interaction exists, 0 otherwise)
            filtered_result['network']['count_matrix'] = pd.DataFrame(
                (aggregated_prob > 0).astype(int),
                index=cell_names,
                columns=cell_names
            )

    return filtered_result

# Function to save multiple files as ZIP
def create_zip_from_files(file_paths, zip_filename="cellchat_files.zip"):
    """Create a ZIP file from multiple file paths"""
    try:
        # Create an in-memory ZIP file
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for file_path in file_paths:
                if os.path.exists(file_path):
                    file_name = os.path.basename(file_path)
                    zip_file.write(file_path, file_name)
                else:
                    st.warning(f"File not found: {file_path}")

        # Reset buffer position
        zip_buffer.seek(0)

        return zip_buffer
    except Exception as e:
        st.error(f"Error creating ZIP file: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

# Function to find first matching item in a list or return default
def find_first_index_or_default(lst, elements, default=0):
    """Find the first matching element in a list or return default index"""
    for element in elements:
        try:
            return lst.index(element)
        except ValueError:
            continue
    return default


def identify_union_overexpressed_genes(adata1, adata2, gene_use,
                            group_by=None,
                            min_cells=10,
                            expr_prop=0,
                            thresh_p=0.05,
                            use_union_genes="union"):


    st.write(f"original data1: {adata1.shape[0]} cells x {adata1.shape[1]} genes")

    # 1. Check cell count per cell group
   # cell_counts = adata1.obs[group_by].value_counts()
  #  valid_groups = cell_counts[cell_counts >= min_cells].index.tolist()
 #   if len(valid_groups) < len(cell_counts):
 #       st.warning(f"{len(cell_counts) - len(valid_groups)} cell groups were excluded because they have fewer than {min_cells} cells")
    # Keep only cells from valid groups
  #  adata1_filtered = adata1[adata1.obs[group_by].isin(valid_groups)].copy()
    valid_signaling_genes = [g for g in gene_use if g in adata1.var_names]
    # Keep only signaling genes (equivalent to subsetData in R version)
    adata1_filtered = adata1[:, valid_signaling_genes].copy()
    st.write(f"LR gene data of data1: {adata1_filtered.shape[0]} cells x {adata1_filtered.shape[1]} genes")

   # cell_counts = adata2.obs[group_by].value_counts()
   # valid_groups = cell_counts[cell_counts >= min_cells].index.tolist()
   # if len(valid_groups) < len(cell_counts):
   #     st.warning(f"{len(cell_counts) - len(valid_groups)} cell groups were excluded because they have fewer than {min_cells} cells")
    # Keep only cells from valid groups
   # adata2_filtered = adata2[adata2.obs[group_by].isin(valid_groups)].copy()
    valid_signaling_genes = [g for g in gene_use if g in adata2.var_names]
    # Keep only signaling genes (equivalent to subsetData in R version)
    adata2_filtered = adata2[:, valid_signaling_genes].copy()
    st.write(f"LR gene data of data2: {adata2_filtered.shape[0]} cells x {adata2_filtered.shape[1]} genes")


    # Identify overexpressed genes for group 1
    result1 = identify_overexpressed_genes(
        adata1_filtered,
        group_by=group_by,
        thresh_pct=0,  # R CellChat thresh.pc default
        thresh_p=thresh_p,
        only_pos=True,
        do_de=do_de,
        do_fast=True,
        min_cells=min_cells
    )

    # Identify overexpressed genes for group 2
    result2 = identify_overexpressed_genes(
        adata2_filtered,
        group_by=group_by,
        thresh_pct=0,  # R CellChat thresh.pc default
        thresh_p=thresh_p,
        only_pos=True,
        do_de=do_de,
        do_fast=True,
        min_cells=min_cells
    )

    # Create the union of overexpressed genes from both groups
    genes1 = set(result1['features'])
    genes2 = set(result2['features'])
    if use_union_genes=="union":
        union_genes = list(genes1.union(genes2))
    elif use_union_genes=="intersection":
        union_genes = list(genes1 & genes2)
    else:
        union_genes = None

    return union_genes, genes1, genes2



if __name__ == "__main__":
    # Set page config
    st.set_page_config(page_title="CellChat Comparison Analysis", page_icon="💬", layout="wide")

    # Main title
    st.title("CellChat Comparison Analysis")

    # Initialize and manage analysis_mode
    if 'completed_analysis' not in st.session_state:
        st.session_state.completed_analysis = False

    # Dynamically set the default value for mode selection
    default_mode_index = 1 if st.session_state.get('completed_analysis', False) else 0

    analysis_mode = st.radio(
        "Choose analysis mode:",
        ["Upload H5AD file for new analysis", "Load saved results for visualization"],
        index=default_mode_index
    )

    # Mode 1: Upload new H5AD file for analysis
    if analysis_mode == "Upload H5AD file for new analysis":
        st.header("Data Settings")

        uploaded_file = st.file_uploader("Upload H5AD file", type=['h5ad'],
                                       help="AnnData file for CellChat analysis")

        if uploaded_file is None:
            _server_file = server_file_tree_browser(
                label="Or select an h5ad from server (SCALA Personal Folders)",
                root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                key_prefix="ccc_h5ad", multiple=False)
            if _server_file:
                uploaded_file = ServerUploadedFile(_server_file)

        if uploaded_file is not None:
            # Try to read the file
            try:
#                with st.spinner('Reading AnnData file...'):
#                    adata = sc.read_h5ad(uploaded_file)

                adata = adata_read(uploaded_file)

                st.success(f"Successfully loaded file: {uploaded_file.name}")

                # Display summary info
                st.write(f"Cells: {adata.n_obs}, Genes: {adata.n_vars}")

                # Show available categorical variables for cell type
                categorical_cols = [col for col in adata.obs.columns if pd.api.types.is_categorical_dtype(adata.obs[col])]
                other_cols = [col for col in adata.obs.columns if col not in categorical_cols]


                # Select cell type annotation column
                default_celltype_idx = find_first_index_or_default(
                    categorical_cols,
                    ['cell.ident', 'cell_type', 'celltype', 'seurat_clusters'],
                    0
                )
                celltype_key = st.selectbox(
                    "Select cell type annotation column:",
                    categorical_cols,
                    index=min(default_celltype_idx, len(categorical_cols)-1) if categorical_cols else 0,
                    help="Column to use for cell type annotations"
                )
                cell_list = sorted(adata.obs[celltype_key].cat.categories.to_list() if hasattr(adata.obs[celltype_key], 'cat') else sorted(adata.obs[celltype_key].unique()))
                st.write(", ".join(cell_list))


                # Select group comparison column
                default_group_idx = find_first_index_or_default(
                    categorical_cols,
                    ['orig.ident', 'stimulus', 'condition', 'treatment', 'sample'],
                    0
                )
                splitby_key = st.selectbox(
                    "Select grouping variable for comparison:",
                    categorical_cols,
                    index=min(default_group_idx, len(categorical_cols)-1) if categorical_cols else 0,
                    help="Column to split the dataset for comparison"
                )

                # Get available groups from the selected grouping variable
                if splitby_key:
                    available_groups = adata.obs[splitby_key].cat.categories.tolist() if hasattr(adata.obs[splitby_key], 'cat') else sorted(adata.obs[splitby_key].unique())

                    # If there are exactly 2 groups, select them by default
                    if len(available_groups) == 2:
                        group1 = available_groups[0]
                        group2 = available_groups[1]
                    else:
                        # Otherwise let the user select
                        group1 = st.selectbox("Select first group", available_groups, index=0)
                        remaining_groups = [g for g in available_groups if g != group1]
                        group2 = st.selectbox("Select second group", remaining_groups, index=0)

                    # Display cell counts for selected groups
                    g1_count = (adata.obs[splitby_key] == group1).sum()
                    g2_count = (adata.obs[splitby_key] == group2).sum()
                    st.write(f"Group 1 ({group1}): {g1_count} cells")
                    st.write(f"Group 2 ({group2}): {g2_count} cells")

                    # Store the selected groups in session state
                    st.session_state.group1 = group1
                    st.session_state.group2 = group2
                    st.session_state.celltype_key = celltype_key
                    st.session_state.splitby_key = splitby_key


                # Available data layers
                available_layers = list(adata.layers.keys()) if hasattr(adata, 'layers') else []
                st.write(f"Available data layers: {', '.join(available_layers) if available_layers else 'No additional layers'}")

                data_layer = st.selectbox(
                    "Select data layer:",
                    ['X (default)'] + available_layers,
                    index=0,
                    help="Data layer to use for analysis"
                )

                # Store the selected layer in session state
                st.session_state.data_layer = None if data_layer == 'X (default)' else data_layer

                # Infer species from gene names
                species = st.radio("Species:", ('mouse', 'human'),
                                  index=check_species_index(adata.var.index.to_list()[:50]))

                # Store species in session state
                st.session_state.species = species

                # Store AnnData in session state
                st.session_state.adata = adata

            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

        # Main panel for analysis options and results
        if 'adata' in st.session_state:
            adata = st.session_state.adata

            # Analysis settings form
            with st.form("analysis_settings"):
                st.header("Analysis Settings")
                col1, col2 = st.columns(2)
                with col1:
                    species = st.radio("Species:", ('mouse', 'human'),
                                      index=check_species_index(adata.var.index.to_list()[:50]))

                    # Define available_layers within the form scope
                    available_layers = list(adata.layers.keys()) if hasattr(adata, 'layers') and adata is not None else []
                    data_layer = st.selectbox("Using layer (should be normalized data):",
                                             ['X (default)'] + available_layers,
                                             index=0)

                    selected_types = st.multiselect(
                        "Signaling types to analyze (can choose multiple):",
                        ["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact", "Non-protein Signaling"],
                        default=["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact"]
                    )

                    st.markdown("---")
                    st.markdown("##### Do not change the following parameters unless necessary.")
                    n_cpus = st.slider("Num CPUs:",
                                  min_value=1, max_value=os.cpu_count(), step=1, value=os.cpu_count()-2)
                   # r_patcher = st.checkbox("Fine-tune to match R calc results", value=False,
                   #     help="Absorbs some differences with R calculation results. weight approximates even without checking. count becomes larger without checking, but trends match. count threshold criteria are somewhat arbitrary.")
                    r_patcher = False

                    n_perms = st.slider("Permutation number:",
                                min_value=20, max_value=500, step=20, value=100)


                    min_cells = st.number_input('Min cells in a cell-type:',
                                               min_value=0, max_value=100, step=1, value=10,
                                               help="Filtering is off in SCALA cellchat.")

                    # expr_prop is unused inside cellchat_analysis (remnant of an old bug).
                    # Expression/DE filtering is instead done via min_cells_expr (when
                    # do_de=False) and thresh.pc / thresh.fc / thresh.p (when do_de=True).
                    expr_prop = 0.0
                    st.markdown('---')
                    population_size = st.checkbox("population.size", value=False, help="Use when you want to evaluate communication between clusters with more cells as stronger (higher probability).")



                with col2:

                    do_de = st.checkbox("Filter pathways by differential expression in at least one cell type.",
                                        value=True, help="Select genes that are DEG in at least one cluster. If off, filter by expressing cell count.")

                    st.markdown("**identifyOverExpressedGenes parameters (R-compatible)**")
                    thresh_p = st.number_input('thresh.p - DE p-value threshold:',
                                               min_value=0.0, max_value=0.9, step=0.01, value=0.05,
                                               help="R CellChat `identifyOverExpressedGenes(thresh.p=)` default is 0.05. "
                                                    "Genes with a Wilcoxon (presto) raw p-value below this are considered significant.")
                    de_thresh_pc = st.number_input('thresh.pc - min pct.max (0-1):',
                                                   min_value=0.0, max_value=0.9, step=0.01, value=0.0,
                                                   help="R CellChat `thresh.pc` default is 0. Only passes genes where the "
                                                        "larger of the per-cluster expressing fractions is at least "
                                                        "thresh.pc*100%. R standard is 0 (effectively only pct>0).")
                    de_thresh_fc = st.number_input('thresh.fc - min |logFC|:',
                                                   min_value=0.0, max_value=5.0, step=0.05, value=0.0,
                                                   help="R CellChat `thresh.fc` default is 0. Only passes genes with "
                                                        "|logFC| at least this value. Raise it to keep only DEGs with "
                                                        "a larger effect size.")

                    # Indent with nested columns
                    subcol1, subcol2 = st.columns([0.1, 0.9])
                    with subcol2:
                        st.write("If DEG filtering is off:")
                        min_cells_expr = st.number_input('Gene filtering for min expressing cells:',
                                                   min_value=0, max_value=100, step=1, value=10,
                                                   help="When DEG filtering is off, filter by the number of expressing cells across all cells. Must be set quite low, otherwise filtering becomes more stringent.")

                    st.markdown("---")
                    fun_type = st.radio("Method to calculate average expression per cell group", ['triMean','truncatedMean'], index = 0, help="The number of inferred ligand-receptor pairs depends on the method for calculating average gene expression per cell group. triMean generates fewer interactions than other methods. CellChat has been shown to be superior in predicting stronger interactions, which is very useful for narrowing down interactions for experimental validation. triMean approximates a 25% trimmed mean, meaning average gene expression becomes zero if less than 25% of cells in a group express the gene. truncatedMean allows setting 5% or 10% trimmed means, etc.")

                    st.markdown("*To reduce stringency for pathway selection, use truncatedMean.*")
                    trim = st.number_input("Trimming for truncated mean:", min_value=0.00, max_value=0.25, value=0.10)

                    st.markdown("---")
                    apply_pval_filter = st.checkbox("Filter interaction pathways by P value", value=True)

                    trim_threshold = st.number_input('Filtering P threshold:',
                                               min_value=0.01, max_value=0.20, step=0.01, value=0.05)
                    st.markdown('---')

                    use_union_genes = st.radio(
                        "Use individual overexpressed genes, or union or intersection from both groups",
                        ['individual','union','intersection'],
                        index=0,
                        help="Identifies overexpressed genes individually or from both groups and uses their union/intersect for analysis. In the CellChat tutorial, each dataset is individually filtered by DEG etc. and analyzed, then LR analysis is performed for those genes. This means some genes are excluded from consideration on one side. Also, LR pairs that are not significant in an individual analysis get an interaction score of 0."
                    )

                submit_button = st.form_submit_button("Run Comparison Analysis")

            if submit_button:
                try:
                    # Fetch variables from session state
                    group1 = st.session_state.group1
                    group2 = st.session_state.group2
                    celltype_key = st.session_state.celltype_key
                    splitby_key = st.session_state.splitby_key
                    data_layer = st.session_state.data_layer
                    species = st.session_state.species

                    # Split AnnData into two groups
                    with st.spinner(f"Splitting data into {group1} and {group2} groups..."):
                        adata1, adata2 = split_anndata(adata, splitby_key, group1, group2)

                        # Check if either group has too few cells
                        if adata1.n_obs < min_cells:
                            st.error(f"Group '{group1}' has fewer than {min_cells} cells.")
                            st.stop()
                        if adata2.n_obs < min_cells:
                            st.error(f"Group '{group2}' has fewer than {min_cells} cells.")
                            st.stop()

                        st.success(f"Successfully split data: {group1} ({adata1.n_obs} cells) and {group2} ({adata2.n_obs} cells)")

                    # Get CellChatDB
                    with st.spinner(f"Getting {species} CellChatDB..."):
                        cellchatdb = get_cellchatdb_from_r(species=species)
                   #     cellchatdb = debug_cellchatdb(cellchatdb)
                        st.success(f"{species} CellChatDB successfully obtained")

                        # Filter CellChatDB to selected signaling types
                        interaction = cellchatdb['interaction']
                        interaction_filtered = interaction[interaction['annotation'].isin(selected_types)]
                        cellchatdb['interaction'] = interaction_filtered

                        st.write(f"Using {len(cellchatdb['interaction'])} ligand-receptor pairs")

                    # Expand the db here
                    gene_use, resource, complex_input, cofactor_input, gene_info = extractGene(cellchatdb)

                    # Validate the database
                    if resource.empty:
                        raise ValueError("The DB's interaction information is empty. Please check that this is a valid CellChatDB.")

                    # Check that required columns exist
                    for required_col in ['ligand', 'receptor']:
                        if required_col not in resource.columns:
                            raise ValueError(f"The resource DataFrame requires a '{required_col}' column")

                    st.write(f"LR genes in db: {len(gene_use)}")

                    # Set up progress tracking and results container
                    st.write("Running cellchat analysis...")
                    progress = st.progress(0)
                    results_container = st.container()

                    if use_union_genes != "individual":
                        # First, preprocessing
                        with st.spinner("Identifying overexpressed genes from both groups..."):
                            union_genes, genes1, genes2 = identify_union_overexpressed_genes(
                                adata1, adata2, gene_use,
                                group_by=celltype_key,
                                min_cells=min_cells,
                                expr_prop=expr_prop,
                                thresh_p=thresh_p,
                                use_union_genes=use_union_genes
                            )

                    if use_union_genes=="union":
                        st.write(f"Union of overexpressed genes: {len(union_genes)}")
                    elif use_union_genes=="intersection":
                        st.write(f"Intersection of overexpressed genes: {len(union_genes)}")

                    # Somewhere in your Streamlit code, after you split adata into adata1, adata2, etc.
                    progress.progress(0.1)
                    results_container = st.container()

                    # Prepare the arguments for the run_cellchat_for_group function
                    args_group1 = (
                        adata1,
                        group1,
                        gene_use,
                        complex_input,
                        cofactor_input,
                        resource,
                        celltype_key,
                        data_layer,
                        min_cells,
                        expr_prop,
                        n_perms,
                        n_cpus,
                        union_genes if use_union_genes in ["union", "intersection"] else None,
                        r_patcher,
                        population_size,
                        fun_type,
                        trim,
                        de_thresh_pc,
                        de_thresh_fc,
                        thresh_p,  # de_thresh_p: from the thresh.p UI input above
                    )
                    args_group2 = (
                        adata2,
                        group2,
                        gene_use,
                        complex_input,
                        cofactor_input,
                        resource,
                        celltype_key,
                        data_layer,
                        min_cells,
                        expr_prop,
                        n_perms,
                        n_cpus,
                        union_genes if use_union_genes in ["union", "intersection"] else None,
                        r_patcher,
                        population_size,
                        fun_type,
                        trim,
                        de_thresh_pc,
                        de_thresh_fc,
                        thresh_p,
                    )

                    # Sequential execution instead of parallel to avoid rpy2 issues
                    try:
                        progress.progress(0.25)
                        st.info(f"Starting CellChat analysis for {group1}...")
                        result1 = run_cellchat_for_group(*args_group1)
                        st.success(f"CellChat analysis for {group1} completed!")

                        progress.progress(0.75)
                        st.info(f"Starting CellChat analysis for {group2}...")
                        result2 = run_cellchat_for_group(*args_group2)
                        st.success(f"CellChat analysis for {group2} completed!")

                    except Exception as e:
                        st.error(f"Error during CellChat analysis: {str(e)}")
                        st.stop()



                    # Now that both analyses are done, we can do the rest of your logic
                    progress.progress(80)
                    st.success("Both CellChat analyses have finished!")

                    # Store results in session state for visualization
                    st.session_state.result1 = result1
                    st.session_state.result2 = result2
                    st.session_state.group1_name = group1
                    st.session_state.group2_name = group2

                    # Combine the results into a single comparison object for visualization
                    combined_results = {
                        'group1': {
                            'name': group1,
                            'result': result1
                        },
                        'group2': {
                            'name': group2,
                            'result': result2
                        },
                        'celltype_key': celltype_key,
                        'splitby_key': splitby_key
                    }

                    st.session_state.combined_results = combined_results

                    progress.progress(100)

                    # Show success message
                    st.success("Comparison analysis completed successfully! Proceed to the visualization tab.")

                    # Add download buttons for saving results
                    st.markdown("#### 💾 Save Analysis Results")

                    # Save individual results as PKL
                    col1, col2 = st.columns(2)

                    # Prepare data for download
                    serialized_results, filename = save_cellchat_results(
                        result1, result2, group1, group2,
                        uploaded_filename=uploaded_file.name,
                        selected_types=selected_types
                    )

                    if serialized_results:
                        st.download_button(
                            label="Download Combined Results",
                            data=serialized_results,
                            file_name=filename,
                            mime="application/octet-stream",
                            help="Download both group analyses as a single file for later import"
                        )

                    # Analysis succeeded
                    st.session_state.completed_analysis = True
                    st.session_state.combined_results = combined_results

                    # Success message and guidance for the next step
                    st.success("Comparison analysis completed successfully!")
                    st.info("Please select 'Load saved results for visualization' from the mode selector above to view the results.")


                except Exception as e:
                    st.error(f"Error during comparison analysis: {str(e)}")
                    st.exception(e)


    # Mode 2: Load saved results for visualization
    else:  # analysis_mode == "Load saved results for visualization"
        st.header("Load Saved CellChat Results")

        load_mode = st.radio(
            "Choose how to load results:",
            ["Upload combined results file", "Upload two separate result files"],
            index=0
        )

        if load_mode == "Upload combined results file":
            uploaded_results = st.file_uploader("Upload saved CellChat results file", type=['pkl'],
                                             help="Upload a previously saved CellChat results file (.pkl)")

            if uploaded_results is not None:
                try:
                    with st.spinner('Loading saved CellChat results...'):
                        # Read the pickle file
                        bytes_data = uploaded_results.read()
                        # Patch AnnData file backing to avoid _adata_ref KeyError
                        import anndata._core.file_backing as _fb
                        _orig_setstate = _fb.AnnDataFileManager.__setstate__
                        def _safe_setstate(self, state):
                            try:
                                _orig_setstate(self, state)
                            except (KeyError, TypeError):
                                self.__dict__.update({k: v for k, v in state.items() if k != '_adata_ref'})
                        _fb.AnnDataFileManager.__setstate__ = _safe_setstate
                        try:
                            loaded_results = pickle.loads(bytes_data)
                        finally:
                            _fb.AnnDataFileManager.__setstate__ = _orig_setstate

                        # Validate the loaded results
                        if isinstance(loaded_results, dict) and 'group1' in loaded_results and 'group2' in loaded_results:
                            st.success(f"Successfully loaded results: {uploaded_results.name}")

                            # Extract necessary information
                            group1_name = loaded_results['group1']['name']
                            group2_name = loaded_results['group2']['name']
                            result1 = loaded_results['group1']['result']
                            result2 = loaded_results['group2']['result']

                            # Store in session state
                            st.session_state.result1 = result1
                            st.session_state.result2 = result2
                            st.session_state.group1_name = group1_name
                            st.session_state.group2_name = group2_name

                            # Store the combined results
                            st.session_state.combined_results = {
                                'group1': {
                                    'name': group1_name,
                                    'result': result1
                                },
                                'group2': {
                                    'name': group2_name,
                                    'result': result2
                                }
                            }

                            # Display summary information
                            # ... (existing summary display code)
                        else:
                            st.error("The uploaded file does not contain valid CellChat results. Please upload a properly formatted results file.")

                except Exception as e:
                    st.error(f"Error loading results: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())

        else:  # "Upload two separate results files"
            # Create two columns for file uploaders
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Group 1")
                group1_name = st.text_input("Group 1 name:", value="Group1")
                uploaded_file1 = st.file_uploader("Upload Group 1 results file", type=['pkl'],
                                                help="Upload CellChat results file for Group 1 (.pkl)")

            with col2:
                st.markdown("### Group 2")
                group2_name = st.text_input("Group 2 name:", value="Group2")
                uploaded_file2 = st.file_uploader("Upload Group 2 results file", type=['pkl'],
                                                help="Upload CellChat results file for Group 2 (.pkl)")

            if uploaded_file1 is not None and uploaded_file2 is not None:
                try:
                    with st.spinner('Loading separate CellChat results...'):
                        # Patch AnnData file backing to avoid _adata_ref KeyError
                        import anndata._core.file_backing as _fb2
                        _orig2 = _fb2.AnnDataFileManager.__setstate__
                        def _safe2(self, state):
                            try:
                                _orig2(self, state)
                            except (KeyError, TypeError):
                                self.__dict__.update({k: v for k, v in state.items() if k != '_adata_ref'})
                        _fb2.AnnDataFileManager.__setstate__ = _safe2
                        try:
                            bytes_data1 = uploaded_file1.read()
                            result1 = pickle.loads(bytes_data1)
                            bytes_data2 = uploaded_file2.read()
                            result2 = pickle.loads(bytes_data2)
                        finally:
                            _fb2.AnnDataFileManager.__setstate__ = _orig2

                        # Validate the results (basic validation for CellChat results)
                        if isinstance(result1, dict) and 'results' in result1 and isinstance(result2, dict) and 'results' in result2:
                            st.success("Successfully loaded both result files")

                            # Store in session state
                            st.session_state.result1 = result1
                            st.session_state.result2 = result2
                            st.session_state.group1_name = group1_name
                            st.session_state.group2_name = group2_name

                            # Store the combined results
                            st.session_state.combined_results = {
                                'group1': {
                                    'name': group1_name,
                                    'result': result1
                                },
                                'group2': {
                                    'name': group2_name,
                                    'result': result2
                                }
                            }

                            # Display summary information
                            st.subheader("Loaded Results Summary")

                            col1, col2 = st.columns(2)

                            with col1:
                                st.write(f"### Group 1: {group1_name}")
                                if 'results' in result1 and not result1['results'].empty:
                                    st.write(f"Significant interactions: {len(result1['results'])}")

                                    # Display cell types
                                    if 'net' in result1 and 'dimnames' in result1['net'] and len(result1['net']['dimnames']) > 0:
                                        cell_types = result1['net']['dimnames'][0]
                                        st.write(f"Cell types: {', '.join(cell_types)}")

                                    # Display pathways
                                    if 'netP' in result1 and 'pathways' in result1['netP']:
                                        st.write(f"Pathways: {len(result1['netP']['pathways'])}")

                            with col2:
                                st.write(f"### Group 2: {group2_name}")
                                if 'results' in result2 and not result2['results'].empty:
                                    st.write(f"Significant interactions: {len(result2['results'])}")

                                    # Display cell types
                                    if 'net' in result2 and 'dimnames' in result2['net'] and len(result2['net']['dimnames']) > 0:
                                        cell_types = result2['net']['dimnames'][0]
                                        st.write(f"Cell types: {', '.join(cell_types)}")

                                    # Display pathways
                                    if 'netP' in result2 and 'pathways' in result2['netP']:
                                        st.write(f"Pathways: {len(result2['netP']['pathways'])}")

                            # Add button to continue to visualization
                            if st.button("Proceed to Visualization"):
                                print("rerun")
                        else:
                            st.error("One or both of the uploaded files do not contain valid CellChat results. Please upload properly formatted results files.")

                except Exception as e:
                    st.error(f"Error loading results: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())




    # Show visualization options if results are available
    if 'combined_results' in st.session_state:
        st.header("Visualizations")
        st.sidebar.title("Options")
        st.markdown("##### Options are displayed at the bottom of the left side panel")

        # ===== Extract shared data (closure scope for all fragments) =====
        combined_results = st.session_state.combined_results
        result1 = combined_results['group1']['result']
        result2 = combined_results['group2']['result']
        group1_name = combined_results['group1']['name']
        group2_name = combined_results['group2']['name']

        # ===== Sidebar: GLOBAL controls only =====
        with st.sidebar:
            colormap_options = [
                "YlOrRd", "OrRd", "YlOrBr", "Oranges", "Reds", "RdPu", "Purples",
                "PuRd", "Blues", "Greens", "YlGn", "YlGnBu", "GnBu", "Greys", "binary",
                "viridis", "plasma", "inferno", "magma", "cividis",
                "viridis_r", "plasma_r", "inferno_r", "magma_r", "cividis_r"
            ]
            color_heatmap = st.selectbox(
                "Heatmap color:",
                colormap_options,
                index=2
            )
            cmap_name = st.sidebar.selectbox(
                "Select colormap for other plots:",
                ["tab10", "Set1", "Set2", "Set3", "tab20", "Paired", "Dark2",
                 "tab20b", "tab20c", "Pastel1",
                 "Pastel2", "Accent", "viridis", "plasma", "inferno", "magma"],
                index=0
            )
            # Get cell types from results
            if result1 and 'net' in result1 and 'dimnames' in result1['net']:
                cell_list = list(result1['net']['dimnames'][0])
            elif result2 and 'net' in result2 and 'dimnames' in result2['net']:
                cell_list = list(result2['net']['dimnames'][0])
            else:
                cell_list = []

            if cell_list:
                if 'cell_color_map' not in st.session_state or st.session_state.get('current_cmap', '') != cmap_name:
                    st.session_state.cell_color_map = create_cell_color_mapping(cell_list, cmap_name)
                    st.session_state.current_cmap = cmap_name

            sort_cell = st.checkbox("Change cell order?")
            if sort_cell and cell_list:
                with st.form("Sorter"):
                    sorted_order = sort_items(cell_list.copy())
                    submitted_sort = st.form_submit_button("Done sorting")
            else:
                sorted_order = None

            if cell_list:
                st.markdown("#### Cell Type Filtering")
                filter_cells = st.checkbox("Filter source/target cells?")
                if filter_cells:
                    sources_use = st.multiselect(
                        "Select source cell types:",
                        options=cell_list,
                        default=cell_list,
                        help="Select which cell types to use as sources (signal senders)"
                    )
                    targets_use = st.multiselect(
                        "Select target cell types:",
                        options=cell_list,
                        default=cell_list,
                        help="Select which cell types to use as targets (signal receivers)"
                    )
                else:
                    sources_use = None
                    targets_use = None
            else:
                filter_cells = False
                sources_use = None
                targets_use = None

        # ===== Define all @st.fragment render functions =====

        # --- Tab 0: Comparison Overview ---
        @st.fragment
        def render_overview_tab():
            st.subheader("Comparison Overview")

            col1, col2 = st.columns(2)

            def get_result_stats(result):
                stats = {}
                if 'results' in result and not result['results'].empty:
                    stats['total_interactions'] = len(result['results'])
                    stats['significant_interactions'] = len(result['results'][result['results']['pval'] <= 0.05])
                else:
                    stats['total_interactions'] = 0
                    stats['significant_interactions'] = 0
                if 'netP' in result and 'pathways' in result['netP']:
                    stats['pathways'] = len(result['netP']['pathways'])
                else:
                    stats['pathways'] = 0
                return stats

            stats1 = get_result_stats(result1)
            stats2 = get_result_stats(result2)

            with col1:
                st.metric(f"{group1_name} - Total Interactions", stats1['total_interactions'])
                st.metric(f"{group1_name} - Significant Interactions", stats1['significant_interactions'])
                st.metric(f"{group1_name} - Pathways", stats1['pathways'])

            with col2:
                st.metric(f"{group2_name} - Total Interactions", stats2['total_interactions'])
                st.metric(f"{group2_name} - Significant Interactions", stats2['significant_interactions'])
                st.metric(f"{group2_name} - Pathways", stats2['pathways'])

            st.subheader("Pathway Comparison")
            pathways1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
            pathways2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
            common_pathways = pathways1.intersection(pathways2)
            unique_pathways1 = pathways1 - pathways2
            unique_pathways2 = pathways2 - pathways1

            st.write(f"Common pathways: {len(common_pathways)}")
            st.write(f"Unique to {group1_name}: {len(unique_pathways1)}")
            st.write(f"Unique to {group2_name}: {len(unique_pathways2)}")

            with st.expander("View common pathways"):
                st.write(", ".join(sorted(common_pathways)))
            with st.expander(f"View pathways unique to {group1_name}"):
                st.write(", ".join(sorted(unique_pathways1)))
            with st.expander(f"View pathways unique to {group2_name}"):
                st.write(", ".join(sorted(unique_pathways2)))

            st.subheader("Ligand-Receptor Pair Comparison")
            def get_lr_pairs(result):
                if 'results' not in result or result['results'].empty:
                    return set()
                pairs = set()
                if 'ligand' in result['results'].columns and 'receptor' in result['results'].columns:
                    for _, row in result['results'].iterrows():
                        if pd.notna(row['ligand']) and pd.notna(row['receptor']):
                            pairs.add(f"{row['ligand']}-{row['receptor']}")
                return pairs

            lr_pairs1 = get_lr_pairs(result1)
            lr_pairs2 = get_lr_pairs(result2)
            common_lr = lr_pairs1.intersection(lr_pairs2)
            unique_lr1 = lr_pairs1 - lr_pairs2
            unique_lr2 = lr_pairs2 - lr_pairs1

            st.write(f"Common L-R pairs: {len(common_lr)}")
            st.write(f"Unique to {group1_name}: {len(unique_lr1)}")
            st.write(f"Unique to {group2_name}: {len(unique_lr2)}")

            st.subheader("Top Interactions by Group")
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"### Top interactions in {group1_name}")
                if 'results' in result1 and not result1['results'].empty:
                    top_lr1 = result1['results'].sort_values('prob', ascending=False).head(10)
                    st.dataframe(top_lr1[['source', 'target', 'ligand', 'receptor', 'prob', 'pval']])
                else:
                    st.info("No interaction data available")
            with col2:
                st.write(f"### Top interactions in {group2_name}")
                if 'results' in result2 and not result2['results'].empty:
                    top_lr2 = result2['results'].sort_values('prob', ascending=False).head(10)
                    st.dataframe(top_lr2[['source', 'target', 'ligand', 'receptor', 'prob', 'pval']])
                else:
                    st.info("No interaction data available")

        # --- Tab 1: Circle Plots ---
        @st.fragment
        def render_circle_tab():
            st.subheader("Circle Plots Comparison")

            if ('netP' in result1 and 'pathways' in result1['netP']) or ('netP' in result2 and 'pathways' in result2['netP']):
                col1, col2 = st.columns(2)
                with col1:
                    option_type = st.radio("Pathway selection:", ["Aggregate", "Specific pathways"],
                                           horizontal=True, key="circle_option_type")
                    if option_type == "Aggregate":
                        selected_pathway = "Aggregate"
                    else:
                        pw1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
                        pw2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
                        all_pw = sorted(pw1.union(pw2))
                        if all_pw:
                            selected_pathway = st.multiselect("Select pathway:", sorted(all_pw),
                                                              default=[all_pw[0]] if all_pw else [],
                                                              key="circle_pathway_select")
                        else:
                            st.warning("No pathways found in either group")
                            selected_pathway = None
                    circle_type = st.radio("Plot type:", ["Total network", "Individual cell-type"],
                                           horizontal=True, key="circle_plot_type")
                with col2:
                    edge_width_max = st.slider("Max edge width:", 1, 20, 8, key="circle_edge_width")
                    circle_alpha_edge = st.slider("Edge transparency:", 0.1, 1.0, 0.6, step=0.1, key="circle_alpha")
                    vertex_size_max = st.slider("Max node size:", 1, 15, 6, key="circle_vertex_size")
                    show_vertex = st.checkbox("Node size reflects the number of cells", False, key="circle_show_vertex")
            else:
                st.warning("Pathway information not available")
                selected_pathway = "Aggregate"
                circle_type = "Total network"
                edge_width_max = 8
                circle_alpha_edge = 0.6
                vertex_size_max = 6

            if selected_pathway is not None:
                if st.button("Generate circle plots", key="btn_circle"):
                    measure_key = "weight"
                    plotcol1, plotcol2 = st.columns(2)
                    circle_plot_files = []

                    for pcol, result, gname in [(plotcol1, result1, group1_name), (plotcol2, result2, group2_name)]:
                        with pcol:
                            st.write(f"### {gname}")
                            try:
                                if selected_pathway == "Aggregate":
                                    plot_title = f"{gname} - Aggregate network"
                                else:
                                    plot_title = f"{gname} - {'.'.join(selected_pathway)} pathway"

                                with st.spinner("Generating circle plot..."):
                                    if circle_type == "Total network":
                                        fig = netVisual_circle(
                                            net=result, title_name=plot_title,
                                            pathway_name=None if selected_pathway == "Aggregate" else selected_pathway,
                                            measure=measure_key, cmap_name=cmap_name,
                                            sorted_order=sorted_order, arrow=True,
                                            edge_width_max=edge_width_max, alpha_edge=circle_alpha_edge,
                                            vertex_size_max=vertex_size_max,
                                            color_use=st.session_state.get('cell_color_map', None),
                                            sources_use=sources_use, targets_use=targets_use)
                                    else:
                                        fig = netVisual_circle_individual(
                                            net=result,
                                            pathway_name=None if selected_pathway == "Aggregate" else selected_pathway,
                                            measure=measure_key, cmap_name=cmap_name,
                                            sorted_order=sorted_order, arrow=True,
                                            edge_width_max=edge_width_max, alpha_edge=circle_alpha_edge,
                                            vertex_size_max=vertex_size_max,
                                            color_use=st.session_state.get('cell_color_map', None))

                                st.pyplot(fig)
                                pdf_path = f"{cellchat_temp_dir}/circle_{gname}_{selected_pathway}.pdf"
                                fig.savefig(pdf_path, bbox_inches='tight')
                                circle_plot_files.append(pdf_path)
                                with open(pdf_path, "rb") as pdf_file:
                                    st.download_button(
                                        label=f"Download {gname} PDF",
                                        data=pdf_file.read(),
                                        file_name=f'cellchat_circle_{gname}_{selected_pathway}.pdf',
                                        mime='application/octet-stream',
                                        key=f"dl_circle_{gname}")
                            except Exception as e:
                                st.error(f"Error generating circle plot for {gname}: {str(e)}")

                    if circle_plot_files:
                        try:
                            zip_buffer = create_zip_from_files(circle_plot_files)
                            if zip_buffer:
                                st.download_button(
                                    label="Download all circle plots as ZIP",
                                    data=zip_buffer,
                                    file_name=f'cellchat_circle_plots_{group1_name}_vs_{group2_name}.zip',
                                    mime='application/zip', key="dl_circle_zip")
                        except Exception as e:
                            st.error(f"Error creating ZIP file: {str(e)}")

        # --- Tab 2: Heatmaps ---
        @st.fragment
        def render_heatmap_tab():
            st.subheader("Interaction Heatmaps Comparison")
            st.info("Heatmaps of cell-cell interaction strength or counts. "
                    "The differential heatmap shows the difference between groups.")

            col1, col2 = st.columns(2)
            with col1:
                heatmap_type = st.radio("Heatmap type:", ["Interaction strength", "Interaction number"],
                                        horizontal=True, key="heatmap_type")
                heatmap_annot = st.checkbox("Show values?", True, key="heatmap_annot")

                if 'net' in result1 and 'dimnames' in result1['net'] and 'net' in result2 and 'dimnames' in result2['net']:
                    cell_types1 = set(result1['net']['dimnames'][0])
                    cell_types2 = set(result2['net']['dimnames'][0])
                    common_cell_types = sorted(cell_types1.intersection(cell_types2))
                    if sort_cell and sorted_order:
                        use_sorted_order = [ct for ct in sorted_order if ct in common_cell_types]
                    else:
                        use_sorted_order = common_cell_types
                else:
                    use_sorted_order = None

                reverse_comparison = st.checkbox("Reverse comparison?", False, key="heatmap_reverse",
                    help="When checked, differential = Group1 - Group2 instead of Group2 - Group1")

                st.markdown("#### Pathway Selection")
                if ('netP' in result1 and 'pathways' in result1['netP']) or ('netP' in result2 and 'pathways' in result2['netP']):
                    pw1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
                    pw2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
                    common_pw = sorted(pw1.union(pw2))
                    pathway_option = st.radio("Heatmap scope:", ["All pathways", "Specific pathways"],
                                              horizontal=True, key="heatmap_scope")
                    if pathway_option == "Specific pathways" and common_pw:
                        selected_pathways = st.multiselect("Select pathways:", common_pw,
                            default=common_pw[:min(3, len(common_pw))], key="heatmap_pw_select")
                    else:
                        selected_pathways = None
                else:
                    selected_pathways = None

            with col2:
                heatmap_title = st.slider("Title font size:", 0, 30, 20, key="heatmap_title_font")
                heatmap_font = st.slider("Font size:", 0, 30, 14, key="heatmap_font")
                heatmap_x = st.slider("Fig width:", 1.0, 20.0, 10.0, key="heatmap_figw")
                heatmap_y = st.slider("Fig height:", 1.0, 20.0, 8.0, key="heatmap_figh")

            if st.button("Generate heatmaps", key="btn_heatmap"):
                heatmap_files = []
                measure = "weight" if heatmap_type == "Interaction strength" else "count"

                with st.spinner("Computing..."):
                    if heatmap_type == "Interaction strength":
                        matrix1 = result1['network']['strength_matrix']
                        matrix2 = result2['network']['strength_matrix']
                    else:
                        matrix1 = result1['network']['count_matrix']
                        matrix2 = result2['network']['count_matrix']

                    if use_sorted_order:
                        matrix1 = matrix1.reindex(index=use_sorted_order, columns=use_sorted_order)
                        matrix2 = matrix2.reindex(index=use_sorted_order, columns=use_sorted_order)

                    global_max = max(matrix1.values.max(), matrix2.values.max())

                    if selected_pathways:
                        filtered_result1 = filter_result_by_pathways(result1, selected_pathways)
                        filtered_result2 = filter_result_by_pathways(result2, selected_pathways)
                        if heatmap_type == "Interaction strength":
                            matrix1_filtered = filtered_result1['network']['strength_matrix']
                            matrix2_filtered = filtered_result2['network']['strength_matrix']
                        else:
                            matrix1_filtered = filtered_result1['network']['count_matrix']
                            matrix2_filtered = filtered_result2['network']['count_matrix']
                        global_max_filtered = max(matrix1_filtered.values.max(), matrix2_filtered.values.max())
                        result1_to_use, result2_to_use, max_to_use = filtered_result1, filtered_result2, global_max_filtered
                        pathway_str = ', '.join(selected_pathways[:3])
                        if len(selected_pathways) > 3:
                            pathway_str += f" (+{len(selected_pathways)-3} more)"
                        title1 = f"{group1_name} - {heatmap_type} ({pathway_str})"
                        title2 = f"{group2_name} - {heatmap_type} ({pathway_str})"
                    else:
                        result1_to_use, result2_to_use, max_to_use = result1, result2, global_max
                        title1 = f"{group1_name} - {heatmap_type}"
                        title2 = f"{group2_name} - {heatmap_type}"
                        matrix1_filtered = matrix1
                        matrix2_filtered = matrix2

                with st.spinner("Generating heatmaps..."):
                    fig_heatmap1 = netVisual_heatmap(
                        result1_to_use, measure=measure, color_heatmap=color_heatmap,
                        font_size=heatmap_font, font_size_title=heatmap_title,
                        sorted_order=use_sorted_order, title=title1, annot=heatmap_annot,
                        vmin=0, vmax=max_to_use, figx=heatmap_x, figy=heatmap_y,
                        color_use=st.session_state.get('cell_color_map', None),
                        sources_use=sources_use if filter_cells else None,
                        targets_use=targets_use if filter_cells else None)
                    fig_heatmap2 = netVisual_heatmap(
                        result2_to_use, measure=measure, color_heatmap=color_heatmap,
                        font_size=heatmap_font, font_size_title=heatmap_title,
                        sorted_order=use_sorted_order, title=title2, annot=heatmap_annot,
                        vmin=0, vmax=max_to_use, figx=heatmap_x, figy=heatmap_y,
                        color_use=st.session_state.get('cell_color_map', None),
                        sources_use=sources_use if filter_cells else None,
                        targets_use=targets_use if filter_cells else None)

                # Display
                filename_suffix = ""
                if selected_pathways:
                    pathway_filename = '_'.join(selected_pathways[:2])
                    if len(selected_pathways) > 2:
                        pathway_filename += f"_plus{len(selected_pathways)-2}"
                    filename_suffix = f"_{pathway_filename}"

                col1, col2 = st.columns(2)
                for c, fig_hm, gname in [(col1, fig_heatmap1, group1_name), (col2, fig_heatmap2, group2_name)]:
                    with c:
                        st.write(f"### {gname}")
                        st.pyplot(fig_hm)
                        pdf_path = f"{cellchat_temp_dir}/heatmap_{gname}{filename_suffix}.pdf"
                        fig_hm.savefig(pdf_path, bbox_inches='tight')
                        heatmap_files.append(pdf_path)
                        with open(pdf_path, "rb") as pdf_file:
                            st.download_button(label=f"Download {gname} heatmap", data=pdf_file.read(),
                                file_name=f'cellchat_{gname}_heatmap{filename_suffix}.pdf',
                                mime='application/octet-stream', key=f"dl_heatmap_{gname}")

                # Differential heatmap
                if 'network' in result1 and 'strength_matrix' in result1['network']:
                    st.subheader("Differential Heatmap")
                    try:
                        with st.spinner("Generating differential heatmap..."):
                            fm1 = matrix1_filtered.copy() if selected_pathways else matrix1.copy()
                            fm2 = matrix2_filtered.copy() if selected_pathways else matrix2.copy()

                            if filter_cells and sources_use and targets_use:
                                vs = [s for s in sources_use if s in fm1.index and s in fm1.columns]
                                vt = [t for t in targets_use if t in fm1.columns and t in fm1.index]
                                if vs and vt:
                                    fm1 = fm1.loc[vs, vt]
                                    fm2 = fm2.loc[vs, vt]

                            if reverse_comparison:
                                diff_matrix = fm1 - fm2
                                diff_title = f"Differential {heatmap_type}: {group1_name} - {group2_name}"
                            else:
                                diff_matrix = fm2 - fm1
                                diff_title = f"Differential {heatmap_type}: {group2_name} - {group1_name}"
                            if selected_pathways:
                                diff_title += f" ({pathway_str})" if 'pathway_str' in dir() else ""

                            max_abs_val = max(abs(diff_matrix.min().min()), abs(diff_matrix.max().max()))
                            fig_diff, ax = plt.subplots(figsize=(10, 8))
                            fmt = ".2f" if measure == "weight" else ".0f"
                            sns.heatmap(diff_matrix, cmap="RdBu_r", center=0,
                                vmin=-max_abs_val, vmax=max_abs_val, square=True,
                                linewidths=0.5, annot=heatmap_annot, fmt=fmt, ax=ax)
                            ax.set_title(diff_title, fontsize=heatmap_title)
                            ax.set_xlabel('Targets (Receiver)', fontsize=heatmap_font+2)
                            ax.set_ylabel('Sources (Sender)', fontsize=heatmap_font+2)
                            plt.xticks(rotation=45, ha='right', fontsize=heatmap_font)
                            plt.yticks(rotation=0, fontsize=heatmap_font)
                            fig_diff.tight_layout()
                            cbar_ax = fig_diff.axes[-1]
                            current_pos = cbar_ax.get_position()
                            cbar_ax.set_position([current_pos.x0, current_pos.y0, 0.01, 0.2])
                            st.pyplot(fig_diff)

                            pdf_path = f"{cellchat_temp_dir}/diff_heatmap{filename_suffix}.pdf"
                            fig_diff.savefig(pdf_path, bbox_inches='tight')
                            heatmap_files.append(pdf_path)
                            with open(pdf_path, "rb") as pdf_file:
                                st.download_button(label="Download differential heatmap", data=pdf_file.read(),
                                    file_name=f'cellchat_diff_heatmap{filename_suffix}.pdf',
                                    mime='application/octet-stream', key="dl_diff_heatmap")
                    except Exception as e:
                        st.error(f"Error generating differential heatmap: {str(e)}")
                        st.exception(e)

                if heatmap_files:
                    try:
                        zip_buffer = create_zip_from_files(heatmap_files)
                        if zip_buffer:
                            st.download_button(label="Download all heatmaps as ZIP", data=zip_buffer,
                                file_name=f'cellchat_all_heatmaps_{group1_name}_vs_{group2_name}.zip',
                                mime='application/zip', key="dl_heatmap_zip")
                    except Exception as e:
                        st.error(f"Error creating ZIP: {str(e)}")

        # --- Tab 3: Pathway Analysis ---
        @st.fragment
        def render_pathway_tab():
            st.subheader("Pathway Analysis Comparison")

            def get_pathway_contribution(result):
                if 'netP' not in result or 'pathways' not in result['netP']:
                    return pd.DataFrame()
                pathways = result['netP']['pathways']
                if isinstance(pathways, (list, np.ndarray)) and len(pathways) == 0:
                    return pd.DataFrame()
                pathway_strength = []
                for i, pathway in enumerate(pathways):
                    strength = np.sum(result['netP']['prob'][:, :, i])
                    pathway_strength.append({"pathway": pathway, "strength": strength})
                df = pd.DataFrame(pathway_strength)
                if not df.empty:
                    df = df.sort_values("strength", ascending=False)
                return df

            pathway_contrib1 = get_pathway_contribution(result1)
            pathway_contrib2 = get_pathway_contribution(result2)

            if not pathway_contrib1.empty and not pathway_contrib2.empty:
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"### Top Pathways in {group1_name}")
                    st.dataframe(pathway_contrib1.head(10))
                    top_n = min(10, len(pathway_contrib1))
                    if top_n > 0:
                        fig1, ax1 = plt.subplots(figsize=(10, 6))
                        top_pathways1 = pathway_contrib1.head(top_n)
                        ax1.barh(top_pathways1['pathway'], top_pathways1['strength'], color='skyblue')
                        ax1.set_xlabel('Interaction Strength')
                        ax1.set_title(f'Top Pathways in {group1_name}')
                        plt.tight_layout()
                        st.pyplot(fig1)
                with col2:
                    st.write(f"### Top Pathways in {group2_name}")
                    st.dataframe(pathway_contrib2.head(10))
                    top_n = min(10, len(pathway_contrib2))
                    if top_n > 0:
                        fig2, ax2 = plt.subplots(figsize=(10, 6))
                        top_pathways2 = pathway_contrib2.head(top_n)
                        ax2.barh(top_pathways2['pathway'], top_pathways2['strength'], color='lightcoral')
                        ax2.set_xlabel('Interaction Strength')
                        ax2.set_title(f'Top Pathways in {group2_name}')
                        plt.tight_layout()
                        st.pyplot(fig2)

                # Comparative fold change
                st.subheader("Comparative Pathway Analysis")
                merged_pathway = pd.merge(pathway_contrib1, pathway_contrib2, on='pathway', how='outer',
                    suffixes=('_' + group1_name, '_' + group2_name)).fillna(0)
                s1col = f"strength_{group1_name}"
                s2col = f"strength_{group2_name}"
                epsilon = 1e-10
                merged_pathway['log2_fold_change'] = np.log2((merged_pathway[s2col] + epsilon) / (merged_pathway[s1col] + epsilon))
                merged_pathway['abs_log2_fold_change'] = np.abs(merged_pathway['log2_fold_change'])
                merged_pathway = merged_pathway.sort_values('abs_log2_fold_change', ascending=False)
                st.dataframe(merged_pathway[['pathway', s1col, s2col, 'log2_fold_change']].head(15))

                try:
                    fig_fc, ax_fc = plt.subplots(figsize=(12, 8))
                    top_n_fc = min(15, len(merged_pathway))
                    if top_n_fc > 0:
                        top_fc = merged_pathway.head(top_n_fc)
                        bar_colors = ['red' if x < 0 else 'blue' for x in top_fc['log2_fold_change']]
                        ax_fc.barh(top_fc['pathway'], top_fc['log2_fold_change'], color=bar_colors)
                        ax_fc.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
                        ax_fc.set_xlabel('Log2 Fold Change')
                        ax_fc.set_title(f'Pathway Fold Change: {group2_name} vs {group1_name}')
                        import matplotlib.patches as mpatches
                        ax_fc.legend(handles=[
                            mpatches.Patch(color='red', label=f'Higher in {group1_name}'),
                            mpatches.Patch(color='blue', label=f'Higher in {group2_name}')])
                        plt.tight_layout()
                        st.pyplot(fig_fc)
                        fc_pdf_path = f"{cellchat_temp_dir}/pathway_fold_change.pdf"
                        fig_fc.savefig(fc_pdf_path, bbox_inches='tight')
                        with open(fc_pdf_path, "rb") as pdf_file:
                            st.download_button(label="Download Pathway Fold Change Plot", data=pdf_file.read(),
                                file_name=f'cellchat_pathway_fold_change_{group1_name}_vs_{group2_name}.pdf',
                                mime='application/octet-stream', key="dl_pathway_fc")
                except Exception as e:
                    st.error(f"Error generating fold change plot: {str(e)}")
            else:
                st.warning("Pathway information not available for one or both groups")

        # --- Tab 4: LR Contribution ---
        @st.fragment
        def render_lr_contribution_tab():
            st.subheader("Ligand-Receptor Contribution Analysis")

            top_n_lr = st.slider("Top N interactions:", 5, 30, 15, key="lr_top_n")

            def get_top_lr_pairs(result, top_n=15):
                if 'results' not in result or result['results'].empty:
                    return pd.DataFrame()
                return result['results'].copy().sort_values('prob', ascending=False).head(top_n)

            top_lr1 = get_top_lr_pairs(result1, top_n=top_n_lr)
            top_lr2 = get_top_lr_pairs(result2, top_n=top_n_lr)

            if not top_lr1.empty and not top_lr2.empty:
                col1, col2 = st.columns(2)
                for c, top_lr, result, gname in [(col1, top_lr1, result1, group1_name), (col2, top_lr2, result2, group2_name)]:
                    with c:
                        st.write(f"### Top L-R Pairs in {gname}")
                        display_cols = top_lr[['source', 'target', 'ligand', 'receptor', 'prob']].copy()
                        display_cols['L-R Pair'] = display_cols['ligand'] + ' -> ' + display_cols['receptor']
                        display_cols['Communication'] = display_cols['source'] + ' -> ' + display_cols['target']
                        st.dataframe(display_cols[['Communication', 'L-R Pair', 'prob']])

                        try:
                            network_data = result['network'].copy()
                            if 'results' in result and not result['results'].empty:
                                results_df = result['results']
                                lr_pairs = {row['interaction_name']: f"{row['ligand']}-{row['receptor']}" for _, row in results_df.iterrows()}
                                network_data['lr_names'] = lr_pairs
                                network_data['interaction_names'] = results_df['interaction_name'].tolist()
                            fig_lr = plot_lr_contribution(network_data, top_n=10, figsize=(10, 8))
                            st.pyplot(fig_lr)
                            lr_pdf = f"{cellchat_temp_dir}/lr_contribution_{gname}.pdf"
                            fig_lr.savefig(lr_pdf, bbox_inches='tight')
                            with open(lr_pdf, "rb") as pdf_file:
                                st.download_button(label=f"Download LR Contribution ({gname})", data=pdf_file.read(),
                                    file_name=f'cellchat_lr_contribution_{gname}.pdf',
                                    mime='application/octet-stream', key=f"dl_lr_{gname}")
                        except Exception as e:
                            st.error(f"Error generating LR contribution plot for {gname}: {str(e)}")
            else:
                st.warning("LR interaction data not available for one or both groups")

        # --- Tab 5: Cell Signaling Roles ---
        @st.fragment
        def render_signaling_role_tab():
            st.markdown("#### Cell Type Signaling Role Comparison")
            st.info("Scatter plot: X = outgoing signal strength, Y = incoming signal strength. "
                    "Dot size reflects interaction count.")

            col1, col2 = st.columns(2)
            with col1:
                dot_size_min = st.slider("Min dot size:", 1, 10, 2, key="role_dot_min")
                dot_size_max = st.slider("Max dot size:", dot_size_min+1, 20, 6, key="role_dot_max")
                role_font = st.slider("Font size:", 6, 14, 10, key="role_font")
                do_label = st.checkbox("Label cell types", True, key="role_label")
            with col2:
                role_x = st.slider("Fig width:", 1, 20, 8, key="role_figw")
                role_y = st.slider("Fig height:", 1, 20, 5, key="role_figh")

            if st.button("Generate Cell Signaling Role Plots", key="btn_role"):
                with st.spinner("Generating plots..."):
                    try:
                        count_matrix1 = result1['network']['count_matrix']
                        count_matrix2 = result2['network']['count_matrix']

                        if hasattr(count_matrix1, 'values'):
                            num_link1 = np.sum(count_matrix1.values, axis=0) + np.sum(count_matrix1.values, axis=1) - np.diag(count_matrix1.values)
                            num_link2 = np.sum(count_matrix2.values, axis=0) + np.sum(count_matrix2.values, axis=1) - np.diag(count_matrix2.values)
                        else:
                            num_link1 = np.sum(count_matrix1, axis=0) + np.sum(count_matrix1, axis=1) - np.diag(count_matrix1)
                            num_link2 = np.sum(count_matrix2, axis=0) + np.sum(count_matrix2, axis=1) - np.diag(count_matrix2)
                        num_link = np.concatenate([num_link1, num_link2])
                        weight_MinMax = [np.min(num_link), np.max(num_link)]

                        fig1 = netAnalysis_signalingRole_scatter(
                            result1, title=f"Signaling Roles - {group1_name}", weight_MinMax=weight_MinMax,
                            dot_size=(dot_size_min, dot_size_max), font_size=role_font, do_label=do_label,
                            color_use=st.session_state.get('cell_color_map', None),
                            width=role_x, height=role_y, use_count=True,
                            sources_use=sources_use if filter_cells else None,
                            targets_use=targets_use if filter_cells else None)
                        fig2 = netAnalysis_signalingRole_scatter(
                            result2, title=f"Signaling Roles - {group2_name}", weight_MinMax=weight_MinMax,
                            dot_size=(dot_size_min, dot_size_max), font_size=role_font, do_label=do_label,
                            color_use=st.session_state.get('cell_color_map', None),
                            width=role_x, height=role_y, use_count=True,
                            sources_use=sources_use if filter_cells else None,
                            targets_use=targets_use if filter_cells else None)

                        # Unify axes
                        ax1 = fig1.axes[0]
                        ax2 = fig2.axes[0]
                        gx = (min(ax1.get_xlim()[0], ax2.get_xlim()[0]), max(ax1.get_xlim()[1], ax2.get_xlim()[1]))
                        gy = (min(ax1.get_ylim()[0], ax2.get_ylim()[0]), max(ax1.get_ylim()[1], ax2.get_ylim()[1]))
                        ax1.set_xlim(gx); ax2.set_xlim(gx)
                        ax1.set_ylim(gy); ax2.set_ylim(gy)

                        col1, col2 = st.columns(2)
                        zip_files = []
                        for c, fig, gname in [(col1, fig1, group1_name), (col2, fig2, group2_name)]:
                            with c:
                                st.pyplot(fig)
                                pdf_path = f"{cellchat_temp_dir}/signaling_roles_{gname}.pdf"
                                fig.savefig(pdf_path, bbox_inches='tight')
                                zip_files.append(pdf_path)
                                with open(pdf_path, "rb") as pdf_file:
                                    st.download_button(label=f"Download {gname} PDF", data=pdf_file.read(),
                                        file_name=f'cellchat_signaling_roles_{gname}.pdf',
                                        mime='application/octet-stream', key=f"dl_role_{gname}")

                        if zip_files:
                            zip_buffer = create_zip_from_files(zip_files)
                            if zip_buffer:
                                st.download_button(label="Download all as ZIP", data=zip_buffer,
                                    file_name=f'cellchat_signaling_roles_{group1_name}_vs_{group2_name}.zip',
                                    mime='application/zip', key="dl_role_zip")
                    except Exception as e:
                        st.error(f"Error generating signaling role plots: {str(e)}")
                        st.exception(e)

        # --- Tab 6: Signaling Changes ---
        @st.fragment
        def render_signaling_changes_tab():
            st.markdown("#### Cell-Specific Signaling Changes Analysis")
            st.info("Analyzes how signaling pathways change for a specific cell type between conditions. "
                    "X = outgoing strength difference, Y = incoming strength difference.")

            cell_types1 = result1['net']['dimnames'][0]
            cell_types2 = result2['net']['dimnames'][0]
            common_cells = sorted(set(cell_types1).intersection(set(cell_types2)))

            if not common_cells:
                st.warning("No common cell types found between datasets")
                return

            idents_use = st.selectbox("Select cell type:", common_cells, index=0, key="changes_cell")

            all_pathways1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
            all_pathways2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
            all_pathways = sorted(all_pathways1.union(all_pathways2))

            if not all_pathways:
                st.warning("No pathway information found")
                return

            pathway_selection = st.radio("Pathway selection:", ["All", "Include specific", "Exclude specific"],
                horizontal=True, key="changes_pw_mode")
            signaling_include = None
            signaling_exclude = None
            if pathway_selection == "Include specific":
                signaling_include = st.multiselect("Include pathways:", all_pathways,
                    default=all_pathways[:min(5, len(all_pathways))], key="changes_pw_include")
            elif pathway_selection == "Exclude specific":
                default_exclude = [p for p in ["MIF"] if p in all_pathways]
                signaling_exclude = st.multiselect("Exclude pathways:", all_pathways,
                    default=default_exclude, key="changes_pw_exclude")

            col1, col2, col3 = st.columns(3)
            with col1:
                dot_size = st.slider("Dot size:", 2, 10, 3, key="changes_dot")
                changes_font = st.slider("Font size:", 8, 16, 12, key="changes_font")
                scatter_x = st.slider("Scatter width:", 1, 20, 6, key="changes_figw")
                scatter_y = st.slider("Scatter height:", 1, 20, 6, key="changes_figh")
            with col2:
                color_mode = st.radio("Color mode:", ["Single color", "Pattern-based"],
                    horizontal=True, index=1, key="changes_color_mode")
                if color_mode == "Single color":
                    use_color_by_pattern = False
                    color_use_changes = st.selectbox("Dot color:", ["teal", "blue", "green", "red", "purple", "orange"],
                        index=0, key="changes_color")
                    color_palette = None
                else:
                    use_color_by_pattern = True
                    color_use_changes = None
                    color_palette = st.selectbox("Color palette:",
                        ["Set1", "Set2", "Set3", "tab10", "tab20", "Dark2", "Pastel1", "Pastel2", "Paired", "Accent"],
                        index=9, key="changes_palette")
            with col3:
                max_label = st.slider("Max labels:", 5, 50, 20, key="changes_maxlabel")
                use_arrows = st.checkbox("Arrow labels", True, key="changes_arrows")
                reverse_groups = st.checkbox("Reverse group order", False, key="changes_reverse")

            if st.button("Generate Signaling Changes Plot", key="btn_changes"):
                with st.spinner("Analyzing signaling changes..."):
                    try:
                        if reverse_groups:
                            merged_cellchat = {
                                'group1': {'name': group2_name, 'result': result2},
                                'group2': {'name': group1_name, 'result': result1}}
                        else:
                            merged_cellchat = {
                                'group1': {'name': group1_name, 'result': result1},
                                'group2': {'name': group2_name, 'result': result2}}

                        fig = netAnalysis_signalingChanges_scatter(
                            merged_cellchat, idents_use=idents_use,
                            signaling_exclude=signaling_exclude, signaling_include=signaling_include,
                            color_use=color_use_changes, use_color_by_pattern=use_color_by_pattern,
                            color_palette=color_palette, font_size=changes_font,
                            dot_size=dot_size, max_label=max_label,
                            use_arrows=use_arrows, figsize=(scatter_x, scatter_y))
                        st.pyplot(fig)

                        pdf_path = f"{cellchat_temp_dir}/signaling_changes_{idents_use}.pdf"
                        fig.savefig(pdf_path, bbox_inches='tight')
                        with open(pdf_path, "rb") as pdf_file:
                            st.download_button(label="Download PDF", data=pdf_file.read(),
                                file_name=f'cellchat_signaling_changes_{idents_use}_{group1_name}_vs_{group2_name}.pdf',
                                mime='application/octet-stream', key="dl_changes")
                    except Exception as e:
                        st.error(f"Error analyzing signaling changes: {str(e)}")
                        st.exception(e)

        # --- Tab 7: Dot Plot (Bubble) --- NEW
        @st.fragment
        def render_dotplot_tab():
            st.subheader("Dot Plot (Bubble) Comparison")
            st.info("Bubble plot: Size = -log10(p-value), Color = communication probability.")

            col1, col2 = st.columns(2)
            with col1:
                pw1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
                pw2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
                all_pw = sorted(pw1.union(pw2))
                bubble_scope = st.radio("Pathway scope:", ["All pathways", "Specific pathways"],
                    horizontal=True, key="bubble_scope")
                if bubble_scope == "Specific pathways" and all_pw:
                    bubble_pathways = st.multiselect("Select pathways:", all_pw,
                        default=all_pw[:min(3, len(all_pw))], key="bubble_pw")
                else:
                    bubble_pathways = None
                top_n_bubble = st.slider("Top N interactions:", 5, 50, 20, key="bubble_top_n")
                sort_by_bubble = st.selectbox("Sort by:", ["prob", "pval"], key="bubble_sort")
            with col2:
                bubble_font = st.slider("Font size:", 6, 16, 10, key="bubble_font")
                bubble_pval = st.number_input("P-value threshold:", 0.001, 1.0, 0.05, key="bubble_pval")
                bubble_figw = st.slider("Fig width:", 4, 24, 12, key="bubble_figw")
                bubble_figh = st.slider("Fig height:", 4, 20, 8, key="bubble_figh")

            if st.button("Generate Dot Plots", key="btn_bubble"):
                try:
                    fig = netVisual_bubble_comparison(
                        result1, result2, group1_name, group2_name,
                        signaling=bubble_pathways, top_n=top_n_bubble,
                        sort_by=sort_by_bubble, pval_threshold=bubble_pval,
                        color_heatmap=color_heatmap, font_size=bubble_font,
                        figsize=(bubble_figw, bubble_figh),
                        sources_use=sources_use if filter_cells else None,
                        targets_use=targets_use if filter_cells else None)
                    st.pyplot(fig)
                    pdf_path = f"{cellchat_temp_dir}/dotplot_comparison.pdf"
                    fig.savefig(pdf_path, bbox_inches='tight')
                    with open(pdf_path, "rb") as pdf_file:
                        st.download_button(label=f"Download comparison PDF", data=pdf_file.read(),
                            file_name='cellchat_dotplot_comparison.pdf',
                            mime='application/octet-stream', key="dl_bubble_compare")
                except Exception as e:
                    st.error(f"Error generating dot plot: {str(e)}")
                    st.exception(e)

        # --- Tab 8: rankNet --- NEW
        @st.fragment
        def render_ranknet_tab():
            st.subheader("rankNet - Pathway Strength Comparison")
            st.info("Compares pathway signaling strengths between two conditions.")

            col1, col2 = st.columns(2)
            with col1:
                ranknet_top_n = st.slider("Top N pathways:", 5, 40, 20, key="ranknet_top_n")
                ranknet_bar = st.radio("Bar type:", ["Stacked", "Grouped"], horizontal=True, key="ranknet_bar")
            with col2:
                ranknet_font = st.slider("Font size:", 6, 16, 12, key="ranknet_font")
                ranknet_figw = st.slider("Fig width:", 4, 20, 10, key="ranknet_figw")
                ranknet_figh = st.slider("Fig height:", 4, 20, 8, key="ranknet_figh")

            if st.button("Generate rankNet Plot", key="btn_ranknet"):
                with st.spinner("Generating rankNet plot..."):
                    try:
                        fig = rankNet(
                            result1, result2, group1_name, group2_name,
                            stacked=(ranknet_bar == "Stacked"),
                            top_n=ranknet_top_n, font_size=ranknet_font,
                            figsize=(ranknet_figw, ranknet_figh),
                            sources_use=sources_use if filter_cells else None,
                            targets_use=targets_use if filter_cells else None)
                        st.pyplot(fig)
                        pdf_path = f"{cellchat_temp_dir}/ranknet_{group1_name}_vs_{group2_name}.pdf"
                        fig.savefig(pdf_path, bbox_inches='tight')
                        with open(pdf_path, "rb") as pdf_file:
                            st.download_button(label="Download rankNet PDF", data=pdf_file.read(),
                                file_name=f'cellchat_ranknet_{group1_name}_vs_{group2_name}.pdf',
                                mime='application/octet-stream', key="dl_ranknet")
                    except Exception as e:
                        st.error(f"Error generating rankNet plot: {str(e)}")
                        st.exception(e)

        # --- Tab 9: Hierarchy Plot --- NEW
        @st.fragment
        def render_hierarchy_tab():
            st.subheader("Hierarchy Plot")
            st.info("Hierarchical network centered on a selected cell type, showing incoming/outgoing signaling.")

            col1, col2 = st.columns(2)
            with col1:
                vertex_receiver = st.selectbox("Center cell type:", cell_list, key="hier_center")
                hier_direction = st.radio("Direction:", ["both", "incoming", "outgoing"],
                    horizontal=True, key="hier_dir")
                pw1 = set(result1['netP']['pathways']) if 'netP' in result1 and 'pathways' in result1['netP'] else set()
                pw2 = set(result2['netP']['pathways']) if 'netP' in result2 and 'pathways' in result2['netP'] else set()
                all_pw = sorted(pw1.union(pw2))
                hier_pathway = st.selectbox("Pathway:", ["Aggregate"] + all_pw, key="hier_pw")
            with col2:
                hier_edge = st.slider("Edge width max:", 1, 20, 8, key="hier_edge")
                hier_alpha = st.slider("Edge transparency:", 0.1, 1.0, 0.6, step=0.1, key="hier_alpha")
                hier_vertex = st.slider("Node size max:", 1, 15, 6, key="hier_vertex")
                hier_font = st.slider("Font size:", 6, 16, 10, key="hier_font")
                hier_figw = st.slider("Fig width:", 4, 20, 10, key="hier_figw")
                hier_figh = st.slider("Fig height:", 4, 20, 8, key="hier_figh")

            if st.button("Generate Hierarchy Plots", key="btn_hier"):
                signaling = None if hier_pathway == "Aggregate" else [hier_pathway]
                plotcol1, plotcol2 = st.columns(2)
                for pcol, result, gname in [(plotcol1, result1, group1_name), (plotcol2, result2, group2_name)]:
                    with pcol:
                        st.write(f"### {gname}")
                        try:
                            fig = netVisual_hierarchy(
                                result, vertex_receiver=vertex_receiver, signaling=signaling,
                                direction=hier_direction, cmap_name=cmap_name,
                                color_use=st.session_state.get('cell_color_map', None),
                                edge_width_max=hier_edge, alpha_edge=hier_alpha,
                                vertex_size_max=hier_vertex, font_size=hier_font,
                                figsize=(hier_figw, hier_figh),
                                sources_use=sources_use if filter_cells else None,
                                targets_use=targets_use if filter_cells else None,
                                title=f"{gname}: {vertex_receiver}")
                            st.pyplot(fig)
                            pdf_path = f"{cellchat_temp_dir}/hierarchy_{gname}_{vertex_receiver}.pdf"
                            fig.savefig(pdf_path, bbox_inches='tight')
                            with open(pdf_path, "rb") as pdf_file:
                                st.download_button(label=f"Download {gname} PDF", data=pdf_file.read(),
                                    file_name=f'cellchat_hierarchy_{gname}_{vertex_receiver}.pdf',
                                    mime='application/octet-stream', key=f"dl_hier_{gname}")
                        except Exception as e:
                            st.error(f"Error generating hierarchy plot for {gname}: {str(e)}")

        # --- Tab 10: Pathway Similarity --- NEW
        @st.fragment
        def render_pathway_similarity_tab():
            st.subheader("Pathway Similarity Analysis")
            st.info("Analyze functional or structural similarity between signaling pathways.")

            col1, col2 = st.columns(2)
            with col1:
                sim_type = st.radio("Similarity type:", ["functional", "structural"],
                    horizontal=True, key="sim_type")
                sim_method = st.selectbox("Similarity metric:", ["correlation", "cosine"], key="sim_method")
                sim_plot = st.radio("Plot type:", ["dendrogram", "umap", "both"],
                    horizontal=True, key="sim_plot")
            with col2:
                sim_clusters = st.slider("Number of clusters (0=auto):", 0, 20, 0, key="sim_nclusters")
                sim_font = st.slider("Font size:", 6, 16, 10, key="sim_font")
                sim_figw = st.slider("Fig width:", 6, 24, 12, key="sim_figw")
                sim_figh = st.slider("Fig height:", 4, 16, 8, key="sim_figh")

            if st.button("Generate Pathway Similarity Plots", key="btn_sim"):
                plotcol1, plotcol2 = st.columns(2)
                for pcol, result, gname in [(plotcol1, result1, group1_name), (plotcol2, result2, group2_name)]:
                    with pcol:
                        st.write(f"### {gname}")
                        try:
                            fig = netAnalysis_pathway_similarity(
                                result, sim_type=sim_type, method=sim_method,
                                n_clusters=sim_clusters if sim_clusters > 0 else None,
                                plot_type=sim_plot, font_size=sim_font,
                                figsize=(sim_figw, sim_figh), cmap_name=cmap_name,
                                title=gname)
                            st.pyplot(fig)
                            pdf_path = f"{cellchat_temp_dir}/pathway_similarity_{gname}.pdf"
                            fig.savefig(pdf_path, bbox_inches='tight')
                            with open(pdf_path, "rb") as pdf_file:
                                st.download_button(label=f"Download {gname} PDF", data=pdf_file.read(),
                                    file_name=f'cellchat_pathway_similarity_{gname}.pdf',
                                    mime='application/octet-stream', key=f"dl_sim_{gname}")
                        except Exception as e:
                            st.error(f"Error generating pathway similarity for {gname}: {str(e)}")

        # ===== Create tabs and invoke fragments =====
        tabs = st.tabs([
            "Comparison Overview",
            "Circle Plots",
            "Heatmaps",
            "Pathway Analysis",
            "LR Contribution",
            "Cell Signaling Roles",
            "Signaling Changes",
            "Dot Plot (Bubble)",
            "rankNet",
            "Hierarchy Plot",
            "Pathway Similarity"
        ])

        with tabs[0]: render_overview_tab()
        with tabs[1]: render_circle_tab()
        with tabs[2]: render_heatmap_tab()
        with tabs[3]: render_pathway_tab()
        with tabs[4]: render_lr_contribution_tab()
        with tabs[5]: render_signaling_role_tab()
        with tabs[6]: render_signaling_changes_tab()
        with tabs[7]: render_dotplot_tab()
        with tabs[8]: render_ranknet_tab()
        with tabs[9]: render_hierarchy_tab()
        with tabs[10]: render_pathway_similarity_tab()

        # ===== Save/Download section =====
        st.markdown("---")
        st.markdown("#### Save Analysis Results")
        serialized_results, filename = save_cellchat_results(
            result1, result2, group1_name, group2_name,
            uploaded_filename=None, selected_types=None)
        if serialized_results:
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(label="Download Combined Results", data=serialized_results,
                    file_name=filename, mime="application/octet-stream",
                    help="Download both group analyses as a single file for later import",
                    use_container_width=True)
            with col2:
                st.info(f"**File name:** {filename}\n\n**Contains:** Both group analyses and metadata")

    else:
        st.info("To visualize CellChat results, please upload the pkl file.")
        st.subheader("No saved results?")
        st.write("If you don't have saved results yet, you can:")
        st.write("1. Use the 'Upload H5AD file for new analysis' option to generate new results")
        st.write("2. After analysis, use the 'Download Combined Results' button to save your results for future use")
