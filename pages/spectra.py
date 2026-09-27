"""
Spectra Gene Program Analysis
Supervised discovery of interpretable gene programs from single-cell data
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os
import time
import json
import glob
from scipy.sparse import issparse
from helper_func import clear_old_directories, clear_old_files, check_species_index
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT, server_save_file

st.set_page_config(page_title="Spectra Gene Program Analysis", page_icon="🎯", layout="wide")


def _render_pyvis_inline(html_content: str, height: int = 600):
    """Render self-contained HTML (e.g. pyvis) inline.

    `st.components.v1.html` is scheduled for removal on 2026-06-01, so
    fall back in the order
    `st.iframe` (temp file) -> `st.html` (inline) -> legacy components.html
    (the fallbacks are insurance until the removal date).
    """
    import tempfile
    # 1) st.iframe with temp file (Streamlit's recommended replacement)
    try:
        if hasattr(st, 'iframe'):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html',
                                             mode='w', encoding='utf-8') as f:
                f.write(html_content)
                tmp_path = f.name
            st.iframe(tmp_path, height=height)
            return
    except Exception:
        pass
    # 2) st.html (inline, requires JS)
    try:
        if hasattr(st, 'html'):
            st.html(html_content, unsafe_allow_javascript=True)
            return
    except Exception:
        pass
    # 3) Legacy fallback (insurance until 2026-06-01)
    import streamlit.components.v1 as _components
    _components.html(html_content, height=height, scrolling=True)

st.title("🎯 Spectra Gene Program Analysis")
st.markdown("""
Supervised gene program analysis with [Spectra](https://github.com/dpeerlab/spectra).

### Overview
Spectra is a factor analysis method that combines user-provided gene sets with cell type information to discover interpretable gene programs.
- **Input**: log-normalized count matrix + cell type annotation + gene sets
- **Output**: factor loadings (gene scores), cell scores, marker genes, gene-gene network

### References
- **Spectra paper**: Kunes, R.Z., Walle, T., Land, M., Nawy, T. & Pe'er, D. Supervised discovery of interpretable gene programs from single-cell data. *Nat. Biotechnol.* **42**, 1084-1095 (2024). [DOI: 10.1038/s41587-023-01940-3](https://doi.org/10.1038/s41587-023-01940-3)
- **HSC aging analysis**: Hu, Y. et al. Multiscale footprints reveal the organization of *cis*-regulatory elements. *Nature* **638**, 779-786 (2025). [DOI: 10.1038/s41586-024-08443-4](https://doi.org/10.1038/s41586-024-08443-4)
- **Cytopus v2**: Walle, T. & Krause, T. Cytopus v2.0. Zenodo (2024). [DOI: 10.5281/zenodo.13767248](https://doi.org/10.5281/zenodo.13767248)
""")


# ========================================
# Helper functions
# ========================================
def parse_gmt(filepath):
    """Parse GMT file into {gene_set_name: [genes]} dict"""
    gene_sets = {}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = [g for g in parts[2:] if g]
            if genes:
                gene_sets[name] = genes
    return gene_sets


def gmt_to_spectra_dict(gene_sets, cell_type_keys=None):
    """
    Convert flat gene set dict to Spectra nested dict format.
    If gene set names have CellType_ prefix matching cell_type_keys, split accordingly.
    Otherwise put everything under 'global'.
    """
    spectra_dict = {"global": {}}

    if cell_type_keys:
        for ct in cell_type_keys:
            spectra_dict[ct] = {}

    for gs_name, genes in gene_sets.items():
        placed = False
        if cell_type_keys:
            for ct in cell_type_keys:
                prefix = ct + "_"
                if gs_name.startswith(prefix):
                    short_name = gs_name[len(prefix):]
                    spectra_dict[ct][short_name] = genes
                    placed = True
                    break
        if not placed:
            spectra_dict["global"][gs_name] = genes

    return spectra_dict


@st.cache_data
def _load_human2mouse_map():
    """Load MGI ortholog mapping (1:1, same-name priority for many-to-many groups)"""
    mgi_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "data", "HOM_MouseHumanSequence.rpt")
    df = pd.read_csv(mgi_path, sep='\t')
    human_rows = df[df['Common Organism Name'] == 'human'][['DB Class Key', 'Symbol']].rename(columns={'Symbol': 'human'})
    mouse_rows = df[df['Common Organism Name'] == 'mouse, laboratory'][['DB Class Key', 'Symbol']].rename(columns={'Symbol': 'mouse'})
    orthologs = human_rows.merge(mouse_rows, on='DB Class Key')

    groups = {}
    for _, row in orthologs.iterrows():
        groups.setdefault(row['human'], set()).add(row['mouse'])

    result = {}
    for src, targets in groups.items():
        if len(targets) == 1:
            result[src] = next(iter(targets))
        else:
            # Same-name priority: e.g. CXCL2 → Cxcl2
            same_name = [t for t in targets if t.upper() == src.upper()]
            if same_name:
                result[src] = same_name[0]
            else:
                for t in targets:
                    reverse_srcs = [s for s, ts in groups.items() if t in ts]
                    if len(reverse_srcs) == 1:
                        result[src] = t
                        break
    return result


def get_marker_genes_for_factor(markers, factor_idx):
    """Extract marker gene list for a given factor index from SPECTRA_markers."""
    if isinstance(markers, dict):
        keys = list(markers.keys())
        if factor_idx < len(keys):
            m = markers[keys[factor_idx]]
            return [g for g in m if g and not pd.isna(g)] if isinstance(m, (list, np.ndarray)) else []
    elif isinstance(markers, (list, np.ndarray)):
        if factor_idx < len(markers):
            return [g for g in markers[factor_idx] if g and not pd.isna(g)]
    elif isinstance(markers, pd.DataFrame):
        if factor_idx < len(markers.columns):
            return [g for g in markers.iloc[:, factor_idx].dropna() if g]
    return []


def compute_zscore_validation(adata, markers, n_factors, cell_scores_dense,
                              ctrl_size=50, n_bins=25, z_threshold=1.96,
                              progress_callback=None):
    """Compute sc.tl.score_genes for each Spectra factor's marker genes.

    Returns:
        results_df: pd.DataFrame with per-factor summary statistics
        per_cell_scores: np.ndarray (n_cells, n_factors) of scanpy scores
    """
    import scanpy as sc
    from scipy.stats import pearsonr

    n_cells = adata.n_obs
    per_cell_scores = np.full((n_cells, n_factors), np.nan)
    results = []

    for i in range(n_factors):
        if progress_callback:
            progress_callback(i, n_factors)

        gene_list = get_marker_genes_for_factor(markers, i)
        # Filter to genes present in adata
        gene_list = [g for g in gene_list if g in adata.var_names]

        if len(gene_list) < 3:
            results.append({
                'factor': i,
                'n_markers': len(gene_list),
                'mean_score': np.nan,
                'std_score': np.nan,
                'mean_z': np.nan,
                'frac_significant': np.nan,
                'pearson_r': np.nan,
                'verdict_note': 'insufficient markers'
            })
            continue

        score_name = f'_spectra_zscore_f{i}'
        try:
            sc.tl.score_genes(adata, gene_list, ctrl_size=ctrl_size, n_bins=n_bins,
                              score_name=score_name, random_state=0, use_raw=False)
            scores = adata.obs[score_name].values.copy()
            del adata.obs[score_name]
        except Exception:
            results.append({
                'factor': i,
                'n_markers': len(gene_list),
                'mean_score': np.nan, 'std_score': np.nan,
                'mean_z': np.nan, 'frac_significant': np.nan,
                'pearson_r': np.nan, 'verdict_note': 'scoring failed'
            })
            continue

        per_cell_scores[:, i] = scores
        mean_s = np.nanmean(scores)
        std_s = np.nanstd(scores)
        mean_z = mean_s / std_s if std_s > 0 else 0.0
        cell_z = (scores - mean_s) / std_s if std_s > 0 else np.zeros(n_cells)
        frac_sig = np.mean(np.abs(cell_z) > z_threshold)

        # Pearson correlation with Spectra cell score
        spectra_scores = cell_scores_dense[:, i]
        try:
            r, _ = pearsonr(spectra_scores, scores)
        except Exception:
            r = np.nan

        results.append({
            'factor': i,
            'n_markers': len(gene_list),
            'mean_score': mean_s,
            'std_score': std_s,
            'mean_z': mean_z,
            'frac_significant': frac_sig,
            'pearson_r': r,
            'verdict_note': ''
        })

    results_df = pd.DataFrame(results)
    return results_df, per_cell_scores


def _convert_gene_set_dict_to_mouse(gene_set_dict):
    """Convert all gene symbols in a Spectra gene set dict from Human to Mouse"""
    h2m = _load_human2mouse_map()
    result = {}
    for category, gene_sets in gene_set_dict.items():
        result[category] = {}
        for gs_name, genes in gene_sets.items():
            converted = []
            for g in genes:
                mouse_sym = h2m.get(g)
                if mouse_sym and not pd.isna(mouse_sym):
                    converted.append(mouse_sym)
            if converted:  # only keep non-empty sets
                result[category][gs_name] = converted
    return result


@st.cache_data(ttl=3600)
def load_cytopus_v2_gene_sets(celltypes, global_celltypes=None, species="Human"):
    """Load gene sets from Cytopus v2 KnowledgeBase for specified cell types.
    Returns Spectra-compatible dict: {celltype: {process: [genes]}, "global": {...}}
    If species=="Mouse", converts human symbols to mouse orthologs via MGI 1:1 (same-name priority).
    """
    import cytopus
    kb = cytopus.KnowledgeBase()
    g = kb.graph

    result = {}

    # Collect processes for each cell type
    # Graph is directed: process → cell_type, process → gene
    # So use predecessors to find processes connected to a cell type
    all_celltypes = list(celltypes) + (list(global_celltypes) if global_celltypes else [])
    ct_set = set(kb.celltypes)
    for ct in all_celltypes:
        ct_procs = {}
        if ct in g.nodes():
            # Process nodes point TO cell type nodes (process → ct)
            for proc_node in g.predecessors(ct):
                node_data = g.nodes.get(proc_node, {})
                if "gene_set_type" in node_data:
                    # Get genes: process → gene (outgoing edges, excluding cell types)
                    genes = [n for n in g.neighbors(proc_node)
                             if n not in ct_set and "gene_set_type" not in g.nodes.get(n, {})]
                    if genes:
                        ct_procs[proc_node] = genes
        if global_celltypes and ct in global_celltypes:
            result.setdefault("global", {}).update(ct_procs)
        else:
            result[ct] = ct_procs

    if "global" not in result:
        result["global"] = {}

    # Convert to mouse orthologs if needed
    if species == "Mouse":
        result = _convert_gene_set_dict_to_mouse(result)

    return result


@st.cache_data(ttl=3600)
def get_cytopus_v2_celltypes():
    """Get list of all cell types in Cytopus v2"""
    import cytopus
    kb = cytopus.KnowledgeBase()
    return sorted(kb.celltypes)


def load_builtin_gene_sets(species="Human"):
    """Load built-in Spectra immunology gene sets"""
    if species == "Human":
        import Spectra
        return Spectra.default_gene_sets.load()
    else:
        # Mouse: load from GMT file
        mouse_gmt_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "db", "custum_gmt_mouse", "Spectra_immunology_knowledge_base.Mouse.gmt"
        )
        if os.path.exists(mouse_gmt_path):
            flat_gs = parse_gmt(mouse_gmt_path)
            # Reconstruct nested dict from CellType_GeneSetName format
            spectra_dict = {"global": {}}
            known_cell_types = [
                "B_GC", "B_memory", "B_naive", "CD4_T", "CD8_T",
                "DC", "ILC3", "MDC", "NK", "Treg", "gdT", "mast", "pDC", "plasma"
            ]
            for ct in known_cell_types:
                spectra_dict[ct] = {}

            for gs_name, genes in flat_gs.items():
                placed = False
                # Check for known cell type prefixes (longest match first)
                for ct in sorted(known_cell_types, key=len, reverse=True):
                    prefix = ct + "_"
                    if gs_name.startswith(prefix):
                        short_name = gs_name[len(prefix):]
                        spectra_dict[ct][short_name] = genes
                        placed = True
                        break
                if not placed:
                    if gs_name.startswith("global_"):
                        spectra_dict["global"][gs_name[7:]] = genes
                    else:
                        spectra_dict["global"][gs_name] = genes

            return spectra_dict
        else:
            st.error(f"Mouse GMT file not found: {mouse_gmt_path}")
            return None


# ========================================
# Initialize session state
# ========================================
if "spectra_temp_dir" not in st.session_state:
    spectra_temp_dir = os.path.join("temp", f"spectra_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(spectra_temp_dir, exist_ok=True)
    st.session_state.spectra_temp_dir = spectra_temp_dir
else:
    spectra_temp_dir = st.session_state.spectra_temp_dir

# ========================================
# Step 1: Upload h5ad
# ========================================
st.header("Step 1: Upload h5ad file")

uploaded_h5ad = st.file_uploader(
    "Upload h5ad file",
    type=['h5ad'],
    key="spectra_h5ad_upload",
    help="h5ad file with a log-normalized count matrix in .X"
)

if uploaded_h5ad is None:
    _server_h5ad = server_file_tree_browser(
        label="Or select an h5ad from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
        key_prefix="spc_h5ad", multiple=False)
    if _server_h5ad:
        uploaded_h5ad = ServerUploadedFile(_server_h5ad)

if uploaded_h5ad is not None:
    st.success("✓ File uploaded")

    if ("spectra_adata" not in st.session_state or
        st.session_state.get("spectra_uploaded_file") != uploaded_h5ad.name):

        with st.spinner("Loading data..."):
            temp_h5ad_path = os.path.join(spectra_temp_dir, "input.h5ad")
            with open(temp_h5ad_path, "wb") as f:
                f.write(uploaded_h5ad.read())

            try:
                adata = sc.read_h5ad(temp_h5ad_path)
            except ValueError as e:
                if "Data must be 1-dimensional" in str(e):
                    st.warning("⚠️ Detected malformed metadata. Attempting to fix...")
                    import anndata as ad
                    adata_backed = ad.read_h5ad(temp_h5ad_path, backed='r')
                    adata = ad.AnnData(
                        X=adata_backed.X[:],
                        obs=adata_backed.obs.copy(),
                        var=adata_backed.var.copy(),
                        uns=adata_backed.uns.copy() if len(adata_backed.uns) > 0 else {},
                        obsm=adata_backed.obsm.copy() if len(adata_backed.obsm) > 0 else {},
                        layers={k: adata_backed.layers[k][:] for k in adata_backed.layers.keys()} if len(adata_backed.layers) > 0 else {}
                    )
                    for col in adata.obs.columns:
                        if hasattr(adata.obs[col], 'shape') and len(adata.obs[col].shape) > 1:
                            if adata.obs[col].shape[1] == 1:
                                adata.obs[col] = adata.obs[col].values.flatten()
                            else:
                                adata.obs = adata.obs.drop(columns=[col])
                else:
                    raise

            st.session_state.spectra_adata = adata
            st.session_state.spectra_uploaded_file = uploaded_h5ad.name
            # Reset downstream state
            for key in list(st.session_state.keys()):
                if key.startswith('spectra_species') or key == 'spectra_results_ready':
                    del st.session_state[key]

            st.info(f"✓ Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

    adata = st.session_state.spectra_adata

    # Get categorical columns
    categorical_columns = []
    for col in adata.obs.columns:
        if adata.obs[col].dtype.name == 'category' or (adata.obs[col].dtype == 'object' and adata.obs[col].nunique() < 100):
            categorical_columns.append(col)

    obsm_keys = list(adata.obsm.keys())

    with st.expander("📊 Data overview", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Cells", adata.n_obs)
        with col2:
            st.metric("Genes", adata.n_vars)
        with col3:
            st.metric("Embeddings", len(obsm_keys))
        if categorical_columns:
            st.write("**Categorical metadata:**", ", ".join(categorical_columns))
        if obsm_keys:
            st.write("**Embeddings (obsm):**", ", ".join(obsm_keys))
        # Check highly_variable
        if 'highly_variable' in adata.var.columns:
            n_hvg = adata.var['highly_variable'].sum()
            st.write(f"**Highly variable genes:** {n_hvg}")
        else:
            st.warning("⚠️ highly_variable not found in adata.var. Consider running sc.pp.highly_variable_genes() first, or set use_highly_variable=False.")

    # ========================================
    # Step 1.5: Normalization check & preprocessing
    # ========================================
    st.subheader("Preprocessing")

    # Detect if data is likely log-normalized
    X_sample = adata.X[:100] if not issparse(adata.X) else adata.X[:100].toarray()
    max_val = X_sample.max()
    has_negative = (X_sample < 0).any()

    if has_negative:
        st.warning("⚠️ .X contains negative values. This may be scaled data (after ScaleData()). Spectra requires log-normalized data (before ScaleData).")
    elif max_val > 100:
        st.warning(f"⚠️ Max value of .X is {max_val:.0f}. This may be raw counts.")
    else:
        st.success(f"✓ .X appears to be log-normalized data (max = {max_val:.2f})")

    normalize_option = st.radio(
        "Normalization",
        ["Already log-normalized (use as-is)", "Normalize + log1p (for raw counts)"],
        key="spectra_normalize",
        help="Data already LogNormalized in Seurat can be used as-is. For raw counts, normalize_total + log1p is applied. Do not use scaled data (after ScaleData)."
    )

    if normalize_option == "Normalize + log1p (for raw counts)":
        if st.button("🔄 Apply normalization", key="spectra_apply_norm"):
            with st.spinner("Normalizing..."):
                # Store raw in layer
                if 'raw_counts' not in adata.layers:
                    adata.layers['raw_counts'] = adata.X.copy()
                sc.pp.normalize_total(adata, target_sum=1e4)
                sc.pp.log1p(adata)
                st.success("✓ Normalization applied (normalize_total + log1p)")
                st.rerun()

    # HVG check / recompute
    st.markdown("---")
    hvg_exists = 'highly_variable' in adata.var.columns
    if hvg_exists:
        n_hvg_current = adata.var['highly_variable'].sum()
        st.write(f"**Highly variable genes:** {n_hvg_current}")
    else:
        st.write("**Highly variable genes** have not been computed yet.")

    hvg_n_top = st.number_input("Number of HVGs", min_value=500, max_value=10000, value=2000, key="spectra_hvg_n")
    _hvg_label = "🔄 Recompute HVGs" if hvg_exists else "🔄 Compute HVGs"
    if st.button(_hvg_label, key="spectra_compute_hvg"):
        with st.spinner("Computing highly variable genes..."):
            sc.pp.highly_variable_genes(adata, n_top_genes=hvg_n_top, flavor='seurat_v3' if max_val > 20 else 'seurat')
            n_hvg = adata.var['highly_variable'].sum()
            st.success(f"✓ Computed {n_hvg} highly variable genes")
            st.rerun()

    st.markdown("---")

    # ========================================
    # Analysis Preset
    # ========================================
    st.header("Analysis Preset")

    analysis_preset = st.radio(
        "Analysis preset",
        ["Custom (manual settings)", "Macrophage activation analysis", "Immunology (multi-cell type)"],
        key="spectra_preset",
        horizontal=True,
        help="Selecting a preset auto-configures gene sets and parameters. You can still change them manually afterwards."
    )

    if analysis_preset == "Macrophage activation analysis":
        st.info(
            "🔬 **Macrophage activation analysis preset**\n\n"
            "- Gene sets: in-house curated or Cytopus v2 macrophage sets + global\n"
            "- Cell type: treat all cells as a single cell type (Macrophage)\n"
            "- Parameters: per Bailey et al. 2024 *Nat. Immunol.* (λ=0.01, ρ=None, κ=None)\n"
            "- Sensitivity analysis: an additional run with λ=0.1 is recommended (check TREM2/SPP1 separation)\n"
            "- See: Hu, Y. et al. *Nature* **638**, 779-786 (2025)"
        )
    elif analysis_preset == "Immunology (multi-cell type)":
        st.info(
            "🧬 **Immunology preset**\n\n"
            "- Gene sets: Cytopus v2 KnowledgeBase (92 cell types, 201 processes)\n"
            "- Cell type: use the data's cell type annotation\n"
            "- Parameters: Spectra default (λ=0.01, ρ=0.001)"
        )

    # ========================================
    # Step 2: Gene Set Configuration
    # ========================================
    st.header("Step 2: Gene Set Configuration")

    # Auto-detect species from gene names (1=human, 0=mouse)
    species_idx = check_species_index(adata.var_names.tolist())
    detected_species = "Human" if species_idx == 1 else "Mouse"
    default_species_idx = 1 if species_idx == 1 else 0  # Mouse=0, Human=1

    # Reset species selection when file changes
    species_key = f"spectra_species_{uploaded_h5ad.name}"
    species = st.radio("Species", ["Mouse", "Human"], index=default_species_idx, horizontal=True, key=species_key,
                       help=f"Auto-detected from gene names: {detected_species}")

    # --- Gene set source selection ---
    if analysis_preset == "Macrophage activation analysis":
        mac_gs_source = st.radio(
            "Macrophage gene set source",
            ["In-house curated (functional programs, 6 sets)",
             "Cytopus v2 (activation response, 4-7 sets)"],
            key="spectra_mac_gs_source",
            help="**In-house**: TREM2/LAM, SPP1 Inflammatory/Remodeling, Inflammasome, Phagocytosis, Iron Handling — literature-curated.\n\n"
                 "**Cytopus v2**: IFNG/LPS/IL4-IL13/CSF1 response — stimulus-response-based classification."
        )
        gene_set_source = "Macrophage preset"
    else:
        _gs_source_options = ["Cytopus v2 (dynamic)", "Built-in immunology (Spectra v1.3)", "Upload GMT file", "Server GMT file"]
        _gs_default_idx = 0
        gene_set_source = st.radio(
            "Gene set source",
            _gs_source_options,
            index=_gs_default_idx,
            key="spectra_gs_source",
            help="**Cytopus v2**: dynamically fetched from the latest KnowledgeBase (92 cell types, 201 processes).\n\n"
                 "**Built-in (v1.3)**: legacy version bundled with the Spectra package (15 cell types). The mouse version is an ortholog-converted GMT."
        )

    gene_set_dict = None

    if gene_set_source == "Macrophage preset":
        if mac_gs_source.startswith("In-house"):
            # Load curated macrophage GMT + built-in global
            mac_gmt_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "db",
                "spectra_celltype_mouse" if species == "Mouse" else "spectra_celltype"
            )
            mac_gmt_name = "macrophage_programs_curated.Mouse.gmt" if species == "Mouse" else "macrophage_programs_curated.Human.gmt"
            mac_gmt_path = os.path.join(mac_gmt_dir, mac_gmt_name)

            if os.path.exists(mac_gmt_path):
                mac_gs = parse_gmt(mac_gmt_path)
                n_mac = len(mac_gs)
                # Load global from Cytopus v2
                try:
                    cytopus_global = load_cytopus_v2_gene_sets([], global_celltypes=["all-cells"], species=species)
                    global_gs = cytopus_global.get("global", {})
                except Exception:
                    builtin = load_builtin_gene_sets(species)
                    global_gs = builtin.get("global", {}) if builtin else {}
                gene_set_dict = {"global": global_gs, "Macrophage": mac_gs}
                st.success(
                    f"✓ In-house curated: {n_mac} Mac-specific sets + {len(global_gs)} global sets\n\n"
                    f"Mac sets: {', '.join(sorted(mac_gs.keys()))}"
                )
            else:
                st.error(f"Macrophage GMT not found: {mac_gmt_path}")
        else:
            # Cytopus v2 macrophage sets
            with st.spinner("Loading Cytopus v2 macrophage gene sets..."):
                try:
                    cytopus_mac = load_cytopus_v2_gene_sets(["Mac"], global_celltypes=["all-cells"], species=species)
                    mac_gs = cytopus_mac.get("Mac", {})
                    global_gs = cytopus_mac.get("global", {})
                    gene_set_dict = {"global": global_gs, "Macrophage": mac_gs}
                    species_note = " (NicheNet v2 ortholog-converted)" if species == "Mouse" else ""
                    st.success(
                        f"✓ Cytopus v2: {len(mac_gs)} Mac-specific sets + {len(global_gs)} global sets{species_note}\n\n"
                        f"Mac sets: {', '.join(sorted(mac_gs.keys()))}"
                    )
                except Exception as e:
                    st.error(f"Cytopus v2 loading failed: {e}")

    elif gene_set_source == "Cytopus v2 (dynamic)":
        try:
            available_cts = get_cytopus_v2_celltypes()
            selected_cts = st.multiselect(
                "Cell types to include",
                available_cts,
                default=["Mac"] if "Mac" in available_cts else [],
                key="spectra_cytopus_cts",
                help="Select cell types to fetch from the Cytopus v2 KnowledgeBase"
            )
            global_ct = st.selectbox(
                "Global cell type (gene sets applied to all cells)",
                ["all-cells", "leukocyte"] + [ct for ct in available_cts if ct not in selected_cts],
                key="spectra_cytopus_global",
                help="Cell type assigned to the global category (usually all-cells)"
            )
            if selected_cts:
                with st.spinner("Loading Cytopus v2 gene sets..."):
                    gene_set_dict = load_cytopus_v2_gene_sets(
                        selected_cts,
                        global_celltypes=[global_ct] if global_ct else None,
                        species=species
                    )
                    total_sets = sum(len(v) for v in gene_set_dict.values())
                    species_note = " (NicheNet v2 ortholog-converted)" if species == "Mouse" else ""
                    st.success(f"✓ Cytopus v2: {total_sets} gene sets across {len(gene_set_dict)} categories "
                              f"({', '.join(gene_set_dict.keys())}){species_note}")
        except Exception as e:
            st.error(f"Cytopus v2 not available: {e}")
            st.info("Install with: pip install git+https://github.com/wallet-maker/cytopus.git")

    elif gene_set_source == "Built-in immunology (Spectra v1.3)":
        with st.spinner("Loading built-in gene sets..."):
            gene_set_dict = load_builtin_gene_sets(species)
        if gene_set_dict:
            total_sets = sum(len(v) for v in gene_set_dict.values())
            st.success(f"✓ Loaded built-in gene sets: {total_sets} gene sets across {len(gene_set_dict)} cell types")

    elif gene_set_source == "Upload GMT file":
        uploaded_gmts = st.file_uploader(
            "Upload GMT file(s)", type=['gmt'], key="spectra_gmt_upload",
            accept_multiple_files=True
        )
        if uploaded_gmts:
            all_flat_gs = {}
            for uploaded_gmt in uploaded_gmts:
                gmt_path = os.path.join(spectra_temp_dir, uploaded_gmt.name)
                with open(gmt_path, 'wb') as f:
                    f.write(uploaded_gmt.read())
                flat_gs = parse_gmt(gmt_path)
                all_flat_gs.update(flat_gs)
                st.write(f"  {uploaded_gmt.name}: {len(flat_gs)} gene sets")
            st.success(f"✓ Loaded {len(all_flat_gs)} gene sets from {len(uploaded_gmts)} file(s)")
            gene_set_dict = {"global": all_flat_gs}

    else:  # Server GMT
        gmt_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db",
                               "custum_gmt_mouse" if species == "Mouse" else "custum_gmt")
        if os.path.exists(gmt_dir):
            gmt_files = sorted([f for f in os.listdir(gmt_dir) if f.endswith('.gmt')])
            if gmt_files:
                selected_gmt = st.selectbox("Select GMT file", gmt_files, key="spectra_server_gmt")
                if selected_gmt:
                    gmt_path = os.path.join(gmt_dir, selected_gmt)
                    flat_gs = parse_gmt(gmt_path)
                    st.success(f"✓ Loaded {len(flat_gs)} gene sets from {selected_gmt}")
                    gene_set_dict = {"global": flat_gs}
            else:
                st.warning("No GMT files found in the directory")
        else:
            st.error(f"Directory not found: {gmt_dir}")

    if gene_set_dict is None:
        st.info("⬆️ Please configure gene sets")
        st.stop()

    # --- Options: include built-in global, additional GMT upload ---
    if gene_set_source not in ["Built-in immunology (Spectra v1.3)", "Macrophage preset", "Cytopus v2 (dynamic)"]:
        include_builtin_global = st.checkbox(
            "Include built-in global gene sets",
            value=True,
            key="spectra_include_global",
            help="Include Spectra's built-in global gene sets (basic pathways such as cell cycle, apoptosis). "
                 "They apply to all cells and prevent these signals from leaking into other factors (recommended)."
        )
        if include_builtin_global:
            builtin = load_builtin_gene_sets(species)
            if builtin and "global" in builtin:
                existing_global = gene_set_dict.get("global", {})
                # Insert built-in global first, then override with user GMT
                merged_global = dict(builtin["global"])
                merged_global.update(existing_global)
                gene_set_dict["global"] = merged_global
                st.info(f"✓ Added built-in global gene sets ({len(builtin['global'])})")

    # Additional GMT upload (for Server GMT and Upload GMT)
    if gene_set_source in ["Server GMT file", "Upload GMT file"]:
        additional_gmts = st.file_uploader(
            "Additional GMT files (optional)", type=['gmt'], key="spectra_additional_gmt",
            accept_multiple_files=True,
            help="GMT files appended to the main gene sets. Merged into global."
        )
        if additional_gmts:
            for add_gmt in additional_gmts:
                add_path = os.path.join(spectra_temp_dir, f"add_{add_gmt.name}")
                with open(add_path, 'wb') as f:
                    f.write(add_gmt.read())
                add_gs = parse_gmt(add_path)
                gene_set_dict["global"].update(add_gs)
                st.write(f"  + {add_gmt.name}: {len(add_gs)} gene sets added to global")

    # --- Minimum gene set size filter ---
    min_gs_size = st.number_input(
        "Minimum gene set size", min_value=1, value=5, key="spectra_min_gs",
        help="Exclude gene sets containing fewer genes than this (Hu et al. 2025: 5)"
    )

    # --- Cell type configuration ---
    st.subheader("Cell type settings")

    # Macrophage preset: simplified cell type setup
    if analysis_preset == "Macrophage activation analysis":
        use_cell_types = True
        st.write("**use_cell_types = True** (preset)")

        mac_ct_mode = st.radio(
            "Cell type assignment",
            ["Treat all cells as 'Macrophage' (for subset data)",
             "Use existing cell type column (cell type mapping)"],
            key="spectra_mac_ct_mode",
            help="For macrophage-only subset data, treat all cells as 'Macrophage'. "
                 "For data containing multiple cell types, use the existing annotation."
        )

        cell_type_key = None
        if mac_ct_mode.startswith("Treat all cells"):
            # Add temporary 'Macrophage' column to adata
            adata.obs["_spectra_celltype"] = "Macrophage"
            adata.obs["_spectra_celltype"] = adata.obs["_spectra_celltype"].astype("category")
            cell_type_key = "_spectra_celltype"
            st.success(f"✓ All {adata.n_obs} cells set to 'Macrophage'")
        else:
            if categorical_columns:
                cell_type_key = st.selectbox(
                    "Cell type column",
                    categorical_columns,
                    key="spectra_mac_ct_key"
                )
                if cell_type_key:
                    ct_values = sorted(adata.obs[cell_type_key].unique().astype(str).tolist())
                    st.write(f"Cell types ({len(ct_values)}): {', '.join(ct_values[:20])}")
                    # Map all to Macrophage in gene_set_dict
                    for data_ct in ct_values:
                        if data_ct not in gene_set_dict and data_ct != "Macrophage":
                            gene_set_dict[data_ct] = dict(gene_set_dict.get("Macrophage", {}))
            else:
                st.warning("Categorical columns not found. Setting all cells to 'Macrophage'.")
                adata.obs["_spectra_celltype"] = "Macrophage"
                adata.obs["_spectra_celltype"] = adata.obs["_spectra_celltype"].astype("category")
                cell_type_key = "_spectra_celltype"
    else:
        use_cell_types = st.checkbox(
            "Use cell type labels",
            value=True,
            help="Estimate separate factors per cell type. If False, only factors shared across all cells are estimated"
        )

    if analysis_preset != "Macrophage activation analysis" and use_cell_types:
        cell_type_key = None
        if categorical_columns:
            cell_type_key = st.selectbox(
                "Cell type column",
                categorical_columns,
                key="spectra_ct_key",
                help="Cell type column in adata.obs"
            )
            if cell_type_key:
                ct_values = sorted(adata.obs[cell_type_key].unique().astype(str).tolist())
                st.write(f"Cell types ({len(ct_values)}): {', '.join(ct_values[:20])}{'...' if len(ct_values) > 20 else ''}")

                # Determine cell type candidates for mapping
                gs_cell_types = [k for k in gene_set_dict.keys() if k != "global"]

                # If no cell type keys in gene_set_dict (e.g. GMT source),
                # load cell type reference from spectra_celltype folder
                if not gs_cell_types:
                    ct_ref_dir = os.path.join(
                        os.path.dirname(os.path.dirname(__file__)), "db",
                        "spectra_celltype_mouse" if species == "Mouse" else "spectra_celltype"
                    )
                    if os.path.exists(ct_ref_dir):
                        ct_ref_files = sorted([f for f in os.listdir(ct_ref_dir) if f.endswith('.gmt')])
                        if ct_ref_files:
                            ct_ref_file = st.selectbox(
                                "Cell type reference GMT",
                                ct_ref_files,
                                key="spectra_ct_ref",
                                help="GMT file defining cell type candidates. Each gene set name is used as a cell type name"
                            )
                            if ct_ref_file:
                                ct_ref_gs = parse_gmt(os.path.join(ct_ref_dir, ct_ref_file))
                                gs_cell_types = sorted(ct_ref_gs.keys())

                if gs_cell_types:
                    matching = set(gs_cell_types) & set(ct_values)
                    if matching == set(ct_values):
                        st.success(f"✓ All cell types match ({len(matching)})")
                        # Build dict with matching cell types
                        if not any(k != "global" for k in gene_set_dict):
                            for data_ct in ct_values:
                                gene_set_dict[data_ct] = {}
                    else:
                        # Show mapping UI
                        st.info("Map the data's cell types to the gene set cell types. Leave unmatched ones as '(global)'.")
                        gs_ct_options = ["(global)"] + gs_cell_types

                        with st.expander("Cell type mapping", expanded=True):
                            mapping = {}
                            for data_ct in ct_values:
                                default_idx = 0  # (global)
                                data_ct_lower = data_ct.lower().replace(" ", "_").replace("-", "_")
                                for i, gs_ct in enumerate(gs_cell_types):
                                    gs_ct_lower = gs_ct.lower()
                                    if data_ct_lower == gs_ct_lower:
                                        default_idx = i + 1
                                        break
                                    elif gs_ct_lower in data_ct_lower or data_ct_lower in gs_ct_lower:
                                        default_idx = i + 1
                                        break
                                    elif any(kw in data_ct_lower for kw in gs_ct_lower.split("_") if len(kw) > 2):
                                        default_idx = i + 1

                                mapping[data_ct] = st.selectbox(
                                    f"{data_ct}",
                                    gs_ct_options,
                                    index=default_idx,
                                    key=f"spectra_ctmap_{data_ct}"
                                )

                        # Rebuild gene_set_dict based on mapping
                        used_gs_cts = set(v for v in mapping.values() if v != "(global)")
                        orig_gs_cell_types = [k for k in gene_set_dict.keys() if k != "global"]
                        unused_gs_cts = set(orig_gs_cell_types) - used_gs_cts

                        new_dict = {"global": dict(gene_set_dict.get("global", {}))}

                        # Add gene sets from unused original cell types to global
                        for gs_ct in unused_gs_cts:
                            for gs_name, genes in gene_set_dict.get(gs_ct, {}).items():
                                new_dict["global"][f"{gs_ct}_{gs_name}"] = genes

                        # Map data cell types to gene set cell types
                        for data_ct in ct_values:
                            gs_ct = mapping.get(data_ct, "(global)")
                            if gs_ct != "(global)":
                                if data_ct not in new_dict:
                                    new_dict[data_ct] = {}
                                if gs_ct in gene_set_dict:
                                    for gs_name, genes in gene_set_dict[gs_ct].items():
                                        new_dict[data_ct][gs_name] = genes
                            if data_ct not in new_dict:
                                new_dict[data_ct] = {}

                        gene_set_dict = new_dict

                        n_mapped = sum(1 for v in mapping.values() if v != "(global)")
                        st.write(f"Mapped: {n_mapped}/{len(ct_values)} cell types")
                else:
                    st.info("Cell type reference GMT not found. Treating everything as global.")
                    for data_ct in ct_values:
                        gene_set_dict[data_ct] = {}
        else:
            st.warning("No categorical columns found. Disabling cell type mode.")
            use_cell_types = False

    # --- Remove unused cell type gene sets ---
    if use_cell_types and gene_set_source in ["Built-in immunology (Spectra v1.3)", "Cytopus v2 (dynamic)", "Server GMT file"]:
        remove_unused_ct = st.checkbox(
            "Remove unused cell type gene sets",
            value=True,
            key="spectra_remove_unused_ct",
            help="Remove gene sets of cell types not mapped to the data (as in Hu et al. 2025). "
                 "If False, gene sets of unused cell types are merged into global."
        )
        if cell_type_key:
            data_ct_set = set(ct_values)
            keys_to_process = [k for k in list(gene_set_dict.keys()) if k != "global" and k not in data_ct_set]
            if keys_to_process:
                if remove_unused_ct:
                    for k in keys_to_process:
                        del gene_set_dict[k]
                else:
                    # Move to global
                    for k in keys_to_process:
                        for gs_name, genes in gene_set_dict[k].items():
                            gene_set_dict["global"][f"{k}_{gs_name}"] = genes
                        del gene_set_dict[k]

    if not use_cell_types:
        # Flatten to global only
        if any(k != "global" for k in gene_set_dict):
            merged = dict(gene_set_dict.get("global", {}))
            for ct in gene_set_dict:
                if ct != "global":
                    for gs_name, genes in gene_set_dict[ct].items():
                        merged[f"{ct}_{gs_name}"] = genes
            gene_set_dict = {"global": merged}

    # --- Apply minimum gene set size filter ---
    n_removed = 0
    for ct in list(gene_set_dict.keys()):
        for gs_name in list(gene_set_dict[ct].keys()):
            # Filter by genes actually in adata
            genes_in_data = [g for g in gene_set_dict[ct][gs_name] if g in adata.var_names]
            if len(genes_in_data) < min_gs_size:
                del gene_set_dict[ct][gs_name]
                n_removed += 1
            else:
                gene_set_dict[ct][gs_name] = genes_in_data
    if n_removed > 0:
        st.info(f"Filtered: {n_removed} gene sets removed (< {min_gs_size} genes in data)")

    # --- Display final gene set dictionary ---
    total_final = sum(len(v) for v in gene_set_dict.values())
    st.subheader(f"Final gene set dictionary: {total_final} gene sets")
    with st.expander("Gene set details", expanded=False):
        for ct in sorted(gene_set_dict.keys(), key=lambda x: (x != "global", x)):
            gs_names = sorted(gene_set_dict[ct].keys())
            n = len(gs_names)
            if n > 0:
                sizes = [len(gene_set_dict[ct][g]) for g in gs_names]
                st.write(f"**{ct}** ({n} sets, {min(sizes)}-{max(sizes)} genes): {', '.join(gs_names[:10])}{'...' if n > 10 else ''}")
            else:
                st.write(f"**{ct}** (0 sets — no cell-type-specific gene sets)")

    # ========================================
    # Step 3: Parameters & Run
    # ========================================
    st.header("Step 3: Parameters & Run")

    # --- Use case reference (expandable) ---
    with st.expander("📖 Published parameters & Use Case reference", expanded=False):
        st.markdown("""
#### Use Case 1: Macrophage activation analysis (recommended settings)
**Goal**: separate activation states using custom Mac gene sets + built-in global
**Reference**: Bailey, J.R. et al. *Nat. Immunol.* (2024) (post-COVID lung macrophages)

| Parameter | Recommended | Notes |
|:--|:--|:--|
| λ (lam) | **0.01** | Per Bailey et al. 2024. Prior-weighted works well for curated sets |
| δ (delta) | 0.001 | Fixed across all published studies |
| κ (kappa) | None | Estimated from data |
| ρ (rho) | None | Estimated from data (avoids GitHub Issue #31) |
| L | Auto | number of gene sets + 1 per category |
| use_cell_types | True | **False is buggy** (Issue #62) |
| HVG | **True** | Gene set genes are automatically retained as a union. False greatly increases runtime |
| Epochs | 10,000 | — |
| min_gs_num | 5 | For compact sets (12-19 genes) |

**Sensitivity analysis**: compare two runs, λ=0.01 (primary) and λ=0.1 (more data-driven). Criteria:
1. Do TREM2/APOE/APOC1/GPNMB/LPL remain at the top of TREM2_LAM?
2. Do SPP1_Inflammatory and SPP1_Remodeling separate?
3. Does Inflammasome concentrate on NLRP3/PYCARD/CASP1/IL1B?

If these break down, **adjust λ** (not κ/ρ). HVG=True is recommended (gene set genes are automatically retained as a union; False greatly increases runtime).

---
#### Use Case 2: HSC subpopulation analysis (strong prior settings)
**Goal**: detect subtle lineage bias
**Reference**: Hu, Y. et al. Multiscale footprints reveal the organization of *cis*-regulatory elements. *Nature* **638**, 779-786 (2025). [DOI: 10.1038/s41586-024-08443-4](https://doi.org/10.1038/s41586-024-08443-4)
(mouse HSC aging, 14,640 cells. SCTransform normalization → SEACells pseudo-bulk → Spectra → z-score evaluation)

| Parameter | Value | Notes |
|:--|:--|:--|
| λ (lam) | **10** | 1000x the default. Extremely strong prior |
| δ (delta) | 0.001 | — |
| κ (kappa) | **0.00001** | Explicitly specified (not None) |
| ρ (rho) | **0.00001** | 1/100 of the default |
| L | Auto | — |
| use_cell_types | True | single cell type "HSC" only |
| HVG | **False** | all genes used |
| Epochs | **2,000** | — |

**Note**: HSCs show small cell-to-cell differences, so this design maximally respects the gene set prior.
It is excessive for cells with clear activation states (e.g. macrophages).

---
#### Use Case 3: Immune cell subtype analysis (standard settings)
**Goal**: identify immune cell programs across multiple cell types
**Reference**: Kunes, R.Z. et al. Supervised discovery of interpretable gene programs from single-cell data. *Nat. Biotechnol.* **42**, 1084-1095 (2024). [DOI: 10.1038/s41587-023-01940-3](https://doi.org/10.1038/s41587-023-01940-3)
(Spectra original paper, tumor-infiltrating leukocytes)

| Parameter | Value | Notes |
|:--|:--|:--|
| λ (lam) | **0.01** | original default |
| δ (delta) | 0.001 | — |
| κ (kappa) | None | — |
| ρ (rho) | 0.001 | — |
| L | Auto | — |
| use_cell_types | True | multiple cell types |
| HVG | True | — |
| Epochs | 10,000 | — |

---
#### Use Case 4: Perturb-seq (data-driven settings)
**Reference**: King et al. (isoform-specific perturb-seq)

| Parameter | Value | Notes |
|:--|:--|:--|
| λ (lam) | **0.1** | slightly data-driven |
| δ (delta) | 0.001 | — |
| κ (kappa) | None | — |
| ρ (rho) | 0.001 | — |
| use_cell_types | True | cell type = "unassigned" |
| HVG | True (2,000) | HVG count explicitly set |
| Epochs | **1,000** | — |

---
#### Interpreting λ
```
λ=0.001  ← maximally respects the gene set prior (prior-weighted)
λ=0.01   ← standard. Appropriate for curated gene sets
λ=0.1    ← more data-driven. For novel factor discovery
λ=0.5    ← almost entirely data-driven
λ=10     ← extreme prior (for detecting subtle differences, e.g. HSC)
```
**Lower λ** = factors stay closer to the gene sets / **higher λ** = factors stay closer to the data
""")

    # --- Parameter defaults based on preset ---
    is_mac_preset = (analysis_preset == "Macrophage activation analysis")
    _default_rho_enabled = not is_mac_preset  # Mac preset: rho=None (Bailey et al. 2024)
    _preset_suffix = "_mac" if is_mac_preset else "_std"  # preset-dependent widget keys

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        L_mode = st.radio("Factor number (L)", ["Auto (match gene sets)", "Auto (eigenvalue)", "Manual"], key="spectra_L_mode")
        if L_mode == "Manual":
            L_value = st.number_input("Number of factors", min_value=2, max_value=500, value=50, key="spectra_L")
        elif L_mode == "Auto (match gene sets)":
            L_value = None
            extra_novel = st.number_input("Extra novel factors per cell type", min_value=0, max_value=50, value=0,
                                          key="spectra_extra_novel",
                                          help="In Auto mode, each cell type is allocated number-of-gene-sets + 1 factors (novel=1). "
                                               "Increasing this adds extra novel factors, allowing discovery of new programs not covered by the gene sets.")
        else:
            L_value = None

    with col_p2:
        lam = st.number_input("Lambda (λ)", value=0.01, format="%g", key="spectra_lam",
                              help="Balance between expression reconstruction and graph prior. Lower = respects the gene set prior, higher = data-driven. "
                                   "Published: 0.01 (Bailey et al. 2024), 0.1 (README quickstart). Recommended range: 0.001-0.5. The most frequently tuned parameter.")
        delta = st.number_input("Delta (δ)", value=0.001, format="%g", key="spectra_delta",
                              help="Gene scaling bound. Nearly always fixed at 0.001 in published studies.")

    col_p3, col_p4 = st.columns(2)
    with col_p3:
        use_hvg = st.checkbox("Use highly variable genes", value=True, key="spectra_hvg",
                              help="Even with HVG=True, input gene set genes are automatically retained as a union (Spectra internal implementation). "
                                   "False uses all genes but greatly increases computation time.")
        num_epochs = st.number_input("Training epochs", min_value=100, max_value=100000, value=10000, step=1000, key="spectra_epochs")
        kappa = st.number_input("Kappa (κ)", value=None, format="%g", key="spectra_kappa",
                              help="Smoothness parameter. Almost always None (default) in published studies. Hu et al. 2025: 0.00001. Empty = None"
                                   + (" (Mac preset: None)" if is_mac_preset else ""))
    with col_p4:
        n_top_vals = st.number_input("Top marker genes per factor", min_value=10, max_value=200, value=50, key="spectra_top_vals")
        overlap_threshold = st.number_input("Overlap threshold for labeling", value=0.2, format="%g", key="spectra_overlap_th")
        rho_enabled = st.checkbox("Use Rho (ρ)", value=_default_rho_enabled, key=f"spectra_rho_enabled{_preset_suffix}",
                              help="Sparsity parameter. README default=0.001. Bailey et al. 2024: None, Hu et al. 2025: 0.00001"
                                   + (". Mac preset: None (estimated from data)" if is_mac_preset else ""))
        rho = st.number_input("Rho (ρ)", value=0.001, format="%g", key="spectra_rho",
                              disabled=not rho_enabled) if rho_enabled else None
        use_weights = st.checkbox("Use weights", value=True, key="spectra_use_weights",
                              help="Use edge weights (Hu et al. 2025: True)")

    # Random seed
    random_seed = st.number_input("Random seed", min_value=0, value=42, key="spectra_seed",
                                  help="Random seed for reproducibility. The same seed produces the same results.")

    # GPU option — disabled: the GPU version differs from the CPU version in parameter structure and optimization method, so results are not reproducible
    use_gpu = False

    run_spectra = st.button("🚀 Run Spectra", type="primary", key="spectra_run")

    if run_spectra:
        try:
            import torch
            import Spectra
            from tqdm import tqdm
            import random

            # Set random seeds for reproducibility
            # Note: torch is required because Spectra CPU is built on PyTorch
            # (nn.Module, nn.Parameter, torch.distributions.Normal for init)
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            random.seed(random_seed)

            # Compute L with extra novel factors if requested
            if L_mode == "Auto (match gene sets)" and extra_novel > 0:
                if use_cell_types:
                    L_value = {}
                    for key in gene_set_dict.keys():
                        n_gs = len(gene_set_dict[key]) if isinstance(gene_set_dict[key], dict) else 0
                        L_value[key] = n_gs + 1 + extra_novel
                    st.info(f"L per cell type (gene sets + 1 + {extra_novel} extra novel): {L_value}")
                else:
                    n_gs = len(gene_set_dict)
                    L_value = n_gs + 1 + extra_novel
                    st.info(f"L = {L_value} (gene sets: {n_gs} + 1 + {extra_novel} extra novel)")

            # Estimate L if needed
            if L_mode == "Auto (eigenvalue)":
                from Spectra import K_est as kst
                if use_cell_types and cell_type_key:
                    L_value = kst.estimate_L(adata, attribute=cell_type_key, highly_variable=use_hvg)
                else:
                    L_value = kst.estimate_L(adata, attribute=None, highly_variable=use_hvg)
                st.info(f"Estimated L = {L_value}")

            # Workaround: scipy sparse indexing fails with pandas Series
            # Convert boolean columns in adata.var to numpy arrays
            for col in adata.var.columns:
                if adata.var[col].dtype == bool:
                    adata.var[col] = adata.var[col].values

            spectra_kwargs = dict(
                adata=adata,
                gene_set_dictionary=gene_set_dict,
                L=L_value,
                use_highly_variable=use_hvg,
                cell_type_key=cell_type_key if use_cell_types else None,
                use_cell_types=use_cell_types,
                use_weights=use_weights,
                lam=lam,
                delta=delta,
                n_top_vals=n_top_vals,
                overlap_threshold=overlap_threshold,
                num_epochs=num_epochs
            )
            if kappa is not None:
                spectra_kwargs["kappa"] = kappa
            if rho is not None:
                spectra_kwargs["rho"] = rho

            # Progress bar: redirect tqdm to Streamlit
            progress_bar = st.progress(0, text="Running Spectra...")
            _original_tqdm = tqdm.__init__

            class StreamlitTqdm(tqdm):
                def __init__(self, *args, **kwargs):
                    kwargs['disable'] = False
                    super().__init__(*args, **kwargs)
                    self._st_total = self.total or 1

                def update(self, n=1):
                    super().update(n)
                    frac = min(self.n / self._st_total, 1.0)
                    progress_bar.progress(frac, text=f"Training: {self.n}/{self._st_total} epochs ({frac*100:.0f}%)")

            # Select CPU or GPU module
            if use_gpu:
                from Spectra import Spectra_gpu as _spectra_mod
                # The GPU version has no overlap_threshold
                spectra_kwargs.pop("overlap_threshold", None)
            else:
                import Spectra.Spectra as _spectra_mod

            # Monkey-patch tqdm in Spectra's module
            _orig_tqdm = _spectra_mod.tqdm
            _spectra_mod.tqdm = StreamlitTqdm

            try:
                model = _spectra_mod.est_spectra(**spectra_kwargs)
            finally:
                _spectra_mod.tqdm = _orig_tqdm
                progress_bar.progress(1.0, text="Training complete!")
                import time; time.sleep(1)
                progress_bar.empty()

            # The GPU version lacks the label_factors post-processing; replicate the CPU-equivalent steps
            if use_gpu and 'SPECTRA_overlap' not in adata.uns:
                from Spectra import Spectra_util
                from Spectra.Spectra import get_factor_celltypes

                # Flatten gene_set_dictionary (same as CPU est_spectra lines 1617-1626)
                gene_set_dictionary_flat = {}
                is_global = True
                for k, v in gene_set_dict.items():
                    if isinstance(v, dict):
                        for k2, v2 in v.items():
                            gene_set_dictionary_flat[k2] = v2
                        is_global = False
                    else:
                        gene_set_dictionary_flat[k] = v

                # Cell type specificity (CPU version lines 1631-1639)
                if not is_global and use_cell_types and cell_type_key:
                    celltype_dict = get_factor_celltypes(
                        adata, cell_type_key, cellscore=model.cell_scores
                    )
                    max_celltype = [
                        celltype_dict[x] for x in range(model.cell_scores.shape[1])
                    ]
                else:
                    max_celltype = ["global"] * (model.cell_scores.shape[1])

                # Compute overlap coefficients (CPU version lines 1641-1644)
                overlap_df = Spectra_util.label_marker_genes(
                    adata.uns["SPECTRA_markers"],
                    gene_set_dictionary_flat,
                    threshold=overlap_threshold,
                )

                # Column labels (CPU version lines 1648-1656)
                column_labels = []
                for i in range(len(model.cell_scores.T)):
                    column_labels.append(
                        str(i)
                        + "-X-"
                        + str(max_celltype[i])
                        + "-X-"
                        + str(list(overlap_df.index)[i])
                    )
                overlap_df.index = column_labels
                adata.uns["SPECTRA_overlap"] = overlap_df

            st.session_state.spectra_results_ready = True
            st.session_state.spectra_model = model
            st.success("✓ Spectra analysis completed!")

        except Exception as e:
            st.error(f"❌ Error running Spectra: {e}")
            import traceback
            st.code(traceback.format_exc())
            st.stop()

    # Check if results exist
    results_ready = st.session_state.get('spectra_results_ready', False)
    if not results_ready:
        if 'SPECTRA_cell_scores' in adata.obsm:
            results_ready = True
            st.session_state.spectra_results_ready = True

    if not results_ready:
        st.info("⬆️ Please run Spectra")
        st.stop()

    st.success("✓ Spectra results available")

    # ========================================
    # Step 4: Visualization
    # ========================================
    st.header("Step 4: Visualization")

    # Sidebar options
    st.sidebar.markdown("### Plot Options")
    plot_dpi = st.sidebar.number_input("DPI", min_value=72, max_value=600, value=150, key="spectra_dpi")
    dot_size = st.sidebar.number_input("Dot size", min_value=0.1, max_value=50.0, value=5.0, step=0.5, key="spectra_dot_size")
    dot_alpha = st.sidebar.slider("Dot opacity", min_value=0.1, max_value=1.0, value=0.7, step=0.05, key="spectra_dot_alpha")

    # Get results
    cell_scores = adata.obsm['SPECTRA_cell_scores']
    if issparse(cell_scores):
        cell_scores_dense = np.array(cell_scores.todense())
    else:
        cell_scores_dense = np.array(cell_scores)

    n_factors = cell_scores_dense.shape[1]

    # Factor labels
    factor_labels = []
    if 'SPECTRA_overlap' in adata.uns and adata.uns['SPECTRA_overlap'] is not None:
        overlap_df = adata.uns['SPECTRA_overlap']
        if isinstance(overlap_df, pd.DataFrame):
            for i in range(n_factors):
                if i < len(overlap_df):
                    row = overlap_df.iloc[i]
                    best_gs = row.idxmax() if row.max() > 0 else ""
                    best_val = row.max()
                    if best_val > overlap_threshold:
                        factor_labels.append(f"Factor {i}: {best_gs} ({best_val:.2f})")
                    else:
                        factor_labels.append(f"Factor {i} (novel)")
                else:
                    factor_labels.append(f"Factor {i}")
        else:
            factor_labels = [f"Factor {i}" for i in range(n_factors)]
    else:
        factor_labels = [f"Factor {i}" for i in range(n_factors)]

    # Factor IDs for download files (no spaces, parens, colons)
    import re
    factor_ids = []
    for i in range(n_factors):
        if i < len(factor_labels):
            label = factor_labels[i]
            if ": " in label:
                # "Factor 0: Lysosome (0.85)" -> "Factor_0_Lysosome"
                gs_name = label.split(": ")[1].split(" (")[0]
                gs_name = re.sub(r'[^A-Za-z0-9_]', '_', gs_name)
                factor_ids.append(f"Factor_{i}_{gs_name}")
            elif "(novel)" in label:
                factor_ids.append(f"Factor_{i}_novel")
            else:
                factor_ids.append(f"Factor_{i}")
        else:
            factor_ids.append(f"Factor_{i}")

    # Tabs
    viz_tab1, viz_tab2, viz_tab3, viz_tab4, viz_tab5, viz_tab6, viz_tab7 = st.tabs([
        "Factor Overview",
        "Cell Scores on Embedding",
        "Factor Correlation",
        "Marker Genes",
        "Gene Network",
        "Factor Validation",
        "Data Download"
    ])

    # --- Tab 1: Factor Overview (Dot Plot) ---
    with viz_tab1:
        st.subheader("Factor Cell Scores by Cell Type")

        if use_cell_types and cell_type_key and cell_type_key in adata.obs.columns:
            ct_col = adata.obs[cell_type_key].astype(str)
            ct_unique = sorted(ct_col.unique())

            # Calculate mean cell score and positive fraction per cell type per factor
            mean_scores = np.zeros((len(ct_unique), n_factors))
            pos_fractions = np.zeros((len(ct_unique), n_factors))

            for i, ct in enumerate(ct_unique):
                mask = (ct_col == ct).values
                ct_scores = cell_scores_dense[mask]
                mean_scores[i] = ct_scores.mean(axis=0)
                pos_fractions[i] = (ct_scores > 0.01).mean(axis=0)

            # Sort factors by max mean score (descending)
            factor_max_score = mean_scores.max(axis=0)
            sorted_factor_idx = np.argsort(-factor_max_score)
            mean_scores = mean_scores[:, sorted_factor_idx]
            pos_fractions = pos_fractions[:, sorted_factor_idx]

            # Normalize mean scores per factor for color
            max_scores = mean_scores.max(axis=0, keepdims=True)
            max_scores[max_scores == 0] = 1
            norm_scores = mean_scores / max_scores

            # Factor labels in sorted order
            sorted_labels = [factor_labels[fi] if fi < len(factor_labels) else f"F{fi}" for fi in sorted_factor_idx]

            # Plot
            fig_dot, ax_dot = plt.subplots(figsize=(max(12, n_factors * 0.3), max(4, len(ct_unique) * 0.4)), dpi=plot_dpi)

            for i in range(len(ct_unique)):
                for j in range(n_factors):
                    size = pos_fractions[i, j] * 200
                    color_val = norm_scores[i, j]
                    ax_dot.scatter(j, i, s=size, c=[[color_val, 0, 1 - color_val]],
                                   alpha=0.8, edgecolors='grey', linewidths=0.3)

            ax_dot.set_xticks(range(n_factors))
            ax_dot.set_xticklabels(sorted_labels, rotation=90, fontsize=6)
            ax_dot.set_yticks(range(len(ct_unique)))
            ax_dot.set_yticklabels(ct_unique, fontsize=8)
            ax_dot.set_xlabel("Factors (sorted by score)", fontsize=10)
            ax_dot.set_title("Factor cell scores (dot size = positive fraction, color = relative mean score)", fontsize=10)
            ax_dot.set_xlim(-0.5, n_factors - 0.5)
            ax_dot.set_ylim(-0.5, len(ct_unique) - 0.5)
            ax_dot.grid(True, alpha=0.2)

            plt.tight_layout()
            st.pyplot(fig_dot)
            plt.close(fig_dot)
        else:
            st.info("Cell type labels are required for the dot plot. Showing mean cell scores per factor instead.")
            mean_per_factor = cell_scores_dense.mean(axis=0)
            sorted_idx = np.argsort(-mean_per_factor)
            sorted_means = mean_per_factor[sorted_idx]
            sorted_labels_bar = [factor_labels[i] if i < len(factor_labels) else f"F{i}" for i in sorted_idx]
            fig_bar, ax_bar = plt.subplots(figsize=(max(10, n_factors * 0.3), 4), dpi=plot_dpi)
            ax_bar.bar(range(n_factors), sorted_means)
            ax_bar.set_xticks(range(n_factors))
            ax_bar.set_xticklabels(sorted_labels_bar, rotation=90, fontsize=6)
            ax_bar.set_xlabel("Factor (sorted by score)")
            ax_bar.set_ylabel("Mean cell score")
            ax_bar.set_title("Mean cell scores per factor")
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

    # --- Tab 2: Cell Scores on Embedding ---
    with viz_tab2:
        st.subheader("Cell Scores on Embedding")

        vis_keys = [k for k in obsm_keys if any(x in k.lower() for x in ['umap', 'tsne'])]
        if not vis_keys:
            vis_keys = obsm_keys

        if vis_keys:
            embedding_basis = st.selectbox("Embedding", vis_keys, key="spectra_emb")
            embedding = adata.obsm[embedding_basis]

            # Factor selection — sorted by mean cell score (descending)
            mean_scores = cell_scores_dense.mean(axis=0)
            factors_by_score = sorted(range(n_factors), key=lambda x: mean_scores[x], reverse=True)
            top_defaults = factors_by_score[:min(6, n_factors)]

            col_emb1, col_emb2 = st.columns(2)
            with col_emb1:
                selected_factors = st.multiselect(
                    "Select factors to display (sorted by mean score)",
                    factors_by_score,
                    default=top_defaults,
                    format_func=lambda x: f"{factor_labels[x]} (mean={mean_scores[x]:.4f})" if x < len(factor_labels) else f"Factor {x} (mean={mean_scores[x]:.4f})",
                    key="spectra_emb_factors"
                )
            with col_emb2:
                emb_ncols = st.number_input("Columns", min_value=1, max_value=6, value=3, key="spectra_emb_ncols")

            if selected_factors and st.button("📊 Plot cell scores", key="spectra_plot_emb"):
                n_plots = len(selected_factors)
                nrows = (n_plots + emb_ncols - 1) // emb_ncols
                fig_emb, axes_emb = plt.subplots(nrows, emb_ncols,
                                                  figsize=(4 * emb_ncols, 3.5 * nrows),
                                                  dpi=plot_dpi, squeeze=False)

                for idx, fi in enumerate(selected_factors):
                    r, c = divmod(idx, emb_ncols)
                    ax = axes_emb[r, c]
                    scores = cell_scores_dense[:, fi]

                    sc_plot = ax.scatter(
                        embedding[:, 0], embedding[:, 1],
                        c=scores, cmap='viridis', s=dot_size, alpha=dot_alpha,
                        rasterized=True, vmin=0
                    )
                    plt.colorbar(sc_plot, ax=ax, shrink=0.7)
                    label = factor_labels[fi] if fi < len(factor_labels) else f"Factor {fi}"
                    ax.set_title(label, fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])

                # Hide unused
                for idx in range(n_plots, nrows * emb_ncols):
                    r, c = divmod(idx, emb_ncols)
                    axes_emb[r, c].set_visible(False)

                plt.tight_layout()
                st.pyplot(fig_emb)
                plt.close(fig_emb)
        else:
            st.warning("No embedding found in the data")

    # --- Tab 3: Factor Correlation ---
    with viz_tab3:
        st.subheader("Factor-Factor Correlation")

        if st.button("📊 Plot correlation heatmap", key="spectra_plot_corr"):
            corr = np.corrcoef(cell_scores_dense.T)
            corr_df = pd.DataFrame(corr,
                                   index=[f"F{i}" for i in range(n_factors)],
                                   columns=[f"F{i}" for i in range(n_factors)])

            g_corr = sns.clustermap(corr_df, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                       xticklabels=True, yticklabels=True,
                       linewidths=0.1, method='average', metric='euclidean',
                       figsize=(max(8, n_factors * 0.15), max(7, n_factors * 0.15)),
                       cbar_kws={'shrink': 0.7, 'label': 'Pearson correlation'})
            g_corr.fig.suptitle("Factor-factor Pearson correlation (clustered)", fontsize=11, y=1.02)
            g_corr.ax_heatmap.tick_params(labelsize=5)
            g_corr.fig.set_dpi(plot_dpi)
            st.pyplot(g_corr.fig)
            plt.close(g_corr.fig)

    # --- Tab 4: Marker Genes ---
    with viz_tab4:
        st.subheader("Marker Genes per Factor")

        if 'SPECTRA_markers' in adata.uns:
            markers = adata.uns['SPECTRA_markers']

            if isinstance(markers, dict):
                selected_factor_markers = st.selectbox(
                    "Select factor",
                    list(markers.keys()),
                    key="spectra_marker_factor"
                )
                if selected_factor_markers and selected_factor_markers in markers:
                    marker_list = markers[selected_factor_markers]
                    if isinstance(marker_list, (list, np.ndarray)):
                        st.write(f"**Top marker genes ({len(marker_list)}):**")
                        st.write(", ".join(str(g) for g in marker_list))
                    elif isinstance(marker_list, pd.DataFrame):
                        st.dataframe(marker_list, width='stretch')

            elif isinstance(markers, pd.DataFrame):
                st.dataframe(markers, width='stretch')

            elif isinstance(markers, (list, np.ndarray)):
                # markers is a list of lists
                factor_idx = st.selectbox(
                    "Select factor",
                    list(range(len(markers))),
                    format_func=lambda x: factor_labels[x] if x < len(factor_labels) else f"Factor {x}",
                    key="spectra_marker_factor_idx"
                )
                if factor_idx is not None:
                    m = markers[factor_idx]
                    st.write(f"**Top marker genes ({len(m)}):**")
                    st.write(", ".join(str(g) for g in m))

        # Overlap coefficients
        if 'SPECTRA_overlap' in adata.uns and adata.uns['SPECTRA_overlap'] is not None:
            st.subheader("Overlap Coefficients (Factor vs Input Gene Sets)")
            overlap_df = adata.uns['SPECTRA_overlap']
            if isinstance(overlap_df, pd.DataFrame):
                try:
                    st.dataframe(overlap_df.style.background_gradient(cmap='YlOrRd', axis=None), width='stretch')
                except AttributeError:
                    st.dataframe(overlap_df, width='stretch')

    # --- Tab 5: Gene Network ---
    with viz_tab5:
        st.subheader("Gene-Gene Network")

        if 'SPECTRA_factors' in adata.uns and 'spectra_vocab' in adata.var.columns:
            factor_idx_net = st.selectbox(
                "Select factor",
                list(range(n_factors)),
                format_func=lambda x: factor_labels[x] if x < len(factor_labels) else f"Factor {x}",
                key="spectra_net_factor"
            )

            col_net1, col_net2 = st.columns(2)
            with col_net1:
                net_threshold = st.number_input("Edge threshold", min_value=0.05, max_value=0.5, value=0.2, step=0.05, key="spectra_net_thres")
            with col_net2:
                net_N = st.number_input("Max neighbor genes", min_value=10, max_value=200, value=50, key="spectra_net_N")

            # Cell type selection for graph (use_cell_types mode)
            model = st.session_state.get('spectra_model')
            graph_ct = "global"
            if model is not None and hasattr(model, 'use_cell_types') and model.use_cell_types:
                if hasattr(model.internal_model.eta, 'keys'):
                    ct_keys = [k for k in model.internal_model.eta.keys()]
                    graph_ct = st.selectbox("Cell type for graph", ct_keys, key="spectra_net_ct")

            if st.button("🔗 Generate network", key="spectra_gen_net"):
                try:
                    import Spectra

                    # Get gene-gene interaction matrix from model
                    if model is not None:
                        graph_mat = model.return_graph(ct=graph_ct) if model.use_cell_types else model.return_graph()
                    else:
                        st.error("Model not in session. Please re-run Spectra analysis.")
                        st.stop()

                    # Get marker genes for selected factor
                    markers = adata.uns.get('SPECTRA_markers')
                    if isinstance(markers, (list, np.ndarray)) and factor_idx_net < len(markers):
                        gene_set = list(markers[factor_idx_net])
                    elif isinstance(markers, dict):
                        keys = list(markers.keys())
                        if factor_idx_net < len(keys):
                            gene_set = list(markers[keys[factor_idx_net]])
                        else:
                            gene_set = []
                    else:
                        gene_set = []

                    if gene_set:
                        # Filter to genes in vocabulary
                        vocab = adata.var_names[adata.var["spectra_vocab"]].tolist()
                        gene_set_filtered = [g for g in gene_set if g in vocab]

                        if gene_set_filtered:
                            net = Spectra.graph_network(
                                adata, graph_mat, gene_set_filtered,
                                thres=net_threshold, N=net_N
                            )

                            # Save and display
                            net_path = os.path.join(spectra_temp_dir, "network.html")
                            net.save_graph(net_path)

                            with open(net_path, 'r') as f:
                                html_content = f.read()
                            _render_pyvis_inline(html_content, height=800)
                        else:
                            st.warning("No marker genes found in vocabulary")
                    else:
                        st.warning("No marker genes available for this factor")

                except Exception as e:
                    st.error(f"❌ Error generating network: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        else:
            st.info("Factor matrix or vocabulary not available")

    # --- Tab 6: Factor Validation (Z-score) ---
    with viz_tab6:
        st.subheader("Factor Validation (Z-score)")
        st.markdown("""
For each factor's marker genes, scores are computed against an expression-matched background
(using `sc.tl.score_genes`). The correlation with the Spectra cell score is also computed to assess factor validity.

- **Mean Z**: effect size (mean score / std score). Higher = clearer factor
- **Frac Sig**: fraction of individual cells whose z-score exceeds the threshold
- **Pearson r**: correlation between the Spectra cell score and the scanpy score. Higher = better agreement between model and data
""")

        if 'SPECTRA_markers' not in adata.uns:
            st.warning("SPECTRA_markers not found. Run Spectra first.")
        else:
            markers = adata.uns['SPECTRA_markers']
            col_zv1, col_zv2, col_zv3 = st.columns(3)
            with col_zv1:
                zv_ctrl_size = st.number_input("Background genes per bin", min_value=10, max_value=200,
                                               value=50, key="spectra_zv_ctrl")
            with col_zv2:
                zv_n_bins = st.number_input("Expression bins", min_value=5, max_value=50,
                                            value=25, key="spectra_zv_bins")
            with col_zv3:
                zv_threshold = st.number_input("Z-score threshold", min_value=1.0, max_value=5.0,
                                               value=1.96, step=0.1, key="spectra_zv_thresh")

            if st.button("🔬 Run Z-score Validation", type="primary", key="spectra_run_zscore"):
                progress_bar = st.progress(0, text="Computing z-scores...")

                def _zv_progress(i, total):
                    progress_bar.progress((i + 1) / total, text=f"Scoring factor {i+1}/{total}...")

                with st.spinner("Running validation..."):
                    results_df, per_cell_scores = compute_zscore_validation(
                        adata, markers, n_factors, cell_scores_dense,
                        ctrl_size=zv_ctrl_size, n_bins=zv_n_bins,
                        z_threshold=zv_threshold, progress_callback=_zv_progress
                    )
                progress_bar.empty()

                # Add labels and overlap info
                results_df['label'] = [factor_labels[i] if i < len(factor_labels) else f"Factor {i}"
                                       for i in results_df['factor']]
                results_df['is_novel'] = results_df['label'].str.contains('novel', case=False, na=False)

                # Overlap coefficient (max per factor)
                if 'SPECTRA_overlap' in adata.uns and isinstance(adata.uns['SPECTRA_overlap'], pd.DataFrame):
                    overlap_df = adata.uns['SPECTRA_overlap']
                    max_overlaps = []
                    for i in results_df['factor']:
                        if i < len(overlap_df):
                            max_overlaps.append(overlap_df.iloc[i].max())
                        else:
                            max_overlaps.append(np.nan)
                    results_df['max_overlap'] = max_overlaps
                else:
                    results_df['max_overlap'] = np.nan

                # Verdict
                verdicts = []
                for _, row in results_df.iterrows():
                    if row.get('verdict_note'):
                        verdicts.append(row['verdict_note'])
                    elif row['is_novel'] and row['mean_z'] > zv_threshold:
                        verdicts.append('Novel & significant')
                    elif row['is_novel']:
                        verdicts.append('Novel & not significant')
                    elif row['mean_z'] > zv_threshold:
                        verdicts.append('Known & validated')
                    else:
                        verdicts.append('Known & NOT validated')
                results_df['verdict'] = verdicts

                # Store in session state
                st.session_state['spectra_zscore_results'] = results_df
                st.session_state['spectra_zscore_percell'] = per_cell_scores
                adata.uns['SPECTRA_zscore_validation'] = results_df

            # Display results
            if 'spectra_zscore_results' in st.session_state:
                results_df = st.session_state['spectra_zscore_results']

                # Summary table
                st.markdown("### Summary")
                display_cols = ['factor', 'label', 'n_markers', 'max_overlap',
                                'mean_score', 'mean_z', 'frac_significant', 'pearson_r', 'verdict']
                display_df = results_df[[c for c in display_cols if c in results_df.columns]].copy()
                display_df = display_df.rename(columns={
                    'factor': 'Factor', 'label': 'Label', 'n_markers': 'N Markers',
                    'max_overlap': 'Max Overlap', 'mean_score': 'Mean Score',
                    'mean_z': 'Mean Z', 'frac_significant': 'Frac Sig',
                    'pearson_r': 'Pearson r', 'verdict': 'Verdict'
                })

                # Color the verdict column
                def _verdict_color(val):
                    if 'significant' in str(val).lower() and 'not' not in str(val).lower():
                        return 'background-color: #d4edda'
                    elif 'validated' in str(val).lower() and 'not' not in str(val).lower():
                        return 'background-color: #d4edda'
                    elif 'not' in str(val).lower():
                        return 'background-color: #f8d7da'
                    elif 'insufficient' in str(val).lower() or 'failed' in str(val).lower():
                        return 'background-color: #fff3cd'
                    return ''

                try:
                    styled = display_df.style.applymap(_verdict_color, subset=['Verdict'])
                    styled = styled.format({
                        'Max Overlap': '{:.3f}', 'Mean Score': '{:.4f}',
                        'Mean Z': '{:.2f}', 'Frac Sig': '{:.3f}', 'Pearson r': '{:.3f}'
                    }, na_rep='—')
                    st.dataframe(styled, width='stretch', height=min(400, 35 * len(display_df) + 38))
                except Exception:
                    st.dataframe(display_df, width='stretch')

                # Counts summary
                verdict_counts = results_df['verdict'].value_counts()
                cols_vc = st.columns(len(verdict_counts))
                for idx, (v, c) in enumerate(verdict_counts.items()):
                    with cols_vc[idx]:
                        st.metric(v, c)

                # Per-factor detail
                st.markdown("### Per-Factor Detail")
                valid_factors = results_df[results_df['verdict_note'] == '']['factor'].tolist()
                if valid_factors:
                    detail_factor = st.selectbox(
                        "Select factor",
                        valid_factors,
                        format_func=lambda x: factor_labels[x] if x < len(factor_labels) else f"Factor {x}",
                        key="spectra_zv_detail_factor"
                    )
                    per_cell_scores = st.session_state.get('spectra_zscore_percell')
                    if per_cell_scores is not None and detail_factor is not None:
                        scanpy_scores = per_cell_scores[:, detail_factor]
                        spectra_scores = cell_scores_dense[:, detail_factor]

                        col_d1, col_d2 = st.columns(2)
                        with col_d1:
                            fig_hist, ax_hist = plt.subplots(figsize=(5, 3.5), dpi=plot_dpi)
                            ax_hist.hist(scanpy_scores[~np.isnan(scanpy_scores)], bins=50, alpha=0.7, color='steelblue')
                            ax_hist.set_xlabel('scanpy score_genes score')
                            ax_hist.set_ylabel('Cells')
                            ax_hist.set_title(f'{factor_labels[detail_factor]}\nscanpy score distribution')
                            plt.tight_layout()
                            st.pyplot(fig_hist)
                            plt.close(fig_hist)

                        with col_d2:
                            from scipy.stats import pearsonr
                            mask = ~np.isnan(scanpy_scores)
                            r_val, p_val = pearsonr(spectra_scores[mask], scanpy_scores[mask])
                            fig_scatter, ax_scatter = plt.subplots(figsize=(5, 3.5), dpi=plot_dpi)
                            ax_scatter.scatter(spectra_scores[mask], scanpy_scores[mask],
                                             alpha=0.3, s=3, color='steelblue')
                            ax_scatter.set_xlabel('Spectra cell score')
                            ax_scatter.set_ylabel('scanpy score_genes')
                            ax_scatter.set_title(f'Pearson r = {r_val:.3f} (p = {p_val:.2e})')
                            plt.tight_layout()
                            st.pyplot(fig_scatter)
                            plt.close(fig_scatter)

    # --- Tab 7: Data Download ---
    with viz_tab7:
        st.subheader("Download Results")

        # Cell scores
        scores_df = pd.DataFrame(
            cell_scores_dense,
            index=adata.obs_names,
            columns=factor_ids
        )

        # Add cell type
        if cell_type_key and cell_type_key in adata.obs.columns:
            scores_df.insert(0, cell_type_key, adata.obs[cell_type_key].values)

        st.dataframe(scores_df.head(100), width='stretch')
        st.caption(f"Showing first 100 of {len(scores_df)} cells")

        tsv_scores = scores_df.T.to_csv(sep='\t')
        st.download_button("📥 Download cell scores (TSV)", tsv_scores, "spectra_cell_scores.tsv", "text/tab-separated-values")

        # Markers
        if 'SPECTRA_markers' in adata.uns:
            markers = adata.uns['SPECTRA_markers']
            if isinstance(markers, (list, np.ndarray)):
                markers_df = pd.DataFrame({factor_ids[i]: list(m) for i, m in enumerate(markers)})
                tsv_markers = markers_df.T.to_csv(sep='\t')
                st.download_button("📥 Download marker genes (TSV)", tsv_markers, "spectra_markers.tsv", "text/tab-separated-values")
                # GMT
                gmt_lines = []
                for i, m in enumerate(markers):
                    genes = [g for g in m if g and not pd.isna(g)]
                    gmt_lines.append('\t'.join([factor_ids[i], "Spectra"] + genes))
                gmt_str = '\n'.join(gmt_lines)
                st.download_button("📥 Download marker genes (GMT)", gmt_str, "spectra_markers.gmt", "text/tab-separated-values", key="dl_markers_gmt")
            elif isinstance(markers, pd.DataFrame):
                markers_df_renamed = markers.copy()
                markers_df_renamed.columns = [factor_ids[i] if i < len(factor_ids) else str(c) for i, c in enumerate(markers.columns)]
                tsv_markers = markers_df_renamed.T.to_csv(sep='\t')
                st.download_button("📥 Download marker genes (TSV)", tsv_markers, "spectra_markers.tsv", "text/tab-separated-values")
                # GMT
                gmt_lines = []
                for idx, col in enumerate(markers.columns):
                    genes = [g for g in markers[col].dropna() if g]
                    gmt_lines.append('\t'.join([factor_ids[idx] if idx < len(factor_ids) else str(col), "Spectra"] + genes))
                gmt_str = '\n'.join(gmt_lines)
                st.download_button("📥 Download marker genes (GMT)", gmt_str, "spectra_markers.gmt", "text/tab-separated-values", key="dl_markers_gmt")

        # Overlap
        if 'SPECTRA_overlap' in adata.uns and isinstance(adata.uns['SPECTRA_overlap'], pd.DataFrame):
            csv_overlap = adata.uns['SPECTRA_overlap'].to_csv()
            st.download_button("📥 Download overlap coefficients (CSV)", csv_overlap, "spectra_overlap.csv", "text/csv")

        # Z-score validation
        if 'SPECTRA_zscore_validation' in adata.uns:
            csv_zscore = adata.uns['SPECTRA_zscore_validation'].to_csv(index=False)
            st.download_button("📥 Download z-score validation (CSV)", csv_zscore, "spectra_zscore_validation.csv", "text/csv")

        # h5ad
        if st.button("💾 Save h5ad with Spectra results", key="spectra_save_h5ad"):
            out_path = os.path.join(spectra_temp_dir, "spectra_results.h5ad")
            with st.spinner("Saving h5ad..."):
                adata.write_h5ad(out_path)
            with open(out_path, "rb") as f:
                st.download_button("📥 Download h5ad", f.read(),
                                   f"spectra_{uploaded_h5ad.name}", "application/octet-stream",
                                   key="spectra_download_h5ad")

        server_save_file(
            default_name="spectra_results.h5ad",
            key_prefix="spc_save",
            write_fn=lambda p: adata.write_h5ad(p),
            last_dir_key="last_scrna_save",
        )

else:
    st.info("👆 Please upload an h5ad file")
    st.markdown("""
    ### Required data
    - **h5ad file**: log-normalized count matrix stored in `.X`
    - **Recommended preprocessing**: scran normalization → log1p transformation
    - **Recommended**: highly variable genes computed (`adata.var['highly_variable']`)
    - **Recommended**: UMAP embedding (for visualization)

    ### Using with SCALA
    1. Complete clustering in SCALA
    2. Export via `Save / Load` → `Export h5ad`
    3. Upload to this page
    4. Select gene sets (Built-in immunology or custom GMT)
    5. Set the cell type column and run Spectra
    """)
