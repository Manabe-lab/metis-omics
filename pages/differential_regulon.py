"""
Differential Regulon Activity (Wilcoxon)
Compares SCENIC AUC between 2 conditions and detects differential regulons per cell type.
- Cell-level Mann-Whitney U (rank-sum) test
- Pseudobulk Mann-Whitney U test (when a patient column is available)
- BH-FDR correction, log2FC of median, AUROC
"""

import os
import io
import tempfile
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import scanpy as sc
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import plotly.express as px
import plotly.graph_objects as go
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Differential Regulon", page_icon="🧬", layout="wide")
st.title("Differential Regulon Activity (Wilcoxon)")
st.caption(
    "Compares a SCENIC AUC matrix between 2 conditions (e.g. CTRL vs MI). "
    "Runs a Mann-Whitney U test per cell type and extracts regulons whose activity changed significantly."
)

# ============================================================
# Cached loaders
# ============================================================
@st.cache_data
def load_auc_data(file_contents, filename):
    return pd.read_csv(file_contents, sep='\t', index_col=0)


@st.cache_data
def load_metadata_tsv(file_contents, filename):
    return pd.read_csv(file_contents, sep='\t', index_col=0)


@st.cache_data
def load_metadata_h5ad(file_contents, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
        tmp.write(file_contents.getvalue())
        tmp_path = tmp.name
    try:
        adata = sc.read_h5ad(tmp_path)
        return adata.obs.copy()
    finally:
        os.unlink(tmp_path)


# ============================================================
# Core: Wilcoxon DRA
# ============================================================
def _auroc_from_u(u_stat, n1, n2):
    """Mann-Whitney U → AUROC ([0, 1]). 0.5 = no difference."""
    if n1 == 0 or n2 == 0:
        return np.nan
    return u_stat / (n1 * n2)


def _log2fc(med1, med2, pseudo=1e-9):
    """log2( (med2 + pseudo) / (med1 + pseudo) ); AUC is assumed to be in the [0, 1] range"""
    return float(np.log2((med2 + pseudo) / (med1 + pseudo)))


@st.cache_data(show_spinner=False)
def wilcoxon_celllevel(auc_df, metadata, celltype_col, condition_col,
                       group1, group2, min_cells=10):
    """
    Cell-level Mann-Whitney U test per regulon × cell type.
    If celltype_col is None, all cells are treated as a single group ("all").
    group2 vs group1 (group1 is the reference; log2FC = log2(group2/group1))

    Returns:
        results_df: test results per regulon × celltype
        diagnostic: per-celltype n_g1/n_g2/skipped info
    """
    common_cells = sorted(set(auc_df.columns) & set(metadata.index))
    auc = auc_df[common_cells]
    meta = metadata.loc[common_cells].copy()

    # If celltype_col is not specified, use a synthetic column so all cells form 1 group
    if celltype_col is None:
        meta['_synth_ct'] = 'all'
        ct_use = '_synth_ct'
    else:
        ct_use = celltype_col

    results = []
    diag = []
    celltypes = sorted(meta[ct_use].dropna().astype(str).unique())
    cond_str = meta[condition_col].astype(str)
    g1_str = str(group1).strip()
    g2_str = str(group2).strip()

    for ct in celltypes:
        ct_mask = meta[ct_use].astype(str) == ct
        cells_g1 = meta.index[ct_mask & (cond_str == g1_str)]
        cells_g2 = meta.index[ct_mask & (cond_str == g2_str)]
        n1, n2 = len(cells_g1), len(cells_g2)
        skipped = n1 < min_cells or n2 < min_cells
        diag.append({
            'celltype': ct,
            f'n_{g1_str}': n1,
            f'n_{g2_str}': n2,
            'skipped': skipped,
            'reason': (
                f'n_{g1_str} ({n1}) < min_cells ({min_cells})' if n1 < min_cells and n2 >= min_cells
                else f'n_{g2_str} ({n2}) < min_cells ({min_cells})' if n2 < min_cells and n1 >= min_cells
                else f'both < min_cells' if skipped
                else ''
            ),
        })
        if skipped:
            continue

        sub_g1 = auc[cells_g1]
        sub_g2 = auc[cells_g2]

        for regulon in auc.index:
            x1 = sub_g1.loc[regulon].values
            x2 = sub_g2.loc[regulon].values
            # mannwhitneyu errors out if all values are identical (constant)
            if np.all(x1 == x1[0]) and np.all(x2 == x2[0]) and x1[0] == x2[0]:
                p = 1.0
                u = n1 * n2 / 2
            else:
                try:
                    u, p = mannwhitneyu(x2, x1, alternative='two-sided')
                except ValueError:
                    p = 1.0
                    u = n1 * n2 / 2
            auroc = _auroc_from_u(u, n2, n1)  # x2 (group2) goes first → AUROC > 0.5 means group2 is higher
            log2fc = _log2fc(float(np.median(x1)), float(np.median(x2)))
            active_frac_g1 = float((x1 > 0).mean())
            active_frac_g2 = float((x2 > 0).mean())
            results.append({
                'regulon': regulon,
                'celltype': ct,
                'n_g1': n1,
                'n_g2': n2,
                'median_g1': float(np.median(x1)),
                'median_g2': float(np.median(x2)),
                'mean_g1': float(np.mean(x1)),
                'mean_g2': float(np.mean(x2)),
                'active_frac_g1': active_frac_g1,
                'active_frac_g2': active_frac_g2,
                'log2FC': log2fc,
                'AUROC': float(auroc),
                'pvalue': float(p),
            })

    df = pd.DataFrame(results)
    diag_df = pd.DataFrame(diag)
    if df.empty:
        return df, diag_df
    # FDR per cell type (recommended: multiple testing correction within each cell type)
    df['padj'] = np.nan
    for ct, idx in df.groupby('celltype').groups.items():
        sub_p = df.loc[idx, 'pvalue'].values
        _, padj, _, _ = multipletests(sub_p, method='fdr_bh')
        df.loc[idx, 'padj'] = padj
    return df, diag_df


@st.cache_data(show_spinner=False)
def wilcoxon_pseudobulk(auc_df, metadata, celltype_col, condition_col, patient_col,
                        group1, group2, min_patients=3):
    """
    Pseudobulk: average AUC per (patient, celltype, condition) → Wilcoxon at the patient level.
    If celltype_col is None, all cells are treated as a single group ("all").
    """
    common_cells = sorted(set(auc_df.columns) & set(metadata.index))
    auc = auc_df[common_cells].T  # cells × regulons
    meta = metadata.loc[common_cells].copy()

    if celltype_col is None:
        meta['_synth_ct'] = 'all'
        ct_use = '_synth_ct'
    else:
        ct_use = celltype_col

    g1_str = str(group1).strip()
    g2_str = str(group2).strip()

    # group label
    grp_key = meta[[patient_col, ct_use, condition_col]].astype(str).agg('||'.join, axis=1)
    auc = auc.copy()
    auc['_grp'] = grp_key.values
    pb = auc.groupby('_grp').mean()  # group × regulons (mean AUC)

    # parse back
    parsed = pd.DataFrame(
        [g.split('||') for g in pb.index],
        columns=[patient_col, ct_use, condition_col],
        index=pb.index,
    )
    pb_full = pd.concat([parsed, pb], axis=1)

    results = []
    diag = []
    celltypes = sorted(parsed[ct_use].unique())
    regulon_cols = pb.columns.tolist()

    for ct in celltypes:
        sub = pb_full[pb_full[ct_use] == ct]
        g1 = sub[sub[condition_col] == g1_str]
        g2 = sub[sub[condition_col] == g2_str]
        n1, n2 = len(g1), len(g2)
        skipped = n1 < min_patients or n2 < min_patients
        diag.append({
            'celltype': ct,
            f'n_patients_{g1_str}': n1,
            f'n_patients_{g2_str}': n2,
            'skipped': skipped,
            'reason': (
                f'n_patients_{g1_str} ({n1}) < min ({min_patients})' if n1 < min_patients and n2 >= min_patients
                else f'n_patients_{g2_str} ({n2}) < min ({min_patients})' if n2 < min_patients and n1 >= min_patients
                else f'both < min_patients' if skipped
                else ''
            ),
        })
        if skipped:
            continue

        for reg in regulon_cols:
            x1 = g1[reg].values.astype(float)
            x2 = g2[reg].values.astype(float)
            if np.all(x1 == x1[0]) and np.all(x2 == x2[0]) and x1[0] == x2[0]:
                p = 1.0
                u = n1 * n2 / 2
            else:
                try:
                    u, p = mannwhitneyu(x2, x1, alternative='two-sided')
                except ValueError:
                    p = 1.0
                    u = n1 * n2 / 2
            auroc = _auroc_from_u(u, n2, n1)
            log2fc = _log2fc(float(np.median(x1)), float(np.median(x2)))
            results.append({
                'regulon': reg,
                'celltype': ct,
                'n_patients_g1': n1,
                'n_patients_g2': n2,
                'median_g1_pb': float(np.median(x1)),
                'median_g2_pb': float(np.median(x2)),
                'log2FC_pb': log2fc,
                'AUROC_pb': float(auroc),
                'pvalue_pb': float(p),
            })

    df = pd.DataFrame(results)
    diag_df = pd.DataFrame(diag)
    if df.empty:
        return df, diag_df
    df['padj_pb'] = np.nan
    for ct, idx in df.groupby('celltype').groups.items():
        sub_p = df.loc[idx, 'pvalue_pb'].values
        _, padj, _, _ = multipletests(sub_p, method='fdr_bh')
        df.loc[idx, 'padj_pb'] = padj
    return df, diag_df


# ============================================================
# Session state
# ============================================================
for key, default in [
    ('dr_auc_original', None),
    ('dr_meta_original', None),
    ('dr_auc', None),
    ('dr_meta', None),
    ('dr_subset_active', False),
    ('dr_subset_filters', {}),
    ('dr_results_cell', None),
    ('dr_results_pb', None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# 1. Data Upload
# ============================================================
st.header("1. Data Upload")
col1, col2 = st.columns(2)

with col1:
    st.subheader("AUC Data (regulons × cells)")
    auc_file = st.file_uploader("Upload AUC_per_cell.txt (TSV)", type=['txt', 'tsv'], key='dr_auc_up')
    if auc_file is not None:
        try:
            loaded = load_auc_data(auc_file, auc_file.name)
            st.session_state.dr_auc_original = loaded
            st.session_state.dr_auc = loaded
            st.success(f"AUC: {loaded.shape[0]} regulons × {loaded.shape[1]} cells")
        except Exception as e:
            st.error(f"Error: {e}")

with col2:
    st.subheader("Metadata")
    meta_kind = st.radio("Source", ["meta.tsv", "h5ad"], horizontal=True, key='dr_meta_kind')
    if meta_kind == "meta.tsv":
        meta_file = st.file_uploader("Upload meta.tsv", type=['tsv', 'txt'], key='dr_meta_tsv')
        if meta_file is not None:
            try:
                loaded = load_metadata_tsv(meta_file, meta_file.name)
                st.session_state.dr_meta_original = loaded
                st.session_state.dr_meta = loaded
                st.success(f"Metadata: {loaded.shape[0]} cells × {loaded.shape[1]} columns")
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        h5ad_file = st.file_uploader("Upload h5ad", type=['h5ad'], key='dr_meta_h5ad')
        if h5ad_file is None:
            _server_h5ad = server_file_tree_browser(
                label="Or select an h5ad from the server (SCALA Personal Folders)",
                root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                key_prefix="dreg_h5ad", multiple=False)
            if _server_h5ad:
                h5ad_file = ServerUploadedFile(_server_h5ad)
        if h5ad_file is not None:
            try:
                loaded = load_metadata_h5ad(h5ad_file, h5ad_file.name)
                st.session_state.dr_meta_original = loaded
                st.session_state.dr_meta = loaded
                st.success(f"Metadata (from h5ad): {loaded.shape[0]} cells × {loaded.shape[1]} columns")
            except Exception as e:
                st.error(f"Error: {e}")

if st.session_state.dr_auc is None or st.session_state.dr_meta is None:
    st.info("Please upload both AUC data and metadata.")
    st.stop()

# ============================================================
# 2. Optional subset
# ============================================================
st.header("2. (Optional) Subset cells by metadata")
enable_subset = st.checkbox(
    "Enable subsetting",
    value=st.session_state.dr_subset_active,
    key='dr_subset_enable',
)
if enable_subset:
    meta_orig = st.session_state.dr_meta_original
    candidate_cols = [c for c in meta_orig.columns
                      if meta_orig[c].dtype == 'object'
                      or meta_orig[c].dtype.name == 'category'
                      or meta_orig[c].dtype == 'bool']
    if not candidate_cols:
        st.warning("No subsettable columns available.")
    else:
        filter_cols = st.multiselect(
            "Filter columns", candidate_cols,
            default=list(st.session_state.dr_subset_filters.keys()),
            key='dr_subset_cols',
        )
        new_filters = {}
        for col in filter_cols:
            uvals = sorted([str(v) for v in meta_orig[col].dropna().unique()])
            prev = st.session_state.dr_subset_filters.get(col, uvals)
            prev = [v for v in prev if v in uvals] or uvals
            sel = st.multiselect(f"Keep '{col}'", uvals, default=prev, key=f'dr_sub_{col}')
            new_filters[col] = sel

        mask = pd.Series(True, index=meta_orig.index)
        for col, vals in new_filters.items():
            mask &= meta_orig[col].astype(str).isin(vals)
        n_kept, n_total = int(mask.sum()), int(len(meta_orig))
        st.info(f"📊 After filtering: {n_kept} / {n_total} cells ({n_kept/n_total*100:.1f}%)")

        bcol = st.columns(2)
        with bcol[0]:
            if st.button("Apply subset", type='primary', key='dr_apply_sub'):
                if n_kept == 0:
                    st.error("0 cells. Please review the filters.")
                else:
                    meta_f = meta_orig.loc[mask].copy()
                    auc_orig = st.session_state.dr_auc_original
                    common = list(meta_f.index.intersection(auc_orig.columns))
                    if not common:
                        st.error("No cells in common with the AUC data.")
                    else:
                        st.session_state.dr_meta = meta_f.loc[common]
                        st.session_state.dr_auc = auc_orig[common]
                        st.session_state.dr_subset_active = True
                        st.session_state.dr_subset_filters = new_filters
                        st.session_state.dr_results_cell = None
                        st.session_state.dr_results_pb = None
                        st.success(f"✅ Subset to {len(common)} cells")
                        st.rerun()
        with bcol[1]:
            if st.button("Reset", key='dr_reset_sub'):
                st.session_state.dr_meta = st.session_state.dr_meta_original
                st.session_state.dr_auc = st.session_state.dr_auc_original
                st.session_state.dr_subset_active = False
                st.session_state.dr_subset_filters = {}
                st.session_state.dr_results_cell = None
                st.session_state.dr_results_pb = None
                st.rerun()
else:
    if st.session_state.dr_subset_active:
        st.session_state.dr_meta = st.session_state.dr_meta_original
        st.session_state.dr_auc = st.session_state.dr_auc_original
        st.session_state.dr_subset_active = False
        st.session_state.dr_subset_filters = {}

if st.session_state.dr_subset_active:
    st.markdown(
        f"🟢 **Subset applied** ({st.session_state.dr_meta.shape[0]} cells): "
        + ", ".join(f"{k}={v}" for k, v in st.session_state.dr_subset_filters.items())
    )
else:
    st.markdown(f"⚪ **Using full data** ({st.session_state.dr_meta.shape[0]} cells)")

# ============================================================
# 3. Column selection
# ============================================================
st.header("3. Column selection")
meta_now = st.session_state.dr_meta
cat_cols = [c for c in meta_now.columns
            if meta_now[c].dtype == 'object'
            or meta_now[c].dtype.name == 'category'
            or meta_now[c].dtype == 'bool']

if not cat_cols:
    st.error("No categorical columns found.")
    st.stop()

CT_NONE = '(none — compare all cells as a single group)'
c1, c2, c3 = st.columns(3)
with c1:
    celltype_col_sel = st.selectbox(
        "Cell type column (optional)",
        [CT_NONE] + cat_cols, key='dr_ct_col',
        help="If not selected, all cells are compared as a single group by condition",
    )
    celltype_col = None if celltype_col_sel == CT_NONE else celltype_col_sel
with c2:
    condition_col = st.selectbox(
        "Condition column (2-group comparison)",
        [c for c in cat_cols if c != celltype_col],
        key='dr_cond_col',
    )
with c3:
    patient_options = ['(none — no pseudobulk)'] + [
        c for c in cat_cols if c not in [celltype_col, condition_col]
    ]
    patient_col_sel = st.selectbox(
        "Patient/Sample column (optional, for pseudobulk)",
        patient_options, key='dr_pat_col',
    )
    patient_col = None if patient_col_sel.startswith('(none') else patient_col_sel

cond_vals = sorted(meta_now[condition_col].dropna().unique().astype(str).tolist())
if len(cond_vals) < 2:
    st.error(f"'{condition_col}' has fewer than 2 unique values.")
    st.stop()

g1col, g2col = st.columns(2)
with g1col:
    group1 = st.selectbox("Group 1 (reference)", cond_vals, index=0, key='dr_g1')
with g2col:
    group2 = st.selectbox(
        "Group 2 (comparison)",
        [v for v in cond_vals if v != group1],
        key='dr_g2',
    )

st.caption(f"Test direction: log2FC = log2(median[{group2}] / median[{group1}]). "
           f"AUROC > 0.5 means higher in {group2}.")

# Cell count summary
if celltype_col is not None:
    ct_table = (meta_now.groupby([celltype_col, condition_col])
                .size().unstack(fill_value=0))
else:
    ct_table = (meta_now.groupby(condition_col)
                .size().to_frame('n_cells').T)
ct_table = ct_table[[c for c in [group1, group2] if c in ct_table.columns]]
with st.expander("Cell count per (cell type × condition)", expanded=True):
    st.dataframe(ct_table)
    st.caption(f"Min cells per group can be adjusted in **Parameters** (default 10). "
               f"If a cell type doesn't meet min_cells, its results will be empty.")

# Parameters
with st.expander("Parameters", expanded=False):
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    with pcol1:
        min_cells = st.number_input("Min cells per group (cell-level)",
                                    min_value=3, max_value=500, value=10, key='dr_minc')
    with pcol2:
        min_patients = st.number_input("Min patients per group (pseudobulk)",
                                       min_value=2, max_value=20, value=3, key='dr_minp')
    with pcol3:
        padj_thr = st.number_input("padj threshold (volcano/top)",
                                   min_value=1e-10, max_value=1.0, value=0.05,
                                   format="%.4f", key='dr_padj')
    with pcol4:
        lfc_thr = st.number_input("|log2FC| threshold (volcano)",
                                  min_value=0.0, max_value=10.0, value=0.25, step=0.05,
                                  key='dr_lfc')

# ============================================================
# 4. Run analysis
# ============================================================
st.header("4. Run analysis")
run_btn = st.button("Run Wilcoxon", type='primary', key='dr_run')

if run_btn:
    with st.spinner("Computing cell-level Wilcoxon test..."):
        st.session_state.dr_results_cell = wilcoxon_celllevel(
            st.session_state.dr_auc, st.session_state.dr_meta,
            celltype_col, condition_col, group1, group2, int(min_cells),
        )
    if patient_col is not None:
        with st.spinner("Computing pseudobulk Wilcoxon test..."):
            st.session_state.dr_results_pb = wilcoxon_pseudobulk(
                st.session_state.dr_auc, st.session_state.dr_meta,
                celltype_col, condition_col, patient_col,
                group1, group2, int(min_patients),
            )
    else:
        st.session_state.dr_results_pb = None
    st.success("✅ Done")

# Unpack (df, diag) tuples
def _unpack(x):
    if x is None:
        return None, None
    if isinstance(x, tuple):
        return x
    return x, None  # backward compatibility

res_cell, diag_cell = _unpack(st.session_state.dr_results_cell)
res_pb, diag_pb = _unpack(st.session_state.dr_results_pb)

if res_cell is None:
    st.info("Click 'Run Wilcoxon' to start the calculation.")
    st.stop()

# Always show diagnostic
with st.expander("🔍 Diagnostic: per-celltype eligibility", expanded=res_cell.empty):
    if diag_cell is not None and not diag_cell.empty:
        st.markdown("**Cell-level**")
        st.dataframe(diag_cell, use_container_width=True)
    if diag_pb is not None and not diag_pb.empty:
        st.markdown("**Pseudobulk**")
        st.dataframe(diag_pb, use_container_width=True)

if res_cell.empty:
    st.error(
        "Cell-level results are empty. Check the skip reasons in the Diagnostic panel above.\n\n"
        f"Things to check:\n"
        f"- Do the labels Group1='{group1}' and Group2='{group2}' actually exist in the metadata?\n"
        f"- Is Min cells per group ({int(min_cells)}) set too high?\n"
        f"- Is the cell type column selection correct? (Too fine-grained clusters make each group small)\n"
        f"- Unique values in the metadata column: {sorted(meta_now[condition_col].dropna().astype(str).unique().tolist())[:20]}"
    )
    st.stop()

# Combined table (merge cell + pb)
if res_pb is not None and not res_pb.empty:
    combined = res_cell.merge(
        res_pb[['regulon', 'celltype', 'n_patients_g1', 'n_patients_g2',
                'median_g1_pb', 'median_g2_pb',
                'log2FC_pb', 'AUROC_pb', 'pvalue_pb', 'padj_pb']],
        on=['regulon', 'celltype'], how='left',
    )
else:
    combined = res_cell

# ============================================================
# 5. Results
# ============================================================
st.header("5. Results")

# Summary per cell type
sig_summary = (
    res_cell.assign(sig=lambda d: (d['padj'] < padj_thr) & (d['log2FC'].abs() > lfc_thr))
    .groupby('celltype')['sig'].sum().reset_index().rename(columns={'sig': 'n_significant'})
)
sig_summary['n_tested'] = res_cell.groupby('celltype').size().values
st.subheader("Significant regulon counts (cell-level)")
st.caption(f"Threshold: padj < {padj_thr}, |log2FC| > {lfc_thr}")
st.dataframe(sig_summary, use_container_width=True)

# --- Per-celltype plots ---
celltypes_with_results = sorted(res_cell['celltype'].unique())
sel_ct = st.selectbox("Cell type to inspect", celltypes_with_results, key='dr_sel_ct')

sub = res_cell[res_cell['celltype'] == sel_ct].copy()
sub['neg_log10_padj'] = -np.log10(sub['padj'].replace(0, np.nan)).fillna(
    -np.log10(sub['padj'][sub['padj'] > 0].min()) if (sub['padj'] > 0).any() else 10
)
sub['significant'] = (sub['padj'] < padj_thr) & (sub['log2FC'].abs() > lfc_thr)

def _build_volcano(df, x_col, padj_col, p_col, auroc_col, label,
                   sel_ct_, group1_, group2_, padj_thr_, lfc_thr_):
    d = df.copy()
    d['neg_log10_padj'] = -np.log10(d[padj_col].replace(0, np.nan)).fillna(
        -np.log10(d[padj_col][d[padj_col] > 0].min()) if (d[padj_col] > 0).any() else 10
    )
    d['significant'] = (d[padj_col] < padj_thr_) & (d[x_col].abs() > lfc_thr_)
    extra_hover = [c for c in ['active_frac_g1', 'active_frac_g2'] if c in d.columns]
    fig = px.scatter(
        d, x=x_col, y='neg_log10_padj',
        color='significant',
        hover_data=['regulon', p_col, padj_col, auroc_col] + extra_hover,
        color_discrete_map={True: '#d62728', False: '#cccccc'},
        title=f"{sel_ct_}: {group2_} vs {group1_} ({label})",
        labels={'neg_log10_padj': f'-log10({padj_col})',
                x_col: f'log2FC ({group2_}/{group1_})'},
    )
    fig.add_vline(x=lfc_thr_, line_dash='dash', line_color='gray')
    fig.add_vline(x=-lfc_thr_, line_dash='dash', line_color='gray')
    fig.add_hline(y=-np.log10(padj_thr_), line_dash='dash', line_color='gray')
    top_label = d[d['significant']].nlargest(15, 'neg_log10_padj')
    for _, row in top_label.iterrows():
        fig.add_annotation(x=row[x_col], y=row['neg_log10_padj'],
                           text=row['regulon'], showarrow=False, font=dict(size=9))
    return fig

# Tabs: Cell-level always, Pseudobulk if available
has_pb = res_pb is not None and not res_pb.empty
if has_pb:
    tab_cell, tab_pb = st.tabs(["Cell-level", "Pseudobulk"])
else:
    tab_cell = st.container()
    tab_pb = None

with tab_cell:
    st.subheader(f"Volcano plot (cell-level) — {sel_ct}")
    fig = _build_volcano(sub, 'log2FC', 'padj', 'pvalue', 'AUROC',
                         'cell-level', sel_ct, group1, group2, padj_thr, lfc_thr)
    st.plotly_chart(fig, use_container_width=True)

if has_pb:
    with tab_pb:
        sub_pb = res_pb[res_pb['celltype'] == sel_ct].copy()
        if sub_pb.empty:
            st.info(f"No pseudobulk result (cell type '{sel_ct}' was skipped due to insufficient patients)."
                    " Check the Diagnostic panel above.")
        else:
            st.subheader(f"Volcano plot (pseudobulk) — {sel_ct}")
            fig_pb = _build_volcano(sub_pb, 'log2FC_pb', 'padj_pb', 'pvalue_pb', 'AUROC_pb',
                                    'pseudobulk', sel_ct, group1, group2, padj_thr, lfc_thr)
            st.plotly_chart(fig_pb, use_container_width=True)
            n_sig_pb = int(((sub_pb['padj_pb'] < padj_thr) & (sub_pb['log2FC_pb'].abs() > lfc_thr)).sum())
            st.caption(f"Significant regulons (pseudobulk): {n_sig_pb} (padj_pb < {padj_thr}, "
                       f"|log2FC_pb| > {lfc_thr})")

# Top regulons bar
st.subheader(f"Top differential regulons — {sel_ct}")
top_n = st.slider("Top N", 5, 50, 20, key='dr_topn')
top_up = sub[(sub['significant']) & (sub['log2FC'] > 0)].nlargest(top_n, 'log2FC')
top_dn = sub[(sub['significant']) & (sub['log2FC'] < 0)].nsmallest(top_n, 'log2FC')
top_df = pd.concat([top_up, top_dn]).sort_values('log2FC')
if not top_df.empty:
    bar_h = max(300, 25 * len(top_df))
    bar_l, bar_r = st.columns(2)
    extra_hover_bar = [c for c in ['active_frac_g1', 'active_frac_g2'] if c in top_df.columns]
    with bar_l:
        fig_bar = px.bar(
            top_df, x='log2FC', y='regulon', orientation='h',
            color='log2FC', color_continuous_scale='RdBu_r', color_continuous_midpoint=0,
            hover_data=['padj', 'AUROC', 'n_g1', 'n_g2'] + extra_hover_bar,
            title=f"log2FC — {sel_ct}",
        )
        fig_bar.update_layout(height=bar_h)
        st.plotly_chart(fig_bar, use_container_width=True)
    with bar_r:
        # Same regulon order as left panel for visual alignment
        top_df_auroc = top_df.copy()
        top_df_auroc['AUROC_centered'] = top_df_auroc['AUROC'] - 0.5
        fig_auroc = px.bar(
            top_df_auroc, x='AUROC_centered', y='regulon', orientation='h',
            color='AUROC_centered', color_continuous_scale='RdBu_r',
            color_continuous_midpoint=0,
            hover_data=['AUROC', 'padj', 'log2FC', 'n_g1', 'n_g2'] + extra_hover_bar,
            title=f"AUROC − 0.5 — {sel_ct}",
            labels={'AUROC_centered': 'AUROC − 0.5'},
        )
        fig_auroc.update_layout(
            height=bar_h,
            yaxis=dict(categoryorder='array', categoryarray=top_df['regulon'].tolist()),
            xaxis=dict(range=[-0.5, 0.5]),
        )
        fig_auroc.add_vline(x=0, line_dash='dash', line_color='gray')
        st.plotly_chart(fig_auroc, use_container_width=True)
    st.caption(
        "Left: log2FC (median-based; prone to blowing up for sparse regulons) | "
        "Right: AUROC − 0.5 (rank-based; bounded ±0.5, a robust effect size)  \n"
        "**Interpreting AUROC − 0.5**: "
        "0 = no difference / ±0.1 = weak / ±0.2 or more = clear difference / "
        "±0.3 or more = strong / ±0.4 or more = near-complete separation (ON/OFF). "
        "Sign indicates direction: > 0 means higher in group2, < 0 means higher in group1.  \n"
        "Hover to also see **active_frac_g1 / active_frac_g2** (fraction of cells with AUC > 0, "
        "equivalent to Seurat's pct.1 / pct.2)."
    )

# ON/OFF candidates table
if 'active_frac_g1' in sub.columns:
    st.subheader(f"ON/OFF candidates — {sel_ct}")
    onoff = sub[
        (sub['padj'] < padj_thr)
        & ((sub['active_frac_g2'] - sub['active_frac_g1']).abs() > 0.2)
    ].copy()
    onoff['Δ_active_frac'] = onoff['active_frac_g2'] - onoff['active_frac_g1']
    onoff = onoff.reindex(onoff['Δ_active_frac'].abs().sort_values(ascending=False).index)
    if not onoff.empty:
        st.caption(
            f"Regulons where `|active_frac({group2}) − active_frac({group1})| > 0.2`, i.e. the fraction of "
            f"active cells changed substantially (candidate ON/OFF switches)."
        )
        st.dataframe(
            onoff[['regulon', 'active_frac_g1', 'active_frac_g2', 'Δ_active_frac',
                   'AUROC', 'log2FC', 'padj']].head(30),
            use_container_width=True,
        )
    else:
        st.caption("No regulon with Δ active_frac > 0.2 (no apparent ON/OFF switch for this cell type)")
else:
    st.info("No significant regulons. Try relaxing the thresholds.")

# Cross-celltype heatmap of top regulons
st.subheader("Heatmap: top differential regulons across cell types (log2FC)")
n_per_ct = st.slider("Top N per cell type (heatmap)", 3, 30, 10, key='dr_hm_n')
top_per_ct = []
for ct in celltypes_with_results:
    s = res_cell[(res_cell['celltype'] == ct) &
                 (res_cell['padj'] < padj_thr) &
                 (res_cell['log2FC'].abs() > lfc_thr)]
    if s.empty:
        continue
    s_top = s.reindex(s['log2FC'].abs().sort_values(ascending=False).index).head(n_per_ct)
    top_per_ct.append(s_top)

if top_per_ct:
    top_all = pd.concat(top_per_ct)
    union_regs = top_all['regulon'].unique()
    pivot = res_cell[res_cell['regulon'].isin(union_regs)].pivot(
        index='regulon', columns='celltype', values='log2FC',
    )
    fig_hm = px.imshow(
        pivot, color_continuous_scale='RdBu_r', color_continuous_midpoint=0,
        aspect='auto', labels=dict(color='log2FC'),
    )
    fig_hm.update_layout(height=max(400, 18 * len(pivot)))
    st.plotly_chart(fig_hm, use_container_width=True)
else:
    st.info("No significant regulons in any cell type.")

# ============================================================
# Δactive_frac heatmap (ON/OFF pattern visualization)
# ============================================================
if 'active_frac_g1' in res_cell.columns:
    st.subheader(f"Heatmap: Δactive_frac across cell types ({group2} − {group1})")
    st.caption(
        f"Per-celltype values of `active_frac_g2 − active_frac_g1`. "
        f"Visualizes **ON/OFF switches / large proportion changes** that log2FC alone can miss. "
        f"Red = higher active-cell fraction in {group2}, blue = lower."
    )

    afhm_col1, afhm_col2 = st.columns([1, 1])
    with afhm_col1:
        afrac_min_delta = st.slider(
            "Min |Δactive_frac| (per cell type)",
            0.05, 0.50, 0.10, 0.05, key='dr_afrac_thr',
            help="Include regulons with |Δafrac| at or above this threshold",
        )
    with afhm_col2:
        afrac_top_n = st.slider(
            "Top N per cell type (Δafrac heatmap)",
            3, 30, 10, key='dr_afrac_n',
        )

    res_cell_af = res_cell.copy()
    res_cell_af['Δafrac'] = res_cell_af['active_frac_g2'] - res_cell_af['active_frac_g1']

    top_af_per_ct = []
    for ct in celltypes_with_results:
        s = res_cell_af[(res_cell_af['celltype'] == ct) &
                        (res_cell_af['padj'] < padj_thr) &
                        (res_cell_af['Δafrac'].abs() > afrac_min_delta)]
        if s.empty:
            continue
        s_top = s.reindex(s['Δafrac'].abs().sort_values(ascending=False).index).head(afrac_top_n)
        top_af_per_ct.append(s_top)

    if top_af_per_ct:
        top_af_all = pd.concat(top_af_per_ct)
        union_regs_af = top_af_all['regulon'].unique()
        pivot_af = res_cell_af[res_cell_af['regulon'].isin(union_regs_af)].pivot(
            index='regulon', columns='celltype', values='Δafrac',
        )
        # Sort regulons by max |Δafrac| across cell types (descending)
        sort_key = pivot_af.abs().max(axis=1).sort_values(ascending=False)
        pivot_af = pivot_af.reindex(sort_key.index)

        # Auto color range: clip to ±max observed (capped at ±0.5)
        max_abs = min(0.5, float(pivot_af.abs().max().max()))
        max_abs = max(max_abs, 0.1)  # Range of at least ±0.1
        fig_af = px.imshow(
            pivot_af, color_continuous_scale='RdBu_r', color_continuous_midpoint=0,
            zmin=-max_abs, zmax=max_abs,
            aspect='auto', labels=dict(color='Δactive_frac'),
        )
        fig_af.update_layout(height=max(400, 18 * len(pivot_af)))
        st.plotly_chart(fig_af, use_container_width=True)
        st.caption(f"Color range: ±{max_abs:.2f} (auto-scaled to the observed maximum absolute value)")

        # Companion: paired active_frac table for top regulons
        with st.expander("Active fraction table (g1 / g2 / Δ) for these regulons"):
            tbl = res_cell_af[res_cell_af['regulon'].isin(union_regs_af)][
                ['regulon', 'celltype', 'active_frac_g1', 'active_frac_g2', 'Δafrac',
                 'AUROC', 'log2FC', 'padj']
            ].copy()
            tbl = tbl.sort_values(['regulon', 'celltype'])
            st.dataframe(tbl, use_container_width=True)
    else:
        st.info(f"No significant regulon meets |Δactive_frac| > {afrac_min_delta}. Try relaxing the threshold.")

# Pseudobulk concordance
if res_pb is not None and not res_pb.empty:
    st.subheader("Cell-level vs Pseudobulk concordance")
    sub_merge = combined[combined['celltype'] == sel_ct].dropna(subset=['log2FC_pb'])
    if not sub_merge.empty:
        sub_merge['both_sig'] = (
            (sub_merge['padj'] < padj_thr) & (sub_merge['padj_pb'] < padj_thr) &
            (sub_merge['log2FC'].abs() > lfc_thr) & (sub_merge['log2FC_pb'].abs() > lfc_thr)
        )
        fig_sc = px.scatter(
            sub_merge, x='log2FC', y='log2FC_pb', color='both_sig',
            hover_data=['regulon', 'padj', 'padj_pb'],
            color_discrete_map={True: '#d62728', False: '#cccccc'},
            title=f"{sel_ct}: log2FC concordance (cell-level vs pseudobulk)",
        )
        fig_sc.add_shape(type='line', x0=-2, x1=2, y0=-2, y1=2,
                        line=dict(color='gray', dash='dash'))
        st.plotly_chart(fig_sc, use_container_width=True)
        n_both = int(sub_merge['both_sig'].sum())
        st.caption(f"Significant in both (padj < {padj_thr}, |log2FC| > {lfc_thr}): "
                   f"{n_both} regulons → the most reliable candidates")

# ============================================================
# 6. Download (single ZIP with everything)
# ============================================================
st.header("6. Download results")

import zipfile

def _safe_name(s):
    """Replace characters not allowed in file names with _"""
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(s))

zip_buf = io.BytesIO()
with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
    # Combined (whole)
    zf.writestr(f"combined.csv", combined.to_csv(index=False))
    # Cell-level (whole + per-celltype)
    zf.writestr(f"cell_level/_all.csv", res_cell.to_csv(index=False))
    for ct, sub_ct in res_cell.groupby('celltype'):
        zf.writestr(f"cell_level/{_safe_name(ct)}.csv",
                    sub_ct.to_csv(index=False))
    # Pseudobulk (if available)
    if res_pb is not None and not res_pb.empty:
        zf.writestr(f"pseudobulk/_all.csv", res_pb.to_csv(index=False))
        for ct, sub_ct in res_pb.groupby('celltype'):
            zf.writestr(f"pseudobulk/{_safe_name(ct)}.csv",
                        sub_ct.to_csv(index=False))
    # Diagnostic
    if diag_cell is not None and not diag_cell.empty:
        zf.writestr("diagnostic_cell.csv", diag_cell.to_csv(index=False))
    if diag_pb is not None and not diag_pb.empty:
        zf.writestr("diagnostic_pseudobulk.csv", diag_pb.to_csv(index=False))
    # README
    readme = (
        f"DRA results: {group2} vs {group1}\n"
        f"  Cell type column: {celltype_col or '(none — all cells)'}\n"
        f"  Patient column:   {patient_col or '(none)'}\n"
        f"  Min cells:        {int(min_cells)}\n"
        f"  Min patients:     {int(min_patients)}\n"
        f"  padj threshold:   {padj_thr}\n"
        f"  |log2FC| threshold: {lfc_thr}\n\n"
        f"Files:\n"
        f"  combined.csv          - cell-level + pseudobulk merged\n"
        f"  cell_level/_all.csv   - all cell types (cell-level)\n"
        f"  cell_level/<CT>.csv   - per cell type\n"
        f"  pseudobulk/...        - same structure (if patient column was set)\n"
        f"  diagnostic_*.csv      - per-celltype skip reasons\n"
    )
    zf.writestr("README.txt", readme)

st.download_button(
    "📦 Download all results (ZIP)",
    data=zip_buf.getvalue(),
    file_name=f"DRA_{group2}_vs_{group1}.zip",
    mime='application/zip',
    type='primary',
    key='dl_zip',
)
st.caption(
    f"Includes: combined.csv / cell_level/_all.csv + per-celltype / "
    + ("pseudobulk/_all.csv + per-celltype / " if (res_pb is not None and not res_pb.empty) else "")
    + "diagnostic_*.csv / README.txt"
)

with st.expander("Full results table preview"):
    st.dataframe(combined.head(200), use_container_width=True)
    st.caption(f"Total rows: {len(combined)}")
