"""
scFEA Postprocessing - Differential Metabolic Flux/Balance Analysis
Similar to compass_postprocess.py but adapted for scFEA output
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from io import BytesIO
import os
from helper_func import (server_file_tree_browser, ServerUploadedFile,
                         SCALA_PF_ROOT)

# Supermodule name mapping
SUPERMODULE_NAMES = {
    1: "Glycolysis + TCA cycle", 2: "Serine metabolism", 3: "Pentose phosphate pathway",
    4: "Fatty acids metabolism", 5: "Aspartate metabolism", 6: "Beta-alanine metabolism",
    7: "Propionyl-CoA metabolism", 8: "Glutamate metabolism", 9: "BCAA (Leu/Val/Ile)",
    10: "Urea cycle", 11: "Spermine metabolism", 12: "Transporters",
    13: "Hyaluronic acid synthesis", 14: "Glycogen synthesis", 15: "Glycosaminoglycan synthesis",
    16: "N-linked glycan synthesis", 17: "O-linked glycan synthesis", 18: "Sialic acid synthesis",
    19: "Glycan synthesis", 20: "Purine synthesis", 21: "Pyrimidine synthesis",
    22: "Steroid hormone synthesis"
}


@st.cache_data
def load_module_info():
    """Load scFEA module information"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, '..', 'scFEA', 'data', 'Human_M168_information.symbols.csv')
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0)
        return df
    return None


def get_module_annotation(module_name, module_info):
    """Get supermodule name for a module"""
    # Extract M_X from descriptive name like M_1_Glucose_to_G6P
    parts = module_name.split('_')
    if len(parts) >= 2:
        mid = parts[0] + '_' + parts[1]
    else:
        mid = module_name

    if module_info is not None and mid in module_info.index:
        sid = module_info.loc[mid, 'Supermodule_id']
        return SUPERMODULE_NAMES.get(int(sid), 'Unknown'), mid
    return 'Unknown', mid


def run_differential(scores, g1_cells, g2_cells, group1, group2):
    """Run differential analysis between two groups"""
    results = []
    for feature in scores.columns:
        g1_values = scores.loc[g1_cells, feature].values.astype(float)
        g2_values = scores.loc[g2_cells, feature].values.astype(float)

        if np.std(g1_values) == 0 and np.std(g2_values) == 0:
            continue

        try:
            stat, pval = mannwhitneyu(g2_values, g1_values, alternative='two-sided')
        except:
            continue

        pooled_std = np.sqrt(
            ((len(g2_values)-1)*np.std(g2_values, ddof=1)**2 +
             (len(g1_values)-1)*np.std(g1_values, ddof=1)**2) /
            (len(g2_values) + len(g1_values) - 2)
        )
        cohens_d = (np.mean(g2_values) - np.mean(g1_values)) / pooled_std if pooled_std > 0 else 0

        # Rank-biserial correlation from U statistic
        n1, n2 = len(g1_values), len(g2_values)
        rank_biserial = (2 * stat) / (n1 * n2) - 1

        mean_g1 = np.mean(g1_values)
        mean_g2 = np.mean(g2_values)
        mean_diff = mean_g2 - mean_g1

        results.append({
            'feature': feature,
            'pvalue': pval,
            'cohens_d': cohens_d,
            'rank_biserial': rank_biserial,
            'mean_diff': mean_diff,
            f'mean_{group1}': mean_g1,
            f'mean_{group2}': mean_g2
        })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df['padj'] = multipletests(results_df['pvalue'], method='fdr_bh')[1]
        results_df = results_df.sort_values('padj')
    return results_df


# ========================================
# Page config
# ========================================
st.set_page_config(page_title="scFEA Postprocess", page_icon="📊", layout="wide")

st.title("📊 scFEA Postprocessing")
st.markdown("""
Differential analysis tool for scFEA results

### Features
- **Flux analysis**: Between-group comparison of metabolic flux per module
- **Balance analysis**: Between-group comparison of metabolite accumulation/depletion
- **Wilcoxon rank-sum test + BH correction**
- **Effect size**: Choose between Cohen's d (parametric) or Rank-biserial correlation (non-parametric)
- **Supermodule aggregation**: Pathway-level analysis across 22 categories
""")

# ========================================
# Step 1: Load Data
# ========================================
st.header("Step 1: Load Data")

analysis_type = st.radio(
    "Analysis target",
    ["Flux (metabolic flux)", "Balance (metabolite accumulation/depletion)"],
    help="Flux: reaction rate per module, Balance: metabolite accumulation/depletion"
)
is_flux = analysis_type.startswith("Flux")

col1, col2 = st.columns(2)
with col1:
    data_file = st.file_uploader(
        "Flux TSV or Balance TSV",
        type=['tsv', 'csv', 'txt'],
        key="scfea_data",
        help="Flux/Balance TSV file output from scFEA analysis"
    )
    if data_file is None:
        _p = server_file_tree_browser(
            label="Or select from server",
            root_dir=SCALA_PF_ROOT, file_extensions=('.tsv', '.csv', '.txt'),
            key_prefix="sfp_data", multiple=False)
        if _p:
            data_file = ServerUploadedFile(_p)
with col2:
    metadata_file = st.file_uploader(
        "Cell metadata TSV",
        type=['tsv', 'csv', 'txt'],
        key="scfea_metadata",
        help="Cell metadata TSV file output from scFEA analysis. If not provided, groups will be inferred from column names"
    )
    if metadata_file is None:
        _p = server_file_tree_browser(
            label="Or select from server",
            root_dir=SCALA_PF_ROOT, file_extensions=('.tsv', '.csv', '.txt'),
            key_prefix="sfp_meta", multiple=False)
        if _p:
            metadata_file = ServerUploadedFile(_p)


def _read_table(f):
    """Read TSV or CSV based on file extension"""
    if f.name.endswith('.tsv') or f.name.endswith('.txt'):
        return pd.read_csv(f, sep='\t', index_col=0)
    else:
        return pd.read_csv(f, index_col=0)


if data_file:
    scores = _read_table(data_file)

    st.session_state.scfea_scores = scores
    st.session_state.scfea_is_flux = is_flux

    if metadata_file:
        cell_metadata = _read_table(metadata_file)
        st.session_state.scfea_meta_df = cell_metadata
    else:
        # Create dummy metadata from cell names
        cell_ids = scores.index.tolist()
        cell_metadata = pd.DataFrame({'cell_id': cell_ids}, index=cell_ids)
        # Try to infer groups
        for keyword_pair in [('CTRL', 'HFD'), ('WT', 'KO'), ('Control', 'Treatment')]:
            if any(keyword_pair[0] in str(c) for c in cell_ids) and any(keyword_pair[1] in str(c) for c in cell_ids):
                cell_metadata['group'] = [keyword_pair[0] if keyword_pair[0] in str(c) else keyword_pair[1] for c in cell_ids]
                break
        st.session_state.scfea_meta_df = cell_metadata

    feature_type = "modules" if is_flux else "metabolites"
    st.success(f"Data loaded: {scores.shape[0]} cells x {scores.shape[1]} {feature_type}")

# ========================================
# Step 2: Configure Analysis
# ========================================
if 'scfea_scores' in st.session_state:
    st.header("Step 2: Analysis Settings")

    scores = st.session_state.scfea_scores
    cell_metadata = st.session_state.scfea_meta_df
    is_flux = st.session_state.scfea_is_flux

    with st.expander("Data Preview"):
        st.write("**Cell metadata:**")
        st.dataframe(cell_metadata.head())
        st.write(f"**Scores (top 5 x 5):**")
        st.dataframe(scores.iloc[:5, :5])

    # Select group column
    st.subheader("Group Settings")

    group_col = st.selectbox(
        "Select group column",
        options=cell_metadata.columns.tolist(),
        index=cell_metadata.columns.tolist().index('cond') if 'cond' in cell_metadata.columns
              else (cell_metadata.columns.tolist().index('group') if 'group' in cell_metadata.columns else 0)
    )

    unique_groups = cell_metadata[group_col].unique().tolist()

    col1, col2 = st.columns(2)
    with col1:
        group1 = st.selectbox("Group 1 (Control)", options=unique_groups, index=0)
    with col2:
        group2 = st.selectbox("Group 2 (Treatment)", options=[g for g in unique_groups if g != group1], index=0)

    g1_cells = cell_metadata[cell_metadata[group_col] == group1].index.tolist()
    g2_cells = cell_metadata[cell_metadata[group_col] == group2].index.tolist()
    g1_cells = [c for c in g1_cells if c in scores.index]
    g2_cells = [c for c in g2_cells if c in scores.index]

    col1, col2 = st.columns(2)
    with col1:
        st.metric(f"{group1} cells", len(g1_cells))
    with col2:
        st.metric(f"{group2} cells", len(g2_cells))

    st.subheader("Analysis Parameters")

    # Effect size selector
    effect_size_method = st.radio(
        "Effect size",
        ["Cohen's d", "Rank-biserial correlation"],
        horizontal=True,
        help="Cohen's d: parametric (assumes normality). Rank-biserial: non-parametric (derived from Mann-Whitney U, range -1 to +1)",
        key="scfea_effect_method"
    )
    is_rank_biserial = (effect_size_method == "Rank-biserial correlation")
    effect_col = 'rank_biserial' if is_rank_biserial else 'cohens_d'
    effect_label = "Rank-biserial r" if is_rank_biserial else "Cohen's d"

    col1, col2 = st.columns(2)
    with col1:
        padj_threshold = st.number_input("Adjusted p-value threshold", min_value=0.001, max_value=0.1, value=0.05, step=0.01, key="scfea_padj")
    with col2:
        if is_rank_biserial:
            effect_threshold = st.number_input(f"{effect_label} threshold", min_value=0.0, max_value=1.0, value=0.3, step=0.05, key="scfea_effect_rb")
        else:
            effect_threshold = st.number_input(f"{effect_label} threshold", min_value=0.0, max_value=2.0, value=0.5, step=0.1, key="scfea_effect_cd")

    # ========================================
    # Step 3: Run Analysis
    # ========================================
    if st.button("Run Differential Analysis", type="primary"):
        with st.spinner("Running analysis..."):
            results_df = run_differential(scores, g1_cells, g2_cells, group1, group2)

        if len(results_df) > 0:

            # Add annotations
            module_info = load_module_info()
            if is_flux and module_info is not None:
                annot = results_df['feature'].apply(lambda x: get_module_annotation(x, module_info))
                results_df['supermodule'] = annot.apply(lambda x: x[0])
                results_df['module_id'] = annot.apply(lambda x: x[1])
                # Add reaction description
                descs = []
                for _, row in results_df.iterrows():
                    mid = row['module_id']
                    if mid in module_info.index:
                        cin = module_info.loc[mid, 'Compound_IN_name']
                        cout = module_info.loc[mid, 'Compound_OUT_name']
                        descs.append(f"{cin} -> {cout}")
                    else:
                        descs.append('')
                results_df['reaction'] = descs

            st.session_state.scfea_results = results_df
            st.session_state.scfea_group1 = group1
            st.session_state.scfea_group2 = group2
            st.success("Analysis complete")
        else:
            st.warning("No analysis results found")

    # ========================================
    # Step 4: Results
    # ========================================
    if 'scfea_results' in st.session_state:
        st.header("Step 4: Results")

        results_df = st.session_state.scfea_results
        group1 = st.session_state.scfea_group1
        group2 = st.session_state.scfea_group2
        is_flux = st.session_state.scfea_is_flux
        has_supermodule = 'supermodule' in results_df.columns

        # Add dynamic significance flags based on selected effect size
        results_df['effect_size'] = results_df[effect_col]
        results_df['significant'] = (results_df['padj'] < padj_threshold) & (np.abs(results_df['effect_size']) > effect_threshold)
        results_df['direction'] = np.where(results_df['effect_size'] > 0, f'Up in {group2}', f'Down in {group2}')

        sig_up = ((results_df['padj'] < padj_threshold) & (results_df['effect_size'] > effect_threshold)).sum()
        sig_down = ((results_df['padj'] < padj_threshold) & (results_df['effect_size'] < -effect_threshold)).sum()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total features", len(results_df))
        with col2:
            st.metric(f"Significant (padj<{padj_threshold})", (results_df['padj'] < padj_threshold).sum())
        with col3:
            st.metric(f"Up in {group2}", sig_up)
        with col4:
            st.metric(f"Down in {group2}", sig_down)

        # ========================================
        # Fragment functions
        # ========================================
        @st.fragment
        def render_volcano():
            fig, ax = plt.subplots(figsize=(10, 8))
            v_colors = np.where(
                (results_df['padj'] < padj_threshold) & (np.abs(results_df['effect_size']) > effect_threshold),
                np.where(results_df['effect_size'] > 0, 'red', 'blue'),
                'gray'
            )
            ax.scatter(results_df['effect_size'], -np.log10(results_df['padj']),
                       c=v_colors, alpha=0.6, s=30)
            ax.axhline(-np.log10(padj_threshold), color='red', linestyle='--', alpha=0.5)
            ax.axvline(effect_threshold, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(-effect_threshold, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel(f"{effect_label} ({group2} - {group1})", fontsize=12)
            ax.set_ylabel("-log10(adjusted p-value)", fontsize=12)
            feature_type_label = "Flux" if is_flux else "Balance"
            ax.set_title(f"scFEA {feature_type_label} Differential Analysis: {group2} vs {group1}", fontsize=14)

            # Label significant points
            sig_df = results_df[results_df['significant']].copy()
            for _, row in sig_df.iterrows():
                label = row['feature']
                if len(label) > 25:
                    label = label[:25] + '...'
                ax.annotate(label, (row['effect_size'], -np.log10(row['padj'])),
                           fontsize=7, alpha=0.8)

            legend_elements = [
                Patch(facecolor='red', alpha=0.6, label=f'Up in {group2}'),
                Patch(facecolor='blue', alpha=0.6, label=f'Down in {group2}'),
                Patch(facecolor='gray', alpha=0.6, label='Not significant')
            ]
            ax.legend(handles=legend_elements, loc='lower right')
            plt.tight_layout()
            st.pyplot(fig)
            # Download buttons
            dl1, dl2 = st.columns(2)
            with dl1:
                buf_png = BytesIO()
                fig.savefig(buf_png, format='png', dpi=150, bbox_inches='tight')
                buf_png.seek(0)
                st.download_button("Volcano Plot (PNG)", data=buf_png.getvalue(),
                                   file_name=f"scfea_volcano_{group2}_vs_{group1}.png",
                                   mime="image/png", key="volcano_main_png")
            with dl2:
                buf_pdf = BytesIO()
                fig.savefig(buf_pdf, format='pdf', bbox_inches='tight')
                buf_pdf.seek(0)
                st.download_button("Volcano Plot (PDF)", data=buf_pdf.getvalue(),
                                   file_name=f"scfea_volcano_{group2}_vs_{group1}.pdf",
                                   mime="application/pdf", key="volcano_main_pdf")
            plt.close()

        @st.fragment
        def render_top_table():
            st.subheader("Top Differential Features")
            display_cols = ['feature', 'effect_size', 'mean_diff', 'pvalue', 'padj']
            if has_supermodule:
                display_cols = ['feature', 'reaction', 'supermodule', 'effect_size', 'mean_diff', 'pvalue', 'padj']

            sub_tab1, sub_tab2 = st.tabs([f"Up in {group2}", f"Down in {group2}"])
            with sub_tab1:
                up_df = results_df[results_df['effect_size'] > 0].head(50).copy()
                up_df['effect_size'] = up_df['effect_size'].apply(lambda x: f"{x:.3f}")
                up_df['mean_diff'] = up_df['mean_diff'].apply(lambda x: f"{x:.3f}")
                up_df['pvalue'] = up_df['pvalue'].apply(lambda x: f"{x:.2e}")
                up_df['padj'] = up_df['padj'].apply(lambda x: f"{x:.2e}")
                show_cols = [c for c in display_cols if c in up_df.columns]
                st.dataframe(up_df[show_cols].rename(columns={'effect_size': effect_label}))
            with sub_tab2:
                down_df = results_df[results_df['effect_size'] < 0].head(50).copy()
                down_df['effect_size'] = down_df['effect_size'].apply(lambda x: f"{x:.3f}")
                down_df['mean_diff'] = down_df['mean_diff'].apply(lambda x: f"{x:.3f}")
                down_df['pvalue'] = down_df['pvalue'].apply(lambda x: f"{x:.2e}")
                down_df['padj'] = down_df['padj'].apply(lambda x: f"{x:.2e}")
                show_cols = [c for c in display_cols if c in down_df.columns]
                st.dataframe(down_df[show_cols].rename(columns={'effect_size': effect_label}))

        @st.fragment
        def render_bar_plot():
            if not has_supermodule:
                st.info("Supermodule annotations are only available for flux analysis")
                return
            st.subheader("Up/Down-regulated Modules per Supermodule")
            sig_data = results_df[
                (results_df['padj'] < padj_threshold) &
                (np.abs(results_df['effect_size']) > effect_threshold)
            ].copy()
            if len(sig_data) == 0:
                st.info("No significant modules found")
                return
            sig_data['dir'] = np.where(sig_data['effect_size'] > 0, 'Up', 'Down')
            direction_counts = sig_data.groupby(['supermodule', 'dir']).size().unstack(fill_value=0)
            direction_counts['total'] = direction_counts.sum(axis=1)
            direction_counts = direction_counts.sort_values('total', ascending=True)
            plot_data = direction_counts.drop(columns=['total'])

            fig, ax = plt.subplots(figsize=(10, max(6, len(plot_data) * 0.4)))
            y_pos = np.arange(len(plot_data))
            if 'Up' in plot_data.columns:
                ax.barh(y_pos, plot_data['Up'], 0.8, label=f'Up in {group2}', color='red', alpha=0.7)
            if 'Down' in plot_data.columns:
                ax.barh(y_pos, -plot_data['Down'], 0.8, label=f'Down in {group2}', color='blue', alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(plot_data.index, fontsize=9)
            ax.set_xlabel('Number of Modules')
            ax.set_title(f'Differential Modules per Supermodule\n{group2} vs {group1}')
            ax.axvline(0, color='black', linewidth=0.5)
            ax.legend(loc='lower right')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            with st.expander("Supermodule summary table"):
                st.dataframe(direction_counts.drop(columns=['total']).sort_values(
                    by=['Up', 'Down'] if 'Up' in direction_counts.columns else ['Down'],
                    ascending=False
                ))

        @st.fragment
        def render_dot_plot():
            if not has_supermodule:
                st.info("Supermodule annotations are only available for flux analysis")
                return
            st.subheader("Cross Pathway Dot Plot")
            st.caption(f"Plotting {effect_label} of each module by Supermodule")

            # Sort supermodules by mean effect size
            sm_mean = results_df.groupby('supermodule')['effect_size'].mean().sort_values()
            sorted_sms = sm_mean.index.tolist()

            fig, ax = plt.subplots(figsize=(12, max(6, len(sorted_sms) * 0.35)))
            sm_to_y = {s: i for i, s in enumerate(sorted_sms)}

            for _, row in results_df.iterrows():
                y = sm_to_y.get(row['supermodule'])
                if y is None:
                    continue
                is_sig = (row['padj'] < padj_threshold) and (abs(row['effect_size']) > effect_threshold)
                color = 'red' if row['effect_size'] > 0 else 'blue'
                alpha = 0.6 if is_sig else 0.2
                size = 50 if is_sig else 25
                ax.scatter(row['effect_size'], y, c=color, alpha=alpha, s=size,
                          edgecolors=color, linewidths=0.3)

            for y in range(len(sorted_sms)):
                ax.axhline(y, color='gray', linewidth=0.3, alpha=0.3)
            ax.axvline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)

            ax.set_yticks(range(len(sorted_sms)))
            ax.set_yticklabels(sorted_sms, fontsize=9)
            ax.set_xlabel(effect_label, fontsize=12)
            ax.set_title(f"Module-level Differential Flux\n{group2} vs {group1}", fontsize=12)

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                       markersize=6, alpha=0.3, label='insignificant'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='black',
                       markersize=8, alpha=0.8, label=f'BH-adjusted p-value < {padj_threshold}')
            ]
            ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.12),
                     ncol=2, frameon=False, fontsize=10)
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.12)
            st.pyplot(fig)
            plt.close()

            with st.expander("Cross-pathway summary"):
                sig_up_d = len(results_df[(results_df['significant']) & (results_df['effect_size'] > 0)])
                sig_down_d = len(results_df[(results_df['significant']) & (results_df['effect_size'] < 0)])
                st.write(f"**Significantly up-regulated:** {sig_up_d} modules")
                st.write(f"**Significantly down-regulated:** {sig_down_d} modules")

        @st.fragment
        def render_supermodule_volcano():
            if not has_supermodule:
                st.info("Supermodule annotations are only available for flux analysis")
                return
            st.subheader("Supermodule-specific Volcano Plot")

            available_sms = results_df['supermodule'].value_counts()
            available_sms = available_sms[available_sms >= 2].index.tolist()

            selected_sm = st.selectbox(
                "Select Supermodule",
                options=available_sms,
                index=0 if available_sms else None,
                key="scfea_sm_select"
            )

            if selected_sm:
                sm_data = results_df[results_df['supermodule'] == selected_sm]

                fig, ax = plt.subplots(figsize=(10, 8))
                sv_colors = np.where(
                    (sm_data['padj'] < padj_threshold) & (np.abs(sm_data['effect_size']) > effect_threshold),
                    np.where(sm_data['effect_size'] > 0, 'red', 'blue'),
                    'gray'
                )
                ax.scatter(sm_data['effect_size'], -np.log10(sm_data['padj']),
                           c=sv_colors, alpha=0.6, s=40)
                ax.axhline(-np.log10(padj_threshold), color='red', linestyle='--', alpha=0.5)
                ax.axvline(effect_threshold, color='gray', linestyle='--', alpha=0.5)
                ax.axvline(-effect_threshold, color='gray', linestyle='--', alpha=0.5)
                ax.set_xlabel(f"{effect_label} ({group2} - {group1})", fontsize=12)
                ax.set_ylabel("-log10(adjusted p-value)", fontsize=12)
                ax.set_title(f"{selected_sm}\n({len(sm_data)} modules)", fontsize=14)

                # Label all points (modules are few)
                for _, row in sm_data.iterrows():
                    label = row.get('reaction', row['feature'])
                    if len(str(label)) > 30:
                        label = str(label)[:30] + '...'
                    ax.annotate(label, (row['effect_size'], -np.log10(row['padj'])),
                               fontsize=8, alpha=0.8)

                legend_elements = [
                    Patch(facecolor='red', alpha=0.6, label=f'Up in {group2}'),
                    Patch(facecolor='blue', alpha=0.6, label=f'Down in {group2}'),
                    Patch(facecolor='gray', alpha=0.6, label='Not significant')
                ]
                ax.legend(handles=legend_elements, loc='lower right')
                plt.tight_layout()

                # Save before close for download
                fig_buf = BytesIO()
                fig.savefig(fig_buf, format='png', dpi=150, bbox_inches='tight')
                fig_buf.seek(0)
                fig_buf_pdf = BytesIO()
                fig.savefig(fig_buf_pdf, format='pdf', bbox_inches='tight')
                fig_buf_pdf.seek(0)
                st.pyplot(fig)
                plt.close()

                with st.expander(f"Module list for {selected_sm}"):
                    disp_cols = ['feature', 'reaction', 'effect_size', 'mean_diff', 'padj']
                    disp_cols = [c for c in disp_cols if c in sm_data.columns]
                    st.dataframe(sm_data[disp_cols].rename(columns={'effect_size': effect_label}).sort_values('padj'))

                # Downloads
                safe_name = selected_sm.replace('/', '_').replace(' ', '_')
                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    tsv_buf = BytesIO()
                    dl_cols = ['feature', 'reaction', 'effect_size', 'mean_diff', 'pvalue', 'padj']
                    dl_cols = [c for c in dl_cols if c in sm_data.columns]
                    sm_data[dl_cols].sort_values('padj').to_csv(tsv_buf, sep='\t', index=False)
                    tsv_buf.seek(0)
                    st.download_button(
                        label=f"TSV: {selected_sm}",
                        data=tsv_buf.getvalue(),
                        file_name=f"scfea_{safe_name}_{group2}_vs_{group1}.tsv",
                        mime="text/tab-separated-values", key="dl_sm_tsv"
                    )
                with dl2:
                    st.download_button(
                        label=f"PNG: {selected_sm}",
                        data=fig_buf.getvalue(),
                        file_name=f"scfea_{safe_name}_{group2}_vs_{group1}.png",
                        mime="image/png", key="dl_sm_png"
                    )
                with dl3:
                    st.download_button(
                        label=f"PDF: {selected_sm}",
                        data=fig_buf_pdf.getvalue(),
                        file_name=f"scfea_{safe_name}_{group2}_vs_{group1}.pdf",
                        mime="application/pdf", key="dl_sm_pdf"
                    )

        @st.fragment
        def render_download():
            st.subheader("Download")
            col1, col2 = st.columns(2)
            with col1:
                tsv_buf = BytesIO()
                results_df.to_csv(tsv_buf, sep='\t', index=False)
                tsv_buf.seek(0)
                st.download_button(
                    label="All Results (TSV)",
                    data=tsv_buf.getvalue(),
                    file_name=f"scfea_differential_{group2}_vs_{group1}.tsv",
                    mime="text/tab-separated-values", key="dl_all"
                )
            with col2:
                sig_buf = BytesIO()
                sig_only = results_df[results_df['significant']]
                sig_only.to_csv(sig_buf, sep='\t', index=False)
                sig_buf.seek(0)
                st.download_button(
                    label="Significant Only (TSV)",
                    data=sig_buf.getvalue(),
                    file_name=f"scfea_significant_{group2}_vs_{group1}.tsv",
                    mime="text/tab-separated-values", key="dl_sig"
                )

        @st.fragment
        def render_pathway_analysis():
            if not has_supermodule:
                st.info("Supermodule annotations are only available for flux analysis")
                return

            module_info = load_module_info()
            if module_info is None:
                st.warning("Module information not found")
                return

            st.subheader("Pathway-level Differential Analysis")
            st.caption("Aggregate modules within each Supermodule per cell, then run Wilcoxon test at the pathway level")

            pw_col1, pw_col2 = st.columns(2)
            with pw_col1:
                agg_method = st.radio("Aggregation method", ["mean", "median"], horizontal=True, key="scfea_pw_agg")
            with pw_col2:
                min_mods = st.number_input("Minimum number of modules", min_value=1, max_value=10, value=2, key="scfea_pw_min_mods")

            agg_func = np.mean if agg_method == "mean" else np.median

            # Map modules to supermodules
            module_to_sm = {}
            for feature in scores.columns:
                parts = feature.split('_')
                mid = parts[0] + '_' + parts[1] if len(parts) >= 2 else feature
                if mid in module_info.index:
                    sid = int(module_info.loc[mid, 'Supermodule_id'])
                    module_to_sm[feature] = SUPERMODULE_NAMES.get(sid, 'Unknown')

            # Group modules per supermodule
            sm_modules = {}
            for mod, sm in module_to_sm.items():
                sm_modules.setdefault(sm, []).append(mod)

            # Aggregate per supermodule per cell
            pathway_scores = {}
            n_mods = {}
            for sm, mods in sm_modules.items():
                valid_mods = [m for m in mods if m in scores.columns]
                if len(valid_mods) >= min_mods:
                    pathway_scores[sm] = agg_func(scores[valid_mods].values, axis=1)
                    n_mods[sm] = len(valid_mods)

            if len(pathway_scores) == 0:
                st.warning("No pathways meet the criteria")
                return

            pathway_df = pd.DataFrame(pathway_scores, index=scores.index)

            # Wilcoxon + effect size per pathway
            pw_results = []
            for pathway in pathway_df.columns:
                g1_v = pathway_df.loc[g1_cells, pathway].values.astype(float)
                g2_v = pathway_df.loc[g2_cells, pathway].values.astype(float)

                if np.std(g1_v) == 0 and np.std(g2_v) == 0:
                    continue
                try:
                    stat, pval = mannwhitneyu(g2_v, g1_v, alternative='two-sided')
                except:
                    continue

                pooled_std = np.sqrt(
                    ((len(g2_v)-1)*np.std(g2_v, ddof=1)**2 +
                     (len(g1_v)-1)*np.std(g1_v, ddof=1)**2) /
                    (len(g2_v) + len(g1_v) - 2)
                )
                cd = (np.mean(g2_v) - np.mean(g1_v)) / pooled_std if pooled_std > 0 else 0
                n1, n2 = len(g1_v), len(g2_v)
                rb = (2 * stat) / (n1 * n2) - 1
                es = rb if is_rank_biserial else cd

                pw_results.append({
                    'pathway': pathway,
                    'n_modules': n_mods[pathway],
                    'pvalue': pval,
                    'effect_size': es,
                    'mean_diff': np.mean(g2_v) - np.mean(g1_v),
                    f'mean_{group1}': np.mean(g1_v),
                    f'mean_{group2}': np.mean(g2_v),
                })

            if len(pw_results) == 0:
                st.warning("No analysis results found")
                return

            pw_df = pd.DataFrame(pw_results)
            pw_df['padj'] = multipletests(pw_df['pvalue'], method='fdr_bh')[1]
            pw_df = pw_df.sort_values('padj')
            pw_df['significant'] = (pw_df['padj'] < padj_threshold) & (np.abs(pw_df['effect_size']) > effect_threshold)

            # Summary
            sig_up_pw = ((pw_df['padj'] < padj_threshold) & (pw_df['effect_size'] > effect_threshold)).sum()
            sig_down_pw = ((pw_df['padj'] < padj_threshold) & (pw_df['effect_size'] < -effect_threshold)).sum()

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Total pathways", len(pw_df))
            with c2:
                st.metric(f"Up in {group2}", sig_up_pw)
            with c3:
                st.metric(f"Down in {group2}", sig_down_pw)

            # Volcano plot
            fig, ax = plt.subplots(figsize=(10, 8))
            pw_colors = np.where(
                pw_df['significant'],
                np.where(pw_df['effect_size'] > 0, 'red', 'blue'),
                'gray'
            )
            ax.scatter(pw_df['effect_size'], -np.log10(pw_df['padj']),
                       c=pw_colors, alpha=0.6, s=50)
            ax.axhline(-np.log10(padj_threshold), color='red', linestyle='--', alpha=0.5)
            ax.axvline(effect_threshold, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(-effect_threshold, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlabel(f"{effect_label} ({group2} - {group1})", fontsize=12)
            ax.set_ylabel("-log10(adjusted p-value)", fontsize=12)
            feature_type_label = "Flux" if is_flux else "Balance"
            ax.set_title(f"Pathway-level {feature_type_label} Analysis ({agg_method})\n{group2} vs {group1}", fontsize=14)

            # Label all points (22 supermodules at most)
            for _, row in pw_df.iterrows():
                label = row['pathway'][:35] + '...' if len(row['pathway']) > 35 else row['pathway']
                ax.annotate(label, (row['effect_size'], -np.log10(row['padj'])),
                           fontsize=7, alpha=0.8)

            legend_elements = [
                Patch(facecolor='red', alpha=0.6, label=f'Up in {group2}'),
                Patch(facecolor='blue', alpha=0.6, label=f'Down in {group2}'),
                Patch(facecolor='gray', alpha=0.6, label='Not significant')
            ]
            ax.legend(handles=legend_elements, loc='lower right')
            plt.tight_layout()
            st.pyplot(fig)
            # Download buttons for pathway volcano
            pw_dl1, pw_dl2 = st.columns(2)
            with pw_dl1:
                pw_png_buf = BytesIO()
                fig.savefig(pw_png_buf, format='png', dpi=150, bbox_inches='tight')
                pw_png_buf.seek(0)
                st.download_button("Pathway Volcano (PNG)", data=pw_png_buf.getvalue(),
                                   file_name=f"scfea_pathway_volcano_{group2}_vs_{group1}.png",
                                   mime="image/png", key="dl_pw_volcano_png")
            with pw_dl2:
                pw_pdf_buf = BytesIO()
                fig.savefig(pw_pdf_buf, format='pdf', bbox_inches='tight')
                pw_pdf_buf.seek(0)
                st.download_button("Pathway Volcano (PDF)", data=pw_pdf_buf.getvalue(),
                                   file_name=f"scfea_pathway_volcano_{group2}_vs_{group1}.pdf",
                                   mime="application/pdf", key="dl_pw_volcano_pdf")
            plt.close()

            # Results table
            with st.expander("Pathway results table", expanded=True):
                disp = pw_df[['pathway', 'n_modules', 'effect_size', 'mean_diff', 'pvalue', 'padj']].copy()
                disp['effect_size'] = disp['effect_size'].apply(lambda x: f"{x:.3f}")
                disp['mean_diff'] = disp['mean_diff'].apply(lambda x: f"{x:.3f}")
                disp['pvalue'] = disp['pvalue'].apply(lambda x: f"{x:.2e}")
                disp['padj'] = disp['padj'].apply(lambda x: f"{x:.2e}")
                st.dataframe(disp.rename(columns={'effect_size': effect_label}))

            # Download
            pw_tsv = BytesIO()
            pw_df.to_csv(pw_tsv, sep='\t', index=False)
            pw_tsv.seek(0)
            st.download_button(
                label="Pathway Results (TSV)",
                data=pw_tsv.getvalue(),
                file_name=f"scfea_pathway_{group2}_vs_{group1}.tsv",
                mime="text/tab-separated-values",
                key="dl_scfea_pathway"
            )

        # ========================================
        # Tabs
        # ========================================
        if has_supermodule:
            tab_names = ["Volcano Plot", "Top Features", "Bar Plot", "Dot Plot", "Supermodule Volcano", "Pathway Analysis", "Download"]
            t1, t2, t3, t4, t5, t6, t7 = st.tabs(tab_names)
            with t1:
                render_volcano()
            with t2:
                render_top_table()
            with t3:
                render_bar_plot()
            with t4:
                render_dot_plot()
            with t5:
                render_supermodule_volcano()
            with t6:
                render_pathway_analysis()
            with t7:
                render_download()
        else:
            tab_names = ["Volcano Plot", "Top Features", "Download"]
            t1, t2, t3 = st.tabs(tab_names)
            with t1:
                render_volcano()
            with t2:
                render_top_table()
            with t3:
                render_download()

        st.caption("""
        For detailed pathway information, see [Metabolic Atlas](https://metabolicatlas.org/).
        """)

else:
    st.info("Please upload a data file to begin")

# Footer
st.markdown("---")
st.markdown("""
**Reference:** Alghamdi, N., et al. (2021). A graph neural network model to estimate
cell-wise metabolic flux using single-cell RNA-seq data. Genome Research, 31(10), 1867-1884.
""")
