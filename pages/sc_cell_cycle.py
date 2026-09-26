"""
Cell Cycle Scoring
S/G2M phase scoring and regression for scRNA-seq data (h5ad)
"""

import streamlit as st
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helper_func import (check_species_index, load_h5ad_hybrid,
                          share_adata, server_h5ad_saver)

st.set_page_config(page_title="Cell Cycle Scoring", page_icon="🔄", layout="wide")
st.title("Cell Cycle Scoring")
st.caption("Perform S/G2M phase scoring and cell cycle effect regression.")

# Tirosh et al. 2016 cell cycle genes
S_GENES_HUMAN = [
    'MCM5', 'PCNA', 'TYMS', 'FEN1', 'MCM2', 'MCM4', 'RRM1', 'UNG',
    'GINS2', 'MCM6', 'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'MLF1IP',
    'HELLS', 'RFC2', 'RPA2', 'NASP', 'RAD51AP1', 'GMNN', 'WDR76',
    'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2', 'RAD51',
    'RRM2', 'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM',
    'CASP8AP2', 'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'BRIP1', 'E2F8',
]

G2M_GENES_HUMAN = [
    'HMGB2', 'CDK1', 'NUSAP1', 'UBE2C', 'BIRC5', 'TPX2', 'TOP2A',
    'NDC80', 'CKS2', 'NUF2', 'CKS1B', 'MKI67', 'TMPO', 'CENPF',
    'TACC3', 'FAM64A', 'SMC4', 'CCNB2', 'CKAP2L', 'CKAP2', 'AURKB',
    'BUB1', 'KIF11', 'ANP32E', 'TUBB4B', 'GTSE1', 'KIF20B', 'HJURP',
    'CDCA3', 'HN1', 'CDC20', 'TTK', 'CDC25C', 'KIF2C', 'RANGAP1',
    'NCAPD2', 'DLGAP5', 'CDCA2', 'CDCA8', 'ECT2', 'KIF23', 'HMMR',
    'AURKA', 'PSRC1', 'ANLN', 'LBR', 'CKAP5', 'CENPE', 'CTCF',
    'NEK2', 'G2E3', 'GAS2L3', 'CBX5', 'CENPA',
]


def to_mouse(gene_list):
    """Convert human gene symbols to mouse (Title case)"""
    return [g[0] + g[1:].lower() for g in gene_list]


# --- Session state ---
if 'cc_completed' not in st.session_state:
    st.session_state.cc_completed = False

# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="cc")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# Auto-detect species
species_idx = check_species_index(adata.var_names.tolist())
species_auto = "Human" if species_idx == 1 else "Mouse"

st.divider()

# ========================================
# Parameters
# ========================================
st.subheader("Parameters")

col1, col2 = st.columns(2)

with col1:
    species = st.selectbox(
        "Species",
        ["Human", "Mouse"],
        index=0 if species_auto == "Human" else 1,
        help=f"Auto-detected: {species_auto}",
    )

    if species == "Human":
        s_genes = S_GENES_HUMAN
        g2m_genes = G2M_GENES_HUMAN
    else:
        s_genes = to_mouse(S_GENES_HUMAN)
        g2m_genes = to_mouse(G2M_GENES_HUMAN)

    # Check gene overlap
    s_found = [g for g in s_genes if g in adata.var_names]
    g2m_found = [g for g in g2m_genes if g in adata.var_names]
    st.write(f"S phase genes: {len(s_found)}/{len(s_genes)} matched")
    st.write(f"G2M phase genes: {len(g2m_found)}/{len(g2m_genes)} matched")

with col2:
    do_regress = st.checkbox(
        "Regress out cell cycle effect",
        value=False,
        help="Remove S_Score and G2M_Score using sc.pp.regress_out. "
             "Expression values in adata.X will be replaced with corrected values."
    )

    if do_regress:
        regress_mode = st.radio(
            "Regression mode",
            ["S_Score + G2M_Score (remove both)",
             "CC.Difference only (remove phase difference only)"],
            help="CC.Difference mode preserves the cycling/non-cycling distinction"
        )

# ========================================
# Run scoring
# ========================================
st.divider()

if st.button("Run Cell Cycle Scoring", type="primary"):
    if len(s_found) < 5 or len(g2m_found) < 5:
        st.error("Too few matching genes. Please check the species selection.")
    else:
        adata_result = adata.copy()

        with st.spinner("Running scoring..."):
            sc.tl.score_genes_cell_cycle(
                adata_result,
                s_genes=s_found,
                g2m_genes=g2m_found,
            )

            if do_regress:
                st.text("Running regression...")
                if regress_mode.startswith("CC.Difference"):
                    adata_result.obs['CC_Difference'] = (
                        adata_result.obs['S_score'] - adata_result.obs['G2M_score']
                    )
                    sc.pp.regress_out(adata_result, ['CC_Difference'])
                else:
                    sc.pp.regress_out(adata_result, ['S_score', 'G2M_score'])

                # Rescale
                sc.pp.scale(adata_result)

        st.session_state.cc_adata = adata_result
        st.session_state.cc_completed = True
        share_adata(adata_result, source_name, "Cell Cycle Scoring")
        st.success("Cell Cycle Scoring complete")

# ========================================
# Results
# ========================================
if st.session_state.cc_completed and 'cc_adata' in st.session_state:
    adata_result = st.session_state.cc_adata

    st.divider()
    st.subheader("Results")

    # Phase distribution
    col_r1, col_r2 = st.columns(2)

    with col_r1:
        # Barplot of phase proportions
        phase_counts = adata_result.obs['phase'].value_counts()
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        colors = {'G1': '#2ca02c', 'S': '#1f77b4', 'G2M': '#d62728'}
        bars = ax1.bar(
            phase_counts.index,
            phase_counts.values,
            color=[colors.get(p, '#999999') for p in phase_counts.index],
        )
        ax1.set_ylabel('Cell count')
        ax1.set_title('Cell Cycle Phase Distribution')
        for bar, count in zip(bars, phase_counts.values):
            pct = count / adata_result.n_obs * 100
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col_r2:
        # S_score vs G2M_score scatter
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        phases = adata_result.obs['phase']
        for phase in ['G1', 'S', 'G2M']:
            mask = phases == phase
            ax2.scatter(
                adata_result.obs.loc[mask, 'S_score'],
                adata_result.obs.loc[mask, 'G2M_score'],
                label=phase, alpha=0.5, s=5,
                color=colors.get(phase, '#999999'),
            )
        ax2.set_xlabel('S score')
        ax2.set_ylabel('G2M score')
        ax2.set_title('S score vs G2M score')
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # UMAP colored by phase (if UMAP exists)
    if 'X_umap' in adata_result.obsm:
        st.subheader("UMAP")
        col_u1, col_u2, col_u3 = st.columns(3)

        with col_u1:
            fig3, ax3 = plt.subplots(figsize=(5, 4))
            sc.pl.umap(adata_result, color='phase', ax=ax3, show=False,
                        title='Phase', legend_loc='right margin')
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close()

        with col_u2:
            fig4, ax4 = plt.subplots(figsize=(5, 4))
            sc.pl.umap(adata_result, color='S_score', ax=ax4, show=False,
                        title='S score', cmap='RdBu_r')
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

        with col_u3:
            fig5, ax5 = plt.subplots(figsize=(5, 4))
            sc.pl.umap(adata_result, color='G2M_score', ax=ax5, show=False,
                        title='G2M score', cmap='RdBu_r')
            plt.tight_layout()
            st.pyplot(fig5)
            plt.close()

    # Stats table
    st.subheader("Phase Statistics")
    stats_df = pd.DataFrame({
        'Phase': phase_counts.index,
        'Count': phase_counts.values,
        'Percentage': (phase_counts.values / adata_result.n_obs * 100).round(2),
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # Download / Save
    st.divider()
    st.subheader("Download / Save")

    st.info("This result can be used in other apps via 'Use result from previous app'.")

    dl_tab1, dl_tab2, dl_tab3 = st.tabs([
        "Download to browser", "Save to server", "Cell Cycle info",
    ])

    with dl_tab1:
        if st.button("Prepare h5ad file", type="primary", key="cc_prep"):
            with st.spinner("Saving..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.h5ad') as tmp:
                    adata_result.write_h5ad(tmp.name)
                    tmp_path = tmp.name
                with open(tmp_path, 'rb') as f:
                    st.session_state['cc_h5ad_bytes'] = f.read()
                os.unlink(tmp_path)

        if 'cc_h5ad_bytes' in st.session_state:
            base = source_name.replace('.h5ad', '') if source_name else 'adata'
            st.download_button(
                label="Download h5ad",
                data=st.session_state['cc_h5ad_bytes'],
                file_name=f"{base}.cell_cycle.h5ad",
                mime="application/octet-stream",
            )

    with dl_tab2:
        base = source_name.replace('.h5ad', '') if source_name else 'adata'
        server_h5ad_saver(adata_result, f"{base}.cell_cycle.h5ad",
                          prefix="cc")

    with dl_tab3:
        cc_tsv = adata_result.obs[['phase', 'S_score', 'G2M_score']].to_csv(sep='\t')
        st.download_button(
            "Cell Cycle info (TSV)",
            cc_tsv,
            "cell_cycle_scores.tsv",
            "text/tab-separated-values",
        )
