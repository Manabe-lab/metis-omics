"""
CINEMA-OT Perturbation Analysis
Causal inference of single-cell perturbation effects using optimal transport (pertpy)
Dong et al., Nature Methods 2023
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
from helper_func import load_h5ad_hybrid, share_adata

st.set_page_config(page_title="CINEMA-OT", page_icon="🎬", layout="wide")
st.title("CINEMA-OT Perturbation Analysis")
st.caption("ICA + Optimal Transport causal perturbation effect estimation "
           "(Dong et al., Nat Methods 2023)")

# Check pertpy (cached to avoid slow reimport of JAX ecosystem)
@st.cache_resource
def _load_pertpy():
    """Import pertpy and create Cinemaot instance (cached across reruns)."""
    import pertpy as pt
    return pt, pt.tl.Cinemaot()

try:
    pt, cot = _load_pertpy()
    PERTPY_AVAILABLE = True
except ImportError as e:
    PERTPY_AVAILABLE = False
    _pertpy_err = str(e)
except Exception as e:
    PERTPY_AVAILABLE = False
    _pertpy_err = f"{type(e).__name__}: {e}"

if not PERTPY_AVAILABLE:
    st.error(f"Failed to load pertpy: {_pertpy_err}")
    st.info("Please run `pip install pertpy`.")
    st.stop()

# --- Session state ---
if 'cinema_completed' not in st.session_state:
    st.session_state.cinema_completed = False

# --- File load ---
adata, source_name = load_h5ad_hybrid(prefix="cinema")
if adata is None:
    st.info("Please select an h5ad file.")
    st.stop()

st.success(f"Loaded: {adata.n_obs} cells, {adata.n_vars} genes")

# Show data info
col_info1, col_info2 = st.columns(2)
with col_info1:
    has_pca = 'X_pca' in adata.obsm
    st.write(f"**PCA:** {'Available' if has_pca else 'Not found (will be computed automatically)'}")
    if has_pca:
        st.caption(f"X_pca: {adata.obsm['X_pca'].shape[1]} dims")
with col_info2:
    has_raw = adata.raw is not None
    st.write(f"**Raw counts:** {'Available' if has_raw else 'Not found'}")

st.divider()

# ========================================
# Parameters
# ========================================
st.subheader("Parameters")

# Analysis mode tabs
tab_standard, tab_weighted, tab_synergy = st.tabs([
    "Standard (supervised)", "Weighted (unsupervised)", "Synergy (combinatorial)",
])

# --- Common parameters ---
obs_cols = adata.obs.columns.tolist()
cat_cols = [c for c in obs_cols
            if adata.obs[c].dtype.name == 'category'
            or adata.obs[c].nunique() < 100]


def _common_params(prefix):
    """Render common parameter widgets. Returns dict of params."""
    col1, col2 = st.columns(2)

    with col1:
        pert_key = st.selectbox(
            "Perturbation column",
            cat_cols if cat_cols else obs_cols,
            help="Column indicating treatment condition (e.g., treatment, perturbation)",
            key=f'{prefix}_pert_key',
        )

        if pert_key:
            conditions = sorted(adata.obs[pert_key].unique().tolist())
            control = st.selectbox(
                "Control condition",
                conditions,
                help="Control/baseline condition",
                key=f'{prefix}_control',
            )
            # If more than 2 conditions, let user pick treatment
            non_control = [c for c in conditions if c != control]
            if len(non_control) > 1:
                treatment = st.selectbox(
                    "Treatment condition",
                    ["(All non-control)"] + non_control,
                    help="Treatment condition to compare. You can select one if multiple exist.",
                    key=f'{prefix}_treatment',
                )
            else:
                treatment = None
        else:
            control = None
            treatment = None

    with col2:
        # use_rep
        obsm_keys = [k for k in adata.obsm.keys()
                     if 'pca' in k.lower() or 'harmony' in k.lower()
                     or 'scvi' in k.lower()]
        if not obsm_keys:
            obsm_keys = ['X_pca']
        use_rep = st.selectbox(
            "Embedding (use_rep)",
            obsm_keys,
            help="Embedding used for ICA decomposition",
            key=f'{prefix}_use_rep',
        )

        dim = st.slider(
            "ICA dimensions (dim)",
            5, 100, 20,
            help="Number of ICA components. None for automatic estimation.",
            key=f'{prefix}_dim',
        )

    # Advanced options
    with st.expander("Advanced Options"):
        col_adv1, col_adv2, col_adv3 = st.columns(3)
        with col_adv1:
            solver = st.selectbox(
                "OT solver",
                ["Sinkhorn", "LRSinkhorn"],
                help="LRSinkhorn: for large-scale data",
                key=f'{prefix}_solver',
            )
            thres = st.slider(
                "Xi correlation threshold",
                0.0, 1.0, 0.5, step=0.05,
                help="Confounder detection threshold (higher = more confounder dimensions)",
                key=f'{prefix}_thres',
            )
        with col_adv2:
            smoothness_exp = st.slider(
                "Smoothness (10^x)",
                -6, -1, -5,
                help="Entropic regularization",
                key=f'{prefix}_smooth',
            )
            smoothness = 10.0 ** smoothness_exp
            st.caption(f"smoothness = {smoothness:.0e}")

            eps_exp = st.slider(
                "Epsilon (10^x)",
                -5, -1, -3,
                help="OT convergence tolerance",
                key=f'{prefix}_eps',
            )
            eps = 10.0 ** eps_exp
            st.caption(f"eps = {eps:.0e}")
        with col_adv3:
            if solver == "LRSinkhorn":
                rank = st.slider("LRSinkhorn rank", 10, 500, 200,
                                 key=f'{prefix}_rank')
            else:
                rank = 200
            batch_size_opt = st.selectbox(
                "Batch size",
                [None, 128, 256, 512, 1024],
                help="For large-scale data. None for all data at once.",
                key=f'{prefix}_batch',
            )
            random_state = st.number_input(
                "Random seed", 0, 99999, 0,
                key=f'{prefix}_seed',
            )

    return {
        'pert_key': pert_key,
        'control': control,
        'treatment': treatment,
        'use_rep': use_rep,
        'dim': dim,
        'solver': solver,
        'thres': thres,
        'smoothness': smoothness,
        'eps': eps,
        'rank': rank,
        'batch_size': batch_size_opt,
        'random_state': random_state,
    }


def _subset_binary(adata_in, pert_key, control, treatment):
    """Subset adata to binary comparison if needed."""
    if treatment is not None and treatment != "(All non-control)":
        mask = adata_in.obs[pert_key].isin([control, treatment])
        return adata_in[mask].copy()
    return adata_in.copy()


def _ensure_pca(adata_work, use_rep):
    """Ensure PCA or selected embedding exists."""
    if use_rep not in adata_work.obsm:
        st.text("Computing PCA...")
        sc.pp.pca(adata_work, n_comps=30)


def _compute_umap(ad, use_rep, random_state=None):
    """Compute UMAP on given embedding."""
    sc.pp.neighbors(ad, use_rep=use_rep)
    if random_state is not None:
        sc.tl.umap(ad, random_state=random_state)
    else:
        sc.tl.umap(ad)


# ========================================
# Tab: Standard
# ========================================
with tab_standard:
    st.caption("Supervised mode using known labels (e.g., cell type) for inverse probability weighting.")

    params = _common_params("std")

    # preweight_label (Standard specific)
    preweight_label = st.selectbox(
        "Cell type column (preweight_label)",
        ["(None)"] + cat_cols,
        help="Known cell type labels. Used for inverse probability weighting.",
        key='std_preweight',
    )
    if preweight_label == "(None)":
        preweight_label = None

    st.divider()

    if st.button("Run Standard Analysis", type="primary", key="run_std"):
        adata_work = _subset_binary(adata, params['pert_key'],
                                    params['control'], params['treatment'])
        _ensure_pca(adata_work, params['use_rep'])

        with st.spinner("Running CINEMA-OT (Standard)..."):
            st.text("Estimating causal effects...")
            de = cot.causaleffect(
                adata_work,
                pert_key=params['pert_key'],
                control=params['control'],
                return_matching=True,
                use_rep=params['use_rep'],
                dim=params['dim'],
                thres=params['thres'],
                smoothness=params['smoothness'],
                eps=params['eps'],
                solver=params['solver'],
                rank=params['rank'],
                batch_size=params['batch_size'],
                preweight_label=preweight_label,
                random_state=params['random_state'],
            )

            st.text("Computing treatment effect UMAP...")
            _compute_umap(de, "X_embedding")

            st.text("Computing confounder UMAP...")
            _compute_umap(adata_work, "cf", random_state=1)

        st.session_state.cinema_de = de
        st.session_state.cinema_adata_post = adata_work
        st.session_state.cinema_params = params
        st.session_state.cinema_preweight = preweight_label
        st.session_state.cinema_mode = "standard"
        st.session_state.cinema_completed = True
        share_adata(de, source_name, "CINEMA-OT Standard")
        st.success("CINEMA-OT (Standard) analysis complete")

# ========================================
# Tab: Weighted
# ========================================
with tab_weighted:
    st.caption("Unsupervised mode without cell type labels. "
               "Automatic resampling balances cell type proportions.")

    params_w = _common_params("wgt")

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        k_nn = st.slider("kNN neighbors (k)", 5, 50, 20,
                          help="k-nearest neighbors for matching",
                          key='wgt_k')
    with col_w2:
        w_resolution = st.slider("Leiden resolution", 0.1, 2.0, 1.0,
                                 step=0.1,
                                 help="Clustering resolution for resampling",
                                 key='wgt_res')

    st.divider()

    if st.button("Run Weighted Analysis", type="primary", key="run_wgt"):
        adata_work = _subset_binary(adata, params_w['pert_key'],
                                    params_w['control'], params_w['treatment'])
        _ensure_pca(adata_work, params_w['use_rep'])

        with st.spinner("Running CINEMA-OT (Weighted)..."):
            st.text("Estimating causal effects (weighted)...")
            adata_resampled, de = cot.causaleffect_weighted(
                adata_work,
                pert_key=params_w['pert_key'],
                control=params_w['control'],
                return_matching=True,
                use_rep=params_w['use_rep'],
                dim=params_w['dim'],
                thres=params_w['thres'],
                smoothness=params_w['smoothness'],
                eps=params_w['eps'],
                solver=params_w['solver'],
                rank=params_w['rank'],
                batch_size=params_w['batch_size'],
                k=k_nn,
                resolution=w_resolution,
            )

            st.text("Computing treatment effect UMAP...")
            _compute_umap(de, "X_embedding")

            st.text("Computing confounder UMAP...")
            _compute_umap(adata_resampled, "cf", random_state=1)

        st.session_state.cinema_de = de
        st.session_state.cinema_adata_post = adata_resampled
        st.session_state.cinema_params = params_w
        st.session_state.cinema_mode = "weighted"
        st.session_state.cinema_completed = True
        share_adata(de, source_name, "CINEMA-OT Weighted")
        st.success("CINEMA-OT (Weighted) analysis complete")

# ========================================
# Tab: Synergy
# ========================================
with tab_synergy:
    st.caption("Quantify synergy effects of combinatorial treatments (A, B, A+B). "
               "Requires 4 conditions (control, A, B, A+B).")

    params_s = _common_params("syn")

    if params_s['pert_key']:
        conditions = sorted(adata.obs[params_s['pert_key']].unique().tolist())
        non_ctrl = [c for c in conditions if c != params_s['control']]

        if len(non_ctrl) < 3:
            st.warning("Synergy analysis requires control + 3 conditions (A, B, A+B). "
                       f"Currently only {len(non_ctrl)} conditions available.")
        else:
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                cond_A = st.selectbox("Perturbation A", non_ctrl,
                                      key='syn_A')
            with col_s2:
                cond_B = st.selectbox("Perturbation B",
                                      [c for c in non_ctrl if c != cond_A],
                                      key='syn_B')
            with col_s3:
                remaining = [c for c in non_ctrl
                             if c != cond_A and c != cond_B]
                cond_AB = st.selectbox("Combinatorial A+B", remaining,
                                       key='syn_AB')

            # preweight for synergy
            syn_preweight = st.selectbox(
                "Cell type column (optional)",
                ["(None)"] + cat_cols,
                key='syn_preweight',
            )
            if syn_preweight == "(None)":
                syn_preweight = None

            st.divider()

            if st.button("Run Synergy Analysis", type="primary", key="run_syn"):
                adata_work = adata.copy()
                _ensure_pca(adata_work, params_s['use_rep'])

                with st.spinner("Running CINEMA-OT (Synergy)..."):
                    st.text("Computing synergy...")
                    combo = cot.synergy(
                        adata_work,
                        pert_key=params_s['pert_key'],
                        base=params_s['control'],
                        A=cond_A,
                        B=cond_B,
                        AB=cond_AB,
                        dim=params_s['dim'],
                        thres=params_s['thres'],
                        smoothness=params_s['smoothness'],
                        eps=params_s['eps'],
                        solver=params_s['solver'],
                        preweight_label=syn_preweight,
                    )

                    # Tutorial: PCA on synergy matrix, then neighbors/UMAP
                    st.text("Computing synergy UMAP...")
                    sc.pp.pca(combo)
                    sc.pp.neighbors(combo)
                    sc.tl.umap(combo)

                st.session_state.cinema_de = combo
                st.session_state.cinema_adata_post = adata_work
                st.session_state.cinema_params = params_s
                st.session_state.cinema_mode = "synergy"
                st.session_state.cinema_synergy_labels = {
                    'A': cond_A, 'B': cond_B, 'AB': cond_AB,
                }
                st.session_state.cinema_completed = True
                share_adata(combo, source_name, "CINEMA-OT Synergy")
                st.success("CINEMA-OT (Synergy) analysis complete")

# ========================================
# Results
# ========================================
if st.session_state.cinema_completed and 'cinema_de' in st.session_state:
    de = st.session_state.cinema_de
    adata_post = st.session_state.cinema_adata_post
    params_used = st.session_state.cinema_params
    mode = st.session_state.cinema_mode

    st.divider()
    st.subheader("Results")

    # Summary
    st.write(f"**Analysis mode:** {mode}")
    st.write(f"**Treatment effect cells:** {de.n_obs}")
    st.write(f"**Genes:** {de.n_vars}")
    if 'X_embedding' in de.obsm:
        st.write(f"**Effect embedding dims:** {de.obsm['X_embedding'].shape[1]}")

    # --- Plots ---
    st.subheader("Visualization")

    col_p1, col_p2 = st.columns(2)

    # Plot 1: Treatment effect UMAP
    with col_p1:
        st.write("**Treatment Effect UMAP**")
        if 'X_umap' in de.obsm:
            # Color options
            de_color_options = [c for c in de.obs.columns
                                if de.obs[c].dtype.name == 'category'
                                or de.obs[c].nunique() < 50]
            de_color = st.selectbox(
                "Color by", de_color_options if de_color_options else ["None"],
                key='cinema_de_color',
            )
            try:
                fig1, ax1 = plt.subplots(figsize=(6, 5))
                sc.pl.umap(de, color=de_color if de_color != "None" else None,
                           ax=ax1, show=False,
                           title=f"Treatment Effect ({mode})")
                plt.tight_layout()
                st.pyplot(fig1)
                plt.close()
            except Exception as e:
                st.error(f"Treatment effect UMAP error: {e}")

    # Plot 2: Confounder UMAP (not for synergy)
    with col_p2:
        if mode != "synergy" and 'X_umap' in adata_post.obsm:
            st.write("**Confounder Space UMAP**")
            cf_color = st.selectbox(
                "Color by",
                [params_used['pert_key']] + [c for c in adata_post.obs.columns
                 if c != params_used['pert_key']
                 and (adata_post.obs[c].dtype.name == 'category'
                      or adata_post.obs[c].nunique() < 50)][:5],
                key='cinema_cf_color',
            )
            try:
                fig2, ax2 = plt.subplots(figsize=(6, 5))
                sc.pl.umap(adata_post, color=cf_color, ax=ax2, show=False,
                           title="Confounder Space")
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()
            except Exception as e:
                st.error(f"Confounder UMAP error: {e}")
        elif mode == "synergy" and 'X_umap' in de.obsm:
            st.write("**Synergy Effect UMAP**")
            # Tutorial: synergy score = norm of genes with large mean effect
            try:
                de_X = np.asarray(de.X)
                synergyscore = np.linalg.norm(
                    de_X[:, np.abs(np.mean(de_X, axis=0)) > 0.15],
                    axis=1,
                )
                de.obs['synergy_score'] = synergyscore
                # Color by cell type if available (tutorial style)
                syn_color_opts = [c for c in de.obs.columns
                                  if c != 'synergy_score'
                                  and (de.obs[c].dtype.name == 'category'
                                       or de.obs[c].nunique() < 50)]
                if not syn_color_opts:
                    syn_color_opts = ['synergy_score']
                syn_color = st.selectbox(
                    "Color by", syn_color_opts,
                    key='cinema_syn_color',
                )
                fig2s, ax2s = plt.subplots(figsize=(6, 5))
                sc.pl.umap(de, color=syn_color, ax=ax2s,
                           show=False, title="Synergy Effect",
                           size=0.3 * synergyscore**2)
                plt.tight_layout()
                st.pyplot(fig2s)
                plt.close()
            except Exception as e:
                st.error(f"Synergy UMAP error: {e}")

    # --- Matching heatmap (Standard/Weighted only) ---
    if mode in ("standard", "weighted") and 'ot' in de.obsm:
        st.subheader("Matching Heatmap")
        match_cols = [c for c in adata_post.obs.columns
                      if adata_post.obs[c].dtype.name == 'category'
                      or adata_post.obs[c].nunique() < 30]
        if match_cols:
            col_match1, col_match2 = st.columns(2)
            with col_match1:
                source_label = st.selectbox(
                    "Source label (cell type etc.)",
                    match_cols,
                    key='cinema_match_label',
                )
            with col_match2:
                match_normalize = st.selectbox(
                    "Normalize",
                    ["row", "col"],
                    help="Tutorial default: row",
                    key='cinema_match_norm',
                )
                match_min_val = st.slider(
                    "Min value threshold",
                    0.0, 0.2, 0.05, step=0.01,
                    help="Tutorial default: 0.05",
                    key='cinema_match_minval',
                )

            # Compute aggregated matching matrix (reproduce plot_vis_matching logic)
            def _compute_matching_matrix(adata_ctrl, de_obj, source_col,
                                         normalize, min_val, resolution=0.5):
                """Aggregate raw OT matrix into source_label x response_cluster."""
                df = pd.DataFrame(de_obj.obsm['ot'])
                if 'leiden' not in de_obj.obs.columns:
                    sc.pp.neighbors(de_obj, use_rep='X_embedding')
                    sc.tl.leiden(de_obj, resolution=resolution)
                df['de_label'] = de_obj.obs['leiden'].astype(str).values
                df['de_label'] = 'Response ' + df['de_label']
                df = df.groupby('de_label').sum().T
                df['source_label'] = adata_ctrl.obs[source_col].astype(str).values
                df = df.groupby('source_label').sum()
                if normalize == 'col':
                    df = df / df.sum(axis=0)
                else:
                    df = (df.T / df.sum(axis=1)).T
                df = df.clip(lower=min_val) - min_val
                if normalize == 'col':
                    df = df / df.sum(axis=0)
                else:
                    df = (df.T / df.sum(axis=1)).T
                return df

            adata_ctrl = adata_post[
                adata_post.obs[params_used['pert_key']] == params_used['control']
            ]
            try:
                matching_df = _compute_matching_matrix(
                    adata_ctrl, de, source_label,
                    match_normalize, match_min_val,
                )
                st.session_state['cinema_matching_df'] = matching_df
            except Exception as e:
                st.warning(f"Matching matrix aggregation error: {e}")

            # Plot
            try:
                fig_match = cot.plot_vis_matching(
                    adata_post, de,
                    pert_key=params_used['pert_key'],
                    control=params_used['control'],
                    de_label=None,
                    source_label=source_label,
                    normalize=match_normalize,
                    min_val=match_min_val,
                    return_fig=True,
                )
                if fig_match is not None:
                    # pertpy may return Axes, Figure, or seaborn ClusterGrid
                    if hasattr(fig_match, 'fig'):
                        fig_match_obj = fig_match.fig
                    elif hasattr(fig_match, 'get_figure'):
                        fig_match_obj = fig_match.get_figure()
                    else:
                        fig_match_obj = fig_match
                    st.pyplot(fig_match_obj)
                    st.session_state['cinema_matching_fig'] = fig_match_obj
                    plt.close('all')
            except Exception as e:
                st.error(f"Matching heatmap error: {e}")

            # Downloads for matching matrix
            dl_match1, dl_match2 = st.columns(2)
            with dl_match1:
                if 'cinema_matching_fig' in st.session_state:
                    from io import BytesIO
                    buf = BytesIO()
                    st.session_state['cinema_matching_fig'].savefig(
                        buf, format='pdf', bbox_inches='tight', dpi=150)
                    buf.seek(0)
                    st.download_button(
                        "Matching Heatmap (PDF)",
                        buf.getvalue(),
                        "cinema_matching_heatmap.pdf",
                        "application/pdf",
                        key="cinema_match_pdf",
                    )
            with dl_match2:
                if 'cinema_matching_df' in st.session_state:
                    match_tsv = st.session_state['cinema_matching_df'].to_csv(
                        sep='\t', float_format='%.4f')
                    st.download_button(
                        "Matching Matrix (TSV)",
                        match_tsv,
                        "cinema_matching_matrix.tsv",
                        "text/tab-separated-values",
                        key="cinema_match_tsv",
                    )

    # --- Attribution scatter (Standard/Weighted only) ---
    if mode in ("standard", "weighted") and 'cf' in adata_post.obsm:
        st.subheader("Attribution Scatter")
        st.caption("X-axis: confounder effect, Y-axis: treatment effect. "
                   "Genes in the upper right are affected by both.")
        try:
            c_effect, s_effect = cot.attribution_scatter(
                adata_post,
                pert_key=params_used['pert_key'],
                control=params_used['control'],
            )
            fig_attr, ax_attr = plt.subplots(figsize=(7, 5))
            ax_attr.scatter(np.log2(c_effect + 1e-6),
                            np.log2(s_effect + 1e-6),
                            s=3, alpha=0.4, c='#333333')
            ax_attr.set_xlabel('log2(Confounder Effect)')
            ax_attr.set_ylabel('log2(Treatment Effect)')
            ax_attr.set_title('Gene Attribution')
            # Highlight top treatment genes
            top_idx = np.argsort(s_effect)[-10:]
            gene_names = de.var_names if len(de.var_names) == len(s_effect) \
                else [f"gene_{i}" for i in range(len(s_effect))]
            for idx in top_idx:
                ax_attr.annotate(
                    gene_names[idx],
                    (np.log2(c_effect[idx] + 1e-6),
                     np.log2(s_effect[idx] + 1e-6)),
                    fontsize=7, alpha=0.8,
                )
            plt.tight_layout()
            st.pyplot(fig_attr)
            plt.close()
        except Exception as e:
            st.error(f"Attribution scatter error: {e}")

    # --- Pseudobulk generation (Standard/Weighted only) ---
    if mode in ("standard", "weighted"):
        with st.expander("Pseudobulk Generation (generate_pseudobulk)"):
            st.caption("Generate pseudobulk profiles considering treatment effect diversity. "
                       "Aggregated by clustering in confounder space and treatment effect space.")
            col_pb1, col_pb2 = st.columns(2)
            with col_pb1:
                pb_cf_res = st.slider(
                    "Confounder clustering resolution",
                    0.1, 2.0, 0.5, step=0.1,
                    key='cinema_pb_cf_res',
                )
            with col_pb2:
                pb_de_res = st.slider(
                    "Treatment effect clustering resolution",
                    0.1, 2.0, 0.5, step=0.1,
                    key='cinema_pb_de_res',
                )
            if st.button("Generate Pseudobulk", key="cinema_gen_pb"):
                with st.spinner("Generating pseudobulk..."):
                    try:
                        adata_pb = cot.generate_pseudobulk(
                            adata_post, de,
                            pert_key=params_used['pert_key'],
                            control=params_used['control'],
                            label_list=None,
                            cf_resolution=pb_cf_res,
                            de_resolution=pb_de_res,
                        )
                        st.session_state['cinema_pseudobulk'] = adata_pb
                        st.success(f"Pseudobulk generation complete: {adata_pb.n_obs} samples, "
                                   f"{adata_pb.n_vars} genes")
                        st.dataframe(adata_pb.obs, use_container_width=True)
                    except Exception as e:
                        st.error(f"Pseudobulk generation error: {e}")

            # Download pseudobulk
            if 'cinema_pseudobulk' in st.session_state:
                adata_pb = st.session_state['cinema_pseudobulk']
                st.caption("Note: This pseudobulk is for exploring and visualizing response patterns. "
                           "For rigorous DE analysis with DESeq2 etc., standard sample x cell type aggregation is recommended.")
                pb_df = pd.DataFrame(
                    adata_pb.X if not hasattr(adata_pb.X, 'toarray')
                    else adata_pb.X.toarray(),
                    index=adata_pb.obs_names,
                    columns=adata_pb.var_names,
                )
                pb_df = pd.concat([adata_pb.obs, pb_df], axis=1)
                pb_tsv = pb_df.to_csv(sep='\t')
                st.download_button(
                    "Pseudobulk (TSV)",
                    pb_tsv,
                    "cinema_pseudobulk.tsv",
                    "text/tab-separated-values",
                    key="cinema_pb_dl",
                )

    # --- Top affected genes ---
    st.subheader("Top Affected Genes")
    try:
        mean_effect = np.abs(de.X).mean(axis=0)
        if hasattr(mean_effect, 'A1'):
            mean_effect = mean_effect.A1
        mean_effect = np.asarray(mean_effect).flatten()
        gene_df = pd.DataFrame({
            'Gene': de.var_names,
            'Mean |Effect|': mean_effect,
            'Mean Effect': np.asarray(de.X.mean(axis=0)).flatten(),
            'Std Effect': np.asarray(de.X.std(axis=0)).flatten(),
        }).sort_values('Mean |Effect|', ascending=False)

        n_top = st.slider("Number of genes to display", 10, 200, 50,
                           key='cinema_n_top')
        st.dataframe(gene_df.head(n_top), use_container_width=True,
                      hide_index=True)

        # Bar plot of top genes
        top_genes = gene_df.head(20)
        fig_bar, ax_bar = plt.subplots(figsize=(10, 4))
        colors = ['#d62728' if v > 0 else '#1f77b4'
                  for v in top_genes['Mean Effect']]
        ax_bar.barh(range(len(top_genes)), top_genes['Mean Effect'].values,
                    color=colors)
        ax_bar.set_yticks(range(len(top_genes)))
        ax_bar.set_yticklabels(top_genes['Gene'].values, fontsize=8)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel('Mean Treatment Effect')
        ax_bar.set_title('Top 20 Affected Genes')
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close()
    except Exception as e:
        st.error(f"Top genes error: {e}")

    # --- Download ---
    st.divider()
    st.subheader("Download")

    st.info("Treatment Effect AnnData can be used in other apps via 'Use result from previous app'. "
            "(e.g., Marker gene analysis for clustering and DEG, GSEApy for functional interpretation)")

    dl_tab1, dl_tab2 = st.tabs(["Treatment Effect (h5ad)", "Gene Table (TSV)"])

    with dl_tab1:
        st.markdown("""
**h5ad file contents** (treated cells only):

| Slot | Contents |
|------|----------|
| `.X` | **Individual Treatment Effect (ITE) matrix** -- Causal treatment effect estimates for each treated cell x each gene (positive: upregulated, negative: downregulated) |
| `.obs` | Original metadata (cell type etc.) |
| `.obsm["X_embedding"]` | Treatment effect embedding -- Low-dimensional representation of ITE. Used for clustering and visualization of response patterns |
| `.obsm["ot"]` | Optimal Transport matching plan -- Correspondence between treated and control cells (raw data for matching matrix) |

**Note**: `.X` contains **treatment effect estimates**, not gene expression values.
""")
        if st.button("Prepare h5ad file", type="primary",
                     key="cinema_prep_h5ad"):
            with st.spinner("Saving h5ad..."):
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix='.h5ad'
                ) as tmp:
                    de.write_h5ad(tmp.name)
                    with open(tmp.name, 'rb') as f:
                        st.session_state['cinema_h5ad_bytes'] = f.read()
                    os.unlink(tmp.name)

        if 'cinema_h5ad_bytes' in st.session_state:
            base = source_name.replace('.h5ad', '') if source_name else 'adata'
            st.download_button(
                label="Download Treatment Effect h5ad",
                data=st.session_state['cinema_h5ad_bytes'],
                file_name=f"{base}.cinemaot_de.h5ad",
                mime="application/octet-stream",
            )

    with dl_tab2:
        if 'gene_df' in dir():
            tsv_data = gene_df.to_csv(sep='\t', index=False)
            st.download_button(
                "Gene Effect Table (TSV)",
                tsv_data,
                "cinemaot_gene_effects.tsv",
                "text/tab-separated-values",
            )
