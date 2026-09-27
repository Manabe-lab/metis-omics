import streamlit as st
import pandas as pd
import csv
import re
import os
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns
import time
from helper_func import clear_old_directories
from helper_func import clear_old_files
from io import StringIO


st.set_page_config(page_title="Count_normalization", page_icon="√")

def normalize_totalreads(df):
    return 10**6 * df / df.sum()

@st.cache_data
def read_excel(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_csv(file, index_col=None, sep=','):
    df_c = pd.read_csv(file, index_col = index_col, header = 0, sep = sep, engine='python')
    return df_c

@st.cache_data
def convert_df(df):
   return df.to_csv(index=True, sep='\t').encode('utf-8')


@st.fragment
def _norm_download_fragment():
    """Render the download button as a fragment. When the button is clicked,
    only this fragment re-runs, so the upstream heavy R computation
    (rlog/vst, batch correction) is not recomputed. All the data it needs
    is read from session_state."""
    dfc = st.session_state.get('norm_result_df')
    if dfc is None:
        return
    fn = st.session_state.get('norm_result_filename', 'normalized.tsv')
    st.download_button("Press to Download", convert_df(dfc), fn, "text/csv",
                       key='download-csv')
    covdf = st.session_state.get('norm_latent_cov_df')
    if covdf is not None:
        st.markdown("##### Export latent factors (SV / ISV / RUV)")
        st.caption("The latent factors removed here (rows=samples, columns=SV1, SV2…). If you add "
                   "**the same factors as covariates** in DESeq2-LRT etc., the batch removal in this "
                   "visualization and the correction applied in the DE analysis will be consistent. "
                   "They can be loaded via DESeq2-LRT's 'Upload precomputed covariates'.")
        st.dataframe(covdf)
        st.download_button("Download latent covariates (SV/ISV/RUV) TSV",
                           convert_df(covdf), file_name="latent_covariates.tsv",
                           mime="text/tab-separated-values", key='download-latent-cov')

def remove_sample_num(i):
    i = re.sub(r'[_-][^-_]*\d+$', '', i)
    i = re.sub(r'\d+$', '', i)
    return i

def remove_after_space(i):
    m = re.match(r'([^\ ]+)(\ )+.+',i)
    if m is not None:
        return m.group(1)
    else:
        return i

def plot_mean_sd_comparison(df_before, df_after, groups=None):
    """
    Plot mean-SD comparison before and after normalization.

    Parameters:
    -----------
    df_before : DataFrame
        Data before normalization
    df_after : DataFrame
        Data after normalization
    groups : list or None
        Group labels for each sample (same order as columns)
        If provided, samples will be color-coded by group
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Calculate mean and standard deviation for each gene (row)
    mean_before = df_before.mean(axis=1)
    sd_before = df_before.std(axis=1)
    mean_after = df_after.mean(axis=1)
    sd_after = df_after.std(axis=1)

    # Plot before normalization
    ax1.scatter(mean_before, sd_before, alpha=0.3, color='blue')
    ax1.set_title('Before Normalization', fontsize = 30)
    ax1.set_xlabel('Mean (log scale)', fontsize = 24)
    ax1.set_ylabel('Standard Deviation (log scale)', fontsize = 24)
    ax1.set_xscale('symlog')
    ax1.set_yscale('symlog')
    ax1.grid(True, linestyle='--', alpha=0.7)

    # Plot after normalization
    ax2.scatter(mean_after, sd_after, alpha=0.3, color='red')
    ax2.set_title('After Normalization', fontsize = 30)
    ax2.set_xlabel('Mean (log scale)', fontsize = 24)
    ax2.set_ylabel('Standard Deviation (log scale)', fontsize = 24)
    ax2.set_xscale('symlog')
    ax2.set_yscale('symlog')
    ax2.grid(True, linestyle='--', alpha=0.7)

    # Overall title
    fig.suptitle('Mean-SD Comparison Before and After Normalization', fontsize=36)

    # Layout adjustment
    plt.tight_layout()

    return fig

def plot_mean_sd_by_group(df_before, df_after, groups):
    """
    Plot mean-SD comparison with group-wise coloring.
    Each group's samples are used to calculate mean and SD separately.

    Parameters:
    -----------
    df_before : DataFrame
        Data before normalization (genes x samples)
    df_after : DataFrame
        Data after normalization (genes x samples)
    groups : list
        Group labels for each sample (same order as columns)
    """
    import matplotlib.cm as cm

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Get unique groups and assign colors
    unique_groups = sorted(set(groups))
    n_groups = len(unique_groups)
    colors = cm.get_cmap('tab10')(range(n_groups))
    group_colors = {group: colors[i] for i, group in enumerate(unique_groups)}

    # Plot for each group
    for group in unique_groups:
        # Get sample indices for this group
        group_mask = [g == group for g in groups]
        group_samples_before = df_before.loc[:, group_mask]
        group_samples_after = df_after.loc[:, group_mask]

        # Calculate mean and SD across samples in this group
        mean_before_group = group_samples_before.mean(axis=1)
        sd_before_group = group_samples_before.std(axis=1)
        mean_after_group = group_samples_after.mean(axis=1)
        sd_after_group = group_samples_after.std(axis=1)

        # Plot before normalization
        ax1.scatter(mean_before_group, sd_before_group,
                   alpha=0.4, color=group_colors[group],
                   label=f'Group: {group}', s=20)

        # Plot after normalization
        ax2.scatter(mean_after_group, sd_after_group,
                   alpha=0.4, color=group_colors[group],
                   label=f'Group: {group}', s=20)

    # Configure before plot
    ax1.set_title('Before Normalization (by group)', fontsize=30)
    ax1.set_xlabel('Mean (log scale)', fontsize=24)
    ax1.set_ylabel('Standard Deviation (log scale)', fontsize=24)
    ax1.set_xscale('symlog')
    ax1.set_yscale('symlog')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(fontsize=16, loc='upper left')

    # Configure after plot
    ax2.set_title('After Normalization (by group)', fontsize=30)
    ax2.set_xlabel('Mean (log scale)', fontsize=24)
    ax2.set_ylabel('Standard Deviation (log scale)', fontsize=24)
    ax2.set_xscale('symlog')
    ax2.set_yscale('symlog')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(fontsize=16, loc='upper left')

    # Overall title
    fig.suptitle('Mean-SD Comparison by Group', fontsize=36)

    # Layout adjustment
    plt.tight_layout()

    return fig


# Set session_state when calling R
if 'use_R' not in st.session_state:
    st.session_state.use_R = False


if 'filename_add' not in globals(): #Keep the previous data when starting over from scratch
 #   st.write('file name kept')
    filename_add = ""



input_file_type = st.radio(
    "Data format:",
    ('auto','tsv','csv', 'excel', 'Homer'), key='auto')

input_file_format = 'row = gene'

if input_file_type != 'Homer':
    input_file_format = st.radio(
        "Data structure:",
        ('row = gene', 'column = gene'))

    if input_file_format == 'row = gene':
        st.markdown("""
    row = gene
    |  | Sample1 | Sample2 |
    | --- | --- | --- |
    | Gene1 |  |  |
    | Gene2 | ||

    """)
    else:
        st.markdown("""
    column = gene
    |  | Gene1 | Gene2 |
    | --- | --- | --- |
    | Sample1 |  |  |
    | Sample2 | ||

    """)

uploaded_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx'])
if uploaded_file is not None:
    try:
        if input_file_type == "csv":
            df = read_csv(uploaded_file, index_col = 0)
        elif input_file_type == "auto":
            df = read_csv(uploaded_file, index_col = 0, sep = None)
        elif input_file_type == "excel":
            df = read_excel(uploaded_file)
        else:
            df = read_csv(uploaded_file, sep = '\t', index_col = 0)
    except:
        df = read_excel(uploaded_file)
      #  st.write(df.head())


    content = df.columns.tolist()
    Gene_column = content[0]

    if "Annotation/Divergence" in content:
         # Convert colnames
        search_word = r'([^\ \(]*)\ \(.*'

        for i in range(1, len(content)):
            match = re.search(search_word, content[i])
            if match:
                content[i] = match.group(1).replace(' ', '_')
        df.columns = content # rename once for now
        df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for excel compatibility
        pattern = "([^|]*)"
        repatter = re.compile(pattern)
        f_annotation = lambda x: repatter.match(x).group(1)
        df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
      #  st.write(df.head())
        # remove everything before annotation/divergence
        df = df.loc[:,'Annotation/Divergence':]
      #  st.write(df.head())
        content = df.columns.tolist()
        content[0] = 'Gene'
        df.columns = content
        st.write("Converted Annotation/Divergence to gene symbols.")
        df.set_index("Gene", inplace = True)

    if input_file_format == 'column = gene':
        df = df.T

    if df.isnull().values.sum() > 0:
        st.write("There are " + str(df.isnull().values.sum()) + " NaN in :")
        st.write(df[df.isnull().any(axis=1)])
        convert_nan = st.radio( "NaN:",
        ('remove Nan containing genes', 'conver to 0' ), key='remove Nan containing genes')
        if convert_nan == "conver to 0":
            df = df.fillna(0)
        else:
            df = df.dropna(how='any')


    st.write('Original:')
    st.write(df.iloc[:4,:7])
    df_sum = pd.DataFrame(df.sum())
    df_sum.columns = ['Total counts']
    fig, ax = plt.subplots()
    ax = sns.barplot(data=df_sum.T)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.set_ylabel("Total counts", fontsize = 14)
    st.pyplot(fig)
    st.write(df_sum)

    if any(df.sum() == 0): # remove columns with a total count of 0
        st.markdown('#### There are the samples that have zero counts.')
        st.write(", ".join(df.columns[df.sum()  == 0].to_list()))
        st.write('They are removed. Now data are:')
        df = df.drop(df.columns[df.sum()  == 0].to_list(), axis = 1)
        st.write(df.iloc[:4,:7])


        df_sum = pd.DataFrame(df.sum())
        df_sum.columns = ['Counts']
        fig, ax = plt.subplots()
        ax = sns.barplot(data=df_sum.T)
#        ax.set_xticklabels(ax.get_xticklabels(),rotation = 90)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
        ax.tick_params(axis='y', labelsize=8)

        ax.set_ylabel("Total counts", fontsize = 14)
        st.pyplot(fig )

    fig, ax = plt.subplots()
    ax = sns.boxplot(data = np.log1p(df))
    ax.set_ylabel("ln(x+1)", fontsize = 14)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    st.pyplot(fig )


    show_cor = st.checkbox('Show correlation coeficient matrix?')
    st.info("💡 **Filtering options** are available in the **side panel** (left sidebar)")
    if show_cor:
        correlation_coefficients = df.corr()
        fig_c, ax_c = plt.subplots() #this shape is required to avoid an error
        ax_c = sns.heatmap(correlation_coefficients, vmax=1, vmin=-1, cmap='seismic', square=True,
            annot=False, xticklabels=1, yticklabels=1)
        st.pyplot(fig_c)

    with st.sidebar:
        # --- Sample-level filter (separate from gene filter) ---
        st.markdown("### Filter out weakly-expressed samples")
        use_sample_filter = st.checkbox("Filter samples by total count", value=False,
                                        help="Exclude samples whose total count is at or below the threshold")
        if use_sample_filter:
            st.markdown("##### Total count min:")
            min_sample_threshold = float(st.number_input(
                "count total minimum", value=0.0, label_visibility='collapsed'))
        else:
            min_sample_threshold = 0.0

        st.markdown("---")
        # --- Gene-level filter (matches DE_count.py's Additional filtering) ---
        st.markdown("### Additional filtering (choose one)")
        filter_method = st.radio(
            "Filter method",
            (
                "None",
                "min(all samples) >= N",
                "max(any sample) >= N",
                "rowSums(counts >= K) >= S (DESeq2 vignette)",
                "filterByExpr (edgeR, CPM-based, group-aware)",
            ),
            index=4,  # default: filterByExpr — general-purpose default (the official edgeR/limma recommendation, also fine for DESeq2)
            label_visibility='collapsed',
            help=(
                "None: no filtering\n"
                "min/max >= N: legacy simple threshold\n"
                "rowSums(counts >= K) >= S: **the DESeq2 vignette's official example code** "
                "(keeps genes with count ≥ K in at least S samples). Vignette-recommended values: K=10, S=smallest group size\n"
                "filterByExpr: Chen, Lun, Smyth 2014 (F1000Res). "
                "CPM-based, automatically accounts for library size and group. Common recommendation of the "
                "**edgeR User's Guide standard workflow** (§1.4 Quick start / §4.x case studies) and the "
                "**limma-voom workflow** (Law et al. 2018 §5.2)\n\n"
                "📌 **The same filter UI** as DE_count.py (calc_deseq2 etc). "
                "In DE_count, the default automatically changes with test_method "
                "(DESeq2→rowSums vignette, edgeR/limma→filterByExpr). "
                "Since this page only does normalization, the default here is filterByExpr"
            ),
        )

        # Sub-input + default for each filter (individually overridden by the radio choice)
        min_threshold = 0.0
        max_threshold = 0.0
        max_n = 1
        rsv_count_threshold = 0
        rsv_smallest_grp = 0
        use_edgeR_filter = False
        filter_min_count, filter_min_total_count = 10, 15
        filter_min_prop, filter_large_n = 0.7, 10

        if filter_method == "min(all samples) >= N":
            min_threshold = float(st.number_input(
                "count minimum (every sample must be >= N)", value=4.0, min_value=0.0, step=1.0))
        elif filter_method == "max(any sample) >= N":
            max_threshold = float(st.number_input(
                "count threshold (at least max_n samples must be > N)", value=0.0, min_value=0.0, step=1.0))
            max_n = int(st.number_input(
                "max_n (minimum number of samples)", value=1, min_value=1, step=1,
                help="Keep genes with count > N in at least this many samples"))
        elif filter_method.startswith("rowSums(counts >= K)"):
            st.caption("The DESeq2 vignette's official code: "
                       "`keep <- rowSums(counts(dds) >= K) >= smallestGroupSize`")
            rsv_count_threshold = int(st.number_input(
                "K: minimum count per sample",
                value=10, min_value=0, step=1,
                help="vignette: 'The count of 10 is a reasonable choice for bulk RNA-seq.'"))
            rsv_smallest_grp = int(st.number_input(
                "S: minimum number of samples meeting that count",
                value=3, min_value=1, step=1,
                help="vignette: 'specify the smallest group size'. Match this to the smallest group's size"))
        elif filter_method.startswith("filterByExpr"):
            use_edgeR_filter = True
            filter_min_count = int(st.number_input(
                "min.count", value=10, min_value=0, step=1,
                help="Minimum count per sample (default 10)"))
            filter_min_total_count = int(st.number_input(
                "min.total.count", value=15, min_value=0, step=1,
                help="Minimum total count across all samples (default 15)"))
            filter_min_prop = float(st.number_input(
                "min.prop", value=0.7, min_value=0.0, max_value=1.0,
                step=0.05, format="%.2f",
                help="Proportion of the smallest group size (default 0.7)"))
            filter_large_n = int(st.number_input(
                "large.n", value=10, min_value=0, step=1,
                help="Group size considered 'large' (default 10)"))

            with st.expander("ℹ️ About edgeR::filterByExpr"):
                st.info("""
                **edgeR::filterByExpr()** filters out low-expression genes based on CPM (counts per million).

                **Parameters**:
                - **min.count**: Minimum count per sample (default: 10). Used to compute the CPM threshold
                - **min.total.count**: Minimum total count across all samples (default: 15)
                - **min.prop**: Proportion of samples in the smallest group (default: 0.7)
                - **large.n**: Group size considered "large" (default: 10)

                **Behavior rules (large.n=10 default)**:
                - Smallest group size ≤ 10 → min.prop is ignored; expression is required in at least the smallest group size worth of samples
                - Smallest group size > 10 → min.prop takes effect

                **Formula**:
                ```
                if smallest_group_size > large.n:
                    required_samples = large.n + (smallest_group_size - large.n) × min.prop
                else:
                    required_samples = smallest_group_size
                ```
                """)


    if min_sample_threshold > 0:
        org_len = df.shape[1]
        org_column = df.columns.tolist()
        df = df.loc[:, df.sum() > min_sample_threshold]
        st.write("Filtered after total min threshold:")
        st.write(df.head(3))
        st.write(f"From {org_len} samples to {df.shape[1]} samples.")
        if df.shape[1] < org_len:
            st.markdown(f"##### {', '.join(list(set(org_column) - set(df.columns.tolist())))} removed.")
            st.write(f'Remaining: {", ".join(df.columns.tolist())}')

    if min_threshold > 0:
        org_len = len(df)
        df = df[df.apply(min, axis=1) >= min_threshold]  # use >= to match DE_count.py
        st.write(f"Filtered min(all samples) >= {min_threshold}: {org_len} → {len(df)} genes.")

    if max_threshold > 0:
        org_len = len(df)
        df = df[(df > max_threshold).sum(axis=1) >= max_n]
        st.write(f"Filtered max threshold (>{max_threshold} in >={max_n} samples): "
                 f"{org_len} → {len(df)} genes.")

    # DESeq2 vignette's official code: rowSums(counts >= K) >= smallestGroupSize
    if rsv_count_threshold > 0 and rsv_smallest_grp > 0:
        org_len = len(df)
        df = df[(df >= rsv_count_threshold).sum(axis=1) >= rsv_smallest_grp]
        st.write(f"Filtered rowSums(counts >= {rsv_count_threshold}) >= {rsv_smallest_grp}: "
                 f"{org_len} → {len(df)} genes.")


    with st.form("Set_method"):
        st.markdown("##### Normalization method:")
        convert_to = st.radio(
        "",
        ('TMM','UQ','CTF', 'CUF', 'CPM', 'rlog', 'vst', 'RPKM to TPM', 'None'), key='TMM', label_visibility='collapsed')
        with st.expander("ℹ️ About normalization methods"):
            st.write("using rnanorm package: https://rnanorm.readthedocs.io/en/latest/index.html")
            st.write("For CTF and CUF: https://genomebiology.biomedcentral.com/articles/10.1186/s13059-021-02568-9")

        submitted = st.form_submit_button("Set normalization method and go")

    # Log transformation and standardization options (outside form)
    if submitted or st.session_state.use_R:
        # Show log transformation option only if NOT rlog or vst
        if convert_to not in ['rlog', 'vst']:
            st.markdown("##### Log transformation:")
            log_transform = st.radio(
            "",
            ('None', 'log2(x+1)', 'ln(x+1)', 'log10(x+1)', 'asinh (hyperbolic arcsine transformation)'), key='log_transform_radio', label_visibility='collapsed')
        else:
            log_transform = "None"  # rlog/vst don't need log transformation

        st.markdown("##### Standardization:")
        zscore = st.checkbox(" Z-score transformation", value = False)
        st.write("  ")

        if convert_to == "CTF":
            from rnanorm import CTF
            df_conv = CTF().set_output(transform="pandas").fit_transform(df.T)
        if convert_to == "TMM":
            from rnanorm import TMM
            df_conv = TMM().set_output(transform="pandas").fit_transform(df.T)

        if convert_to == "CUF":
            from rnanorm import CUF
            df_conv = CUF().set_output(transform="pandas").fit_transform(df.T)

        if convert_to == "UQ":
            from rnanorm import UQ
            df_conv = UQ().set_output(transform="pandas").fit_transform(df.T)

        if convert_to == "CPM":
            from rnanorm import CPM
            df_conv = CPM().set_output(transform="pandas").fit_transform(df.T)

        if convert_to == "RPKM to TPM":
            df_conv = normalize_totalreads(df).T

        if convert_to == "None":
            df_conv = df.copy()

        if (input_file_format == 'row = gene') and (convert_to not in ['rlog', 'vst', 'None']):
            df_conv = df_conv.T

        rlog_finish = False
        # Suffix for the correction method (batch/SVA/RUVs). It gets written when a
        # correction is actually applied in the rlog/vst path, and is ultimately
        # reflected in the download filename.
        correction_word = ''
        if convert_to in ['rlog', 'vst']:
            st.session_state.use_R = True
            import rpy2.robjects as ro
            from rpy2.robjects.packages import importr
            from rpy2.robjects.vectors import StrVector
            f = ro.r("source('pages/deseq2_func.R')") # full path required

            condition = [str(i) for i in df.columns.tolist()] #avoid errors
            group_condition = [remove_after_space(x) for x in condition] #remove everything after the space
            group_condition = [remove_sample_num(x) for x in group_condition] #remove trailing digits
            df_e = pd.DataFrame(group_condition, index = condition, columns = ["Group"])
            df_b = pd.DataFrame({'Batch': group_condition}, index=condition)
            df = df.astype(float)
            df = df.round(0)
            batch = None
            group = st.checkbox('Set group for vst and rlog?', value=True,
                               help='Choose whether to use group information for rlog/vst normalization. '
                                    'Checked (recommended): equivalent to blind=FALSE. Emphasizes between-group differences, suitable for PCA/heatmaps. '
                                    'Unchecked: equivalent to blind=TRUE. Completely unsupervised analysis, suitable for quality control and outlier detection.')
            use_batch = st.checkbox('Set batch and use limma::removeBatchEffect?', value=False,
                                   help='Corrects batch effects using `limma::removeBatchEffect()`.\n\n'
                                        '## 🎯 Core principle (the one thing to remember)\n\n'
                                        '| Column | Meaning | What to put in it |\n'
                                        '|---|---|---|\n'
                                        '| **Group** | Biological signal you want to **keep** | The **condition** you want to compare (Control / Treatment, etc.) |\n'
                                        '| **Batch** | Technical/temporal noise you want to **remove** | Experiment date, lot, instrument, operator, etc. |\n\n'
                                        '→ **Swapping these removes the condition difference you wanted to compare and leaves the noise behind** (the exact opposite of what you want).\n\n'
                                        '## How to use\n'
                                        '1. Turn `Set group for vst and rlog?` ON (recommended)\n'
                                        '2. Turn this checkbox ON\n'
                                        '3. In the data editor, edit the Group and Batch columns following the principle above\n\n'
                                        '## Combination with the Group checkbox\n\n'
                                        '| Group | Internal processing | Result |\n'
                                        '|---|---|---|\n'
                                        '| ON | `removeBatchEffect(y, batch, design=model.matrix(~Group))` | **Removes batch while preserving the Group contrast** (recommended) |\n'
                                        '| OFF | `removeBatchEffect(y, batch)` | Removes only the per-batch mean. If the Stim effect differs across batches, **Control will not converge** |\n\n'
                                        '## ❌ Common mistake\n\n'
                                        'Case: "3 independent experiments — DIO, TAC, SDS — each with Control×2 + Stim_i×2, 12 samples total. Control drifts apart, so I want to correct for it":\n\n'
                                        '- Group: `DIO,DIO,DIO,DIO, TAC,TAC,TAC,TAC, SDS,SDS,SDS,SDS` (= experiment ID)\n'
                                        '- Batch: `c,c,s,s, c,c,s,s, c,c,s,s` (= control / stim)\n\n'
                                        '→ **Wrong**: treating "c vs s" as the batch removes the Control-vs-Stim difference and leaves the experiment difference (DIO/TAC/SDS) behind. **The exact opposite of what was intended**.\n\n'
                                        '## ✅ Correct example (same data)\n\n'
                                        '- Group: `Control,Control,HFD,HFD, Control,Control,TAC,TAC, Control,Control,SDS,SDS` (4 levels)\n'
                                        '- Batch: `DIO,DIO,DIO,DIO, TAC,TAC,TAC,TAC, SDS,SDS,SDS,SDS` (3 levels)\n\n'
                                        '→ **All 6 controls converge to a single point on the PCA**. HFD / TAC / SDS each occupy their own distinct position.\n\n'
                                        '## Theoretical background (limma User\'s Guide §9.4)\n'
                                        '- With a design → fit `y = b0 + b_Group + b_Batch + e` and **subtract only the b_Batch term**. The Group effect is preserved.\n'
                                        '- Without a design → simply subtract each batch\'s mean. If Group is unbalanced across batches, Control gets dragged along by the Stim effect too.\n\n'
                                        '## Design caveat (avoiding saturation)\n'
                                        'Number of parameters = (Group levels) + (Batch levels − 1) must be ≤ number of samples so that residual df > 0.\n'
                                        '- ✅ 12 samples, Group=4-level + Batch=3-level → 6 params, 6 df\n'
                                        '- ⚠️ 6 samples (no replicates), Group=4-level + Batch=3-level → 6 params, 0 df = saturated\n'
                                        '  → Collapsing Group to 2 levels (Control vs Stim) gives 4 params, 2 df, which works\n\n'
                                        '## ⚠️ Scope of use\n'
                                        'Batch-corrected data is **for visualization only** (PCA / heatmap). For DE analysis, do not feed in the '
                                        'corrected data — instead include batch as a covariate in the model, `design = ~batch + group` '
                                        '(DESeq2 etc.) — that is the correct approach.')

            # --- Latent factor correction (None / SVA / iSVA / RUVs / RUVg / RUV-III) ---
            # The 5 methods each extract mathematically overlapping unwanted variation
            # through different routes, so they are made **mutually exclusive**. A 6-way
            # radio avoids confusion, with None as the default.
            latent_method = st.radio(
                'Latent factor correction (unwanted variation removal):',
                ('None', 'SVA (svaseq, SVD-based)', 'iSVA (DoISVA, ICA-based)',
                 'RUVs (replicate-based)',
                 'RUVg (control gene-based)',
                 'RUV-III (replicate + control gene)'),
                index=0,
                key='norm_latent_method',
                help='Estimates unwanted variation that cannot be explained within Group as a latent '
                     'factor, and removes it from the visualization matrix by passing it to '
                     '`removeBatchEffect()`\'s `covariates=`.\n\n'
                     '## Comparing the 6 options\n'
                     '- **None** (default): no correction\n'
                     '- **SVA** (Leek 2014 NAR `svaseq`): SVD-based, general purpose, first choice\n'
                     '- **iSVA** (Teschendorff 2011 `DoISVA`): ICA-based, suited to heterogeneous tissue\n'
                     '- **RUVs** (Risso 2014 Nat Biotech): anchored on **replicate samples**. '
                     'The scIdx mode lets you choose all-groups / control-only\n'
                     '- **RUVg** (Risso 2014): anchored on **control genes**. '
                     'empirical / ribosomal / housekeeping / custom\n'
                     '- **RUV-III** (Molania 2019 NAR): uses **both replicate and control gene** info, the most robust\n\n'
                     '## Common to all\n'
                     '- All of them use **group protection via mod=~Group** (the biological contrast is preserved)\n'
                     '- Can be **combined** with a known batch (`Set batch` above)\n'
                     '- Intended **for visualization only** (PCA / heatmap). Use `DE_count.py` for DE')

            # --- Load and use an external latent factor (SV/ISV/RUV) (shared bidirectionally with DESeq2-LRT/DE_count) ---
            st.markdown("###### Or: load a precomputed latent factor (shared with DESeq2-LRT etc.)")
            ext_cov_file = st.file_uploader(
                "external latent factors", type=['tsv', 'txt', 'csv'],
                key='norm_ext_cov', label_visibility='collapsed',
                help="A table with rows=samples (1st column), columns=SV1, etc. Loading factors that were "
                     "exported by, e.g., DESeq2-LRT's 'Download surrogate variables' adds them **in "
                     "addition to** the estimate above as covariates for removeBatchEffect (so the batch "
                     "removal in this visualization matches the correction used for DE). Setting "
                     "latent_method=None lets you correct using only this external factor.")
            ext_cov_df = None
            if ext_cov_file is not None:
                try:
                    _esep = ',' if ext_cov_file.name.endswith('.csv') else '\t'
                    ext_cov_df = pd.read_csv(ext_cov_file, sep=_esep, index_col=0)
                    ext_cov_df.columns = [re.sub(r'\W+', '_', str(c)) for c in ext_cov_df.columns]
                    ext_cov_df = ext_cov_df.apply(pd.to_numeric, errors='coerce')
                    st.caption(f"External latent factors: {', '.join(ext_cov_df.columns)} "
                               f"({ext_cov_df.shape[0]} samples × {ext_cov_df.shape[1]} factors)")
                except Exception as _ee:
                    st.error(f"Failed to load the external latent factors: {_ee}")
                    ext_cov_df = None

            # Sub-options + defaults for each method
            use_sva  = latent_method.startswith('SVA')
            use_isva = latent_method.startswith('iSVA')
            use_ruv  = latent_method.startswith('RUVs')
            use_ruvg = latent_method.startswith('RUVg')
            use_ruv3 = latent_method.startswith('RUV-III')
            n_sv_input  = 2
            n_isv_input = 2
            ruv_k_input = 2
            ruvs_scidx_mode = "all_groups"
            ruvs_control_group = None   # user-selected control for control_only mode
            ruvg_ctl_source = "empirical"
            ruvg_species = "mouse"
            ruvg_custom_genes = []
            if use_ruv:
                ruv_k_input = st.number_input('Number of RUVs factors (k):',
                                              min_value=1, max_value=10, value=2, step=1,
                                              key='norm_ruv_k',
                                              help='Number of factors estimated by RUVs. 1–4 is typical')
                _scidx_lbl = st.radio(
                    'RUVs scIdx mode:',
                    ('All groups (Risso 2014 standard)',
                     'Control only (ref group only, conservative)'),
                    index=0, key='norm_ruvs_scidx',
                    help='**Control only**: suppresses over-correction when the control samples are noisy')
                ruvs_scidx_mode = ("control_only" if _scidx_lbl.startswith("Control")
                                    else "all_groups")
                # In control_only mode, have the user explicitly select the control group.
                # df_e is the initial Group-label guess built earlier (inferred from column
                # names). The condition after the data_editor isn't finalized yet, but df_e's
                # Group values can be used as the default group labels.
                if ruvs_scidx_mode == "control_only":
                    _group_candidates = sorted(set(df_e.iloc[:, 0].tolist()))
                    ruvs_control_group = st.selectbox(
                        'Select control group:',
                        _group_candidates,
                        key='norm_ruvs_ctrl_group',
                        help='Which group to treat as the control when estimating W. '
                             'Only this group\'s within-replicate variance is fed into scIdx. '
                             'The group candidates are inferred from the column names — if '
                             'they are changed in the data_editor below, the candidates '
                             'update accordingly')
            if use_ruvg or use_ruv3:
                ruv_k_input = st.number_input(
                    f'Number of {"RUVg" if use_ruvg else "RUV-III"} factors (k):',
                    min_value=1, max_value=10, value=2, step=1,
                    key='norm_ruvg_k')
                _src_lbl = st.radio(
                    'Control gene source:',
                    ('Empirical (bottom 5000 least-DE)',
                     'Ribosomal protein genes (^Rp[sl]\\d / ^RP[SL]\\d)',
                     'Housekeeping (curated subset, Eisenberg & Levanon 2013)',
                     'Custom (upload TSV / GMT)'),
                    index=1 if use_ruv3 else 0,
                    key='norm_ruvg_src',
                    help='**Empirical**: the bottom N genes from an initial fit\n'
                         '**Ribosomal**: assumes ribosomal protein genes are constant\n'
                         '**Housekeeping**: literature-standard HKGs\n'
                         '**Custom**: upload a TSV/GMT')
                _src_map = {'Empirical': 'empirical', 'Ribosomal': 'ribosomal',
                             'Housekeeping': 'housekeeping', 'Custom': 'custom'}
                ruvg_ctl_source = next(
                    (v for k_, v in _src_map.items() if _src_lbl.startswith(k_)),
                    'empirical')
                ruvg_species = st.radio(
                    'Species (for ribo/HKG pattern):',
                    ('mouse', 'human'), horizontal=True,
                    key='norm_ruvg_species')
                if ruvg_ctl_source == 'custom':
                    _ruvg_up = st.file_uploader(
                        'Control gene file (TSV/GMT, 1st col=gene name)',
                        type=['tsv', 'txt', 'gmt'], key='norm_ruvg_custom')
                    if _ruvg_up is not None:
                        try:
                            _txt = _ruvg_up.getvalue().decode('utf-8', errors='ignore')
                            if _ruvg_up.name.lower().endswith('.gmt'):
                                ruvg_custom_genes = [g for line in _txt.splitlines()
                                                      for g in line.split('\t')[2:]
                                                      if g.strip()]
                            else:
                                ruvg_custom_genes = [line.strip().split('\t')[0]
                                                      for line in _txt.splitlines()
                                                      if line.strip()]
                            ruvg_custom_genes = list(dict.fromkeys(ruvg_custom_genes))
                            st.caption(f"Custom control genes loaded: {len(ruvg_custom_genes)}")
                        except Exception as _e:
                            st.error(f"Parse failed: {_e}")

            # SVA/iSVA/RUVs/RUVg/RUV-III require Group protection -> hard error if group is off
            _any_latent = use_sva or use_isva or use_ruv or use_ruvg or use_ruv3
            if _any_latent and not group:
                _methods = []
                if use_sva: _methods.append("SVA")
                if use_isva: _methods.append("iSVA")
                if use_ruv: _methods.append("RUVs")
                if use_ruvg: _methods.append("RUVg")
                if use_ruv3: _methods.append("RUV-III")
                st.error(f"❌ To use **{' / '.join(_methods)}**, please turn **`Set group for vst and rlog?` ON**."
                         f" Protecting Group (mod=~Group) is required for latent-factor estimation — "
                         f"without protecting Group, even the biological contrast gets removed (Leek & Storey 2007 PLoS Genet, the design rationale behind the original SVA paper).\n\n"
                         f"Please turn the `Set group for vst and rlog?` checkbox above ON and run again.")
                st.stop()
            # NOTE: this is structurally mutually exclusive because the radio only allows selecting one latent_method.
            if use_edgeR_filter or group or use_batch or _any_latent:
                with st.form("Set_groups_and_batch"):
                    # Display appropriate message based on what group is being used for
                    group_usage_msg = "##### Group table for "
                    purposes = []
                    if use_edgeR_filter:
                        purposes.append("edgeR::filterByExpr filtering")
                    if group:
                        purposes.append("vst/rlog normalization")
                    if use_sva:
                        purposes.append("SVA (svaseq)")
                    if use_isva:
                        purposes.append("iSVA (DoISVA)")
                    if use_ruv:
                        purposes.append("RUVs")
                    if use_ruvg:
                        purposes.append("RUVg")
                    if use_ruv3:
                        purposes.append("RUV-III")
                    group_usage_msg += " AND ".join(purposes) if purposes else "filtering/normalization"
                    st.markdown(group_usage_msg)

                    if group or use_edgeR_filter:
                        edited_df_e = st.data_editor(df_e)
                        condition = edited_df_e.iloc[:,0].tolist()
                        st.write('Group: ' + '  '.join(condition))
                    else:
                        condition = df.columns.tolist()
                        batch = None

                    if use_batch:
                        edited_df_b = st.data_editor(df_b)
                        batch = edited_df_b['Batch'].tolist()
                        st.write('Group: ' + '  '.join(condition))
                        st.write('Batch: ' + '  '.join(batch))
                    else:
                        batch = None

                    group_submitted = st.form_submit_button("Set group/batch")

            # --- SVA n.sv detection (Calc_DESeq2-style: show the recommended value first, then let the user pick the count) ---
            # Clicking the "Detect recommended n.sv" button runs num.sv (BE method + Leek
            # method) on the raw counts and caches the result in session_state.
            # The result is shown via metrics, and the number_input below it
            # (default = BE) lets the user finalize the count actually used.
            if use_sva and group:
                st.markdown("##### SVA: number of surrogate variables")
                _sva_detect_col1, _sva_detect_col2 = st.columns([1, 3])
                with _sva_detect_col1:
                    _detect_clicked = st.button('Detect recommended n.sv',
                                                help='Runs num.sv() on the raw counts and computes the '
                                                     'recommended number via the BE (Buja-Eyuboglu) method '
                                                     'and the Leek method')
                if _detect_clicked:
                    try:
                        with st.spinner('Running num.sv...'):
                            import rpy2.robjects as ro
                            from rpy2.robjects import FloatVector
                            import rpy2.robjects as _robjects
                            ro.r("suppressMessages(library(sva))")
                            # Push raw counts (df, already int-rounded)
                            _r_vec = FloatVector(df.values.T.flatten())
                            _r_mat = _robjects.r.matrix(_r_vec,
                                                        nrow=len(df), ncol=len(df.columns),
                                                        byrow=False)
                            ro.r.assign('cts_detect', _r_mat)
                            ro.r('colnames(cts_detect) <- c(' +
                                 ','.join([f'"{c}"' for c in df.columns]) + ')')
                            ro.r('rownames(cts_detect) <- c(' +
                                 ','.join([f'"{r}"' for r in df.index]) + ')')
                            _cond_r = ro.StrVector([str(c) for c in condition])
                            ro.r.assign('cond_detect', _cond_r)
                            ro.r('''
                              mod_d  <- model.matrix(~as.factor(cond_detect))
                              mod0_d <- model.matrix(~1, data=data.frame(s=as.factor(cond_detect)))
                              n_sv_be   <- tryCatch(num.sv(as.matrix(cts_detect), mod_d, method='be'),
                                                    error=function(e) -1)
                              n_sv_leek <- tryCatch(num.sv(as.matrix(cts_detect), mod_d, method='leek'),
                                                    error=function(e) -1)
                            ''')
                            st.session_state['norm_n_sv_be']   = int(ro.r('n_sv_be')[0])
                            st.session_state['norm_n_sv_leek'] = int(ro.r('n_sv_leek')[0])
                    except Exception as _e:
                        st.error(f"n.sv detection failed: {_e}")

                # Show the detection result if it's cached in session_state
                _be   = st.session_state.get('norm_n_sv_be')
                _leek = st.session_state.get('norm_n_sv_leek')
                if _be is not None:
                    _m1, _m2 = st.columns(2)
                    with _m1:
                        st.metric("BE method (default)", _be if _be >= 0 else "Failed",
                                  help="Buja-Eyuboglu method (sva package default). "
                                       "Tends to estimate a larger number than the Leek method")
                    with _m2:
                        st.metric("Leek method", _leek if _leek >= 0 else "Failed",
                                  help="A more conservative estimate")
                    # Warning: BE >> Leek, or BE too high
                    if _leek is not None and _leek >= 0 and _be >= 0:
                        if _be > 10:
                            st.warning(f"⚠️ High n.sv ({_be}): the data may have a strong batch effect. "
                                       "Watch out for overfitting risk")
                        if _be > _leek * 2:
                            st.info(f"💡 BE ({_be}) is more than 2x Leek ({_leek}) → it is safer to use the "
                                    "more conservative Leek value, or start with a smaller number")

                # Input for the number of SVs to actually use (default = the BE detection value if present, otherwise 2)
                _default_n_sv = _be if (_be is not None and _be > 0) else 2
                n_sv_input = st.number_input(
                    'Number of SVs to use:',
                    min_value=1, max_value=20,
                    value=int(_default_n_sv), step=1,
                    key='norm_n_sv_input',
                    help='n.sv passed to svaseq(). Decide based on the detected values (BE/Leek) above. '
                         'Too many will also strip biological signal — starting with fewer is safer')

            # --- iSVA n.isv detection (same detect → finalize pattern as SVA) ---
            # The "Detect recommended n.isv" button runs isva::EstDimRMT and caches the
            # result in session_state. After it is displayed, number_input finalizes the value.
            if use_isva and group:
                st.markdown("##### iSVA: number of independent surrogate variables")
                _isva_detect_col1, _ = st.columns([1, 3])
                with _isva_detect_col1:
                    _detect_isva_clicked = st.button('Detect recommended n.isv',
                                                     help='Estimates the data\'s dimensionality via EstDimRMT '
                                                          '(Random Matrix Theory), then uses the value after '
                                                          'subtracting n_phenotype as the candidate ISV count')
                if _detect_isva_clicked:
                    try:
                        with st.spinner('Running EstDimRMT...'):
                            import rpy2.robjects as ro
                            from rpy2.robjects import FloatVector
                            import rpy2.robjects as _robjects
                            ro.r("suppressMessages(library(isva))")
                            # iSVA expects log/Gaussian-like input. Approximate the raw counts as a pseudo-vst via log2(x+1).
                            # The actual Run calc step uses rld_data (the vst/rlog output), so this is only a ballpark estimate.
                            _r_vec = FloatVector(df.values.T.flatten())
                            _r_mat = _robjects.r.matrix(_r_vec,
                                                        nrow=len(df), ncol=len(df.columns),
                                                        byrow=False)
                            ro.r.assign('cts_detect', _r_mat)
                            ro.r('colnames(cts_detect) <- c(' +
                                 ','.join([f'"{c}"' for c in df.columns]) + ')')
                            ro.r('rownames(cts_detect) <- c(' +
                                 ','.join([f'"{r}"' for r in df.index]) + ')')
                            ro.r('log_detect <- log2(as.matrix(cts_detect) + 1)')
                            ro.r('log_detect <- log_detect[rowSums(cts_detect) > 0, , drop=FALSE]')
                            ro.r('rmt_o <- tryCatch(EstDimRMT(log_detect, plot=FALSE), '
                                 'error=function(e) list(dim=-1))')
                            _rmt_dim = int(ro.r('rmt_o$dim')[0])
                            _n_pheno_lvls = len(set([str(c) for c in condition]))
                            _n_isv_auto = max(0, _rmt_dim - _n_pheno_lvls)
                            st.session_state['norm_isva_rmt_dim']  = _rmt_dim
                            st.session_state['norm_isva_n_pheno']  = _n_pheno_lvls
                            st.session_state['norm_isva_n_auto']   = _n_isv_auto
                    except Exception as _e:
                        st.error(f"n.isv detection failed: {_e}")

                _rmt_dim_cache = st.session_state.get('norm_isva_rmt_dim')
                if _rmt_dim_cache is not None:
                    _n_pheno = st.session_state.get('norm_isva_n_pheno', 0)
                    _n_auto  = st.session_state.get('norm_isva_n_auto',  0)
                    _m1, _m2, _m3 = st.columns(3)
                    with _m1:
                        st.metric("RMT estimated dim", _rmt_dim_cache if _rmt_dim_cache >= 0 else "Failed",
                                  help="Overall dimensionality estimated via Random Matrix Theory")
                    with _m2:
                        st.metric("n phenotype levels", _n_pheno,
                                  help="Number of Group levels (subtracted to obtain the ISV candidate count)")
                    with _m3:
                        st.metric("Recommended n.isv", _n_auto,
                                  help="RMT dim - n_phenotype. If 0 or below, no ISV is detectable")
                    if _n_auto == 0:
                        st.info("💡 RMT dim ≤ n_phenotype → no structural unwanted variation was detected. "
                                "If you still want to try, test a value like 1-3 in the input below")

                _default_n_isv = st.session_state.get('norm_isva_n_auto')
                if _default_n_isv is None or _default_n_isv <= 0:
                    _default_n_isv = 2
                n_isv_input = st.number_input(
                    'Number of ISVs to use:',
                    min_value=1, max_value=20,
                    value=int(_default_n_isv), step=1,
                    key='norm_n_isv_input',
                    help='ncomp passed to DoISVA(). The RMT estimate above minus n_phenotype is a rough '
                         'guide. Too many will also strip biological signal — starting with fewer is safer')

            if st.button('Run calc'):
                # Create temp directory first
                temp_dir = "temp/" + str(round(time.time()))

                if not os.path.exists('temp'):
                    os.mkdir('temp')
                else:
                    clear_old_directories("temp")
                    clear_old_files("temp")
                os.mkdir(temp_dir)

                # Apply edgeR::filterByExpr filtering first if enabled
                if use_edgeR_filter:
                    org_len = len(df)
                    st.markdown("#### Applying edgeR::filterByExpr filtering...")

                    import rpy2.robjects as ro
                    from rpy2.robjects.packages import importr

                    # Import edgeR
                    edgeR = importr('edgeR')

                    # Save DataFrame to CSV temporarily
                    filter_temp_csv = temp_dir + "/filter_temp.csv"
                    df.to_csv(filter_temp_csv)

                    # Create R code to set filter_groups
                    filter_groups_code = '"' + '", "'.join(condition) + '"'

                    # Run filterByExpr with group information
                    r_output = ro.r(f"""
                    library(edgeR)

                    # Read data from CSV
                    df_filter <- read.csv('{filter_temp_csv}', row.names=1, check.names=FALSE)

                    # Set parameters
                    min_count <- {filter_min_count}
                    min_total_count <- {filter_min_total_count}
                    min_prop <- {filter_min_prop}
                    large_n <- {filter_large_n}

                    # Set groups
                    filter_groups <- c({filter_groups_code})

                    cat('Number of samples:', ncol(df_filter), '\\n')
                    cat('Parameters: min.count=', min_count, ', min.total.count=', min_total_count, ', min.prop=', min_prop, ', large.n=', large_n, '\\n')

                    # Create group factor
                    group <- factor(filter_groups)
                    cat('Groups:', as.character(group), '\\n')
                    group_table <- table(group)
                    cat('Group sizes:', paste(names(group_table), '=', group_table, collapse=', '), '\\n')
                    smallest_group <- min(group_table)
                    cat('Smallest group size:', smallest_group, '\\n')
                    min_samples_needed <- ceiling(smallest_group * min_prop)
                    cat('Minimum samples needed (', min_prop, ' of smallest group):', min_samples_needed, '\\n')
                    cat('Note: Since smallest group (', smallest_group, ') is ', ifelse(smallest_group >= large_n, '>=', '<'), ' large.n (', large_n, '), edgeR will use ', ifelse(smallest_group >= large_n, 'standard', 'modified'), ' calculation.\\n\\n')

                    # Create DGEList object
                    dge <- DGEList(counts=df_filter, group=group)

                    # Apply filterByExpr
                    keep <- filterByExpr(dge, min.count=min_count, min.total.count=min_total_count, min.prop=min_prop, large.n=large_n)
                    cat('Genes passing filter:', sum(keep), 'out of', length(keep), '\\n')

                    filtered_genes <- rownames(df_filter)[keep]
                    """)

                    # Get the filtered gene names
                    filtered_genes = list(ro.r['filtered_genes'])
                    df = df.loc[filtered_genes]

                    st.write(f"**Filter parameters:**")
                    st.write(f"- min.count={filter_min_count}, min.total.count={filter_min_total_count}, min.prop={filter_min_prop}, large.n={filter_large_n}")
                    st.write(f"- Groups: {', '.join(set(condition))}")
                    st.write(f"**Result:** From {org_len} to {len(df)} genes ({len(df)/org_len*100:.1f}% retained, {org_len - len(df)} genes removed).")
                    st.write(df.head(3))
                    st.markdown("---")

                # If group checkbox is OFF for vst/rlog, use sample names instead of edited groups
                # This needs to be done BEFORE edgeR filtering uses 'condition'
                vst_rlog_condition = condition if group else [str(i) for i in df.columns.tolist()]

                # Convert DataFrame to R matrix using rpy2 directly (avoiding pandas2ri.iteritems issue)
                from rpy2.robjects import FloatVector, StrVector, IntVector
                import rpy2.robjects as robjects

                # Flatten dataframe to vector (column-major order for R)
                r_vector = FloatVector(df.values.T.flatten())

                # Create R matrix with proper dimensions
                r_matrix = robjects.r.matrix(r_vector, nrow=len(df), ncol=len(df.columns), byrow=False)

                # Assign to R environment first
                ro.r.assign('cts', r_matrix)

                # Set column and row names in R
                ro.r('colnames(cts) <- c(' + ','.join([f'"{c}"' for c in df.columns]) + ')')
                ro.r('rownames(cts) <- c(' + ','.join([f'"{r}"' for r in df.index]) + ')')

                #convert to a vector first (use vst_rlog_condition for DESeq2)
                r_condition =  ro.StrVector(vst_rlog_condition)
                ro.r.assign('condition', r_condition)
                ro.r.assign('temp_dir', temp_dir)


                ro.r("make_coldata2()")

                if convert_to == 'rlog':
                    if group:
                        ro.r('calc_rlog()')
                    else:
                        ro.r('calc_rlog_no_group()')
                else:
                    if group:
                        ro.r('calc_vst()')
                    else:
                        ro.r('calc_vst_no_group()')

                # df_conv = ro.conversion.rpy2py(rld) doesn't work well
                rld_path = temp_dir + '/rld.tsv'
                df_conv = pd.read_csv(rld_path, sep = '\t', header = 0)
                content = df_conv.columns.tolist()
                content[0] = 'Gene'
                df_conv.columns = content
                df_conv.set_index("Gene", inplace = True)
          #      os.unlink(temp_dir + "/rld.tsv")


                # --- Unwanted variation correction (known batch + SVA + iSVA + RUVs) ---
                # If any of these are enabled, run svaseq / DoISVA / RUVs / removeBatchEffect
                # together on the R side, estimate factors from the raw counts (cts) or the
                # log matrix (rld_data), and apply them to rld_data.
                _has_batch_input = bool(batch) and any(batch)
                # The latent factor methods are mutually exclusive via the radio (sidebar's
                # `latent_method`), so no additional mutex check is needed here.
                _do_correction = ((use_batch and _has_batch_input)
                                  or use_sva or use_isva or use_ruv
                                  or use_ruvg or use_ruv3
                                  or (ext_cov_df is not None and ext_cov_df.shape[1] > 0))
                if _do_correction:
                    from sklearn.decomposition import PCA

                    # ----- Pass scalar flags to R -----
                    ro.r.assign('use_batch_r', bool(use_batch and _has_batch_input))
                    ro.r.assign('use_sva_r',   bool(use_sva))
                    ro.r.assign('use_isva_r',  bool(use_isva))
                    ro.r.assign('use_ruv_r',   bool(use_ruv))
                    ro.r.assign('use_ruvg_r',  bool(use_ruvg))
                    ro.r.assign('use_ruv3_r',  bool(use_ruv3))
                    ro.r.assign('n_sv_input',  int(n_sv_input))
                    ro.r.assign('n_isv_input', int(n_isv_input))
                    ro.r.assign('ruv_k_input', int(ruv_k_input))
                    ro.r.assign('ruvs_scidx_mode', ruvs_scidx_mode)
                    ro.r.assign('ruvg_ctl_source', ruvg_ctl_source)
                    ro.r.assign('ruvg_species', ruvg_species)
                    if ruvg_custom_genes:
                        ro.r.assign('ruvg_custom_genes',
                                     ro.StrVector(list(ruvg_custom_genes)))
                    else:
                        ro.r('if (exists("ruvg_custom_genes")) rm(ruvg_custom_genes)')

                    # When adding an external latent factor (SV etc.) as a covariate, align
                    # it to the sample order before passing it in
                    _ext_ok = False
                    if ext_cov_df is not None and ext_cov_df.shape[1] > 0:
                        _samples = [str(c) for c in df.columns]
                        _e = ext_cov_df.copy(); _e.index = [str(i) for i in _e.index]
                        _al = _e.reindex(_samples)
                        if _al.isna().all(axis=1).any():
                            # Collapse every delimiter ('-'/'_'/'.'/whitespace) to '_' to build
                            # the matching key (this normalized name is only for matching — the
                            # output name stays as the original _samples). Because LRT writes
                            # '-' -> '_' during R-safe sanitization, align raw 'pre-1' (raw) and
                            # 'pre_1' (cov) to 'pre_1' so they match (matching on '\W+' alone
                            # would miss this).
                            _nm = {re.sub(r'[\W_]+', '_', str(i)): i for i in _e.index}
                            _al = _e.reindex([_nm.get(re.sub(r'[\W_]+', '_', s)) for s in _samples])
                            _al.index = _samples
                        if _al.isna().all(axis=1).any() and len(_e) == len(_samples):
                            _al = _e.copy(); _al.index = _samples
                            st.warning("The sample names in the external latent factors did not match, so rows were aligned by order instead.")
                        if not _al.isna().all(axis=1).any():
                            _al.to_csv(temp_dir + '/external_covariates_in.tsv', sep='\t')
                            ro.r.assign('ext_cov_path_r', temp_dir + '/external_covariates_in.tsv')
                            _ext_ok = True
                        else:
                            st.error("Could not align the external latent factors to the samples. Skipping.")
                    ro.r.assign('use_ext_cov_r', bool(_ext_ok))

                    if _has_batch_input:
                        batch_code = '"' + '", "'.join(batch) + '"'
                        st.write("Batch to R:")
                        st.write(batch_code)
                        ro.r(f'batch <- c({batch_code})')
                    else:
                        ro.r('batch <- NULL')

                    # design: protect the Group contrast (limma User's Guide §9.4)
                    if group:
                        st.info("removeBatchEffect: preserving the Group contrast via `design=model.matrix(~Group)`.")
                        ro.r('design <- model.matrix(~as.factor(condition))')
                    else:
                        st.warning("Group not set: `design=NULL` (only the per-batch mean is corrected). "
                                   "Setting Group is recommended if you want Control to converge, or if using SVA/RUVs.")
                        ro.r('design <- NULL')

                    # mod / mod0: for SVA, iSVA, RUVs, RUVg, RUV-III (Group is required)
                    if (use_sva or use_isva or use_ruv or use_ruvg or use_ruv3) and group:
                        ro.r('mod  <- model.matrix(~as.factor(condition))')
                        ro.r('mod0 <- model.matrix(~1, data=data.frame(s=as.factor(condition)))')
                    else:
                        ro.r('mod  <- NULL; mod0 <- NULL')

                    # Status trackers — read on the Python side to determine "what was actually applied"
                    ro.r('sva_status   <- "skipped"; sva_n_produced  <- 0')
                    ro.r('isva_status  <- "skipped"; isva_n_produced <- 0')
                    ro.r('ruv_status   <- "skipped"; ruv_n_produced  <- 0')
                    ro.r('ruvg_status  <- "skipped"; ruvg_n_produced <- 0')
                    ro.r('ruv3_status  <- "skipped"; ruv3_n_produced <- 0')
                    # ref_group prefers the user's selection in control_only mode, and
                    # otherwise falls back to condition[0] (the first entry in sample-sheet order).
                    _norm_ref = (ruvs_control_group
                                  if (ruvs_scidx_mode == "control_only"
                                      and ruvs_control_group)
                                  else (str(condition[0]) if 'condition' in dir() else ""))
                    ro.r.assign('ref_group_r', str(_norm_ref))

                    # Sink R's cat output to a log file (shown in a Streamlit expander)
                    # NOTE: R identifiers can't start with `_` -> use `log_path_r`
                    _log_path = os.path.join(temp_dir, "correction_log.txt").replace("\\", "/")
                    ro.r.assign('log_path_r', _log_path)

                    # Remove any leftover latent-factor file from a previous run so the download isn't stale
                    try:
                        os.remove(temp_dir + '/latent_covariates.tsv')
                    except OSError:
                        pass

                    ro.r(f'''
                    suppressMessages({{
                      library(limma)
                      if (use_sva_r)  library(sva)
                      if (use_isva_r) library(isva)
                      if (use_ruv_r || use_ruvg_r || use_ruv3_r) library(RUVSeq)
                      if (use_ruv3_r) library(ruv)
                    }})
                    # Helpers for control gene selection (RUVg / RUV-III)
                    source("pages/deseq2_func.R", local = TRUE)
                    sink(log_path_r, split=TRUE)
                    cat('--- removeBatchEffect orchestration ---\\n')
                    cat('use_batch:', use_batch_r, ' use_sva:', use_sva_r,
                        ' use_isva:', use_isva_r, ' use_ruv:', use_ruv_r, '\\n')
                    cat('n_sv_input received:', n_sv_input,
                        ' n_isv_input:', n_isv_input,
                        ' ruv_k_input:', ruv_k_input, '\\n')
                    rld_data <- as.matrix(read.table("{rld_path}", header=TRUE, row.names=1,
                                                     sep="\t", check.names=FALSE))
                    cat('rld_data dim:', dim(rld_data), '\\n')
                    cat('cts dim:', dim(cts), ' zero-rows:', sum(rowSums(cts) == 0), '\\n')

                    covariates_list <- list()

                    # ----- SVA (svaseq on raw counts `cts`) -----
                    # n_sv_input is already finalized in the UI (Calc_DESeq2-style: detect -> display -> user confirms).
                    if (use_sva_r && !is.null(mod)) {{
                      n_sv_use <- as.integer(n_sv_input)
                      cat('SVA: n.sv requested =', n_sv_use, '\\n')
                      # An all-zero row causes NaN in svaseq's internal moderated log,
                      # which makes the IRW fail, so filter them out beforehand (R
                      # identifiers can't start with `_`)
                      nonzero_rows <- rowSums(cts) > 0
                      cts_for_sva <- cts[nonzero_rows, , drop=FALSE]
                      cat('SVA: cts dim after zero-row filter:', dim(cts_for_sva), '\\n')
                      if (n_sv_use > 0 && nrow(cts_for_sva) > 0) {{
                        svseq <- tryCatch(
                          svaseq(as.matrix(cts_for_sva), mod, mod0, n.sv=n_sv_use),
                          error=function(e) {{
                            cat('svaseq ERROR:', conditionMessage(e), '\\n')
                            sva_status <<- paste('error:', conditionMessage(e))
                            NULL
                          }}
                        )
                        if (!is.null(svseq) && !is.null(svseq$sv)) {{
                          sv_mat <- if (is.vector(svseq$sv)) matrix(svseq$sv, ncol=1) else svseq$sv
                          colnames(sv_mat) <- paste0('SV', seq_len(ncol(sv_mat)))
                          covariates_list[['SVs']] <- sv_mat
                          sva_status <<- 'ok'
                          sva_n_produced <<- ncol(sv_mat)
                          cat('SVA: produced', ncol(sv_mat), 'surrogate variables\\n')
                          cat('SVA: SV column variance:\\n')
                          print(apply(sv_mat, 2, var))
                          cat('SVA: SV column summary (sv1):\\n')
                          print(summary(sv_mat[,1]))
                        }} else if (is.null(svseq)) {{
                          cat('SVA: svaseq returned NULL\\n')
                          if (sva_status == 'skipped') sva_status <<- 'svaseq returned NULL'
                        }} else {{
                          cat('SVA: svseq$sv is NULL/empty\\n')
                          sva_status <<- 'svseq$sv NULL'
                        }}
                      }} else {{
                        cat('SVA: n.sv=', n_sv_use, ', non-zero rows=', nrow(cts_for_sva),
                            ' — skipping\\n')
                        sva_status <<- paste0('skipped (n_sv=', n_sv_use,
                                              ', nonzero_rows=', nrow(cts_for_sva), ')')
                      }}
                    }}

                    # ----- iSVA (DoISVA on log matrix `rld_data`) -----
                    # Teschendorff 2011 Bioinformatics: ICA-based latent factor extraction.
                    # Mathematically different from SVA (orthogonal vs independent components).
                    # Takes rld_data (the vst/rlog output) as input (log/Gaussian-like is required).
                    if (use_isva_r && !is.null(mod)) {{
                      n_isv_use <- as.integer(n_isv_input)
                      cat('iSVA: n.isv requested =', n_isv_use, '\\n')
                      # rld_data shouldn't have all-zero rows (it's post rlog/vst), but check anyway to be safe
                      if (n_isv_use > 0 && nrow(rld_data) > 0) {{
                        isva_obj <- tryCatch(
                          DoISVA(data.m=rld_data,
                                 pheno.v=as.factor(condition),
                                 cf.m=NULL, factor.log=FALSE,
                                 ncomp=n_isv_use, icamethod="JADE"),
                          error=function(e) {{
                            cat('DoISVA ERROR:', conditionMessage(e), '\\n')
                            isva_status <<- paste('error:', conditionMessage(e))
                            NULL
                          }}
                        )
                        if (!is.null(isva_obj) && !is.null(isva_obj$isv)) {{
                          isv_mat <- if (is.vector(isva_obj$isv))
                                       matrix(isva_obj$isv, ncol=1)
                                     else isva_obj$isv
                          colnames(isv_mat) <- paste0('ISV', seq_len(ncol(isv_mat)))
                          covariates_list[['ISVs']] <- isv_mat
                          isva_status <<- 'ok'
                          isva_n_produced <<- ncol(isv_mat)
                          cat('iSVA: produced', ncol(isv_mat), 'independent surrogate variables\\n')
                          cat('iSVA: ISV column variance:\\n'); print(apply(isv_mat, 2, var))
                        }} else if (is.null(isva_obj)) {{
                          if (isva_status == 'skipped') isva_status <<- 'DoISVA returned NULL'
                        }} else {{
                          cat('iSVA: isva_obj$isv is NULL/empty\\n')
                          isva_status <<- 'isva_obj$isv NULL'
                        }}
                      }} else {{
                        cat('iSVA: n.isv=', n_isv_use, ' — skipping\\n')
                        isva_status <<- paste0('skipped (n_isv=', n_isv_use, ')')
                      }}
                    }}

                    # ----- RUVs (replicate-based) — with scIdx mode support -----
                    if (use_ruv_r && !is.null(mod)) {{
                      cond_factor <- as.factor(condition)
                      unique_cond <- levels(cond_factor)
                      scIdx <- NULL
                      if (ruvs_scidx_mode == 'control_only') {{
                        ref_use <- if (nchar(ref_group_r) > 0) ref_group_r else unique_cond[1]
                        members <- which(cond_factor == ref_use)
                        if (length(members) < 2) {{
                          cat('RUVs control_only: ref group has <2 samples, skipping\\n')
                          ruv_status <<- 'skipped: ref n<2'
                        }} else {{
                          scIdx <- matrix(members, nrow=1)
                          cat('RUVs: control_only mode, ref =', ref_use, ', n =',
                              length(members), '\\n')
                        }}
                      }} else {{
                        max_reps <- max(table(cond_factor))
                        if (max_reps < 2) {{
                          cat('RUVs: all_groups requires >=2 replicates, skipping\\n')
                          ruv_status <<- 'skipped: no replicates'
                        }} else {{
                          scIdx <- matrix(-1, nrow=length(unique_cond), ncol=max_reps)
                          for (i in seq_along(unique_cond)) {{
                            mm <- which(cond_factor == unique_cond[i])
                            scIdx[i, seq_along(mm)] <- mm
                          }}
                        }}
                      }}
                      if (!is.null(scIdx)) {{
                        ruv_out <- tryCatch(
                          RUVs(as.matrix(cts), cIdx=rownames(cts),
                               k=as.integer(ruv_k_input), scIdx=scIdx, isLog=FALSE),
                          error=function(e) {{
                            cat('RUVs ERROR:', conditionMessage(e), '\\n')
                            ruv_status <<- paste('error:', conditionMessage(e))
                            NULL
                          }}
                        )
                        if (!is.null(ruv_out) && !is.null(ruv_out$W)) {{
                          W_mat <- ruv_out$W
                          colnames(W_mat) <- paste0('RUVs', seq_len(ncol(W_mat)))
                          covariates_list[['RUVs']] <- W_mat
                          ruv_status <<- 'ok'
                          ruv_n_produced <<- ncol(W_mat)
                          cat('RUVs: produced', ncol(W_mat), 'factors\\n')
                          print(apply(W_mat, 2, var))
                        }}
                      }}
                    }}

                    # ----- RUVg (control gene-based) -----
                    if (use_ruvg_r && !is.null(mod)) {{
                      coldata_df <- data.frame(condition = as.factor(condition))
                      ctl_genes <- .select_control_genes(as.matrix(cts), coldata_df,
                                                          source = ruvg_ctl_source,
                                                          species = ruvg_species)
                      cat('RUVg: # control genes =', length(ctl_genes), '\\n')
                      if (length(ctl_genes) < 50) {{
                        cat('RUVg: too few control genes (<50), skipping\\n')
                        ruvg_status <<- paste0('skipped: only ', length(ctl_genes), ' ctl genes')
                      }} else {{
                        ruvg_out <- tryCatch(
                          RUVg(as.matrix(cts), cIdx=ctl_genes,
                               k=as.integer(ruv_k_input), isLog=FALSE),
                          error=function(e) {{
                            cat('RUVg ERROR:', conditionMessage(e), '\\n')
                            ruvg_status <<- paste('error:', conditionMessage(e))
                            NULL
                          }}
                        )
                        if (!is.null(ruvg_out) && !is.null(ruvg_out$W)) {{
                          Wg_mat <- ruvg_out$W
                          colnames(Wg_mat) <- paste0('RUVg', seq_len(ncol(Wg_mat)))
                          covariates_list[['RUVg']] <- Wg_mat
                          ruvg_status <<- 'ok'
                          ruvg_n_produced <<- ncol(Wg_mat)
                          cat('RUVg: produced', ncol(Wg_mat), 'factors\\n')
                          print(apply(Wg_mat, 2, var))
                        }}
                      }}
                    }}

                    # ----- RUV-III (replicate + control gene) -----
                    if (use_ruv3_r && !is.null(mod)) {{
                      coldata_df <- data.frame(condition = as.factor(condition))
                      ctl_genes <- .select_control_genes(as.matrix(cts), coldata_df,
                                                          source = ruvg_ctl_source,
                                                          species = ruvg_species)
                      cat('RUV-III: # control genes =', length(ctl_genes), '\\n')
                      if (length(ctl_genes) < 50) {{
                        cat('RUV-III: too few control genes (<50), skipping\\n')
                        ruv3_status <<- paste0('skipped: only ', length(ctl_genes), ' ctl genes')
                      }} else {{
                        # Y takes rld_data (vst/rlog) as a log-scale Gaussian-like input
                        Y3 <- t(rld_data)
                        ctl_log3 <- colnames(Y3) %in% ctl_genes
                        M3 <- model.matrix(~ 0 + as.factor(condition))
                        colnames(M3) <- levels(as.factor(condition))
                        k_use3 <- as.integer(ruv_k_input)
                        ruv3_obj <- tryCatch(
                          ruv::RUVIII(Y=Y3, M=M3, ctl=ctl_log3, k=k_use3,
                                       return.info=TRUE),
                          error=function(e) {{
                            cat('RUV-III ERROR:', conditionMessage(e), '\\n')
                            ruv3_status <<- paste('error:', conditionMessage(e))
                            NULL
                          }}
                        )
                        if (!is.null(ruv3_obj) && !is.null(ruv3_obj$newY)) {{
                          removed3 <- Y3 - ruv3_obj$newY
                          svd3 <- svd(removed3, nu=k_use3, nv=0)
                          W3 <- svd3$u %*% diag(svd3$d[seq_len(k_use3)], nrow=k_use3)
                          colnames(W3) <- paste0('RUVIII', seq_len(k_use3))
                          rownames(W3) <- rownames(Y3)
                          covariates_list[['RUVIII']] <- W3
                          ruv3_status <<- 'ok'
                          ruv3_n_produced <<- k_use3
                          cat('RUV-III: produced', k_use3, 'factors (SVD of Y-newY)\\n')
                          print(apply(W3, 2, var))
                        }}
                      }}
                    }}

                    # ----- Add an external latent factor (e.g. an SV computed by DESeq2-LRT) as a covariate -----
                    if (exists("use_ext_cov_r") && isTRUE(use_ext_cov_r)) {{
                      ext_cov <- as.matrix(read.table(ext_cov_path_r, header=TRUE,
                                                      row.names=1, sep="\t", check.names=FALSE))
                      # Align the sample order to rld_data (prefer matching by row name)
                      if (all(colnames(rld_data) %in% rownames(ext_cov)))
                        ext_cov <- ext_cov[colnames(rld_data), , drop=FALSE]
                      covariates_list[['external']] <- ext_cov
                      cat('External latent factors added:', ncol(ext_cov),
                          '(', paste(colnames(ext_cov), collapse=','), ')\\n')
                    }}

                    # ----- Compose covariates matrix -----
                    covariates_mat <- if (length(covariates_list) > 0)
                      do.call(cbind, covariates_list) else NULL
                    if (!is.null(covariates_mat)) {{
                      # Mean-center the latent factors so they are orthogonal to the model's
                      # intercept. Example: DoISVA(ncomp=1) can return a near-constant ISV
                      # whose mean is not 0, which is collinear with the intercept if left
                      # as-is -> removeBatchEffect's coefficients diverge and the corrected
                      # output blows up to values like ±90. After centering, drop any
                      # near-constant (variance ~0) columns.
                      covariates_mat <- scale(covariates_mat, center=TRUE, scale=FALSE)
                      attr(covariates_mat, "scaled:center") <- NULL
                      .keep_cov <- apply(covariates_mat, 2,
                                         function(z) is.finite(sd(z)) && sd(z) > 1e-8)
                      if (any(!.keep_cov))
                        cat('Dropped degenerate (near-constant) latent factors:',
                            paste(colnames(covariates_mat)[!.keep_cov], collapse=','), '\\n')
                      covariates_mat <- covariates_mat[, .keep_cov, drop=FALSE]
                      if (ncol(covariates_mat) == 0) covariates_mat <- NULL
                    }}
                    if (!is.null(covariates_mat)) {{
                      cat('removeBatchEffect covariates total:', ncol(covariates_mat),
                          '(', paste(colnames(covariates_mat), collapse=','), ')\\n')
                      # Write out the latent factors (SV/ISV/RUV) with samples as rows, so
                      # that DESeq2-LRT etc. can use the same latent factor as a covariate
                      # and keep the visualization and DE correction consistent.
                      cov_out <- as.data.frame(covariates_mat)
                      rownames(cov_out) <- colnames(rld_data)
                      write.table(cov_out, file=file.path(temp_dir, "latent_covariates.tsv"),
                                  sep="\t", quote=FALSE, col.names=NA)
                    }}

                    # ----- removeBatchEffect -----
                    rbe_args <- list(x=rld_data)
                    if (use_batch_r && !is.null(batch) && length(batch) > 0) {{
                      rbe_args$batch <- as.factor(batch)
                      cat('removeBatchEffect: using known batch\\n')
                    }}
                    if (!is.null(covariates_mat)) rbe_args$covariates <- covariates_mat
                    if (!is.null(design))         rbe_args$design     <- design
                    rld_batch_removed <- do.call(removeBatchEffect, rbe_args)

                    write.table(rld_batch_removed,
                                file=file.path(temp_dir, "rld_batch_removed.tsv"),
                                sep="\t", quote=FALSE)
                    cat('--- correction done ---\\n')
                    # max abs diff diagnostic
                    max_diff_val <- max(abs(rld_data - rld_batch_removed))
                    cat('max |before - after|:', max_diff_val, '\\n')
                    sink()
                    ''')
                    df_conv_batch_removed = pd.read_csv(temp_dir + '/rld_batch_removed.tsv',
                                                        sep='\t', header=0, index_col=0)

                    # --- Get the factor counts actually applied on the R side ---
                    _sva_status      = str(ro.r('sva_status')[0])
                    _sva_n_produced  = int(ro.r('sva_n_produced')[0])
                    _isva_status     = str(ro.r('isva_status')[0])
                    _isva_n_produced = int(ro.r('isva_n_produced')[0])
                    _ruv_status      = str(ro.r('ruv_status')[0])
                    _ruv_n_produced  = int(ro.r('ruv_n_produced')[0])
                    _ruvg_status     = str(ro.r('ruvg_status')[0])
                    _ruvg_n_produced = int(ro.r('ruvg_n_produced')[0])
                    _ruv3_status     = str(ro.r('ruv3_status')[0])
                    _ruv3_n_produced = int(ro.r('ruv3_n_produced')[0])

                    # --- Methods summary banner (based on the actual state on the R side) ---
                    _applied = []
                    _failed  = []
                    if use_batch and _has_batch_input:
                        _applied.append('known batch')
                    if use_sva:
                        if _sva_status == 'ok' and _sva_n_produced > 0:
                            _applied.append(f'SVA (svaseq, {_sva_n_produced} SVs)')
                        else:
                            _failed.append(f'SVA ({_sva_status})')
                    if use_isva:
                        if _isva_status == 'ok' and _isva_n_produced > 0:
                            _applied.append(f'iSVA (DoISVA, {_isva_n_produced} ISVs)')
                        else:
                            _failed.append(f'iSVA ({_isva_status})')
                    if use_ruv:
                        if _ruv_status == 'ok' and _ruv_n_produced > 0:
                            _applied.append(f'RUVs ({ruvs_scidx_mode}, k={_ruv_n_produced})')
                        else:
                            _failed.append(f'RUVs ({_ruv_status})')
                    if use_ruvg:
                        if _ruvg_status == 'ok' and _ruvg_n_produced > 0:
                            _applied.append(f'RUVg ({ruvg_ctl_source}, k={_ruvg_n_produced})')
                        else:
                            _failed.append(f'RUVg ({_ruvg_status})')
                    if use_ruv3:
                        if _ruv3_status == 'ok' and _ruv3_n_produced > 0:
                            _applied.append(f'RUV-III ({ruvg_ctl_source}, k={_ruv3_n_produced})')
                        else:
                            _failed.append(f'RUV-III ({_ruv3_status})')
                    if _ext_ok:
                        _applied.append(f'external latent factors ({ext_cov_df.shape[1]})')

                    if _applied:
                        st.success(f"✓ Applied removeBatchEffect with: **{' + '.join(_applied)}** "
                                   f"(design={'~Group' if group else 'NULL'})")
                    else:
                        st.error("❌ removeBatchEffect was called but no covariates were produced "
                                 "(matrix unchanged). See R log below.")
                    if _failed:
                        st.warning(f"⚠️ The following corrections were not applied: **{', '.join(_failed)}**")

                    # --- Show the R diagnostic log in an expander (for debugging, normally commented out) ---
                    # Un-comment the following when needed to check the dim / variance /
                    # error details of svaseq / RUVs. The R sink itself still runs
                    # regardless, and is left behind as a file at temp_dir/correction_log.txt.
                    # _log_file = os.path.join(temp_dir, "correction_log.txt")
                    # if os.path.exists(_log_file):
                    #     with open(_log_file) as _f:
                    #         _log_content = _f.read()
                    #     with st.expander("🔍 R correction log (svaseq / RUVs / removeBatchEffect)"):
                    #         st.code(_log_content, language='text')

                    # Scatter: before vs after
                    fig, ax = plt.subplots(figsize=(10, 10))
                    sns.scatterplot(x=df_conv.values.flatten(),
                                    y=df_conv_batch_removed.values.flatten(), alpha=0.1)
                    plt.xlabel('Before correction', fontsize=16)
                    plt.ylabel('After correction', fontsize=16)
                    plt.title('Comparison before and after unwanted-variation correction')
                    st.pyplot(fig)

                    # PCA before/after — color by Group (or batch fallback)
                    _hue = condition if group else (batch if _has_batch_input else None)
                    _hue_label = 'Group' if group else ('Batch' if _has_batch_input else None)
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
                    pca = PCA(n_components=2)
                    pca_result_before = pca.fit_transform(df_conv.T)
                    pca_result_after  = pca.fit_transform(df_conv_batch_removed.T)
                    sns.scatterplot(x=pca_result_before[:, 0], y=pca_result_before[:, 1],
                                    hue=_hue, ax=ax1, s=400, alpha=0.5)
                    ax1.set_title('PCA Before Correction', fontsize=30)
                    ax1.set_xlabel('PC1', fontsize=24); ax1.set_ylabel('PC2', fontsize=24)
                    if _hue_label: ax1.legend(title=_hue_label)
                    sns.scatterplot(x=pca_result_after[:, 0], y=pca_result_after[:, 1],
                                    hue=_hue, ax=ax2, s=400, alpha=0.5)
                    ax2.set_title('PCA After Correction', fontsize=30)
                    ax2.set_xlabel('PC1', fontsize=24); ax2.set_ylabel('PC2', fontsize=24)
                    if _hue_label: ax2.legend(title=_hue_label)
                    plt.tight_layout()
                    st.pyplot(fig)

                    df_conv = df_conv_batch_removed

                os.unlink(temp_dir + "/rld.tsv")

                if os.path.exists(temp_dir + "/rld_batch_removed.tsv"):
                    os.unlink(temp_dir + "/rld_batch_removed.tsv")

                # Build the suffix that reflects the applied correction method(s) in the
                # filename. Uses the factor count actually produced on the R side
                # (reflecting any silent failure).
                # Example: ".batchRemoved.SVA3" / ".ISVA2" / ".RUVs2" / ".batchRemoved"
                # No suffix is added if everything is OFF / silently failed.
                if _do_correction:
                    if use_batch and _has_batch_input:
                        correction_word += '.batchRemoved'
                    if use_sva and _sva_status == 'ok' and _sva_n_produced > 0:
                        correction_word += f'.SVA{_sva_n_produced}'
                    if use_isva and _isva_status == 'ok' and _isva_n_produced > 0:
                        correction_word += f'.ISVA{_isva_n_produced}'
                    if use_ruv and _ruv_status == 'ok' and _ruv_n_produced > 0:
                        correction_word += f'.RUVs{_ruv_n_produced}'
                    if use_ruvg and _ruvg_status == 'ok' and _ruvg_n_produced > 0:
                        correction_word += f'.RUVg{_ruvg_n_produced}'
                    if use_ruv3 and _ruv3_status == 'ok' and _ruv3_n_produced > 0:
                        correction_word += f'.RUVIII{_ruv3_n_produced}'

                rlog_finish = True
                log_transform = "None"

        else:
            st.session_state.use_R = False # not rlog/vst

        if (convert_to not in ['rlog', 'vst']) or (rlog_finish):

            st.write('Converted:')
            st.write(df_conv.iloc[:4,:7])


            log_transform_word = ''
            if log_transform  != "None":
                if log_transform == 'asinh (hyperbolic arcsine transformation)':
                    df_conv = np.arcsinh(df_conv)
                    log_transform_word = ".asinh"
                if log_transform == 'log2(x+1)':
                    df_conv = np.log2(df_conv+1)
                    log_transform_word = ".log2"
                if log_transform == 'log10(x+1)':
                    df_conv = np.log10(df_conv+1)
                    log_transform_word = ".log10"
                if log_transform == 'ln(x+1)':
                    df_conv = np.log1p(df_conv)
                    log_transform_word = ".ln"

                st.write('Transformed:')
                st.write(df_conv.iloc[:4,:7])


            fig, ax = plt.subplots()
            if log_transform != "None":
                ax = sns.boxplot(data = df_conv)
                ax.set_ylabel("transformed value", fontsize = 14)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
                ax.tick_params(axis='y', labelsize=8)

            else:
                ax = sns.boxplot(data = np.log1p(df_conv))
                ax.set_ylabel("ln(transformed value+1)", fontsize = 14)
                ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
                ax.tick_params(axis='y', labelsize=8)

            ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
            ax.tick_params(axis='y', labelsize=8)
            st.pyplot(fig )

            # RLE plot for normalized data
            st.markdown("### RLE (Relative Log Expression) Plot - Normalized Data")

            with st.expander("ℹ️ About the RLE plot"):
                st.info("""
                **RLE (Relative Log Expression) Plot** explanation:

                A plot comparing each sample's expression levels to the median across all samples.

                - **Calculation method**: For each gene, calculate the median across all samples and plot the difference between each sample value and the median
                - **Ideal state**: All boxes centered around 0 with narrow width
                - **Problematic case**: Specific samples far from 0 or wide box width

                This plot is useful for confirming normalization effects and batch effects.
                """)
            # Use the normalized data (df_conv) for RLE calculation
            if log_transform != "None":
                # If already log-transformed, use the data as is
                log_norm_data = df_conv
            else:
                # If not log-transformed, apply log transformation for RLE calculation
                log_norm_data = np.log1p(df_conv)

            # Calculate median expression for each gene across all samples
            median_expression = log_norm_data.median(axis=1)

            # Calculate RLE values
            rle_data = log_norm_data.subtract(median_expression, axis=0)

            # Create RLE plot
            fig_rle, ax_rle = plt.subplots(figsize=(10, 6))
            ax_rle = sns.boxplot(data=rle_data)
            ax_rle.set_ylabel("RLE", fontsize=14)
            ax_rle.set_xlabel("Samples", fontsize=14)
            ax_rle.set_title("Relative Log Expression (RLE) Plot - After Normalization", fontsize=16)
            ax_rle.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            ax_rle.set_xticklabels(ax_rle.get_xticklabels(), rotation=90, fontsize=8)
            ax_rle.tick_params(axis='y', labelsize=8)
            plt.tight_layout()
            st.pyplot(fig_rle)

            if show_cor:
                correlation_coefficients = df.corr()
                fig_c, ax_c = plt.subplots() #this shape is required to avoid an error
                ax_c = sns.heatmap(correlation_coefficients, vmax=1, vmin=-1, cmap='seismic', square=True,
                    annot=False, xticklabels=1, yticklabels=1)
                st.pyplot(fig_c)


            # Insert the correction_word (combination of .batchRemoved / .SVA{n} / .RUVs{k}) between the log and method suffixes
            _base = os.path.splitext(uploaded_file.name)[0]
            if convert_to == "RPKM to TPM":
                file_name = _base + log_transform_word + correction_word + '.TPM.txt'
                st.session_state.uploaded_file_name = _base + log_transform_word + correction_word + '.TPM'
            elif convert_to == "None":
                file_name = _base + '.filtered' + log_transform_word + correction_word + '.txt'
                st.session_state.uploaded_file_name = _base + '.filtered' + log_transform_word + correction_word
            else:
                file_name = _base + '.' + convert_to + log_transform_word + correction_word + '.txt'
                st.session_state.uploaded_file_name = _base + '.' + convert_to + log_transform_word + correction_word

            st.session_state.df = df_conv

                # Add the Mean-SD Comparison Plot
            fig_mean_sd = plot_mean_sd_comparison(df, df_conv)
            st.pyplot(fig_mean_sd)

            # Group-wise Mean-SD plot (only when rlog/vst and group is True)
            if convert_to in ['rlog', 'vst'] and group and 'vst_rlog_condition' in locals():
                st.markdown("---")
                st.markdown("### Mean-SD Comparison by Group")
                st.caption("Each group's samples are analyzed separately to show group-specific patterns")
                fig_mean_sd_group = plot_mean_sd_by_group(df, df_conv, vst_rlog_condition)
                st.pyplot(fig_mean_sd_group)


            if zscore:
                center0_z= True
                df_z = df_conv.copy()
                m = df_z.mean(1)
                s = df_z.std(1)
                df_z = df_z.sub(m, axis=0).div(s, axis = 0)
                df_z = np.round(df_z, decimals=10)
                df_z = df_z.loc[~(df_z==0).all(axis=1)] #Remove rows that are all zero
                df_z = df_z.dropna(how='any', axis=0) #Error handling
                df_conv = df_z
                st.markdown("#### Normalized data are standardized.")

                # Show the data after Z-score standardization
                st.write('Z-score standardized:')
                st.write(df_conv.iloc[:4,:7])

                # Box plot after Z-score standardization
                st.markdown("##### Distribution after Z-score standardization")
                fig_zscore, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

                # Box plot
                ax1 = sns.boxplot(data=df_conv, ax=ax1)
                ax1.set_ylabel("Z-score", fontsize=14)
                ax1.set_xlabel("Samples", fontsize=14)
                ax1.set_title("Z-score Distribution by Sample", fontsize=16)
                ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5)
                ax1.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
                ax1.axhline(y=-1, color='gray', linestyle=':', alpha=0.5)
                ax1.set_xticklabels(ax1.get_xticklabels(), rotation=90, fontsize=8)
                ax1.tick_params(axis='y', labelsize=8)

                # Histogram (distribution of all the data)
                ax2.hist(df_conv.values.flatten(), bins=50, edgecolor='black', alpha=0.7)
                ax2.set_xlabel("Z-score", fontsize=14)
                ax2.set_ylabel("Frequency", fontsize=14)
                ax2.set_title("Overall Z-score Distribution", fontsize=16)
                ax2.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Mean=0')
                ax2.axvline(x=1, color='gray', linestyle=':', alpha=0.5, label='±1 SD')
                ax2.axvline(x=-1, color='gray', linestyle=':', alpha=0.5)
                ax2.legend()

                plt.tight_layout()
                st.pyplot(fig_zscore)

                # Show statistical info
                with st.expander("📊 Z-score statistics"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Per-sample statistics:**")
                        sample_stats = pd.DataFrame({
                            'Mean': df_conv.mean(axis=0),
                            'Std': df_conv.std(axis=0),
                            'Min': df_conv.min(axis=0),
                            'Max': df_conv.max(axis=0)
                        })
                        st.dataframe(sample_stats.round(3))
                    with col2:
                        st.write("**Overall statistics:**")
                        st.write(f"Global mean: {df_conv.values.mean():.6f}")
                        st.write(f"Global std: {df_conv.values.std():.6f}")
                        st.write(f"Min value: {df_conv.values.min():.3f}")
                        st.write(f"Max value: {df_conv.values.max():.3f}")

            # Save the result to session_state and render the download via a
            # fragment. This way, clicking the download button only re-runs
            # the fragment, and the upstream heavy R computation (rlog/vst,
            # batch correction) is not recomputed.
            st.session_state['norm_result_df'] = df_conv
            st.session_state['norm_result_filename'] = file_name
            _cov_path = temp_dir + '/latent_covariates.tsv'
            st.session_state['norm_latent_cov_df'] = (
                pd.read_csv(_cov_path, sep='\t', index_col=0)
                if os.path.exists(_cov_path) else None)
            _norm_download_fragment()
