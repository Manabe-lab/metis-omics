#!!!!!!!!!!!!!! pip install rpy2==3.5.1  newer versions raise errors

# Computation is basically done via global variables.
# What gets assigned from python are global variables


import streamlit as st
import rpy2
import csv
import re
import os
import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects import pandas2ri
from rpy2.robjects.vectors import StrVector
import shutil
from PIL import Image
from helper_func import clear_old_directories, clear_old_files, remove_after_space, remove_sample_num, remove_common_suffix_tokens
from helper_func import remove_text_from_group_names, remove_saved_text_from_group_names, REMOVE_TEXT_HELP
import time
import sys
from rpy2.robjects.conversion import localconverter

from collections import Counter

def clean_column_names_for_r(df):
    """
    Convert DataFrame column names to R-safe format
    """
    original_columns = df.columns.tolist()
    cleaned_columns = []
    mapping = {}

    for col in original_columns:
        # Replace anything that isn't R-safe (alphanumeric + underscore) with a period
        cleaned = re.sub(r'[^a-zA-Z0-9_]', '.', str(col))
        # Prepend X if it starts with a digit
        if cleaned and cleaned[0].isdigit():
            cleaned = 'X' + cleaned
        # Collapse consecutive periods into one
        cleaned = re.sub(r'\.+', '.', cleaned)
        # Strip trailing period
        cleaned = cleaned.rstrip('.')

        cleaned_columns.append(cleaned)
        if col != cleaned:
            mapping[col] = cleaned

    # Rename the DataFrame's columns
    df.columns = cleaned_columns

    return df, mapping, original_columns

def remove_common_suffix(strings):
    if not strings or len(strings) == 0:
        return []
    # Get the length of the shortest string
    min_length = min(len(s) for s in strings)
    # Find the length of the common trailing part
    suffix_length = 0
    for i in range(1, min_length + 1):
        suffix = strings[0][-i:]
        if all(s.endswith(suffix) for s in strings):
            suffix_length = i
        else:
            break
    # Return the original list if no common suffix was found
    if suffix_length == 0:
        return strings
    # Build a new list with the common suffix removed
    return [s[:-suffix_length] for s in strings]



def rename_duplicates(df):
    """
    Rename duplicate indices by adding _2, _3, etc. to subsequent occurrences
    Args:
        df: pandas DataFrame
    Returns:
        DataFrame with renamed indices
    """
    # Get current index values
    lis = df.index.values

    # Count occurrences of each value
    counts = Counter()
    new_indices = []

    for x in lis:
        counts[x] += 1
        if counts[x] == 1:
            new_indices.append(x)
        else:
            new_indices.append(f"{x}_{counts[x]}")

    # Check if there were any duplicates
    if len(lis) != len(set(lis)):
        st.markdown("#### There are duplicated rows. Converting the names...")
        st.write("The gene names of subsequent occurrences have _2, _3, etc. at the end.")

        # Display which names were changed
        for name, count in counts.items():
            if count > 1:
                st.write(f"'{name}' appears {count} times → {name}, " +
                        ", ".join([f"{name}_{i}" for i in range(2, count + 1)]))

    # Set new index
    df.index = new_indices
    return df

# Handle March-1 / Sept-1 style conversions
def excel_autoconversion(dfx):
    p = re.compile(r'(\d+)\-(Mar|Sep)')
    index_name = dfx.index.values
    j = 0
    k = 0
    for i in df.index.values:
        x = p.match(i)
        if x:
            if k == 0:
                st.write("There are Excel-autoconverted gene names")
                k = 1
            autoconvert_flag = True
            st.write("Converting " + i)
            if x.group(2) == "Mar":
                index_name[j] = "March" + x.group(1)
            elif x.group(2) == "Sep":
                index_name[j] = "Sept" + x.group(1)
        j += 1
    dfx.index = index_name
    return(dfx)


def check_excel_autoconversion(dfx):
    p = re.compile(r'(\d+)\-(Mar|Sep|Oct|Dec|Feb|Nov)')
    index_name = dfx.index.values
    j = 0
    k = 0
    for i in df.index.values:
        x = p.match(i)
        if x:
            if k == 0:
                st.markdown("#### There are Excel-autoconverted gene names")
                st.write("Gene names are not converted.")
                k = 1
            autoconvert_flag = True
            st.write(i)
#    return(dfx)

# PypeR was replaced by RBridge (pages/_r_bridge.py) in Phase 1/2.
# No need to initialize pyper.R(use_pandas=True).
f = ro.r("source('pages/deseq2_func.R')") # needs the full path

# ---- Definitions for the reproducibility record (repro_log) ----
from repro_log import ReproRecorder

# Optional settings that the functions in deseq2_func.R look up with exists("...") (for those not
# assigned in this run, the value left in R at run time is recorded) + size factor settings.
with open('pages/deseq2_func.R', encoding='utf-8') as _f:
    _REPRO_R_OPTIONAL = sorted(
        (set(re.findall(r'exists\("([\w.]+)"', _f.read())) - {'coldata', 'condition', 'dat', 'mod'})
        | {'use_custom_size_factors', 'custom_size_factors'})

_REPRO_R_PACKAGES = {
    'DESeq2': ['DESeq2', 'apeglm', 'ashr', 'sva', 'isva', 'RUVSeq', 'ruv', 'edgeR'],
    'edgeR': ['edgeR', 'limma', 'sva', 'isva', 'RUVSeq', 'ruv'],
    'limma eBayes': ['limma', 'edgeR', 'sva', 'isva', 'RUVSeq', 'ruv'],
    'Beta Regression': ['betareg', 'lmtest'],
    'Generalized Linear Model (GLM)': ['mgcv', 'betareg'],
}

_REPRO_PARAM_NAMES = {
    'common': ['test_method', 'filter_method', 'min_threshold', 'max_threshold',
               'rsv_count_threshold', 'rsv_smallest_grp', 'use_edgeR_filter',
               'fbe_min_count', 'fbe_min_total_count', 'fbe_min_prop', 'fbe_large_n',
               'sample_threshold', 'remove_zero_samples', 'deseq2_flag', 'ref_in', 'ref_group',
               'latent_method', 'extra_cov_cols', 'extra_continuous_vars'],
    'latent': ['sva_calc', 'n_isv_input', 'ruv_k_input', 'ruvs_scidx_mode',
               'ruvg_ctl_source', 'ruvg_species', 'RUV_alpha'],
    'DESeq2': ['independentFiltering', 'results_alpha', 'type', 'rld_calc', 'use_sf'],
    'edgeR': ['edger_use_treat', 'edger_treat_lfc', 'edger_robust'],
    'limma eBayes': ['limma_count', 'apply_logit', 'limma_trend', 'limma_robust',
                     'limma_voom_variant', 'limma_voom_sample_weights',
                     'limma_use_treat', 'limma_treat_lfc', 'independentFiltering'],
    'Beta Regression': ['epsilon', 'n_cores', 'use_batch'],
    'Generalized Linear Model (GLM)': ['dist_short', 'epsilon', 'nb_theta', 'binomial_link',
                                       'n_cores', 'use_batch'],
}
_REPRO_RENAME = {'type': 'deseq2_fc_shrink', 'deseq2_flag': 'comparison_naming',
                 'n_isv_input': 'isva_n_components', 'use_sf': 'custom_size_factors_uploaded',
                 'use_edgeR_filter': 'filterByExpr_used'}


def _repro_plain(v):
    """Convert to a JSON-serializable type (numpy scalars etc.)."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (list, tuple, set)):
        return [_repro_plain(x) for x in v]
    return str(v)


def _repro_params(g):
    """Collect the UI settings at run time into a dict for the record (g = globals())."""
    method = g.get('test_method')
    names = list(_REPRO_PARAM_NAMES['common']) + _REPRO_PARAM_NAMES.get(method, [])
    if str(g.get('latent_method', 'None')) != 'None' and g.get('latent_method') is not None:
        names += _REPRO_PARAM_NAMES['latent']
    out = {}
    for n in names:
        if n.startswith('fbe_') and not g.get('use_edgeR_filter'):
            continue  # do not record the defaults when filterByExpr is not used
        if n in g:
            out[_REPRO_RENAME.get(n, n)] = _repro_plain(g[n])
    df_, cond_, batch_ = g.get('df'), g.get('condition'), g.get('batch')
    if df_ is not None and cond_ is not None:
        out['samples'] = [str(c) for c in df_.columns]
        out['groups'] = [str(c) for c in cond_]
        out['genes_sent_to_R'] = int(len(df_))
    if batch_ is not None and batch_ != ["No batch"]:
        out['batch'] = [str(b) for b in batch_]
    return out


# Set graphics device to avoid X11 errors in non-interactive environments
ro.r('options(bitmapType="cairo")')

st.set_page_config(page_title="DESeq2 etc", page_icon="📈")


@st.cache_data
def convert_df(df):
   return df.to_csv(index=True, sep='\t').encode('utf-8')

@st.cache_data
def read_excel(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_csv(file, index_col=None, sep=','):
    df_c = pd.read_csv(file, index_col = index_col, header = 0, sep = sep, engine='python')
    return df_c



@st.cache_data
def calc_barplot(data, ylabel):
    fig, ax = plt.subplots()
    ax = sns.barplot(data=data)
    ax.set_xticklabels(ax.get_xticklabels(),rotation = 90)
    ax.set_ylabel(ylabel, fontsize = 14)
    return fig

st.markdown("### DE — RNA-seq count differential expression (DESeq2 / edgeR / limma-voom)")

# Analysis Method selection is placed at the top of the main flow (the first thing on the page).
st.markdown("### Analysis Method:")
de_method = st.radio(
    "Select analysis method:",
    ["DESeq2", "edgeR", "limma-voom"],
    index=0,
    help="DESeq2: NB-GLM (Love 2014). edgeR: NB-GLM, QL F-test "
         "(Chen 2016). limma-voom: voom transform + linear model (Law 2014). "
         "All three are for RNA-seq raw counts.",
)
# Internal test_method: for compatibility with the existing execution branches,
# limma-voom is normalized to 'limma eBayes' (routed via the voom path when limma_count=True)
test_method = 'limma eBayes' if de_method == 'limma-voom' else de_method

st.sidebar.title("Options")
st.markdown("#### Method-specific options are displayed in the left side panel")

# Save inside temp
# --- Initialising SessionState ---
if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = True
    # remove old directories and files
    temp_dir = "temp/" + str(round(time.time()))
    if not os.path.exists('temp'):
        os.mkdir('temp')
    else:
        clear_old_directories("temp")
        clear_old_files("temp")
        if not os.path.exists(temp_dir):
            os.mkdir(temp_dir)
    st.session_state.temp_dir = temp_dir
    res_dir = temp_dir + '/res'
    st.session_state.res_dir = res_dir
    if not os.path.exists(res_dir):
        os.mkdir(res_dir)

else:
    temp_dir = st.session_state.temp_dir
    res_dir = temp_dir + '/res'
    st.session_state.res_dir = res_dir
    if not os.path.exists(temp_dir):
        os.mkdir(temp_dir)
        os.mkdir(res_dir)
    if not os.path.exists(res_dir):
        os.mkdir(res_dir)


st.markdown("### Input: raw count data (shared by DESeq2 / edgeR / limma-voom)")

use_sf = False # whether to use size factors

use_upload = 'Yes'
if 'df' in st.session_state and st.session_state.df is not None:
    st.write("Available data")
    st.write(st.session_state.df.head())
    use_upload = st.radio("Upload new file?", ('Yes','No'), index = 1)
    if use_upload == "No":
        df = st.session_state.df
        input_file_type = 'tsv'
        file_name_head = st.session_state.uploaded_file_name
        # Homer support
        if "Transcript/RepeatID" in df.columns[0]:
            df = df.iloc[:,8:]
            st.write(df.head())
        if "Row_name" in df.columns.to_list(): # when Row_name is present
            df = df.set_index('Row_name')
            df.index.name = "Gene"

uploaded_size_factors = None
if "use_custom_size_factors" not in st.session_state:
    st.session_state.use_custom_size_factors = False

if use_upload == 'Yes':
    st.markdown("##### Data format:")
    file_type = st.radio(
        "",    ('auto', 'Homer','tsv','csv','excel'), index = 0, label_visibility = 'collapsed')
    uploaded_file = st.file_uploader("Choose a file", type=['txt','tsv', 'csv', 'xls','xlsx'])
    use_sf = st.checkbox('Upload Size Factors (Optional)')
    if use_sf:
        uploaded_size_factors = st.file_uploader("Choose a size factors file (TSV format)", type=['tsv'])

    if uploaded_file is not None:

        if file_type == 'auto':
            try:
                df = read_csv(uploaded_file, sep = None)
                st.write("Uploaded file:")
                st.write(df.head())

                content = df.columns.tolist()
#                Gene_column = content[0]

                if "Annotation/Divergence" in content:
                     # convert column names
                    search_word = '([^\ \(]*)\ \(.*'

                    for i in range(1, len(content)):
                        match = re.search(search_word, content[i])
                        if match:
                            content[i] = match.group(1).replace(' ', '_')
                    df.columns = content # rename temporarily
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for excel compatibility
                    pattern = "([^|]*)"
                    repatter = re.compile(pattern)
                    f_annotation = lambda x: repatter.match(x).group(1)
                    df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                  #  st.write(df.head())
                    # drop everything before Annotation/Divergence
                    df = df.loc[:,'Annotation/Divergence':]
                  #  st.write(df.head())
                    st.write("Converted Annotation/Divergence to gene symbols.")
                content = df.columns.tolist()
                content[0] = 'Gene'
                df.columns = content

         #       df.set_index("Gene", inplace = True)

            except:# excel
                df = read_excel(uploaded_file)
                content = df.columns.tolist()
                if "Annotation/Divergence" in content:
                     # convert column names
                    search_word = '([^\ \(]*)\ \(.*'

                    for i in range(1, len(content)):
                        match = re.search(search_word, content[i])
                        if match:
                            content[i] = match.group(1).replace(' ', '_')
                    df.columns = content # rename temporarily
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for excel compatibility
                    pattern = "([^|]*)"
                    repatter = re.compile(pattern)
                    f_annotation = lambda x: repatter.match(x).group(1)
                    df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                    # drop everything before Annotation/Divergence
                    df = df.loc[:,'Annotation/Divergence':]
                    content = df.columns.tolist()
                    content[0] = 'Gene'
                    df.columns = content
                    st.write("Converted Annotation/Divergence to gene symbols.")
                else:
                    colnames = df.columns.tolist()
                    colnames[0] = 'Gene'
                    df.columns = colnames

        elif file_type != 'excel':
            if file_type == 'csv':
                df = read_csv(uploaded_file)
            else:
                df = read_csv(uploaded_file, sep = '\t')
            st.write("Original:")
            st.write(df.head())
            if file_type == 'Homer':
                df = df.iloc[:,7:]
                colnames = df.columns.tolist()
                colnames[0] = 'Gene'
                # convert column names
                search_word = '([^\ \(]*)\ \(.*'
                for i in range(1, len(colnames)):
                    match = re.search(search_word, colnames[i])
                    if match:
                        colnames[i] = match.group(1).replace(' ', '_')
                pattern = "([^|]*)"
                repatter = re.compile(pattern)
                f_annotation = lambda x: repatter.match(x).group(1)
                try:
                    df.iloc[:,0] = df.iloc[:,0].apply(f_annotation)
                    df.columns = colnames
                except:
                    st.markdown("### File format error. Non-Homer file?")

            else:
                colnames = df.columns.tolist()
                colnames[0] = 'Gene'
                df.columns = colnames
        else: # excel
            df = read_excel(uploaded_file)
            content = df.columns.tolist()
            if "Annotation/Divergence" in content:
                 # convert column names
                search_word = '([^\ \(]*)\ \(.*'

                for i in range(1, len(content)):
                    match = re.search(search_word, content[i])
                    if match:
                        content[i] = match.group(1).replace(' ', '_')
                df.columns = content # rename temporarily
                df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for excel compatibility
                pattern = "([^|]*)"
                repatter = re.compile(pattern)
                f_annotation = lambda x: repatter.match(x).group(1)
                df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                # drop everything before Annotation/Divergence
                df = df.loc[:,'Annotation/Divergence':]
                content = df.columns.tolist()
                content[0] = 'Gene'
                df.columns = content
                st.write("Converted Annotation/Divergence to gene symbols.")
            else:
                colnames = df.columns.tolist()
                colnames[0] = 'Gene'
                df.columns = colnames

        df = df.set_index('Gene')
        file_name_head = os.path.splitext(uploaded_file.name)[0]

    else:
        sys.exit(1)

if df is not None:
    st.write('Original gene number:  ' + str(len(df)))
    st.write(df.head())

    # Handle leftover non-numeric annotation columns (e.g. gene_id + gene_name)
    non_numeric_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric_cols:
        st.info("Non-numeric columns detected: " + ", ".join(map(str, non_numeric_cols)) +
                ". Choose the column used as gene names; the other non-numeric columns are dropped.")
        index_label = str(df.index.name) + " (current row names)"
        gene_col_options = [index_label] + non_numeric_cols
        symbol_like = [c for c in non_numeric_cols
                       if str(c).lower() in ('gene_name', 'genename', 'gene_symbol', 'symbol', 'gene')]
        gene_col = st.selectbox("Gene name column:", gene_col_options,
                                index=gene_col_options.index(symbol_like[0]) if symbol_like else 0,
                                key='de_count_gene_col')
        if gene_col != index_label:
            df = df.set_index(gene_col)
            df.index.name = 'Gene'
        df = df.drop(columns=[c for c in non_numeric_cols if c != gene_col])

    # convert to float (avoid rounding surprises)
    df = df.astype(float)

    if (df.iloc[:50,:2] % 1 != 0).any().any():
        st.warning("Data contains non-integer values. If this is Salmon output, fractional counts are expected and will be rounded for DESeq2/edgeR. If this is normalized data (TPM, FPKM, etc.), please upload unnormalized raw counts instead.")

    if test_method in ("DESeq2", "edgeR"): # NB-GLM methods assume integer counts
        df = df.round(0)

    # The old L409 removal of all-zero rows has been deleted (verified empirically 2026-05-27):
    #  - DESeq2: internal independent filtering achieves the same result -> padj diff = 0 (bit-identical)
    #  - edgeR/limma-voom: the default filterByExpr already subsumes all-zero rows -> fully redundant
    #  - Even with filter_method=None, each method's internal handling is fine
    # -> removed for code simplicity

########## Excel compatibility?
    if df.isnull().values.sum() > 0:
        st.write("There are " + str(df.isnull().values.sum()) + " NaN in :")
        st.write(df[df.isnull().any(axis=1)])
        convert_nan = st.radio( "NaN:",
        ('remove Nan containing genes', 'conver to 0' ), key='remove Nan containing genes')
        if convert_nan == "conver to 0":
            df = df.fillna(0)
        else:
            df = df.dropna(how='any')
############
    check_excel_autoconversion(df)


    if len(df.index.values) != len(set(df.index.values)):
#        st.markdown("#### There are duplicated rows. Converting the names...")
#        st.write("The gene name of the second occurrence has _2 at the end.")
#        lis = df.index.values
#        df.index = [x + ['', '_2'][x in lis[0:i]] for i, x in enumerate(lis)]
        df = rename_duplicates(df)
    # add the new processing step here
    df, column_name_mapping, original_column_names = clean_column_names_for_r(df)

    # show a warning if any conversion happened
    if column_name_mapping:
        st.warning("⚠️ Special characters in sample names have been converted for R compatibility:")
        for orig, clean in column_name_mapping.items():
            st.write(f"  • '{orig}' → '{clean}'")

    st.write(df.head())
    total_count = pd.DataFrame(df.sum()[1:])
    total_count.columns= ['Total counts']
    large_var = False
    if max(total_count['Total counts']) > min(total_count['Total counts']) * 2:
        large_var = True
        st.markdown("### Large difference (>2x) in counts")
        st.write(f"Minimum total counts: {min(total_count['Total counts'])}")
        st.markdown("##### Low count samples can be filtered on the side panel.")
        import matplotlib.pyplot as plt
        import seaborn as sns
        df_sum = pd.DataFrame(df.sum())
        df_sum.columns = ['Counts']


        f1 = calc_barplot(df_sum.T, ylabel = "Total counts")
        st.pyplot(f1)

        f2 = calc_barplot(np.log1p(df), ylabel = "ln(x+1)")
        st.pyplot(f2)

    with st.sidebar:
        # NOTE: the "Batch correction (latent factor)" radio used to live here
        # (top of the sidebar), but was moved to "directly above Output style:"
        # per user request (see further below). Here we just initialize the
        # flags early with their default values — the actual radio is rendered
        # further down and overwrites sva/isva/ruv/sva_calc/n_isv_input/ruv_k_input.
        sva = False; isva = False; ruv = False
        ruvg = False; ruv3 = False
        sva_calc = True; n_isv_input = 2; ruv_k_input = 2
        ruvs_scidx_mode = "all_groups"
        ruvg_ctl_source = "empirical"
        ruvg_species = "mouse"
        ruvg_custom_genes = []

        # Existing DESeq2 options
        if test_method == 'DESeq2':
            # The FC adjustment method is shown near the top of the sidebar
            # (above alpha). However, since its default should follow ref_in,
            # the widget itself is actually rendered right after the ref_in
            # checkbox in the main flow (via an st.empty placeholder).
            st.markdown("##### FC adjustment method:")
            _fc_adj_placeholder = st.empty()
            _fc_adj_caption_placeholder = st.empty()

            # NOTE: 'FDR cutoff for independent filtering' (alpha) is placed
            # directly under the main flow's `independentFiltering` checkbox
            # (they belong to the same functional group).

            # NOTE: RUV checkbox was here (DESeq2-only, RUVg with empirical controls).
            # Migration: folded into the 4-way "Latent factor correction" radio
            # (top of sidebar). Since RUVs (replicate-based) is now shared
            # across all methods, the DESeq2-only checkbox here was removed.
            # `RUV_alpha` (the control-gene p-value threshold for RUVg) is no
            # longer needed either, but the default is kept for backward
            # compatibility with calc_ruvseq().
            RUV_alpha = 0.2

            with st.expander("ℹ️ DESeq2 parameter guide (defaults and what to tune)"):
                st.markdown("""
**Method**: negative-binomial GLM. `DESeq()` runs in 3 stages: ①size-factor
estimation → ②dispersion estimation → ③Wald test (or LRT)
(Love, Huber, Anders 2014, *Genome Biol*).

#### Quick reference of default parameters
| Item | DESeq2 function default | This app | Notes |
|------|------|------|------|
| test | Wald | Wald | Wald for a single comparison; LRT for testing multiple levels at once |
| fitType (dispersion) | parametric | parametric | falls back to local on poor fit; glmGamPoi for scRNA |
| sfType (size factor) | ratio | ratio | poscounts if many zeros |
| Comparisons | — | **all pairs** if no reference specified | reference vs each group if specified |
| FC adjustment | apeglm | **ashr** | apeglm requires a reference |
| results alpha | 0.1 | **0.05** | matched to the significance level |
| lfcThreshold | 0 | 0 | >0 tests against a fold-change threshold |
| independentFiltering | TRUE | TRUE | removes low-expression genes, boosting power |
| cooksCutoff | 0.99 quantile of F(p,m-p) | default | sets outlier genes' p-values to NA |
| minReplicatesForReplace | 7 | 7 | with ≥7 replicates, outlier counts are replaced |

#### Details of the key parameters
- **test (Wald / LRT)**: Wald tests the coefficient (log2FC) divided by its
  SE for a single comparison. LRT tests the deviance difference between the
  full and reduced models via a χ² test — it can test a factor with 3+
  levels or an interaction **all at once**, and suits time-course designs.
  This page uses Wald; LRT is available on the separate `Calc_DESeq2_LRT.py` page.
- **fitType**: fits the dispersion-mean trend. `parametric` (default) falls
  back to `local` (locfit) on poor convergence. `glmGamPoi` is fast and
  appropriate for scRNA or many low-count genes. Check the fit with `plotDispEsts`.
- **sfType**: `ratio` = median-of-ratios (Anders & Huber 2010). Use
  `poscounts` when many genes contain zeros (scRNA, metagenomics).
- **FC adjustment (lfcShrink)**: `apeglm` (Zhu et al. 2018, recommended by
  the vignette) uses a heavy-tailed prior that shrinks only low-count noise
  while preserving large true LFCs. However it **only supports `coef`**, i.e.
  it is limited to reference vs each group. `ashr` (Stephens 2017) supports
  `contrast` and so **allows all-pairs comparisons** (this app's default).
  `normal` is the 2014 version. p-values / adj.pvalue are unaffected by
  shrinkage. If you use LFC as a ranking metric for GSEA, use a shrinkage
  estimate (apeglm/ashr).
- **alpha**: the target FDR used both to optimize independent filtering and
  for significance calls in `summary()`. Per the vignette, "if you are
  using a cutoff of alpha other than 0.1, alpha should be set to that value."
- **independentFiltering**: excludes low-information genes (by mean
  normalized count) from multiple testing to maximize the number of
  rejections (Bourgon et al. 2010, *PNAS*). Excluded genes get padj=NA.
  Because the filter statistic is independent of the test statistic under
  the null, p-values remain unbiased.
- **Cook's distance — two kinds of outlier handling**: ①**filtering** =
  `results()` sets the p-value to NA for genes above `cooksCutoff` (on by
  default with ≥3 replicates). ②**replacement** = if a group has at least
  `minReplicatesForReplace` (default 7) replicates, the outlier count is
  replaced with the trimmed mean and refit. With fewer replicates the whole
  gene is excluded; with more, only the single value is repaired.
- **lfcThreshold / altHypothesis**: with `lfcThreshold>0`, directly tests
  "LFC exceeds the threshold" (statistically more rigorous than post-hoc
  filtering).

#### Summary of what to tune
- whether a reference group is set (comparison scheme), FC adjustment,
  alpha (match it to your significance level), Additional filtering
  (`rowSums(counts ≥ K) ≥ S` = the vignette's official example code /
  `filterByExpr` = recommended for edgeR & limma-voom), SVA/RUV (only when
  technical variation can't be explained by a known batch).

Sources: DESeq2 Bioconductor vignette / reference manual (v1.52);
Love, Huber & Anders 2014; Bourgon et al. 2010; Zhu et al. 2018.
                """)

        # edgeR options
        elif test_method == 'edgeR':
            st.markdown("### edgeR Options:")
            edger_test = st.radio(
                "edgeR test:",
                ["glmQLFTest (standard)", "glmTreat (minimum fold-change)"],
                index=0,
                help="glmQLFTest: tests log2FC=0 (standard, suitable for GSEA "
                     "ranking). glmTreat: tests only changes exceeding a "
                     "minimum fold-change (for narrowing down candidates).",
            )
            edger_use_treat = edger_test.startswith("glmTreat")
            edger_treat_lfc = 0.585
            if edger_use_treat:
                edger_treat_lfc = st.number_input(
                    "glmTreat log2 fold-change threshold",
                    min_value=0.0, max_value=5.0, value=0.585, step=0.1,
                    help="The minimum log2 fold-change tested by glmTreat. "
                         "The edgeR function's default is log2(1.2)≈0.263. "
                         "This app presets 0.585 (=log2 1.5, i.e. 1.5x), which "
                         "is a bit stricter. Use 0.585 to narrow candidates, "
                         "0.263 to loosen it.",
                )
            edger_robust = st.checkbox(
                "robust QL dispersion fit", value=True,
                help="ON: glmQLFit(robust=TRUE) — recommended by Phipson et "
                     "al. 2016 and the current edgeR User's Guide. "
                     "OFF: glmQLFit() — the function's default (robust=FALSE), "
                     "reproducing results identical to the legacy edgeR page "
                     "(pages/edgeR.py).",
            )
            st.caption("Normalization: TMM (normLibSizes); dispersion: "
                       "estimateDisp(robust=TRUE); fit: glmQLFit"
                       f"(robust={'TRUE' if edger_robust else 'FALSE'}, "
                       "legacy=FALSE = edgeR 4.x's new QL method)."
                       " Comparisons are all pairs if no reference is "
                       "specified, or reference vs each group if specified.")

            with st.expander("ℹ️ edgeR parameter guide (defaults and what to tune)"):
                st.markdown("""
**Method**: negative-binomial GLM + quasi-likelihood (QL) F-test (Chen, Lun,
Smyth 2016, *F1000Res*). This app uses **edgeR v4's new QL method**
(`glmQLFit(legacy=FALSE)`). Per the edgeR User's Guide:
"The QL pipeline of edgeR v4 is now the default and recommended
approach in edgeR due to its robustness and highly reliable FDR
control."

**Pipeline**: `DGEList` → `normLibSizes` (TMM) → `estimateDisp` →
`glmQLFit` → `glmQLFTest` / `glmTreat` → `topTags`.
(In edgeR v4, `estimateDisp` is optional, but this app still runs it.)

#### Quick reference of default parameters
| Item | edgeR function default | This app | Notes |
|------|------|------|------|
| Normalization | TMM | TMM | `normLibSizes` |
| estimateDisp robust | FALSE | **TRUE** | robust to outlier genes |
| glmQLFit robust | FALSE | **TRUE** (checkbox) | OFF reproduces the legacy edgeR.py |
| glmQLFit legacy | FALSE | FALSE | edgeR v4's new QL method |
| glmTreat lfc | log2(1.2)≈0.263 | **0.585** (=1.5x) | preset |
| topTags adjust.method | BH | BH | FDR |

#### Details of the key parameters
- **Normalization (TMM)**: trimmed mean of M-values (Robinson & Oshlack 2010).
  norm.factor<1 means highly expressed genes dominate the reads, so the
  library is shrunk. Do not feed in RPKM/FPKM/other derived values (it
  breaks the mean-variance estimation).
- **Two kinds of dispersion**: NB dispersion (overall biological variation,
  a trend shared across all genes) and QL dispersion (gene-specific
  up/down variability). The QL pipeline uses only the trended NB dispersion
  and moderates the QL dispersion via empirical Bayes.
- **estimateDisp robust=TRUE**: makes the dispersion trend estimate robust
  to outlier genes. The User's Guide's QL case studies also use `robust=TRUE`.
- **glmQLFit robust / legacy**: `robust` makes the empirical Bayes
  moderation of the QL dispersion robust (Phipson 2016). `legacy=FALSE` =
  edgeR v4's new QL method (improves the quasi-dispersion estimate for
  counts with small means / large dispersion, using fractional df; ties in
  with limma 3.62's `fitFDistUnequalDF1`).
- **edgeR test**: `glmQLFTest` = QL F-test for log2FC≠0 (standard, suited to
  GSEA ranking). `glmTreat` = tests only fold-changes exceeding a threshold
  (edgeR's version of TREAT, with higher power than the original TREAT).
- **glmTreat lfc**: per the User's Guide, this is "not the minimum
  fold-change you expect, but rather the largest fold-change that is of no
  interest for that gene." Genes that test significant will exceed the
  threshold by some margin. Use a larger value when many genes are DE
  (to narrow down), a smaller value / 0 when few are (≈ equivalent to glmQLFTest).
- **filterByExpr**: a CPM-based low-expression-gene filter that accounts
  for library size and group composition (min.count=10, min.total.count=15,
  large.n=10, min.prop=0.7). The threshold is set by the number of genes in
  the smallest group. Per the User's Guide, filtering should be based on
  the factor relevant to DE analysis, not on blocking variables (e.g. batch).
  Recomputing library size after filtering is recommended.

#### Summary of what to tune
- edgeR test (glmQLFTest / glmTreat), glmTreat lfc, robust ON/OFF,
  Additional filtering (filterByExpr recommended).

Sources: edgeR User's Guide (2026-04 revision); Chen, Lun, Smyth 2016;
Robinson & Oshlack 2010; Phipson et al. 2016.
                """)

        # limma-voom options (count-only; voom transform + lmFit + eBayes)
        elif test_method == 'limma eBayes':
            # In DE_count, limma-voom always means RNA-seq count mode
            apply_logit = False
            limma_count = True
            default_trend = False
            limma_data = "RNA-seq count"

            st.markdown("### limma-voom Options:")
            st.caption("voom transform (precision weights) + lmFit + "
                       "eBayes/TREAT. Comparisons are all pairs if no "
                       "reference is specified, or reference vs each group "
                       "if specified.")

            # voom variant selection (default: voomLmFit — the currently
            # recommended function in the limma User's Guide)
            voom_variant_label = st.radio(
                "voom variant:",
                [
                    "voomLmFit (recommended, default)",
                    "voomWithQualityWeights",
                    "voom (standard, legacy)",
                ],
                index=0,
                help="**voomLmFit** (edgeR/limma): voom + lmFit + automatic "
                     "sample/block weights. The currently recommended "
                     "function in the limma User's Guide (Chen et al).\n\n"
                     "**voomWithQualityWeights**: voom + sample quality "
                     "weights (Liu et al. 2015). Downweights outlier samples "
                     "to recover power. Equivalent to voomLmFit + "
                     "`sample.weights=TRUE`.\n\n"
                     "**voom** (legacy): the standard voom from Law et al. "
                     "2014. Simple, but voomLmFit is preferable with sparse "
                     "counts or blocking.",
            )
            if voom_variant_label.startswith("voomLmFit"):
                limma_voom_variant = "voomLmFit"
            elif voom_variant_label.startswith("voomWithQualityWeights"):
                limma_voom_variant = "voomWithQualityWeights"
            else:
                limma_voom_variant = "voom"

            limma_voom_sample_weights = False
            if limma_voom_variant == "voomLmFit":
                limma_voom_sample_weights = st.checkbox(
                    "sample.weights (quality weights)", value=False,
                    help="Enables sample-level quality weights in voomLmFit. "
                         "Equivalent in effect to voomWithQualityWeights. "
                         "Recommended when some samples are low quality.",
                )

            # test type selection: eBayes vs TREAT
            limma_test_label = st.radio(
                "Test type:",
                [
                    "eBayes + topTable (standard)",
                    "TREAT + topTreat (minimum fold-change)",
                ],
                index=0,
                help="**eBayes + topTable**: standard. Tests log2FC=0. "
                     "Good for ranking (e.g. for GSEA).\n\n"
                     "**TREAT + topTreat** (McCarthy & Smyth 2009): "
                     "tests the interval null |log2FC|>threshold. "
                     "Narrows down to biologically meaningful fold-changes, "
                     "reducing false positives. More rigorous than post-hoc "
                     "filtering topTable by fold-change (which can distort "
                     "the FDR).",
            )
            limma_use_treat = limma_test_label.startswith("TREAT")
            limma_treat_lfc = 0.585
            if limma_use_treat:
                limma_treat_lfc = st.number_input(
                    "TREAT log2 fold-change threshold",
                    min_value=0.0, max_value=5.0, value=0.585, step=0.1,
                    help="The lfc passed to treat(). "
                         "The limma function's default is log2(1.2)≈0.263; "
                         "this app presets 0.585 (=log2 1.5, i.e. 1.5x), a "
                         "bit stricter (matched with edgeR's glmTreat). "
                         "Per the User's Guide: 'the threshold is the "
                         "largest fold-change that is of no interest for "
                         "that gene.' Genes found significant will exceed "
                         "the threshold by some margin. "
                         "Use a larger value when many genes are DE, "
                         "smaller / 0 when few are.",
                )

            # trend and robust options
            st.markdown("##### Advanced eBayes/TREAT options:")
            limma_trend = st.checkbox(
                "Use trend", value=default_trend,
                help="eBayes/treat(trend=). The function's default is FALSE. "
                     "When routed through voom, the mean-variance "
                     "relationship is already handled by voom's precision "
                     "weights, so this normally stays OFF. "
                     "Turn it ON only if you intend limma-trend without "
                     "voom (log-CPM + trend).")
            limma_robust = st.checkbox(
                "Use robust", value=True,
                help="eBayes/treat(robust=). The function's default is "
                     "FALSE. A more robust empirical Bayes estimate against "
                     "outlier genes (Phipson et al. 2016). This app defaults "
                     "it to ON.")

            with st.expander("ℹ️ limma-voom parameter guide (defaults and what to tune)"):
                st.markdown("""
**Method**: mean-variance modeling via voom + precision weights → linear
model `lmFit` → empirical Bayes `eBayes` (Law et al. 2014, *Genome
Biol*; Ritchie et al. 2015, *NAR*).

**Pipeline**: `DGEList` → `calcNormFactors` (TMM) → `voom` →
`lmFit` → `contrasts.fit` → `eBayes` → `topTable`.

#### Quick reference of default parameters
| Item | limma function default | This app | Notes |
|------|------|------|------|
| Normalization | TMM | TMM | `calcNormFactors` |
| voom normalize.method | none | none | already TMM-normalized |
| voom span | adaptive | adaptive | LOWESS bandwidth (auto-selected) |
| eBayes trend | FALSE | **FALSE** | already handled by voom weights |
| eBayes robust | FALSE | **TRUE** | robust to outlier genes |
| eBayes proportion | 0.01 | 0.01 | only affects the B statistic |
| topTable adjust.method | BH | BH | FDR |

#### voom vs limma-trend (an important upstream decision)
RNA-seq log-CPM has a mean-variance relationship. Two ways to model it:
- **limma-voom**: `voom` folds the trend into per-observation precision
  weights. Theoretically favorable when library sizes **vary across
  samples**. Used by this page.
- **limma-trend**: `eBayes(trend=TRUE)` folds the trend into the prior
  variance (running `lmFit` directly on log-CPM). Simplest and most robust
  when the max/min library-size ratio is **within about 3-fold**.
- **Do not combine the two**: applying `eBayes(trend=TRUE)` after voom
  double-counts the trend. After voom, keep `trend=FALSE`.

#### Details of the key parameters
- **voom**: ①converts raw counts to log2-CPM (+0.5 to avoid log(0)) →
  ②fits the mean-variance trend with LOWESS → ③predicts each observation's
  variance from the trend and uses its reciprocal as the precision weight.
  The weights let the linear model handle heteroscedastic count data
  (Law et al. 2014). Low-expression genes should be removed before voom.
- **normalize.method**: microarray-style between-sample normalization
  inside voom. Normally `none` since DGEList is already TMM-normalized.
  Use `quantile` only for very noisy data.
- **eBayes trend**: see the discussion above. OFF when using voom.
- **eBayes robust** (Phipson 2016): makes the df.prior / var.prior
  estimation robust to hyper/hypo-variable genes. Recommended for RNA-seq
  (this app defaults it to ON).
- **eBayes proportion**: the assumed proportion of DE genes. Affects
  **only the B statistic (log-odds)** — t-values, p-values, and
  adj.pvalue are unaffected. Irrelevant if ranking by p-value/FDR.
- **TREAT (treat / topTreat)**: tests the interval null against a
  fold-change threshold (McCarthy & Smyth 2009). Post-hoc filtering
  `topTable` by fold-change can push the FDR above its nominal value, but
  TREAT is rigorous because the threshold is built into the hypothesis.
  Equivalent to edgeR's `glmTreat`. Selectable via this page's "Test type" radio.
- **voom variant**: selectable via the "voom variant" radio.
  `voomWithQualityWeights` = voom + sample quality weights (Liu et al.
  2015; useful when MDS reveals outlier samples). `voomLmFit` (edgeR) =
  voom + lmFit + automatic sample/block weights, the currently
  recommended function for sparse counts or blocking (check
  `sample.weights` for an effect equivalent to voomWithQualityWeights).
- **eBayes legacy** (limma 3.62+): uses the new estimator
  `fitFDistUnequalDF1` when residual df are unequal (missing values,
  edgeR v4 QL). Gives identical results to before on complete voom data.

#### Summary of what to tune
- trend (fixed OFF when using voom), robust (ON recommended), Additional
  filtering (filterByExpr stabilizes voom's mean-variance estimate).

Sources: limma User's Guide / reference manual (v3.68); Law et al. 2014;
Ritchie et al. 2015; Phipson et al. 2016; McCarthy & Smyth 2009.
                """)

        # Beta Regression options
        elif test_method == 'Beta Regression':
            st.markdown("### Beta Regression Options:")
            epsilon = st.number_input("Epsilon for boundary adjustment (0-1 data)",
                                    min_value=0.0000001, max_value=0.01, value=0.000001, format="%.7f")
            st.markdown("#### Batch correction:")
            use_batch = st.checkbox('Include batch effect?', value=False)
            n_cores = st.slider("Parallel cores", min_value=1,
                               max_value=os.cpu_count()-1,
                               value=max(1, os.cpu_count()//2-4))

        # GLM options
        elif test_method == 'Generalized Linear Model (GLM)':
            st.markdown("### GLM Options:")
            dist_family = st.radio("Probability distribution",
                                  ["Beta (0-1)", "Gaussian", "Poisson", "Negative Binomial", "Binomial"],
                                  index=0)


            with st.expander("Explain models"):
                st.markdown("""
GLM is implemented via the mgcv package's gam() function

1. Beta Distribution
Applicable data: values between 0 and 1 (normalized expression, proportion data)
Link function: usually the logit link
Estimation: maximum likelihood (Beta distribution shape parameters α, β)
Test: Wald test on the condition coefficient (coefficient / standard error)
Multiple-testing correction: FDR control via Benjamini-Hochberg
Beta regression and the GAM-Beta implementation are essentially the same algorithm
Without a batch term, this is essentially "ANOVA adapted to 0-1 data"

2. Gaussian Distribution
Applicable data: continuous, normally-distributed data (e.g. normalized log counts)
Link function: identity link
Estimation: least squares (or maximum likelihood)
Test: evaluates between-group differences via a t-test
Multiple-testing correction: FDR control via Benjamini-Hochberg
A standard linear model (ANOVA-like approach)
Without a batch term, matches standard ANOVA (F-test for between-group differences)

3. Poisson Distribution
Applicable data: simple count data (when there is no overdispersion)
Link function: log link
Estimation: maximum likelihood (λ: mean = variance)
Test: likelihood ratio test or Wald test
Multiple-testing correction: FDR control via Benjamini-Hochberg

4. Negative Binomial Distribution
Applicable data: overdispersed count data (e.g. RNA-seq data)
Link function: log link
Estimation: maximum likelihood (μ: mean, θ: overdispersion parameter)
Overdispersion estimation: models per-gene variance (similar to DESeq2)
Test: likelihood ratio test or Wald test
Multiple-testing correction: FDR control via Benjamini-Hochberg
An extension of the Poisson distribution that allows variance > mean

5. Binomial Distribution
Applicable data: binary data (0/1), or number of successes k out of n trials
Link function: logit link (default), probit link, complementary log-log link
Estimation: maximum likelihood (p: success probability)
Test: Wald test or score test
Multiple-testing correction: FDR control via Benjamini-Hochberg
Equivalent to logistic regression (for binary data)
                """)

            if dist_family == "Beta (0-1)":
                dist_short = "beta"
                epsilon = st.number_input("Epsilon for boundary adjustment",
                                       min_value=0.0000001, max_value=0.01, value=0.000001, format="%.7f")
            elif dist_family == "Gaussian":
                dist_short = "gaussian"
            elif dist_family == "Poisson":
                dist_short = "poisson"
            elif dist_family == "Negative Binomial":
                dist_short = "nb"
                nb_theta = st.number_input("Overdispersion parameter (theta)",
                                         min_value=0.1, max_value=100.0, value=10.0)
            elif dist_family == "Binomial":
                dist_short = "binomial"
                binomial_link = st.selectbox("Link function",
                                           ["logit", "probit", "cloglog"],
                                           index=0)
                st.markdown("""
                **Binomial distribution:**
                - For binary data (0/1) or count data (number of successes out of n trials)
                - Logit link (default): log(p/(1-p))
                - Probit link: inverse normal CDF
                - Complementary log-log: log(-log(1-p))
                """)

            st.markdown("#### Batch correction:")
            use_batch = st.checkbox('Include batch effect?', value=False)
            n_cores = st.slider("Parallel cores", min_value=1,
                               max_value=os.cpu_count()-1,
                               value=max(1, os.cpu_count()//2-4))

        # Common options
        independentFiltering = True  # set the default value
        results_alpha = 0.05  # DESeq2's default alpha (safely unused when filtering is OFF or for non-DESeq2 methods)
        if test_method == 'DESeq2' or (test_method == 'limma eBayes' and limma_count):
            st.markdown("#### Filter out weakly-expressed genes before multiple test correction:",help = "independentFiltering default: TRUE. Filters genes based on mean normalized count, reducing the multiple-testing burden and increasing statistical power")
            independentFiltering = st.checkbox('Yes', value=True)

            # alpha belongs to the same group as independent filtering, so show it here
            # (DESeq2 path only. limma eBayes does not use alpha)
            if test_method == 'DESeq2' and independentFiltering:
                results_alpha = st.number_input(
                    "FDR cutoff (alpha) for independent filtering",
                    value=0.05, max_value=0.20, min_value=0.00,
                    help="The alpha passed to results(). The FDR cutoff used "
                         "both to optimize independent filtering and for "
                         "significance calls in summary(). "
                         "The DESeq2 function's default is 0.1; this app "
                         "uses 0.05. Per the vignette: 'if you are using a "
                         "cutoff of adj.p other than 0.1, alpha should be "
                         "set to that value' — if you change your "
                         "significance level, match it here too.")

        st.markdown("#### Additional filtering (choose one):")
        # Defaults based on each tool's official standard workflow:
        #  - DESeq2 -> rowSums(counts >= K) >= S  (vignette "Pre-filtering")
        #  - edgeR -> filterByExpr                (edgeR User's Guide §1.4/§2.7/§4.x)
        #  - limma eBayes (voom) -> filterByExpr  (Law et al. 2018 §5.2)
        _filter_options = (
            "None",
            "min(all samples) >= N",
            "max(any sample) >= N",
            "rowSums(counts >= K) >= S (DESeq2 vignette)",
            "filterByExpr (edgeR, CPM-based, group-aware)",
        )
        if test_method == 'DESeq2':
            _default_filter_idx = 3   # vignette rowSums
        elif test_method in ('edgeR', 'limma eBayes'):
            _default_filter_idx = 4   # filterByExpr
        else:
            _default_filter_idx = 0   # None
        filter_method = st.radio(
            "Filter method",
            _filter_options,
            index=_default_filter_idx,
            label_visibility='collapsed',
            help=(
                "None: no filtering (for DESeq2, this defers to internal "
                "independent filtering)\n"
                "min/max >= N: the old simple threshold\n"
                "rowSums(counts >= K) >= S: **the DESeq2 vignette's official "
                "example code** (keeps genes with count ≥ K in at least S "
                "samples). The vignette's recommended values are K=10, "
                "S=smallest group size\n"
                "filterByExpr: Chen, Lun, Smyth 2014 (F1000Res). "
                "CPM-based, automatically accounting for library size and "
                "group. Recommended jointly by the **edgeR User's Guide "
                "standard workflow** (§1.4 Quick start / §4.x case studies) "
                "and the **limma-voom workflow** (Law et al. 2018 §5.2)\n\n"
                f"📌 The **officially recommended default** for the current "
                f"test_method (`{test_method}`): "
                f"**{_filter_options[_default_filter_idx]}**"
            ),
        )

        # defaults (individually overridden by the radio selection)
        min_threshold = 0
        max_threshold = 0
        rsv_count_threshold = 0  # vignette filter: per-sample count threshold (K)
        rsv_smallest_grp    = 0  # vignette filter: minimum number of samples (S)
        use_edgeR_filter = False
        fbe_min_count, fbe_min_total_count = 10, 15
        fbe_min_prop, fbe_large_n = 0.7, 10

        if filter_method == "min(all samples) >= N":
            min_threshold = int(st.number_input(
                "count minimum (every sample must be >= N)", value=4, min_value=0, step=1))
        elif filter_method == "max(any sample) >= N":
            max_threshold = int(st.number_input(
                "count max (at least one sample must be >= N)", value=10, min_value=0, step=1))
        elif filter_method.startswith("rowSums(counts >= K)"):
            rsv_count_threshold = int(st.number_input(
                "K: minimum count per sample",
                value=10, min_value=0, step=1,
                help="vignette: 'The count of 10 is a reasonable choice for bulk RNA-seq.'",
            ))
            rsv_smallest_grp = int(st.number_input(
                "S: minimum number of samples meeting that count",
                value=3, min_value=1, step=1,
                help="vignette: 'A recommendation for the minimal number of samples "
                     "is to specify the smallest group size'. Match this to the smallest group size",
            ))
        elif filter_method.startswith("filterByExpr"):
            use_edgeR_filter = True
            fbe_min_count = int(st.number_input(
                "min.count", value=10, min_value=0, step=1,
                help="Minimum count in each sample (default 10)"))
            fbe_min_total_count = int(st.number_input(
                "min.total.count", value=15, min_value=0, step=1,
                help="Minimum total count across all samples (default 15)"))
            fbe_min_prop = float(st.number_input(
                "min.prop", value=0.7, min_value=0.0, max_value=1.0,
                step=0.05, format="%.2f",
                help="Proportion of the minimum group size (default 0.7)"))
            fbe_large_n = int(st.number_input(
                "large.n", value=10, min_value=0, step=1,
                help="The group size considered 'large' (default 10)"))

        sample_threshold = 0
        remove_zero_samples = False

        if large_var:
            st.markdown("##### Filter the samples <= counts:")
            sample_threshold = st.number_input("Minimum total cout", value = 0, label_visibility = 'collapsed')

        # For non-DESeq2 methods, show an option to remove zero-count samples
        if test_method != 'DESeq2':
            st.markdown("##### Remove samples with zero counts:")
            remove_zero_samples = st.checkbox("Remove samples with total count = 0", value=False)
        else:
            # DESeq2 always removes them
            remove_zero_samples = True

        # --- Latent factor correction (None / SVA / iSVA / RUVs / RUVg / RUV-III) ---
        # Placed directly above Output style. A shared 6-way choice across all
        # 3 methods (DESeq2/edgeR/limma-voom) (RUVg/RUV-III were also
        # implemented for edgeR/limma in Stage 2).
        st.markdown("##### Batch correction (latent factor, all methods):")
        _latent_options = ['None',
                           'SVA (svaseq, SVD-based)',
                           'iSVA (DoISVA, ICA-based)',
                           'RUVs (replicate-based)',
                           'RUVg (control gene-based)',
                           'RUV-III (replicate + control gene)']
        latent_method = st.radio(
            'Latent factor correction:',
            _latent_options,
            index=0,
            key='dec_latent_method',
            help="Estimates unwanted variation not explained by a known "
                 "batch as a latent factor, adds it to the design, and fits "
                 "with each method (DESeq2 / edgeR / limma-voom).\n\n"
                 "## 6 options (RUVg / RUV-III are currently DESeq2-only)\n"
                 "- **None** (default): no latent-factor correction\n"
                 "- **SVA** (Leek 2014 NAR `svaseq`): SVD-based, general "
                 "purpose, first choice\n"
                 "- **iSVA** (Teschendorff 2011 `DoISVA`): ICA-based, better "
                 "separation than SVA for cell-type mixtures / heterogeneous tissue\n"
                 "- **RUVs** (Risso 2014 Nat Biotech): anchors on "
                 "**replicate samples**. scIdx mode can be all-groups or control-only\n"
                 "- **RUVg** (Risso 2014 Nat Biotech): anchors on "
                 "**control genes**. Choose from empirical / ribosomal / "
                 "housekeeping / custom\n"
                 "- **RUV-III** (Molania 2019 NAR): uses **both replicates "
                 "and control genes**. Most robust; extracts W via the SVD "
                 "of Y - newY\n\n"
                 "## Common to all\n"
                 "- All **preserve the biological contrast** (condition "
                 "stays in the design)\n"
                 "- Cannot be combined (risk of multicollinearity)")
        # sub-options and defaults per method
        sva  = latent_method.startswith('SVA')
        isva = latent_method.startswith('iSVA')
        ruv  = latent_method.startswith('RUVs')
        ruvg = latent_method.startswith('RUVg')
        ruv3 = latent_method.startswith('RUV-III')
        sva_calc = True
        n_isv_input = 2
        ruv_k_input = 2
        if sva:
            sva_calc = st.checkbox(
                'Calculate only 2 surrogate variables?',
                value=True,
                help="ON: estimate 2 surrogate variables with SVA (fast, "
                     "stable). OFF: use svaseq's automatically estimated "
                     "number (NULL). Too many SVs may also remove "
                     "biological signal.")
        if isva:
            n_isv_input = int(st.number_input(
                "Number of ISVs (ncomp):",
                min_value=1, max_value=20, value=2, step=1,
                key='dec_n_isv_2',
                help="The ncomp passed to DoISVA(). Safer to start small. "
                     "1-3 is typical. Too many can strip out biological signal too"))
        if ruv:
            ruv_k_input = int(st.number_input(
                "Number of RUVs factors (k):",
                min_value=1, max_value=10, value=2, step=1,
                key='dec_ruv_k_2',
                help="The number of W factors estimated by RUVs. 1-4 is typical"))
            ruvs_scidx_mode_label = st.radio(
                "RUVs scIdx mode:",
                ('All groups (Risso 2014 standard)',
                 'Control only (ref group only, conservative)'),
                index=0, key='dec_ruvs_scidx',
                help="**All groups**: pools within-replicate variance across "
                     "all groups → stable, but risk of overcorrection.\n"
                     "**Control only**: uses **only the within-variance of "
                     "the ref group** for W. Preserves the biological "
                     "treatment effect, conservative. Useful when the "
                     "control group itself is variable (e.g. an outlier "
                     "ctrl2 in your data).\n"
                     "⚠️ **requires `Setting reference group?` to be ON** — "
                     "you need to explicitly tell it which group counts as "
                     "the control")
            ruvs_scidx_mode = ("control_only" if ruvs_scidx_mode_label.startswith("Control")
                                else "all_groups")
            # explicitly warn since control_only mode treats ref_group as the control
            if ruvs_scidx_mode == "control_only":
                st.caption("Control only mode treats the group selected in "
                           "the **`Setting reference group?`** option below "
                           "as the control.")
        if ruvg or ruv3:
            ruv_k_input = int(st.number_input(
                f"Number of {'RUVg' if ruvg else 'RUV-III'} factors (k):",
                min_value=1, max_value=10, value=2, step=1,
                key='dec_ruvg_k',
                help="The number of W factors to extract. 1-4 is typical"))
            ruvg_ctl_source_label = st.radio(
                "Control gene source:",
                ('Empirical (bottom 5000 least-DE)',
                 'Ribosomal protein genes (^Rp[sl]\\d / ^RP[SL]\\d)',
                 'Housekeeping (curated subset, Eisenberg & Levanon 2013)',
                 'Custom (upload TSV / GMT)'),
                index=1 if ruv3 else 0,  # RUV-III default: ribosomal; RUVg default: empirical
                key='dec_ruvg_src',
                help="**Empirical**: bottom N genes from an initial fit → "
                     "data-driven, risk of circularity\n"
                     "**Ribosomal**: assumes ribosomal protein genes are constant\n"
                     "**Housekeeping**: literature-standard HKGs (curated subset)\n"
                     "**Custom**: upload a TSV (1 column of gene names) or GMT")
            _src_map = {'Empirical': 'empirical', 'Ribosomal': 'ribosomal',
                         'Housekeeping': 'housekeeping', 'Custom': 'custom'}
            ruvg_ctl_source = next(
                (v for k, v in _src_map.items() if ruvg_ctl_source_label.startswith(k)),
                'empirical')
            ruvg_species = st.radio(
                "Species (for ribo/housekeeping pattern):",
                ('mouse', 'human'), horizontal=True,
                key='dec_ruvg_species',
                help="Switches the namespace used by the ribosomal regex / housekeeping list")
            if ruvg_ctl_source == 'custom':
                _ruvg_up = st.file_uploader(
                    "Control gene file (TSV/GMT, 1st column=gene name)",
                    type=['tsv', 'txt', 'gmt'], key='dec_ruvg_custom')
                if _ruvg_up is not None:
                    try:
                        _txt = _ruvg_up.getvalue().decode('utf-8', errors='ignore')
                        # GMT format: pathway_name<TAB>desc<TAB>gene1<TAB>gene2...
                        # TSV format: gene per line (or 1 column)
                        if _ruvg_up.name.lower().endswith('.gmt'):
                            ruvg_custom_genes = [g for line in _txt.splitlines()
                                                  for g in line.split('\t')[2:]
                                                  if g.strip()]
                        else:
                            ruvg_custom_genes = [line.strip().split('\t')[0]
                                                  for line in _txt.splitlines()
                                                  if line.strip()]
                        ruvg_custom_genes = list(dict.fromkeys(ruvg_custom_genes))  # dedup
                        st.caption(f"Custom control genes loaded: {len(ruvg_custom_genes)}")
                    except Exception as _e:
                        st.error(f"Parse failed: {_e}")

        st.markdown("##### Output style:")
        deseq2_flag = st.radio( "Homer: positive in A vs B means up in B; DESeq2: positive in A vs B means up in A", ('Homer','DESeq2'), index = 1)
        if deseq2_flag =='DESeq2':
            deseq2 = True
        else:
            deseq2 = False

    # Remove zero-count samples for DESeq2, or when explicitly requested
    if test_method == 'DESeq2' or remove_zero_samples:
        if any(df.sum() <= sample_threshold): # exclude columns with count 0
            st.markdown('#### There are the samples that have counts <= ' + str(sample_threshold))
            st.write(", ".join(df.columns[df.sum() <= sample_threshold].to_list()))
            st.markdown('##### They are removed. Now data are:')
            df = df.drop(df.columns[df.sum() <= sample_threshold].to_list(), axis = 1)
            st.write(df.head())

    _n_pre_filter = len(df)
    if min_threshold > 0:
        df = df[df.apply(min, axis=1) >= min_threshold]
        st.caption(f"  min(all-sample) >= {min_threshold}: {_n_pre_filter} → {len(df)}")
        _n_pre_filter = len(df)
    if max_threshold > 0:
        df = df[df.apply(max, axis=1) >= max_threshold]
        st.caption(f"  max(any-sample) >= {max_threshold}: {_n_pre_filter} → {len(df)}")
        _n_pre_filter = len(df)
    if rsv_count_threshold > 0 and rsv_smallest_grp > 0:
        df = df[(df >= rsv_count_threshold).sum(axis=1) >= rsv_smallest_grp]
        st.caption(f"  rowSums(counts ≥ {rsv_count_threshold}) ≥ {rsv_smallest_grp}: "
                   f"{_n_pre_filter} → {len(df)}")
        _n_pre_filter = len(df)

    condition = [str(i) for i in df.columns.tolist()] # avoid errors
    group_condition = remove_common_suffix(condition) # strip the common trailing part
#    group_condition = [remove_after_space(x) for x in condition] # strip anything after a space
    group_condition = [remove_sample_num(x) for x in group_condition] # strip trailing digits and underscores
    group_condition = [x.rstrip('.') for x in group_condition] # strip periods
    group_condition = remove_common_suffix_tokens(group_condition) # strip a common token left after removing the number (e.g. Rep)


    df_e = pd.DataFrame(remove_saved_text_from_group_names(group_condition, 'de_count_grp_remove'),
                        index = condition, columns = ["Group"])
    df_b = pd.DataFrame(condition, index =condition, columns = ["Batch"])

    batch_in = st.checkbox('Setting batch?')
    with st.form("input_groups and batch"):
        st.write('Set groups:')
    #    edited_df_e = st.experimental_data_editor(df_e)
        edited_df_e = st.data_editor(df_e)
        remove_text = st.text_input('Remove text from group names (comma or space separated):', key='de_count_grp_remove', help=REMOVE_TEXT_HELP)

        condition = remove_text_from_group_names(edited_df_e.iloc[:,0].tolist(), remove_text)
        
        if batch_in:
            st.write('Set batch:')
    #        edited_df_b = st.experimental_data_editor(df_b)
            edited_df_b = st.data_editor(df_b)

        if batch_in:
            batch = edited_df_b.iloc[:,0].tolist()
            st.write('Batch: ' + '  '.join(batch))
        else:
            batch = ["No batch"] # when there is no batch

        submitted = st.form_submit_button("Submit")
    st.write('Group: ' + ' '.join(condition))

    if (len(condition) != len(df.columns)):
            st.write("The number of group name does not match the data.")

    if use_edgeR_filter:
        # group uses the `condition` fixed in "Set groups" below (the edited groups).
        # It runs after the group editing so that filtering uses the same groups as the test.
        # NOTE: PypeR's `r.assign(name, list_of_str)` crashes on Python 3.11
        #   with `NameError: StringType`, so we use RBridge (rpy2 + TSV) instead.
        try:
            from pages._r_bridge import RBridge
            if len(condition) != len(df.columns):
                raise ValueError("The number of groups does not match the number of samples")
            _grp = [str(x) for x in condition]
            rb = RBridge(temp_dir=temp_dir)
            rb.assign_df(df, 'df_filter_in')
            rb.assign_vector(_grp, 'grp_filter_in')
            rb.run("""
            suppressMessages(library(edgeR))
            y_fbe <- DGEList(counts = as.matrix(df_filter_in),
                              group  = factor(grp_filter_in))
            keep_fbe <- filterByExpr(
                y_fbe,
                min.count       = %d,
                min.total.count = %d,
                min.prop        = %f,
                large.n         = %d
            )
            df_filter_out <- df_filter_in[keep_fbe, , drop=FALSE]
            cat('filterByExpr kept', sum(keep_fbe), 'of', length(keep_fbe), 'genes\\n')
            """ % (fbe_min_count, fbe_min_total_count, fbe_min_prop, fbe_large_n))
            df_filtered = rb.get_df('df_filter_out')
            if df_filtered is not None and len(df_filtered) > 0:
                df = df_filtered
            st.caption(
                f"  filterByExpr "
                f"(min.count={fbe_min_count}, min.total.count={fbe_min_total_count}, "
                f"min.prop={fbe_min_prop}, large.n={fbe_large_n}): "
                f"{_n_pre_filter} → {len(df)}"
            )
        except Exception as _e:
            st.error(f"Error while running filterByExpr: {_e}")

    st.markdown(f'#### Filtered gene number: {str(len(df))}')

#    df_condition = pd.DataFrame(condition)
#    df_batch = pd.DataFrame(batch)

    # Optional: additional sample-level covariates (categorical or continuous)
    # to adjust DEG for. design becomes ~ batch + <covs> + condition (Wald).

    # --- (Optional) upload of precomputed covariates (SV/ISV/RUV, etc.) ---
    # Loads latent_covariates.tsv / {PREFIX}{k}_covariates.tsv bundled in the
    # results zip from normalization or other pages (DE_count/Calc_DESeq2_LRT
    # etc.), and uses it as additional covariates.
    # Expected shape: rows=samples (1st column), columns=SV1, SV2, ... Works
    # for SVA/iSVA/RUVs/RUVg/RUV-III alike.
    st.markdown("##### (Optional) Upload precomputed covariates (SV/ISV/RUV from normalization):")
    _precomp_cov_file = st.file_uploader(
        "precomputed covariates", type=['tsv', 'txt', 'csv'],
        key='decount_cov_upload', label_visibility='collapsed',
        help="A table with rows=samples (1st column), columns=SV1, SV2, .... "
             "e.g. latent_covariates.tsv bundled in a normalization or DE "
             "results zip. Uploading this automatically turns on "
             "'Add additional covariates?' and adds it to the design "
             "(~ batch + covs + condition) as continuous covariates. Only "
             "effective on the DESeq2 (Wald) path.")
    uploaded_cov_df = None
    if _precomp_cov_file is not None:
        try:
            _sep = ',' if _precomp_cov_file.name.endswith('.csv') else '\t'
            _raw = pd.read_csv(_precomp_cov_file, sep=_sep, index_col=0)
            _raw.columns = [re.sub(r'\W+', '_', str(c)) for c in _raw.columns]
            _raw = _raw.apply(pd.to_numeric, errors='coerce')
            # align rows to the count matrix's sample order (df.columns)
            _samples = [str(s) for s in df.columns]
            _al = _raw.copy()
            _al.index = [str(i) for i in _al.index]
            # 1) try matching by sample name
            _res = _al.reindex(_samples)
            if _res.isna().all(axis=1).any():
                # 2) try matching after normalizing to R-compatible names (non-alnum -> .)
                # Collapse separators ('-'/'_'/'.' etc.) to '_' as a matching
                # key only (the output name stays as-is). This aligns the
                # R-safe-converted 'pre_1' ('-' -> '_') with the raw 'pre-1'
                # by mapping both to 'pre_1'; using only '\W+' would fail to match.
                _norm = {re.sub(r'[\W_]+', '_', str(i)): i for i in _al.index}
                _res = _al.reindex(
                    [_norm.get(re.sub(r'[\W_]+', '_', s)) for s in _samples])
                _res.index = _samples
            if _res.isna().all(axis=1).any():
                # 3) names don't match -> fall back to positional order if the
                #    row counts match, otherwise error out
                if len(_al) == len(_samples):
                    _res = _al.copy()
                    _res.index = _samples
                    st.warning("Covariate sample names did not match, so rows "
                               "were matched by **row order** instead. Please "
                               "double-check that the sample order in the "
                               "data and the covariate file match.")
                else:
                    st.error("Covariate samples do not match the data, and "
                             "the row counts also differ. Please align the "
                             "sample names or order.")
                    _res = None
            uploaded_cov_df = _res
            if uploaded_cov_df is not None:
                st.caption(f"Loaded covariates: {', '.join(uploaded_cov_df.columns)} "
                           f"({uploaded_cov_df.shape[0]} samples × "
                           f"{uploaded_cov_df.shape[1]} factors)")
        except Exception as _e:
            st.error(f"Failed to load covariate file: {_e}")
            uploaded_cov_df = None

    use_extra_covs = st.checkbox(
        'Add additional covariates?',
        value=True if uploaded_cov_df is not None else False,
        disabled=(uploaded_cov_df is not None),
        help="Adds sample-level covariates (e.g. EC_z, glial_z) to the "
             "design to adjust the condition effect. design = ~ batch + "
             "covs + condition. Only effective on the DESeq2 (Wald) path. "
             "Automatically forced ON if precomputed covariates were "
             "uploaded above.")
    # if there is an upload, force it ON (to merge it into the covariates data)
    if uploaded_cov_df is not None:
        use_extra_covs = True
    extra_cov_cols = []
    extra_cov_df = None
    extra_continuous_vars = []
    if use_extra_covs:
        cov_text = st.text_input(
            "Covariate column names (comma / space / CR separated):",
            value="",
            help="e.g.: EC_z, microglia_z")
        if cov_text.strip():
            extra_cov_cols = [c.strip() for c in re.split(r'[,\s]+', cov_text)
                              if c.strip()]
            _df_cov_init = pd.DataFrame(
                "0", index=condition, columns=extra_cov_cols)
            with st.form("input_covariates"):
                st.write('Enter covariate values per sample '
                         '(row order matches the count matrix columns):')
                edited_cov = st.data_editor(_df_cov_init)
                st.markdown(
                    "##### Variable type per covariate "
                    "(continuous = numeric covariate, "
                    "categorical = factor):")
                _type_cols = st.columns(max(1, len(extra_cov_cols)))
                _type_map = {}
                for _i, _c in enumerate(extra_cov_cols):
                    with _type_cols[_i]:
                        _type_map[_c] = st.radio(
                            f"{_c}",
                            options=["continuous", "categorical"],
                            index=0,
                            key=f"covtype_{_c}",
                        )
                st.form_submit_button("Submit covariates")
            extra_cov_df = edited_cov
            extra_continuous_vars = [c for c in extra_cov_cols
                                     if _type_map.get(c) == "continuous"]
            st.write(f"Additional covariates: {extra_cov_cols} "
                     f"(continuous: {extra_continuous_vars})")

            # ---- (1) covariate vs condition visualization / correlation check ----
            # ---- (2) pre-fit UI warning for a rank-deficient design ----
            import matplotlib.pyplot as _plt
            st.markdown("##### Covariate diagnostics (pre-fit)")
            _cond_s = pd.Series(condition).astype(str).reset_index(drop=True)
            _levels = sorted(_cond_s.unique())

            for _c in extra_cov_cols:
                _vals_raw = extra_cov_df[_c].reset_index(drop=True)
                if _c in extra_continuous_vars:
                    _vals = pd.to_numeric(_vals_raw, errors='coerce')
                    _fig, _ax = _plt.subplots(figsize=(4, 2.6))
                    _data = [_vals[_cond_s == g].dropna() for g in _levels]
                    _ax.boxplot(_data, labels=_levels)
                    _ax.set_xlabel('condition')
                    _ax.set_ylabel(_c)
                    if len(_levels) == 2:
                        _code = (_cond_s == _levels[1]).astype(int)
                        _ok = _vals.notna() & _code.notna()
                        if _ok.sum() > 2:
                            _r = float(np.corrcoef(_code[_ok], _vals[_ok])[0, 1])
                            _ax.set_title(f"{_c} vs condition  (Pearson r = {_r:.3f})")
                            if abs(_r) > 0.9:
                                st.error(
                                    f"⚠️ **{_c}** is highly correlated with "
                                    f"condition (|r|={abs(_r):.2f}). The "
                                    f"condition effect may not be separable "
                                    f"from this covariate (near-confounding).")
                            elif abs(_r) > 0.7:
                                st.warning(
                                    f"**{_c}** is moderately correlated with "
                                    f"condition (|r|={abs(_r):.2f}). Interpret "
                                    f"the adjusted condition coefficient with "
                                    f"caution.")
                    else:
                        _ax.set_title(f"{_c} vs condition")
                    st.pyplot(_fig)
                    _plt.close(_fig)
                else:
                    _ct = pd.crosstab(_vals_raw.astype(str), _cond_s,
                                      dropna=False)
                    st.write(f"**{_c}** vs condition (contingency):")
                    st.dataframe(_ct)
                    if (_ct > 0).sum(axis=1).max() == 1 \
                            or (_ct > 0).sum(axis=0).max() == 1:
                        st.error(
                            f"⚠️ **{_c}** is perfectly confounded with "
                            f"condition (each level of one variable maps to "
                            f"a single level of the other). The two effects "
                            f"cannot be separated.")

            # design rank check (proxy of R's model.matrix(~ batch+covs+condition))
            _parts = [pd.DataFrame({'_intercept': np.ones(len(_cond_s))})]
            _cd = pd.get_dummies(_cond_s, drop_first=True).astype(float)
            _cd.columns = [f"condition_{c}" for c in _cd.columns]
            _parts.append(_cd.reset_index(drop=True))
            if batch != ['No batch']:
                _bd = pd.get_dummies(
                    pd.Series(batch).astype(str), drop_first=True).astype(float)
                _bd.columns = [f"batch_{c}" for c in _bd.columns]
                _parts.append(_bd.reset_index(drop=True))
            for _c in extra_cov_cols:
                if _c in extra_continuous_vars:
                    _v = pd.to_numeric(extra_cov_df[_c], errors='coerce')
                    _parts.append(_v.reset_index(drop=True).to_frame(_c))
                else:
                    _d = pd.get_dummies(
                        extra_cov_df[_c].astype(str),
                        drop_first=True).astype(float)
                    _d.columns = [f"{_c}_{x}" for x in _d.columns]
                    _parts.append(_d.reset_index(drop=True))
            _X = pd.concat(_parts, axis=1).dropna()
            if _X.shape[0] >= 2:
                _rank = int(np.linalg.matrix_rank(_X.values))
                _ncol = int(_X.shape[1])
                if _rank < _ncol:
                    st.error(
                        f"⚠️ **Design matrix is rank-deficient** "
                        f"(rank = {_rank} / {_ncol}). Some covariate is "
                        f"collinear with condition or with another covariate "
                        f"(or sample size is too small for the number of "
                        f"terms). DESeq2 will fail to fit — remove a "
                        f"redundant term, drop a covariate, or simplify.")
                else:
                    st.success(
                        f"Design matrix is full rank "
                        f"({_rank} / {_ncol}). Safe to fit.")
            else:
                st.warning("Not enough non-NA samples to evaluate design rank.")

        # Merge uploaded precomputed covariates (SV/ISV/RUV) into the extra
        # covariates. Since latent factors are continuous, treat them as
        # continuous; append to any manually entered covariates.
        # (Rows are already aligned to the count matrix's sample order, df.columns.)
        if uploaded_cov_df is not None:
            if extra_cov_df is None:
                extra_cov_df = pd.DataFrame(index=list(condition))
            for _c in uploaded_cov_df.columns:
                extra_cov_df[_c] = uploaded_cov_df[_c].values
                if _c not in extra_cov_cols:
                    extra_cov_cols.append(_c)
                if _c not in extra_continuous_vars:
                    extra_continuous_vars.append(_c)
            st.success(
                f"Added the uploaded covariates {', '.join(uploaded_cov_df.columns)} "
                "to the design as continuous covariates "
                "(~ batch + covs + condition).")

    # Whether a reference group is specified (shared across the 3 methods).
    # RUVs control_only mode uses ref_group as the control, so force it ON.
    _force_ref_for_control_only = (ruv and ruvs_scidx_mode == "control_only")
    ref_in = st.checkbox(
        'Setting reference group?',
        value=True if _force_ref_for_control_only else False,
        disabled=_force_ref_for_control_only,
        help="Decides the comparison scheme. OFF (default): outputs all "
             "pairwise comparisons across groups (3 comparisons for 3 "
             "groups). ON: only pairs including the specified reference "
             "group = reference vs each group (2 comparisons for 3 groups). "
             " Shared by all 3 methods (DESeq2 / edgeR / limma-voom). "
             "For 2 groups both settings give the same single comparison. "
             "For DESeq2, the FC adjustment default is also linked to this "
             "(apeglm when ON, ashr when OFF).\n\n"
             "**Forced ON for RUVs control_only mode** "
             "(that group is used as the control for W estimation)")

    # DESeq2's FC adjustment method — the widget is rendered into the sidebar
    # placeholder (`_fc_adj_placeholder`) at the top, but it's drawn here so
    # that `index=` can be evaluated against ref_in (whose current value is
    # visible at this point).
    type = 'ashr'  # default for non-DESeq2 paths (unused but safe)
    if test_method == 'DESeq2':
        _fc_options = ('ashr', 'apeglm', 'normal', 'None')
        type = _fc_adj_placeholder.radio(
            "FC adjustment method", _fc_options,
            index=(1 if ref_in else 0),
            label_visibility="collapsed",
            help="Selects the log2FC shrinkage estimator used by "
                 "lfcShrink(). **Default is apeglm when a reference is "
                 "specified, ashr otherwise**.\n\n"
                 " **ashr** (Stephens 2017): a normal-mixture prior. "
                 "Supports `contrast`, so all-pairs comparisons are possible "
                 "even without a reference.\n\n"
                 " **apeglm** (Zhu et al. 2018, recommended by the DESeq2 "
                 "vignette): a heavy-tailed t prior that preserves large "
                 "true LFCs. **Only supports `coef` → a reference group "
                 "must be specified**, and comparisons are limited to "
                 "reference vs each group.\n\n"
                 " **normal**: the 2014 version (single normal prior). "
                 "Cannot shrink models that include interaction terms.\n\n"
                 " **None**: does not apply lfcShrink, and outputs the raw "
                 "MLE log2FC. Matches the scale of edgeR / limma-voom's "
                 "`logFC` (neither of which is shrunk), useful when you want "
                 "symmetric LFC comparisons across the 3 methods, or plan to "
                 "apply your own shrinkage estimator downstream.\n\n"
                 " In every case, p-values / adj.pvalue are unaffected by "
                 "shrinkage (the set of significant genes is the same). "
                 "The shrunk log2FC is more stable for low-count genes and "
                 "suits use as a GSEA ranking metric.",
        )
        _fc_adj_caption_placeholder.caption(
            "apeglm is reference vs each group only. "
            "ashr / normal / None give all-pairs comparisons when no "
            "reference is specified. None returns the raw MLE LFC without shrinkage."
        )

    # ref_group selectbox — forced to show if DESeq2 + apeglm is selected
    if ref_in or (type == 'apeglm'):
        st.markdown("##### Select a group used as the referece:")
        # Deduplicate in order of appearance (with set() the order changes from run to run, making the default reference unstable).
        # The default is the group of the first sample, the same as when no reference is given (condition[0]).
        ref_group = st.selectbox("", list(dict.fromkeys(condition)), label_visibility="collapsed")
    else:
        ref_group = condition[0]

    # rlog is DESeq2-only (DESeq2::rlog()). Not used on the edgeR / limma-voom paths.
    if test_method == 'DESeq2':
        rld_calc = st.checkbox('Calculate rlog?', value=False,
                               help='Computes a regularized-log-transformed matrix via '
                                    'DESeq2::rlog(blind=FALSE) (for visualization/clustering). '
                                    'edgeR / limma-voom use voom\'s internal log-CPM instead, '
                                    'so no separate computation is needed')
    else:
        rld_calc = False

    for i in df.columns.values:
        a = df.select_dtypes(exclude='number')
        if not a.empty:
            st.write("There is a non-nemeric value in ")
            st.write(a)

#    df = excel_autoconversion(df) # handles miss-conversions like 1-Mar


    st.markdown("---")
    # setting and confirming the size factors
    if use_sf and uploaded_size_factors is not None:
        size_factors_df = pd.read_csv(uploaded_size_factors, sep='\t', index_col=0)
        st.write("Uploaded size factors file:")
        st.write(size_factors_df.head())

        selected_column = st.selectbox("Select the column containing size factors:", size_factors_df.columns)

        if st.button("Confirm size factors"):
            if size_factors_df.index.tolist() == df.columns.tolist():
                size_factors = size_factors_df[selected_column]
                with localconverter(ro.default_converter + pandas2ri.converter):
                    ro.r.assign('custom_size_factors', ro.FloatVector(size_factors.values))
                ro.r('use_custom_size_factors <- TRUE')
                st.success(f"Size factors from column '{selected_column}' will be used in the analysis.")
                st.session_state.use_custom_size_factors = True

                # check the contents of the R variables
                display_r_variable("use_custom_size_factors")
                display_r_variable("custom_size_factors")
            else:
                st.error("The row names in the size factors file do not match the column names in the count data. Please check your file.")
                ro.r('use_custom_size_factors <- FALSE')
                ro.r('custom_size_factors <- NULL')
                st.session_state.use_custom_size_factors = False
        st.markdown("---")
    else:
        ro.r('use_custom_size_factors <- FALSE')
        ro.r('custom_size_factors <- NULL')
        st.session_state.use_custom_size_factors = False



    # Renamed the "Run DESeq2" button to "Run Analysis"
    if st.button('Run Analysis'):
        # If result files from a previous run remain in res_dir (the source
        # for the zip), stale files would end up mixed into the new zip, so
        # clear it and recreate it at the start of each run.
        try:
            if os.path.exists(res_dir):
                shutil.rmtree(res_dir)
            os.makedirs(res_dir, exist_ok=True)
        except Exception:
            os.makedirs(res_dir, exist_ok=True)
        # Reproducibility record (repro_log): records parameters, inputs and versions, plus the values passed to R
        # and the R functions called, and bundles them in reproducibility/ inside the result zip.
        rec = ReproRecorder("DE_count", app_file=__file__, path_roots=[temp_dir],
                            title=f"DE_count: {test_method}")
        rec.add_input("R functions (pages/deseq2_func.R)", "pages/deseq2_func.R", bundle=True)
        rec.add_setup('source("deseq2_func.R")')
        rec.add_setup('options(bitmapType="cairo")')
        rec.add_setup('dir.create("res", showWarnings = FALSE)')
        for _pkg in _REPRO_R_PACKAGES.get(test_method, []):
            rec.use_r_package(_pkg)
        rec.set_params(**_repro_params(globals()))
        _up = globals().get('uploaded_file')
        if _up is not None and hasattr(_up, 'getvalue'):
            rec.add_input("uploaded count file", data=_up.getvalue(), file_name=_up.name)
        rec.note("Gene/sample filtering, rounding and group assignment are done in Python "
                 "before R is called; counts_filtered.tsv is the matrix that was sent to R "
                 "and the settings are listed under Parameters.")
        # common setup
        try:
            # Pass df to R as `cts` via RBridge (rpy2 + TSV) instead of PypeR.
            # Formerly a two-step bridge: r.assign('df', df) + saveRDS + rec.r(readRDS).
            # New: a single rb.assign_df(df, 'cts') call (more stable types/column names via TSV).
            from pages._r_bridge import RBridge
            rec.assign_df(df, 'cts', 'counts_filtered.tsv',
                          input_name='count matrix after filtering (as sent to R)')

            r_condition = ro.StrVector(condition)
            rec.assign('condition', r_condition)
            r_batch = ro.StrVector(batch)
            rec.assign('batch', r_batch)
            rec.assign('ref_in', ref_in)
            rec.assign('ref_group', ref_group)
            rec.assign('independentFiltering', independentFiltering)
            rec.assign('deseq2', deseq2)
            rec.assign('res_dir', res_dir, record_code='res_dir <- "res"')
            rec.assign('temp_dir', temp_dir, record_code='temp_dir <- "."')

            rec.r("make_coldata()")

        except Exception as e:
            st.markdown(f"## Error: {str(e)}")
            st.markdown("## rpy2 error. Reinstall: pip install rpy2==3.5.1")
            sys.exit(1)

        # method-specific execution logic
        if test_method == 'DESeq2':
            # existing DESeq2 code
            rec.assign('sva', sva)
            rec.assign('isva', isva)
            rec.assign('isva_ncomp', int(n_isv_input))
            rec.assign('ruv', ruv)
            rec.assign('RUV.alpha', RUV_alpha)
            rec.assign('type', type)
            rec.assign('sva_calc', sva_calc)
            rec.assign('rld_calc', rld_calc)
            rec.assign('results_alpha', results_alpha)
            # new RUVs/RUVg/RUV-III sub-options
            rec.assign('ruvs_scidx_mode', ruvs_scidx_mode)
            rec.assign('ruvg_ctl_source', ruvg_ctl_source)
            rec.assign('ruvg_species', ruvg_species)
            if ruvg_custom_genes:
                rec.assign('ruvg_custom_genes',
                             ro.StrVector(list(ruvg_custom_genes)))
            else:
                # explicitly assign an empty vector (avoid a stale value lingering in the R env)
                rec.r('if (exists("ruvg_custom_genes")) rm(ruvg_custom_genes)')

            rec.snapshot(_REPRO_R_OPTIONAL)
            with st.spinner('Calculating DESeq2...'):
                if extra_cov_cols and extra_cov_df is not None:
                    # Build the full coldata in Python (condition + optional
                    # batch + extra covariates) and override the simpler
                    # coldata that make_coldata() just built. Then route to
                    # calc_dds_covariates() which honors continuous_vars.
                    _cov_data = {'condition': list(condition)}
                    if batch != ['No batch']:
                        _cov_data['batch'] = list(batch)
                    for _c in extra_cov_cols:
                        _cov_data[_c] = extra_cov_df[_c].tolist()
                    _coldata_full = pd.DataFrame(_cov_data,
                                                 index=df.columns)
                    # Send coldata to R via RBridge (rpy2 + TSV).
                    # Old: PypeR assign + saveRDS + rpy2 readRDS (two-step bridge)
                    # New: a single rb.assign_df(coldata, 'coldata') call
                    from pages._r_bridge import RBridge
                    rec.assign_df(_coldata_full, 'coldata', 'coldata.tsv',
                                  input_name='sample table with covariates')
                    rec.r("rownames(coldata) <- colnames(cts)")
                    rec.assign('continuous_vars',
                                ro.StrVector(extra_continuous_vars))
                    rec.r('calc_dds_covariates()')
                elif batch == ['No batch']:
                    rec.r('calc_dds_nobatch()')
                else:
                    rec.r('calc_dds_batch()')
                py_res = rec.r('calc_deseq()')

            image = Image.open(res_dir + '/DispersionEstimates.png')
            st.image(image, caption='Despersion Estimates')

            with open(res_dir + '/DESeq2_output.txt') as f:
                out = f.readlines()
                for i in out:
                    if ("NULL" not in i) and ("results" not in i):
                        st.write(i)

            res_df = pd.read_csv(res_dir + '/DESeq2_res.tsv', sep='\t', index_col=0)
            res_df = res_df.fillna(1)
            st.dataframe(res_df)

            if sva:
                st.markdown("#### =======SVA=======")
                try:
                    with st.spinner('Preparing SVAseq...'):
                        sva_n = rec.r("sv_n <- calc_sva_n()")
                    st.write("Recommended number of SVA covariates: " + str(int(sva_n[0])))
                except:
                    pass

                                # compute with both methods
                rec.r("sv_both <- calc_sva_n_both()")

                # retrieve the results
                sv_be = int(ro.r("svn_be")[0])
                sv_leek_result = ro.r("svn_leek")

                # check the Leek method's result (may be NA)
                if sv_leek_result[0] != ro.NA_Logical:
                    sv_leek = int(sv_leek_result[0])
                else:
                    sv_leek = None

                # show the results
                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "BE method (default)",
                        sv_be,
                        help="Buja-Eyuboglu method - tends to estimate more factors"
                    )

                with col2:
                    if sv_leek is not None:
                        st.metric(
                            "Leek method",
                            sv_leek,
                            help="More conservative estimation"
                        )
                    else:
                        st.metric("Leek method", "Failed")


                # show warnings or advice
                if sv_leek is not None:
                    if sv_be > 10:
                        st.warning(f"""
                        ⚠️ **High number of surrogate variables detected**

                        - BE method suggests {sv_be} variables
                        - Leek method suggests {sv_leek} variables

                        This may indicate:
                        - Strong batch effects in your data
                        - Potential overfitting risk
                        - Need for alternative approaches
                        """)

                    if sv_be > sv_leek * 2:
                        st.info(f"""
                        💡 **Large discrepancy between methods**

                        The BE estimate ({sv_be}) is more than twice the Leek estimate ({sv_leek}).
                        Consider:
                        1. Using the more conservative Leek estimate
                        2. Starting with fewer SVs and checking DEG retention
                        3. Investigating sample outliers
                        """)

                with st.spinner('Calculating SVAseq...'):
                    rec.r("calc_svseq()")

                with open(res_dir + '/SVA_output.txt') as f:
                    out = f.readlines()
                    for i in out:
                        if ("NULL" not in i)  and ("results" not in i):
                            st.write(i)

            if isva:
                st.markdown("#### =======iSVA (DoISVA, ICA-based)=======")

                # 1) RMT recommendation (parallels SVA's calc_sva_n)
                try:
                    with st.spinner('Estimating iSVA dimension (Random Matrix Theory)...'):
                        isva_n_rmt = rec.r("calc_isva_n()")
                    rmt_val = isva_n_rmt[0]
                    # check for NA_Integer (rpy2 returns NA as <int>NA or <NA>)
                    is_na = False
                    try:
                        is_na = bool(pd.isna(rmt_val))
                    except Exception:
                        # rpy2's NA_Integer sometimes can't be handled by pd.isna
                        try:
                            is_na = (rmt_val == ro.NA_Integer)
                        except Exception:
                            is_na = False
                    if not is_na and rmt_val is not None:
                        rmt_int = int(rmt_val)
                        st.metric(
                            "RMT recommendation (Random Matrix Theory)",
                            rmt_int,
                            help="isva::EstDimRMT() — Plerou et al 1999 / "
                                 "Patterson et al 2006 PLoS Genet. "
                                 "The standard estimator DoISVA() uses "
                                 "internally when ncomp=NULL. Treats "
                                 "components exceeding the noise eigenvalue "
                                 "distribution (Marchenko-Pastur) as significant"
                        )
                        if rmt_int > int(n_isv_input):
                            st.info(f"💡 RMT recommendation ({rmt_int}) > user setting "
                                    f"({n_isv_input}). Consider raising `Number of ISVs` and recomputing")
                        elif rmt_int < int(n_isv_input):
                            st.caption(f"User setting ({n_isv_input}) ≥ RMT recommendation "
                                       f"({rmt_int}). The extra steps may risk over-correction")
                    else:
                        st.metric("RMT recommendation", "Failed")
                except Exception as _e:
                    st.warning(f"RMT estimation failed: {_e}")

                # 2) Per-step calculation (parallels calc_svseq, up to 1..n_isv_input)
                st.caption(f"Computing results for ncomp = 1, 2, ..., {int(n_isv_input)} "
                           f"(user setting); each step's contrast is output under column names ISVA{{x}}_A_vs_B")
                with st.spinner(f'Calculating iSVA step 1..{int(n_isv_input)} '
                                '(DoISVA per ncomp)...'):
                    rec.r("calc_isvaseq()")

                # 3) Log display
                try:
                    with open(res_dir + '/ISVA_output.txt') as f:
                        out = f.readlines()
                        for i in out:
                            if ("NULL" not in i) and ("results" not in i):
                                st.write(i)
                except FileNotFoundError:
                    st.warning("iSVA output log not found (calc_isvaseq may have failed early)")

            if ruv:
                st.markdown("#### =======RUVs (replicate-based)=======")
                rec.assign('ruv_k_input', int(ruv_k_input))
                if ruvs_scidx_mode == "control_only":
                    st.caption(f"scIdx mode: **control_only** — "
                               f"group treated as control = **`{ref_group}`** "
                               f"(reference setting: forced ON), "
                               f"looping k=1..{int(ruv_k_input)}")
                else:
                    st.caption(f"scIdx mode: **all_groups** (Risso 2014 standard), "
                               f"looping k=1..{int(ruv_k_input)}")
                with st.spinner('Calculating RUVs (replicate-based)...'):
                    rec.r("calc_ruvs_deseq()")
                try:
                    with open(res_dir + '/RUVS_output.txt') as f:
                        out = f.readlines()
                        for i in out:
                            if ("NULL" not in i) and ("results" not in i):
                                st.write(i)
                except FileNotFoundError:
                    st.warning("RUVs output log not found (calc_ruvs_deseq may have failed early)")

            if ruvg:
                st.markdown("#### =======RUVg (control gene-based)=======")
                rec.assign('ruv_k_input', int(ruv_k_input))
                st.caption(f"Control source: **{ruvg_ctl_source}** "
                           f"(species: {ruvg_species})")
                with st.spinner('Calculating RUVg (control gene-based)...'):
                    rec.r("calc_ruvg_deseq()")
                try:
                    with open(res_dir + '/RUVG_output.txt') as f:
                        out = f.readlines()
                        for i in out:
                            if ("NULL" not in i) and ("results" not in i):
                                st.write(i)
                except FileNotFoundError:
                    st.warning("RUVg output log not found (calc_ruvg_deseq may have failed early)")

            if ruv3:
                st.markdown("#### =======RUV-III (replicate + control gene)=======")
                rec.assign('ruv_k_input', int(ruv_k_input))
                st.caption(f"Control source: **{ruvg_ctl_source}** "
                           f"(species: {ruvg_species})")
                with st.spinner('Calculating RUV-III (Molania 2019)...'):
                    rec.r("calc_ruv3_deseq()")
                try:
                    with open(res_dir + '/RUVIII_output.txt') as f:
                        out = f.readlines()
                        for i in out:
                            if ("NULL" not in i) and ("results" not in i):
                                st.write(i)
                except FileNotFoundError:
                    st.warning("RUV-III output log not found (calc_ruv3_deseq may have failed early)")

            # keep the data in the session
            # priority order: RUV-III > RUVg > iSVA > SVA > RUVs > standard
            # (only one can be active via the radio; higher in the list = newer method)
            if ruv3 and os.path.exists(res_dir + "/RUVIII_res.tsv"):
                st.session_state.deseq2 = read_csv(res_dir + "/RUVIII_res.tsv", sep='\t', index_col=0)
            elif ruvg and os.path.exists(res_dir + "/RUVG_res.tsv"):
                st.session_state.deseq2 = read_csv(res_dir + "/RUVG_res.tsv", sep='\t', index_col=0)
            elif isva and os.path.exists(res_dir + "/ISVA_res.tsv"):
                st.session_state.deseq2 = read_csv(res_dir + "/ISVA_res.tsv", sep='\t', index_col=0)
            elif sva:
                st.session_state.deseq2 = read_csv(res_dir + "/SVA_res.tsv", sep='\t', index_col=0)
            elif ruv and os.path.exists(res_dir + "/RUVS_res.tsv"):
                st.session_state.deseq2 = read_csv(res_dir + "/RUVS_res.tsv", sep='\t', index_col=0)
            else:
                st.session_state.deseq2 = read_csv(res_dir + "/DESeq2_res.tsv", sep='\t', index_col=0)

            # Latent factors (SV/ISV/RUV) are written to res_dir and bundled
            # into the Download Results zip below as latent_covariates.tsv /
            # {PREFIX}{k}_covariates.tsv (can be loaded on other pages'
            # 'Upload precomputed covariates' to share them).
            # -> no separate download button is needed, so none is added.

            file_name = file_name_head + "_DESeq2"

        elif test_method == 'limma eBayes':
            # execution logic for limma eBayes / TREAT (voom variant / TREAT
            # added in Phase 3b; SVA added in this session)
            rec.assign('limma_count', limma_count)
            rec.assign('apply_logit', apply_logit)
            rec.assign('limma_trend', limma_trend)
            rec.assign('limma_robust', limma_robust)
            # SVA / iSVA / RUV (the sidebar's latent_method radio) — inside
            # calc_limma, these call svaseq / DoISVA / RUVs and add SV/ISV/W
            # columns to the design (count path only)
            rec.assign('sva', bool(sva))
            rec.assign('sva_calc', bool(sva_calc))
            rec.assign('isva', bool(isva))
            rec.assign('isva_ncomp', int(n_isv_input))
            rec.assign('ruv', bool(ruv))
            rec.assign('ruvg', bool(ruvg))
            rec.assign('ruv3', bool(ruv3))
            rec.assign('ruv_k_input', int(ruv_k_input))
            rec.assign('ruvs_scidx_mode', ruvs_scidx_mode)
            rec.assign('ruvg_ctl_source', ruvg_ctl_source)
            rec.assign('ruvg_species', ruvg_species)
            if ruvg_custom_genes:
                rec.assign('ruvg_custom_genes',
                             ro.StrVector(list(ruvg_custom_genes)))
            else:
                rec.r('if (exists("ruvg_custom_genes")) rm(ruvg_custom_genes)')
            # Phase 3b: voom variant + TREAT — assigned only on this page's
            # limma path, so calc_limma still works safely on paths where the
            # UI hasn't set these (e.g. DE_proportion). If unset, calc_limma
            # falls back to its own defaults.
            if test_method == 'limma eBayes' and 'limma_voom_variant' in dir():
                rec.assign('limma_voom_variant', limma_voom_variant)
                rec.assign('limma_voom_sample_weights',
                            bool(limma_voom_sample_weights))
                rec.assign('limma_use_treat', bool(limma_use_treat))
                rec.assign('limma_treat_lfc', float(limma_treat_lfc))

            rec.snapshot(_REPRO_R_OPTIONAL)
            _limma_label = (' + SVA' if sva else (' + iSVA' if isva
                            else (' + RUVs' if ruv else (' + RUVg' if ruvg
                            else (' + RUV-III' if ruv3 else '')))))
            with st.spinner('Calculating limma eBayes/TREAT' + _limma_label + '...'):
                rec.r('calc_limma()')

            if limma_count:
                try:
                    image = Image.open(res_dir + '/voom_plot.png')
                    st.image(image, caption='Voom Mean-Variance Trend')
                except:
                    st.write("Voom plot not available")
            res_df = pd.read_csv(res_dir + '/limma_res.tsv', sep='\t', index_col=0)
            res_df = res_df.fillna(1)
            # find columns ending in adj.pvalue and show the number of significant genes per comparison
            adj_pvalue_columns = [col for col in res_df.columns if '.adj.pvalue' in col]
            st.markdown("### Significant genes (FDR < 0.05):")
            total_significant = 0
            for col in adj_pvalue_columns:
                comparison = col.split('.adj.pvalue')[0]  # get the comparison name
                sig_count = (res_df[col] < 0.05).sum()
                total_significant += sig_count
                st.write(f"- {comparison}: {sig_count}")
            st.write(f"Total significant genes: {total_significant}")

            st.dataframe(res_df)

            st.session_state.deseq2 = res_df  # save the result in the session
            file_name = file_name_head + "_limma"

        elif test_method == 'edgeR':
            # execution logic for edgeR (quasi-likelihood)
            rec.assign('edger_use_treat', bool(edger_use_treat))
            rec.assign('edger_treat_lfc', float(edger_treat_lfc))
            rec.assign('edger_robust', bool(edger_robust))
            # SVA / iSVA / RUV (the sidebar's latent_method radio) — inside
            # calc_edger, these call svaseq / DoISVA / RUVs and add SV/ISV/W
            # columns to the design.
            rec.assign('sva', bool(sva))
            rec.assign('sva_calc', bool(sva_calc))
            rec.assign('isva', bool(isva))
            rec.assign('isva_ncomp', int(n_isv_input))
            rec.assign('ruv', bool(ruv))
            rec.assign('ruvg', bool(ruvg))
            rec.assign('ruv3', bool(ruv3))
            rec.assign('ruv_k_input', int(ruv_k_input))
            rec.assign('ruvs_scidx_mode', ruvs_scidx_mode)
            rec.assign('ruvg_ctl_source', ruvg_ctl_source)
            rec.assign('ruvg_species', ruvg_species)
            if ruvg_custom_genes:
                rec.assign('ruvg_custom_genes',
                             ro.StrVector(list(ruvg_custom_genes)))
            else:
                rec.r('if (exists("ruvg_custom_genes")) rm(ruvg_custom_genes)')
            rec.snapshot(_REPRO_R_OPTIONAL)
            _correction_label = (' + SVA' if sva else
                                 (' + iSVA' if isva else
                                  (' + RUVs' if ruv else
                                   (' + RUVg' if ruvg else
                                    (' + RUV-III' if ruv3 else '')))))
            with st.spinner('Calculating edgeR' + _correction_label + '...'):
                rec.r('calc_edger()')
            try:
                image = Image.open(res_dir + '/edger_BCV.png')
                st.image(image, caption='edgeR BCV (biological CV) plot')
            except Exception:
                st.write("BCV plot not available")
            res_df = pd.read_csv(res_dir + '/edger_res.tsv', sep='\t', index_col=0)
            res_df = res_df.fillna(1)
            adj_pvalue_columns = [c for c in res_df.columns if '.adj.pvalue' in c]
            st.markdown("### Significant genes (FDR < 0.05):")
            total_significant = 0
            for col in adj_pvalue_columns:
                comparison = col.split('.adj.pvalue')[0]
                sig_count = int((res_df[col] < 0.05).sum())
                total_significant += sig_count
                st.write(f"- {comparison}: {sig_count}")
            st.write(f"Total significant genes: {total_significant}")
            st.dataframe(res_df)
            st.session_state.deseq2 = res_df
            file_name = file_name_head + "_edgeR"

        elif test_method == 'Beta Regression':
            rec.assign('epsilon', epsilon)
            rec.assign('n_cores', n_cores)
            rec.assign('use_batch', use_batch)

            rec.snapshot(_REPRO_R_OPTIONAL)
            with st.spinner('Calculating Beta Regression...'):
                rec.r('calc_betareg()')

            # load and display the results
            try:
                res_df = pd.read_csv(res_dir + '/betareg_res.tsv', sep='\t', index_col=0)
                res_df = res_df.fillna(1)

                # find columns ending in adj.pvalue and show the number of significant genes per comparison
                adj_pvalue_columns = [col for col in res_df.columns if '.adj.pvalue' in col]
                st.markdown("### Significant genes (FDR < 0.05):")
                total_significant = 0
                for col in adj_pvalue_columns:
                    comparison = col.split('.adj.pvalue')[0]  # get the comparison name
                    sig_count = (res_df[col] < 0.05).sum()
                    total_significant += sig_count
                    st.write(f"- {comparison}: {sig_count}")
                st.write(f"Total significant genes: {total_significant}")

                st.dataframe(res_df)

                st.session_state.deseq2 = res_df
            except Exception as e:
                st.error(f"Error processing Beta Regression results: {str(e)}")
                st.write("Check the R output for details.")

            file_name = file_name_head + "_betareg"

        elif test_method == 'Generalized Linear Model (GLM)':
            # execution logic for GLM
            rec.assign('dist_short', dist_short)
            rec.assign('use_batch', use_batch)
            rec.assign('n_cores', n_cores)

            if dist_short == "beta":
                rec.assign('epsilon', epsilon)
            elif dist_short == "nb":
                rec.assign('nb_theta', nb_theta)
            elif dist_short == "binomial":
                rec.assign('binomial_link', binomial_link)

            rec.snapshot(_REPRO_R_OPTIONAL)
            with st.spinner('Calculating GLM...'):
                rec.r('calc_gam()')

            # for GAM
            res_df = pd.read_csv(res_dir + f'/glm_{dist_short}_res.tsv', sep='\t', index_col=0)
            res_df = res_df.fillna(1)

            adj_pvalue_columns = [col for col in res_df.columns if '.adj.pvalue' in col]
            st.markdown("### Significant genes (FDR < 0.05):")
            total_significant = 0
            for col in adj_pvalue_columns:
                comparison = col.split('.adj.pvalue')[0]
                sig_count = (res_df[col] < 0.05).sum()
                total_significant += sig_count
                st.write(f"- {comparison}: {sig_count}")
            st.write(f"Total significant genes: {total_significant}")

            st.dataframe(res_df)

            st.session_state.deseq2 = res_df
            file_name = file_name_head + "_glm"

        # build the results ZIP archive and the download button
        try:
            rec.add_outputs_in(res_dir)
            rec.write_dir(os.path.join(res_dir, 'reproducibility'))
        except Exception as _e:
            st.warning(f"Reproducibility record could not be written: {_e}")
        shutil.make_archive(file_name, format='zip', root_dir=res_dir)

        with open(file_name + ".zip", "rb") as fp:
            btn = st.download_button(
                label="Download Results",
                data=fp,
                file_name=file_name + ".zip",
                mime="zip",
                on_click="ignore"   # do not rerun on download (keep the results on screen)
            )

        try:
            os.remove(file_name + ".zip")
        except:
            pass



# Should exclude all-zero data before sending it off

# Should the filename be adjusted when a reference is specified?
