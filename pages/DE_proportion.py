#!!!!!!!!!!!!!! pip install rpy2==3.5.1  newer versions raise errors

# Calculations are basically done with global variables.
# Variables assigned from Python are global variables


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
from helper_func import clear_old_directories, clear_old_files, remove_after_space, remove_sample_num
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
        # Replace characters other than R-safe ones (alphanumeric and underscore) with periods
        cleaned = re.sub(r'[^a-zA-Z0-9_]', '.', str(col))
        # Add an X prefix if it starts with a digit
        if cleaned and cleaned[0].isdigit():
            cleaned = 'X' + cleaned
        # Collapse consecutive periods into one
        cleaned = re.sub(r'\.+', '.', cleaned)
        # Remove trailing period
        cleaned = cleaned.rstrip('.')

        cleaned_columns.append(cleaned)
        if col != cleaned:
            mapping[col] = cleaned

    # Rename the DataFrame columns
    df.columns = cleaned_columns

    return df, mapping, original_columns

def remove_common_suffix(strings):
    if not strings or len(strings) == 0:
        return []
    # Get the length of the shortest string
    min_length = min(len(s) for s in strings)
    # Find the length of the common suffix
    suffix_length = 0
    for i in range(1, min_length + 1):
        suffix = strings[0][-i:]
        if all(s.endswith(suffix) for s in strings):
            suffix_length = i
        else:
            break
    # If no common suffix is found, return the original list
    if suffix_length == 0:
        return strings
    # Remove the common suffix and create a new list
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

# Handle March-1 / Sept-1 style Excel autoconversion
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
# No need to initialize pyper.R(use_pandas=True) anymore.
f = ro.r("source('pages/deseq2_func.R')") # full path required

# Set graphics device to avoid X11 errors in non-interactive environments
ro.r('options(bitmapType="cairo")')

st.set_page_config(page_title="DE (proportion / non-count)", page_icon="📊")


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

st.markdown("### DE analysis for proportion / non-count data — limma eBayes, beta regression, GLM")
st.info(
    "This page performs differential expression analysis for "
    "**proportion (0-1) / continuous / non-count data** "
    "(limma eBayes / Beta Regression / GLM).\n\n"
    "- **RNA-seq raw count data** → use the `DESeq2 etc` page "
    "(or `edgeR` / `limma` / `DE method comparison`).\n"
    "- **TPM data** → cannot be fed into limma-voom (voom requires raw counts). "
    "If you must use limma, convert to `log2(TPM+1)` and use **Non-count data** "
    "mode (`lmFit`+`eBayes`, no precision weights). For publication use, we "
    "strongly recommend reverting to raw counts."
)
st.sidebar.title("Options")
st.markdown("#### Options are displayed at the bottom of the left side panel")
with st.sidebar:
    st.markdown("### Analysis Method:")
    # The internal test_method keeps the value 'limma eBayes' for backward compatibility.
    # The UI label has been updated to explicitly state the kind of test.
    _test_method_label = st.radio(
        "Select analysis method:",
        ["limma (moderated t-test)", "Beta Regression",
         "Generalized Linear Model (GLM)"],
        index=0,
        help="**limma (moderated t-test)**: Linear model + eBayes "
             "empirical-Bayes moderated t-test. Tests one contrast per "
             "pairwise comparison. Non-count mode also works for continuous "
             "values / log-TPM, etc.; 0-1 logit mode supports proportion "
             "data.\n\n"
             "**Beta Regression**: dedicated to 0-1 proportion data (R "
             "`betareg`).\n\n"
             "**GLM**: choose the family via mgcv `gam()` "
             "(Beta / Gaussian / Poisson / NB / Binomial).",
    )
    test_method = ('limma eBayes'
                   if _test_method_label.startswith('limma')
                   else _test_method_label)

    st.markdown("###### `limma (moderated t-test)` (logit) / `Beta Regression` / `GLM (beta)` are for proportion data. The Non-count mode of `limma` can also be used for continuous values, log-TPM, etc.")

# Save inside temp
# --- Initialising SessionState ---
if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = True
    # Remove old directories and files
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


st.markdown("### Use raw count data for DESeq2")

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
        if "Row_name" in df.columns.to_list(): # when Row_name is included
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
                     # Convert column names
                    search_word = '([^\ \(]*)\ \(.*'

                    for i in range(1, len(content)):
                        match = re.search(search_word, content[i])
                        if match:
                            content[i] = match.group(1).replace(' ', '_')
                    df.columns = content # temporarily rename
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # Excel handling
                    pattern = "([^|]*)"
                    repatter = re.compile(pattern)
                    f_annotation = lambda x: repatter.match(x).group(1)
                    df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                  #  st.write(df.head())
                    # remove everything before Annotation/Divergence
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
                     # Convert column names
                    search_word = '([^\ \(]*)\ \(.*'

                    for i in range(1, len(content)):
                        match = re.search(search_word, content[i])
                        if match:
                            content[i] = match.group(1).replace(' ', '_')
                    df.columns = content # temporarily rename
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # Excel handling
                    pattern = "([^|]*)"
                    repatter = re.compile(pattern)
                    f_annotation = lambda x: repatter.match(x).group(1)
                    df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                    # remove everything before Annotation/Divergence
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
                # Convert column names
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
                 # Convert column names
                search_word = '([^\ \(]*)\ \(.*'

                for i in range(1, len(content)):
                    match = re.search(search_word, content[i])
                    if match:
                        content[i] = match.group(1).replace(' ', '_')
                df.columns = content # temporarily rename
                df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # Excel handling
                pattern = "([^|]*)"
                repatter = re.compile(pattern)
                f_annotation = lambda x: repatter.match(x).group(1)
                df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                # remove everything before Annotation/Divergence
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

    # Convert to float
    df = df.astype(float)

    if (df.iloc[:50,:2] % 1 != 0).any().any():
        st.warning("Data contains non-integer values. If this is Salmon output, fractional counts are expected and will be rounded for DESeq2/edgeR. If this is normalized data (TPM, FPKM, etc.), please upload unnormalized raw counts instead.")

    if test_method == "DESeq2": # round to integers only for DESeq2
        df = df.round(0)

    df = df.loc[~(df==0).all(axis=1)] # remove rows that are all zero

########## Excel handling?
    st.write("All zero count genes are removed.")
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
    # New processing added here
    df, column_name_mapping, original_column_names = clean_column_names_for_r(df)

    # Show a warning if any conversion occurred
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
        # Existing DESeq2 options
        if test_method == 'DESeq2':
            st.markdown("##### FC adjustment method:")
            type = st.radio("", ('ashr','apeglm', 'normal'), label_visibility="collapsed")
            st.write('The DESeq2 default is apeglm. apeglm requires specifying a reference group.')

            st.markdown("##### FDR cutoff for independent filtering:")
            results_alpha = st.number_input("alpha", value = 0.05, max_value=0.20, min_value=0.00, label_visibility = 'collapsed')
            st.write("alpha in results func")

            st.markdown("##### Batch correction:")
            sva = st.checkbox('SVA batch removal?')
            sva_calc = True
            if sva:
                sva_calc = st.checkbox('Calculate only 2 surrogate variables? Deselect if want to calculate up to the recommended number.', value = True)
                st.markdown("---")

            ruv = st.checkbox('RUV batch removal?')

            if ruv:
                RUV_alpha = st.number_input('P values threshold for control genes in RUV', min_value=0.0, max_value = 0.5, step = 0.05, value=0.2)
            else:
                RUV_alpha = 0.2

        # limma eBayes options (proportion / non-count specific — for RNA-seq
        # count data use the DESeq2 etc / limma pages. voom is not used;
        # lmFit is applied directly)
        elif test_method == 'limma eBayes':
            limma_data = st.radio("Data type:",
                ["Non-count data", "0-1 data (proportion, AUC etc) to logit transformation"],
                index=0,
                help="Non-count data: log-TPM, continuous values, etc. "
                     "Applies lmFit directly. "
                     "0-1 data: applies a logit transformation to "
                     "proportion/AUC before lmFit.")

            if limma_data == "Non-count data":
                apply_logit = False
                limma_count = False
                default_trend = False  # trend defaults to FALSE for Non-count data
            else:
                apply_logit = True
                limma_count = False
                default_trend = False  # trend defaults to FALSE for 0-1 data

            # trend and robust options
            st.markdown("##### Advanced eBayes options:")
            limma_trend = st.checkbox("Use trend", value=default_trend)
            limma_robust = st.checkbox("Use robust", value=True)

            with st.expander("ℹ️ About trend and robust options"):
                st.markdown("""
                **trend option:**
                - Models the relationship between variance and mean expression level
                - Useful when variance differs between low- and high-expression genes
                - Recommended for RNA-seq data, voom output, or log-transformed data
                - Applies a more flexible model instead of assuming constant variance across all genes

                **robust option:**
                - Performs estimation that is robust to outliers
                - Reduces the influence of outliers in the empirical Bayes estimation
                - Recommended when the data may contain artifacts or outliers
                - Takes slightly longer to compute, but gives more stable results

                **Recommended settings:**
                - RNA-seq count data: trend=TRUE, robust=TRUE
                - Non-count data (microarray, etc.): trend=FALSE, robust=TRUE
                - 0-1 data (proportion data): trend=FALSE, robust=TRUE
                - Clean, already-normalized data: both FALSE (default)

                **Recommended settings by data type:**
                - **"RNA-seq count"**: trend=TRUE, robust=TRUE (set automatically)
                  - Count data has a mean-variance relationship and is more likely to contain outliers
                - **"Non-count data"**: trend=FALSE, robust=TRUE (set automatically)
                  - Normalized data already has a stabilized mean-variance relationship
                  - Robustness to outliers is still useful
                - **"0-1 data"**: trend=FALSE, robust=TRUE (set automatically)
                  - Proportion data is already transformed and has a stable mean-variance relationship
                  - Robust estimation reduces the influence of outliers

                **Note:**
                - The default values for trend and robust are set automatically based on the selected data type
                - The robust option defaults to TRUE (for more stable results)
                - You can manually change these settings if needed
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
GLM implemented via the mgcv package's gam() function

1. Beta Distribution
Applicable data: values between 0 and 1 (normalized expression, proportion data)
Link function: usually the logit link
Estimation: maximum likelihood (Beta distribution shape parameters α, β)
Test: Wald test on the condition coefficient (coefficient / standard error)
Multiple-testing correction: FDR controlled via the Benjamini-Hochberg method
Beta regression and the GAM-Beta implementation are essentially the same algorithm
Without batch, this is essentially "ANOVA adapted to 0-1 data"

2. Gaussian Distribution
Applicable data: continuous, normally distributed data (e.g., normalized log counts)
Link function: identity link
Estimation: least squares (or maximum likelihood)
Test: evaluates between-group differences based on a t-test
Multiple-testing correction: FDR controlled via the Benjamini-Hochberg method
A standard linear model (ANOVA-like approach)
Without batch, matches standard ANOVA (F-test evaluating between-group differences)

3. Poisson Distribution
Applicable data: simple count data (when there is no overdispersion)
Link function: log link
Estimation: maximum likelihood (λ: mean = variance)
Test: likelihood ratio test or Wald test
Multiple-testing correction: FDR controlled via the Benjamini-Hochberg method

4. Negative Binomial Distribution
Applicable data: overdispersed count data (e.g., RNA-seq data)
Link function: log link
Estimation: maximum likelihood (μ: mean, θ: dispersion parameter)
Dispersion estimation: models per-gene variance (similar to DESeq2)
Test: likelihood ratio test or Wald test
Multiple-testing correction: FDR controlled via the Benjamini-Hochberg method
An extension of the Poisson distribution that allows variance > mean

5. Binomial Distribution
Applicable data: binary data (0/1), or number of successes k out of n trials
Link function: logit link (default), probit link, complementary log-log link (cloglog)
Estimation: maximum likelihood (p: probability of success)
Test: Wald test or score test
Multiple-testing correction: FDR controlled via the Benjamini-Hochberg method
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
                nb_theta = st.number_input("Dispersion parameter (theta)",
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
        if test_method == 'DESeq2' or (test_method == 'limma eBayes' and limma_count):
            st.markdown("#### Filter out weakly-expressed genes before multiple test correction:",help = "independentFiltering default: TRUE. Filters genes based on mean normalized counts, improving statistical power by reducing the multiple-testing correction burden")
            independentFiltering = st.checkbox('Yes', value=True)

        st.markdown("#### Additional filtering (choose only one):")
        filter_method = st.radio(
            "Filter method",
            (
                "None",
                "min(all samples) >= N",
                "max(any sample) >= N",
                "rowSums(counts) >= N (DESeq2 vignette recommended)",
                "filterByExpr (edgeR, CPM-based, group-aware)",
            ),
            index=0,
            label_visibility='collapsed',
            help=(
                "None: no filtering (leave it entirely to DESeq2's independent filtering)\n"
                "min/max > N: classic simple threshold\n"
                "rowSums >= N: recommended by Love et al. 2014 / the Bioconductor "
                "vignette. A light pre-filter for speed/memory purposes (default 10)\n"
                "filterByExpr: Chen, Lun, Smyth 2014 (F1000Res). "
                "CPM-based, automatically accounts for library size and group; "
                "the most academically recommended option"
            ),
        )

        # Defaults (individually overridden by the radio selection)
        min_threshold = 0
        max_threshold = 0
        rowsums_threshold = 0
        use_edgeR_filter = False
        fbe_min_count, fbe_min_total_count = 10, 15
        fbe_min_prop, fbe_large_n = 0.7, 10

        if filter_method == "min(all samples) >= N":
            min_threshold = int(st.number_input(
                "count minimum (every sample must be >= N)", value=4, min_value=0, step=1))
        elif filter_method == "max(any sample) >= N":
            max_threshold = int(st.number_input(
                "count max (at least one sample must be >= N)", value=10, min_value=0, step=1))
        elif filter_method.startswith("rowSums"):
            rowsums_threshold = int(st.number_input(
                "rowSums(counts) >= N",
                value=10, min_value=0, step=1,
                help=(
                    "The Love et al. 2014 / Bioconductor vignette default is 10. "
                    "Raise it (e.g., to n×5) when sample size is large (n≥10), "
                    "and also raise it for higher sequencing depth."
                ),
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
                help="Minimum proportion of samples in the smallest group (default 0.7)"))
            fbe_large_n = int(st.number_input(
                "large.n", value=10, min_value=0, step=1,
                help="Group size considered 'large' (default 10)"))

        sample_threshold = 0
        remove_zero_samples = False

        if large_var:
            st.markdown("##### Filter the samples <= counts:")
            sample_threshold = st.number_input("Minimum total cout", value = 0, label_visibility = 'collapsed')

        # For non-DESeq2 methods, show the option to remove zero-count samples
        if test_method != 'DESeq2':
            st.markdown("##### Remove samples with zero counts:")
            remove_zero_samples = st.checkbox("Remove samples with total count = 0", value=False)
        else:
            # Always remove for DESeq2
            remove_zero_samples = True

        st.markdown("##### Output style:")
        deseq2_flag = st.radio( "Homer: positive in A vs B means up in B; DESeq2: positive in A vs B means up in A", ('Homer','DESeq2'), index = 1)
        if deseq2_flag =='DESeq2':
            deseq2 = True
        else:
            deseq2 = False

    # Remove zero-count samples for DESeq2, or when explicitly requested
    if test_method == 'DESeq2' or remove_zero_samples:
        if any(df.sum() <= sample_threshold): # remove columns with count 0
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
    if rowsums_threshold > 0:
        df = df[df.sum(axis=1) >= rowsums_threshold]
        st.caption(f"  rowSums ≥ {rowsums_threshold}: {_n_pre_filter} → {len(df)}")
        _n_pre_filter = len(df)
    if use_edgeR_filter:
        # group uses group_condition, inferred from the column names (since
        # data_editor hasn't been filled in yet); the detailed design is
        # reconstructed later.
        # Statistically, group_condition is sufficient (filterByExpr mainly
        # uses group sizes and library size as its key factors).
        # NOTE: PypeR's `r.assign(name, list_of_str)` crashes with
        #   `NameError: StringType` on Python 3.11, so we use RBridge (rpy2 + TSV) instead.
        try:
            from pages._r_bridge import RBridge
            _grp = remove_common_suffix(list(df.columns))
            _grp = [remove_sample_num(x).rstrip('.') for x in _grp]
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

    condition = [str(i) for i in df.columns.tolist()] # avoid errors
    group_condition = remove_common_suffix(condition) # remove common trailing elements
#    group_condition = [remove_after_space(x) for x in condition] # remove everything after the space
    group_condition = [remove_sample_num(x) for x in group_condition] # remove trailing digits and underscore
    group_condition = [x.rstrip('.') for x in group_condition] # remove period


    df_e = pd.DataFrame(group_condition, index = condition, columns = ["Group"])
    df_b = pd.DataFrame(condition, index =condition, columns = ["Batch"])

    batch_in = st.checkbox('Setting batch?')
    with st.form("input_groups and batch"):
        st.write('Set groups:')
    #    edited_df_e = st.experimental_data_editor(df_e)
        edited_df_e = st.data_editor(df_e)

        condition = edited_df_e.iloc[:,0].tolist()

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

#    df_condition = pd.DataFrame(condition)
#    df_batch = pd.DataFrame(batch)

    # Optional: additional sample-level covariates (categorical or continuous)
    # to adjust DEG for. design becomes ~ batch + <covs> + condition (Wald).
    use_extra_covs = st.checkbox(
        'Add additional covariates?', value=False,
        help="Add per-sample covariates (e.g., EC_z, glial_z) to the design "
             "to adjust for the condition effect. "
             "design = ~ batch + covs + condition. "
             "Only effective for the DESeq2 (Wald) pathway.")
    extra_cov_cols = []
    extra_cov_df = None
    extra_continuous_vars = []
    if use_extra_covs:
        cov_text = st.text_input(
            "Covariate column names (comma / space / CR separated):",
            value="",
            help="e.g., EC_z, microglia_z")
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

            # ---- (1) Visualize / correlation-check covariates vs condition ----
            # ---- (2) Pre-fit UI warning for design rank deficiency ----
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

    ref_in = st.checkbox('Setting referece group?')
    if ref_in or (type == 'apeglm'):
        st.markdown("##### Select a group used as the referece:")
        ref_group = st.selectbox("", set(condition), label_visibility="collapsed")
    else:
        ref_group = condition[0]

    rld_calc = st.checkbox('Calculate rlog?', value = False )

    for i in df.columns.values:
        a = df.select_dtypes(exclude='number')
        if not a.empty:
            st.write("There is a non-nemeric value in ")
            st.write(a)

#    df = excel_autoconversion(df) # handling misconversions such as 1-Mar


    st.markdown("---")
    # Configure and confirm size factors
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

                # Check the contents of the R variables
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
        # Common setup
        try:
            # Instead of PypeR, pass df to R as `cts` via RBridge (rpy2 + TSV).
            # Old: a 2-step bridge — r.assign('df', df) + saveRDS + ro.r(readRDS).
            # New: a single line — rb.assign_df(df, 'cts') (stable types/column names via TSV).
            from pages._r_bridge import RBridge
            _rb_main = RBridge(temp_dir=temp_dir)
            _rb_main.assign_df(df, 'cts')

            r_condition = ro.StrVector(condition)
            ro.r.assign('condition', r_condition)
            r_batch = ro.StrVector(batch)
            ro.r.assign('batch', r_batch)
            ro.r.assign('ref_in', ref_in)
            ro.r.assign('ref_group', ref_group)
            ro.r.assign('independentFiltering', independentFiltering)
            ro.r.assign('deseq2', deseq2)
            ro.r.assign('res_dir', res_dir)
            ro.r.assign('temp_dir', temp_dir)

            ro.r("make_coldata()")

        except Exception as e:
            st.markdown(f"## Error: {str(e)}")
            st.markdown("## rpy2 error. Reinstall: pip install rpy2==3.5.1")
            sys.exit(1)

        # Method-specific execution logic
        if test_method == 'DESeq2':
            # Existing DESeq2 code
            ro.r.assign('sva', sva)
            ro.r.assign('ruv', ruv)
            ro.r.assign('RUV.alpha', RUV_alpha)
            ro.r.assign('type', type)
            ro.r.assign('sva_calc', sva_calc)
            ro.r.assign('rld_calc', rld_calc)
            ro.r.assign('results_alpha', results_alpha)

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
                    # Old: PypeR assign + saveRDS + rpy2 readRDS (2-step bridge)
                    # New: a single line — rb.assign_df(coldata, 'coldata')
                    from pages._r_bridge import RBridge
                    _rb_cov = RBridge(temp_dir=temp_dir)
                    _rb_cov.assign_df(_coldata_full, 'coldata')
                    ro.r("rownames(coldata) <- colnames(cts)")
                    ro.r.assign('continuous_vars',
                                ro.StrVector(extra_continuous_vars))
                    ro.r('calc_dds_covariates()')
                elif batch == ['No batch']:
                    ro.r('calc_dds_nobatch()')
                else:
                    ro.r('calc_dds_batch()')
                py_res = ro.r('calc_deseq()')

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
                        sva_n = ro.r("sv_n <- calc_sva_n()")
                    st.write("Recommended number of SVA covariates: " + str(int(sva_n[0])))
                except:
                    pass

                                # Compute using both methods
                ro.r("sv_both <- calc_sva_n_both()")

                # Retrieve results
                sv_be = int(ro.r("svn_be")[0])
                sv_leek_result = ro.r("svn_leek")

                # Check Leek method result (may be NA)
                if sv_leek_result[0] != ro.NA_Logical:
                    sv_leek = int(sv_leek_result[0])
                else:
                    sv_leek = None

                # Display results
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


                # Display warnings and advice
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
                    ro.r("calc_svseq()")

                with open(res_dir + '/SVA_output.txt') as f:
                    out = f.readlines()
                    for i in out:
                        if ("NULL" not in i)  and ("results" not in i):
                            st.write(i)

            if ruv:
                st.markdown("#### =======RUV=======")
                with st.spinner('Calculating RUVseq...'):
                    ro.r("calc_ruvseq()")

                with open(res_dir + '/RUVseq.txt') as f:
                    out = f.readlines()
                    for i in out:
                        if ("NULL" not in i)  and ("results" not in i):
                            st.write(i)

            # Keep data in session
            if sva:
                st.session_state.deseq2 = read_csv(res_dir + "/SVA_res.tsv", sep='\t', index_col=0)
            elif ruv:
                st.session_state.deseq2 = read_csv(res_dir + "/RUV_res.tsv", sep='\t', index_col=0)
            else:
                st.session_state.deseq2 = read_csv(res_dir + "/DESeq2_res.tsv", sep='\t', index_col=0)

            file_name = file_name_head + "_DESeq2"

        elif test_method == 'limma eBayes':
            # limma eBayes execution logic
            ro.r.assign('limma_count', limma_count)
            ro.r.assign('apply_logit', apply_logit)
            ro.r.assign('limma_trend', limma_trend)
            ro.r.assign('limma_robust', limma_robust)

            with st.spinner('Calculating limma eBayes...'):
                ro.r('calc_limma()')

            if limma_count:
                try:
                    image = Image.open(res_dir + '/voom_plot.png')
                    st.image(image, caption='Voom Mean-Variance Trend')
                except:
                    st.write("Voom plot not available")
            res_df = pd.read_csv(res_dir + '/limma_res.tsv', sep='\t', index_col=0)
            res_df = res_df.fillna(1)
            # Find columns ending in adj.pvalue and show the number of significant genes for each comparison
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

            st.session_state.deseq2 = res_df  # save results to session
            file_name = file_name_head + "_limma"

        elif test_method == 'Beta Regression':
            ro.r.assign('epsilon', epsilon)
            ro.r.assign('n_cores', n_cores)
            ro.r.assign('use_batch', use_batch)

            with st.spinner('Calculating Beta Regression...'):
                ro.r('calc_betareg()')

            # Load and display results
            try:
                res_df = pd.read_csv(res_dir + '/betareg_res.tsv', sep='\t', index_col=0)
                res_df = res_df.fillna(1)

                # Find columns ending in adj.pvalue and show the number of significant genes for each comparison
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
            # GLM execution logic
            ro.r.assign('dist_short', dist_short)
            ro.r.assign('use_batch', use_batch)
            ro.r.assign('n_cores', n_cores)

            if dist_short == "beta":
                ro.r.assign('epsilon', epsilon)
            elif dist_short == "nb":
                ro.r.assign('nb_theta', nb_theta)
            elif dist_short == "binomial":
                ro.r.assign('binomial_link', binomial_link)

            with st.spinner('Calculating GLM...'):
                ro.r('calc_gam()')

            # For GAM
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

        # Create a ZIP archive of the results and add a download button
        shutil.make_archive(file_name, format='zip', root_dir=res_dir)

        with open(file_name + ".zip", "rb") as fp:
            btn = st.download_button(
                label="Download Results",
                data=fp,
                file_name=file_name + ".zip",
                mime="zip"
            )

        try:
            os.remove(file_name + ".zip")
        except:
            pass



# All-zero data should be removed before sending it to R


# Adjust the file name when a ref is specified?
