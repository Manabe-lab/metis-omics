#!!!!!!!!!!!!!! pip install rpy2==3.5.1  Newer versions cause errors

# Basically, calculations are done with global variables.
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
import itertools
from helper_func import clear_old_directories, clear_old_files, remove_after_space, remove_sample_num
import time
import sys
from collections import Counter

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
    # Return the original list if no common suffix is found
    if suffix_length == 0:
        return strings        
    # Create a new list with the common suffix removed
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

@st.cache_data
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


# PypeR was replaced by RBridge (pages/_r_bridge.py) in Phase 1/2.
# No need to initialize pyper.R(use_pandas=True).
f = ro.r("source('pages/deseq2_func.R')") # full path is required

st.set_page_config(page_title="DESeq2-LRT", page_icon="📃")

@st.cache_data
def read_csv(file, index_col=None, sep=',', header = 0):
    df_c = pd.read_csv(file, index_col = index_col, header = header, sep = sep)
    return df_c


@st.cache_data
def convert_df(df):
   return df.to_csv(index=True, sep='\t').encode('utf-8')

@st.cache_data
def read_excel(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def calc_barplot(data, ylabel):
    fig, ax = plt.subplots()
    ax = sns.barplot(data=data)
    ax.set_xticklabels(ax.get_xticklabels(),rotation = 90)
    ax.set_ylabel(ylabel, fontsize = 14)
    return fig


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
    os.makedirs(temp_dir, exist_ok=True)
    st.session_state.temp_dir = temp_dir
    res_dir = temp_dir + '/res_LRT'
    st.session_state.res_dir = res_dir
    os.mkdir(res_dir)

else:
    temp_dir = st.session_state.temp_dir
    res_dir = temp_dir + '/res_LRT'
    st.session_state.res_dir = res_dir
    if not os.path.exists(temp_dir):
        os.mkdir(temp_dir)
        os.mkdir(res_dir)
    if not os.path.exists(res_dir):
        os.mkdir(res_dir)

st.sidebar.title("Options")
with st.sidebar:
    st.markdown("#### Test medhod:")
    # Internal test_method keeps the legacy name ('limma eBayes' etc.) for
    # backward compatibility; only the UI label was updated to make the test type explicit.
    _test_method_label = st.radio("Test method:",
                         ["DESeq2-LRT", "limma (moderated F-test)", "edgeR-QL",
                          "Beta Regression",
                          "Generalized Linear Model (GLM)",
                          "Generalized Additive Model (GAM)", "maSigPro"],
                         index=0, label_visibility='collapsed',
                         help="DESeq2-LRT / edgeR-QL are true likelihood-ratio "
                              "test / quasi-likelihood F-test. "
                              "limma (moderated F-test) tests the full vs reduced "
                              "added coefficient group together via a contrast, as a "
                              "moderated F-test — an ANOVA-like test "
                              "(not a true LRT, but used for the same purpose).")
    # Normalize to keep the downstream if test_method == 'limma eBayes':
    test_method = ('limma eBayes'
                   if _test_method_label.startswith('limma')
                   else _test_method_label)

    st.markdown("##### `limma (moderated F-test)` with logit transformation and `Beta Regression` are for proportion data.")
    st.markdown("##### `edgeR-QL` is for RNA-seq count data (quasi-likelihood F-test for LRT-like analysis).")

    if test_method == 'DESeq2-LRT':
        st.markdown("---")
        st.markdown("### DESeq2-LRT Polynomial Options:")
        add_polynomial = st.checkbox("Add polynomial terms for time variable?", value=False, 
                                   help="Add polynomial terms to detect non-linear changes over time")

        
        if add_polynomial:
            st.markdown("#### Using first variable from full model as time variable, which must be numeric.")

            polynomial_term = st.radio("Polynomial degree", 
                                    ['2: Quadratic: U-shaped pattern', 
                                     '3: Cubic: S-shaped pattern'], 
                                    index=0, 
                                    help="Quadratic (2nd degree): detects one directional change (e.g., increase→decrease). Cubic (3rd degree): detects two directional changes (e.g., increase→decrease→increase).")
            
            # Selection of polynomial implementation method
            poly_implementation = st.radio("Implementation method",
                                        ["poly() function", "I() function (explicit powers)"],
                                        index=0,
                                        help="poly() function: supports orthogonal polynomials, recommended. I() function: uses simple power terms.")
            
            # Additional option when using the poly() function
            use_poly_function = poly_implementation.startswith("poly()")
            
            if use_poly_function:
                # Polynomial type selection option
                poly_type = st.radio("Polynomial type",
                                   ["Orthogonal", "Raw"],
                                   index=0,
                                   help="Orthogonal: recommended to avoid collinearity. Raw: gives more interpretable coefficients but may have collinearity issues.")
                use_raw = poly_type.startswith("Raw")
            else:
                use_raw = False  # Irrelevant when using the I() function, so False
                            
            polynomial_degree = 2 if polynomial_term.startswith('2:') else 3
            
        else:
            polynomial_variable = None
            polynomial_degree = 1
            use_raw = False
            use_poly_function = True  # Default value


    if test_method == 'limma eBayes':
        limma_data = st.radio("Data type:",
            ["RNA-seq count", "Non-count data", "0-1 data (proportion, AUC etc) to logit transformation"],
            index = 1)

        if limma_data == "RNA-seq count":
            apply_logit = False
            limma_count = True
        elif limma_data == "Non-count data":
            apply_logit = False
            limma_count = False
        else:
            apply_logit = True
            limma_count = False

        # Options specific to RNA-seq count data
        if limma_count:
            st.markdown("---")
            st.markdown("### RNA-seq Count Data Options:")

            # Dedicated filterByExpr (applied internally by limma, for count data)
            # — the generic "Further filtering" UI below is
            #   hidden for count-data methods, so there's no risk of double-applying it
            use_edgeR_filter = st.checkbox("Use edgeR::filterByExpr()", value=False,
                                          help="CPM-based statistical filtering (recommended). Removes low-expression genes appropriately, taking group composition into account.")
            if use_edgeR_filter:
                st.markdown("##### filterByExpr parameters:")
                filter_min_count = st.number_input("min.count", value=10, min_value=0,
                                                  help="Minimum count per sample (default: 10)")
                filter_min_total_count = st.number_input("min.total.count", value=15, min_value=0,
                                                        help="Minimum total count across all samples (default: 15)")
                filter_min_prop = st.number_input("min.prop", value=0.7, min_value=0.0, max_value=1.0, step=0.1,
                                                 help="Proportion of samples in the smallest group (default: 0.7)")
                filter_large_n = st.number_input("large.n", value=10, min_value=0,
                                                help="Group size considered 'large' (default: 10)")
            else:
                filter_min_count = None
                filter_min_total_count = None
                filter_min_prop = None
                filter_large_n = None

            st.markdown("---")
            st.markdown("##### Voom transformation method:")
            which_voom = st.radio(
                "Select voom method:",
                ['voom', 'voomWithQualityWeights', 'voomLmFit'],
                index=2,
                help="""**voom**: Standard method. Gene-level precision weighting only.

**voomWithQualityWeights**: For datasets containing low-quality samples. Downweights low-quality samples using sample-level quality weights, converging through iteration.

**voomLmFit**: For sparse data (e.g., scRNA-seq). Runs voom and lmFit together. Efficient. Sample quality weighting available via the sample.weights option."""
            )

            # sample.weights option for voomLmFit
            use_sample_weights = False
            if which_voom == 'voomLmFit':
                use_sample_weights = st.checkbox(
                    "Use sample quality weights",
                    value=False,
                    help="Uses sample.weights=TRUE. Sample-level quality weighting. Achieves an effect similar to voomWithQualityWeights, efficiently."
                )

            st.markdown("---")
            st.markdown("##### eBayes options:")
            use_robust_ebayes = st.checkbox("Use robust eBayes", value=True,
                                           help="Uses eBayes(robust=TRUE). Performs outlier-robust estimation (recommended)")

            st.markdown("---")
            st.markdown("##### Repeated measures / Donor correlation:")
            use_duplicate_correlation = st.checkbox(
                "Use duplicateCorrelation for repeated measures",
                value=False,
                help="""Handles repeated measures / donor correlation. Used for multiple subtype measurements within the same donor, time-course data, etc.

Example: if you create pseudobulk profiles for multiple subtypes (e.g., Arterial, Capillary) from each donor, estimate the within-donor subtype correlation with duplicateCorrelation(block=donor), then account for it with lmFit(..., block=donor, correlation=ρ).

This lets a single model across subtypes properly handle biological variation between donors.

Note: the blocking-variable selector appears after metadata is entered."""
            )
        else:
            # Non-count or logit transformation
            use_edgeR_filter = False
            filter_min_count = None
            filter_min_total_count = None
            filter_min_prop = None
            filter_large_n = None
            which_voom = 'voom'
            use_sample_weights = False
            use_duplicate_correlation = False
            block_variable = None

            # eBayes options for non-count data
            st.markdown("---")
            st.markdown("### Options for Non-count / Logit-transformed Data:")
            st.markdown("##### eBayes options:")
            use_robust_ebayes = st.checkbox("Use robust eBayes", value=True,
                                           help="Uses eBayes(robust=TRUE). Performs outlier-robust estimation (recommended)")

        st.markdown("---")
        st.markdown("### Batch Correction (SVA):")
        use_sva = st.checkbox('Use SVA (Surrogate Variable Analysis) for batch correction?', value=False,
                             help="Uses SVA to estimate unknown batch effects or latent variables and adds them to the design matrix.")

        if use_sva:
            sva_n_sv = st.number_input(
                'Number of surrogate variables to estimate',
                min_value=1,
                max_value=10,
                value=2,
                help="Number of surrogate variables to estimate. Default is 2. Too many may also remove biological signal."
            )
        else:
            sva_n_sv = 2  # Default value

        st.markdown("---")
        st.markdown("### limma Polynomial Options:")
        limma_add_polynomial = st.checkbox("Add polynomial terms for time variable?", value=False, 
                                   help="Add polynomial terms to detect non-linear changes over time")

        if limma_add_polynomial:
            st.markdown("#### Using first variable from full model as time variable, which must be numeric.")

            limma_polynomial_term = st.radio("Polynomial degree", 
                                    ['2: Quadratic: U-shaped pattern', 
                                     '3: Cubic: S-shaped pattern'], 
                                    index=0, 
                                    help="Quadratic (2nd degree): detects one directional change (e.g., increase→decrease). Cubic (3rd degree): detects two directional changes (e.g., increase→decrease→increase).")
            
            # Selection of polynomial implementation method
            limma_poly_implementation = st.radio("Implementation method",
                                        ["poly() function", "I() function (explicit powers)"],
                                        index=0,
                                        help="poly() function: supports orthogonal polynomials, recommended. I() function: uses simple power terms.")
            
            # Additional option when using the poly() function
            limma_use_poly_function = limma_poly_implementation.startswith("poly()")
            
            if limma_use_poly_function:
                # Polynomial type selection option
                limma_poly_type = st.radio("Polynomial type",
                                   ["Orthogonal", "Raw"],
                                   index=0,
                                   help="Orthogonal: recommended to avoid collinearity. Raw: gives more interpretable coefficients but may have collinearity issues.")
                limma_use_raw = limma_poly_type.startswith("Raw")
            else:
                limma_use_raw = False  # Irrelevant when using the I() function, so False
                            
            limma_polynomial_degree = 2 if limma_polynomial_term.startswith('2:') else 3
            
        else:
            limma_polynomial_variable = None
            limma_polynomial_degree = 1
            limma_use_raw = False
            limma_use_poly_function = True  # Default value

    # Options specific to edgeR-QL (RNA-seq count data only)
    if test_method == 'edgeR-QL':
        st.markdown("---")
        st.markdown("### edgeR-QL Options (RNA-seq count data):")

        # Dedicated filterByExpr (applied internally by edgeR-QL)
        # — when checked, hides the generic Further filtering UI below
        #   to avoid double-application and confusion
        use_edgeR_filter = st.checkbox("Use edgeR::filterByExpr()", value=True,
                                      help="CPM-based statistical filtering (recommended). Removes low-expression genes appropriately, taking group composition into account.")
        if use_edgeR_filter:
            st.markdown("##### filterByExpr parameters:")
            filter_min_count = st.number_input("min.count", value=10, min_value=0,
                                              help="Minimum count per sample (default: 10)")
            filter_min_total_count = st.number_input("min.total.count", value=15, min_value=0,
                                                    help="Minimum total count across all samples (default: 15)")
            filter_min_prop = st.number_input("min.prop", value=0.7, min_value=0.0, max_value=1.0, step=0.1,
                                             help="Proportion of samples in the smallest group (default: 0.7)")
            filter_large_n = st.number_input("large.n", value=10, min_value=0,
                                            help="Group size considered 'large' (default: 10)")
        else:
            filter_min_count = None
            filter_min_total_count = None
            filter_min_prop = None
            filter_large_n = None

        st.markdown("---")
        st.markdown("##### Quasi-likelihood test method:")
        edger_test_method = st.radio(
            "Select test method:",
            ["glmQLFTest (standard)", "glmTreat (minimum fold-change)"],
            index=0,
            help="""**glmQLFTest (standard)**: tests log2FC=0. Detects even small changes (suitable for GSEA ranking).

**glmTreat (minimum fold-change)**: tests changes exceeding a minimum fold-change threshold. Narrows down to biologically meaningful genes (suitable for candidate gene selection / validation).

Example: with lfc=0.585, only log2FC>0.585 (>=1.5-fold change) is called significant; small changes (e.g., log2FC=0.05) are excluded.

Common thresholds: 0.585 (1.5-fold, standard), 1.0 (2-fold, stricter)

Reference: McCarthy & Chen (2012) Nucleic Acids Res"""
        )

        use_glmtreat = (edger_test_method == "glmTreat (minimum fold-change)")

        if use_glmtreat:
            treat_lfc = st.number_input(
                "Log2 fold-change threshold",
                value=0.585,
                min_value=0.0,
                step=0.1,
                help="Minimum log2FC threshold. 0.585 = 1.5-fold change (standard), 1.0 = 2-fold change, 1.5 = 3-fold change. Common thresholds: 0.585 (standard), 1.0 (stricter)"
            )
        else:
            treat_lfc = None

        st.markdown("---")
        st.markdown("##### Robust estimation:")
        use_robust_edger = st.checkbox("Use robust estimation", value=True,
                                       help="Uses robust=TRUE in estimateDisp() and glmQLFit(). Performs outlier-robust estimation (recommended)")

        # Polynomial — same feature as DESeq2/limma/GLM. Since edgeR works by putting
        # poly() or I() into the `model.matrix` design formula, the same UI is provided.
        st.markdown("---")
        st.markdown("### edgeR-QL Polynomial Options:")
        edger_add_polynomial = st.checkbox(
            "Add polynomial terms for time variable?", value=False,
            help="Turn ON when you want to capture non-linear (2nd/3rd degree) changes in time-course data."
                 " Adds higher-order terms via poly() or I() to the "
                 "first term of full_model (the time variable). Same implementation as DESeq2/limma/GLM.")
        if edger_add_polynomial:
            edger_polynomial_term = st.radio(
                "Polynomial degree",
                ['2:Quadratic term', '3:Cubic term'], index=0,
                key='edger_poly_degree',
                help="2nd degree: U-shaped / inverted U-shaped pattern."
                     "3rd degree: more complex changes (e.g., sharp rise then plateau→decline, wave-like patterns)")
            edger_poly_implementation = st.radio(
                "Implementation method",
                ['poly() function (recommended)', 'I() explicit powers'],
                index=0, key='edger_poly_impl',
                help="poly(): R-recommended orthogonal polynomial (coefficients are hard to interpret but numerically stable)."
                     " I(x^2)/I(x^3): explicit power terms, easier to interpret but prone to collinearity.")
            edger_use_poly_function = edger_poly_implementation.startswith("poly()")
            if edger_use_poly_function:
                edger_poly_type = st.radio(
                    "Polynomial type",
                    ['Orthogonal (default, recommended)', 'Raw'],
                    index=0, key='edger_poly_type',
                    help="Orthogonal: poly(time, degree=N) — an orthogonalized "
                         "polynomial basis. Raw: poly(time, degree=N, raw=TRUE) "
                         "is the same as = I(time) + I(time^2) ...")
                edger_use_raw = edger_poly_type.startswith("Raw")
            else:
                edger_use_raw = False
            edger_polynomial_degree = 2 if edger_polynomial_term.startswith('2:') else 3
        else:
            edger_polynomial_variable = None
            edger_polynomial_degree = 1
            edger_use_raw = False
            edger_use_poly_function = True

    # Options specific to Beta Regression
    if test_method == 'Beta Regression':
        st.markdown("### Beta Regression Options:")
        epsilon = st.number_input("Epsilon for boundary adjustment (0-1 data)",
                                min_value=0.0000001, max_value=0.01, value=0.000001, format="%.7f")
        beta_normalize_time = st.checkbox(
            "Normalize time variable to [0, 1] (divide by max)",
            value=True,
            help="ON (default): for betareg's numerical stability, divides the "
                 "time variable by its maximum to scale it to [0, 1]. OFF: keeps the original scale "
                 "(useful if the time variable is already standardized, or if you want to "
                 "interpret coefficients on the original scale).")
        add_higher = st.checkbox("Add polynomial terms?", value=False, help="Add polynomial terms to capture non-linear changes")
        beta_polynomial_degree = 1
        if add_higher:
            polynomial_term = st.radio("Degree", ['2:Quadratic term','3:Cubic term'], index = 0, help = "Adding a 2nd-degree term captures U-shaped/inverted U-shaped patterns. Adding a 3rd-degree term captures more complex expression patterns, e.g. a sharp rise followed by a plateau and then a decline, or wave-like patterns.")
            st.markdown("#### The first item in full model will be used for polynominal term.")
            if polynomial_term == "2:Quadratic term":
                beta_polynomial_degree = 2
            else:
                beta_polynomial_degree = 3

        
    # Options specific to GLM
    if test_method == 'Generalized Linear Model (GLM)':
        st.markdown("### GLM Options:")
        # Distribution family selection option
        glm_dist_family = st.radio("Probability distribution", 
                              ["Beta (0-1)", 
                               "Gaussian", 
                               "Poisson", 
                               "Negative Binomial"],
                              index=0,
                              help="Select the probability distribution matching your data type. Beta: values in 0-1 (e.g. proportions), Gaussian: continuous data, Poisson: simple count data, Negative Binomial: overdispersed count data (RNA-seq, scRNA-seq, etc.)")

        if glm_dist_family == "Beta (0-1)":
            glm_dist_short = "beta"
        elif glm_dist_family == "Gaussian":
            glm_dist_short = "gaussian"
        elif glm_dist_family == "Poisson":
            glm_dist_short = "poisson"
        elif glm_dist_family == "Negative Binomial":
            glm_dist_short = "nb"

        glm_epsilon = 0
        glm_nb_theta = None

        # Link function selection
        if glm_dist_family == "Beta (0-1)":
            glm_link = st.radio("Link function for Beta distribution",
                               ["logit", "probit", "cloglog"],
                               index=0,
                               help="logit: most common, probit: normal-distribution-based, cloglog: extreme-value-distribution-based")
            glm_epsilon = st.number_input("Epsilon for boundary adjustment", 
                                   min_value=0.0000001, max_value=0.01, value=0.000001, format="%.7f")
        elif glm_dist_family == "Gaussian":
            glm_link = st.radio("Link function for Gaussian distribution",
                               ["identity", "log", "inverse"],
                               index=0,
                               help="identity: linear relationship, log: positive values only, inverse: reciprocal transform")
        elif glm_dist_family == "Poisson":
            glm_link = st.radio("Link function for Poisson distribution",
                               ["log", "identity", "sqrt"],
                               index=0,
                               help="log: most common (count data), identity: linear, sqrt: square-root transform")
        elif glm_dist_family == "Negative Binomial":
            glm_link = st.radio("Link function for Negative Binomial distribution",
                               ["log", "identity", "sqrt"],
                               index=0,
                               help="log: most common (overdispersed count data), identity: linear, sqrt: square-root transform")
            glm_nb_theta = st.number_input("Overdispersion parameter (theta)", 
                                     min_value=0.1, max_value=100.0, value=10.0,
                                     help="Smaller values mean greater overdispersion. Typically 5-10 for RNA-seq. scRNA: 0.5-3 (10x: 1-2)")

        # Polynomial options for GLM
        st.markdown("---")
        st.markdown("### GLM Polynomial Options:")
        glm_add_polynomial = st.checkbox("Add polynomial terms for time variable?", value=False, 
                                   help="Add polynomial terms to detect non-linear changes over time")

        if glm_add_polynomial:
            st.markdown("#### Using first variable from full model as time variable, which must be numeric.")

            glm_polynomial_term = st.radio("Polynomial degree", 
                                    ['2: Quadratic: U-shaped pattern', 
                                     '3: Cubic: S-shaped pattern'], 
                                    index=0, 
                                    help="Quadratic (2nd degree): detects one directional change (e.g., increase→decrease). Cubic (3rd degree): detects two directional changes (e.g., increase→decrease→increase).")
            
            # Selection of polynomial implementation method
            glm_poly_implementation = st.radio("Implementation method",
                                        ["poly() function", "I() function (explicit powers)"],
                                        index=0,
                                        help="poly() function: supports orthogonal polynomials, recommended. I() function: uses simple power terms.")
            
            # Additional option when using the poly() function
            glm_use_poly_function = glm_poly_implementation.startswith("poly()")
            
            if glm_use_poly_function:
                # Polynomial type selection option
                glm_poly_type = st.radio("Polynomial type",
                                   ["Orthogonal", "Raw"],
                                   index=0,
                                   help="Orthogonal: recommended to avoid collinearity. Raw: gives more interpretable coefficients but may have collinearity issues.")
                glm_use_raw = glm_poly_type.startswith("Raw")
            else:
                glm_use_raw = False  # Irrelevant when using the I() function, so False
                            
            glm_polynomial_degree = 2 if glm_polynomial_term.startswith('2:') else 3
            
        else:
            glm_polynomial_variable = None
            glm_polynomial_degree = 1
            glm_use_raw = False
            glm_use_poly_function = True  # Default value

    # Options specific to GAM
    if test_method == 'Generalized Additive Model (GAM)':
        st.markdown("### GAM Options:")
        # Add distribution family selection option
        dist_family = st.radio("Probability distribution", 
                              ["Beta (0-1)", 
                               "Gaussian", 
                               "Poisson", 
                               "Negative Binomial"],
                              index=0,
                              help="Select the probability distribution matching your data type. Beta: values in 0-1 (e.g. proportions), Gaussian: continuous data, Poisson: simple count data, Negative Binomial: overdispersed count data (RNA-seq, scRNA-seq, etc.)")

        if dist_family == "Beta (0-1)":
            dist_short = "beta"
        elif dist_family == "Gaussian":
            dist_short = "gaussian"
        elif dist_family == "Poisson":
            dist_short = "poisson"
        elif dist_family == "Negative Binomial":
            dist_short = "nb"

        st.write(dist_short)

        epsilon = 0
        nb_theta = None


        # Parameter settings depending on the distribution
        if dist_family == "Beta (0-1)":
            epsilon = st.number_input("Epsilon for boundary adjustment", 
                                   min_value=0.0000001, max_value=0.01, value=0.000001, format="%.7f")
        elif dist_family == "Negative Binomial":
            nb_theta = st.number_input("Overdispersion parameter (theta)", 
                                     min_value=0.1, max_value=100.0, value=10.0,
                                     help="Smaller values mean greater overdispersion. Typically 5-10 for RNA-seq. scRNA: 0.5-3 (10x: 1-2)")


        gam_k = st.slider("Spline basis dimension (k)", min_value=3, max_value=20, value=4, help = "Parameter controlling the flexibility (complexity) of the smoothing function used to model non-linear relationships. Larger k lets the model capture more complex non-linear patterns. Rule of thumb: 'number of time points + 0-1'")
        gam_method = st.radio("Smoothing parameter estimation method", 
                            ["REML", "GCV.Cp", "ML"], index=0,
                            help="REML (Restricted Maximum Likelihood): estimates variance and smoothing parameters simultaneously. Less biased, more reliable estimates. Relatively stable even for small sample sizes.   ML (Maximum Likelihood): maximum likelihood estimation. Suited for model comparison (AIC, BIC, etc.). May be biased for small sample sizes.  GCV.Cp (Generalized Cross Validation / Mallows' Cp): based on cross-validation. Optimizes the model's predictive performance. Useful when prediction is the goal.")

        selected_spline = st.radio("Spline type",
                        ['Thin Plate Regression Splines (tp)', 'Cubic Regression Splines (cr)', 'Cubic Smoothing Splines (cs)'],
                        index =1, help="tp: most general-purpose spline type. Typically the default.  cr: piecewise combination of cubic polynomials. Can be well suited when there are few time points.  cs: places knots at the observed data points. Very flexible, interpolates smoothly between data points. Can be useful when there are few data points.")
        # Set the variable based on the selection
        if selected_spline == 'Thin Plate Regression Splines (tp)':
            spline_type = "tp"
        elif selected_spline == 'Cubic Regression Splines (cr)':
            spline_type = "cr"
        elif selected_spline == 'Cubic Smoothing Splines (cs)':
            spline_type = "cs"

    #    beta_norm = st.checkbox("Normalization by maximum value of time variable", value = False,
    #        help='Normalization by maximum value. Try this if convergence fails when including time') # doesn't seem to help

#        beta_normalization = "TRUE" if beta_norm else "FALSE"
        beta_normalization = "FALSE"
    if test_method in ['Beta Regression', 'Generalized Linear Model (GLM)', 'Generalized Additive Model (GAM)']:
        n_cores = st.slider("Parallel cores", min_value=1, 
                           max_value=os.cpu_count()-1, 
                           value=max(1, os.cpu_count()//2-4))


    if test_method == 'maSigPro':
        st.markdown("### maSigPro Options:")
        
        # Data type selection
        data_type = st.radio(
            "Data type:",
            ["RNA-seq count data (GLM)", "qPCR/continuous data (Gaussian)", "0-1 data (logit transformation)"],
            index=0
        )
        
        # Parameter settings depending on the data type
        if data_type == "0-1 data (logit transformation)":
            st.markdown("##### Boundary adjustment for 0-1 data:")
            epsilon = st.number_input("Epsilon", 
                                    min_value=1e-8, 
                                    max_value=0.01, 
                                    value=1e-6,
                                    format="%.8f")
        elif data_type == "qPCR/continuous data (Gaussian)":
            st.markdown("##### qPCR/Continuous data options:")
            log_transform = st.checkbox("Log2 transform data", value=True, 
                                      help="For qPCR data, log2 transformation is usually applied (e.g. ΔCt values)")
            normalization = st.checkbox("Z-score normalization across samples", value=False,
                                       help="Usually unnecessary for qPCR")
        
        # Common parameters
        degree = st.slider("Polynomial degree", min_value=1, max_value=3, value=2)
        rsq = st.number_input("R-squared cutoff", min_value=0.1, max_value=0.9, value=0.7, step=0.05)
        q_value = st.number_input("Q-value (FDR)", min_value=0.001, max_value=0.5, value=0.05, step=0.01)
        
        # Clustering options
        st.markdown("##### Clustering options:")
        cluster_method = st.radio("Clustering method", 
                                ["hclust", "kmeans", "clara"], index=0)
        k = st.slider("Number of clusters", min_value=2, max_value=15, value=9)
        
        # Visualization options
        st.markdown("##### Visualization:")
        plot_top_n = st.slider("Number of genes to plot", min_value=5, max_value=50, value=20)

    st.markdown("---")

st.markdown("### Nested model comparison — LRT / moderated F-test / ANOVA-like testing")
st.caption(
    '*Compares a "full model" vs a "reduced model" and tests whether the '
    'coefficient group for the difference is jointly zero. **Not limited to time-course** — used for omnibus tests of factors with 3+ levels, '
    'presence/absence of interactions, multi-factor designs, effects of continuous covariates, and any '
    'nested-model comparison.*'
)

with st.expander("📘 Use-case / method selection guide", expanded=False):
    st.markdown("""
**Typical use cases**:
- **Omnibus test for a multi-level factor** (genotype with 3+ levels, treatment with 4 groups, etc. — "is there a difference anywhere")
- **Interaction test** (`time × group`, `treatment × tissue`, etc.)
- **Multi-factor / multi-covariate design** (extracting the `condition` effect from `~ batch + age + sex + condition`)
- **Effect of a continuous covariate** (the effect of score in `~ score + condition`)
- **Time-course** (see trend modeling below)

**Recommended method by input data type**:

| Input data | Methods |
|---|---|
| **RNA-seq raw count** | **DESeq2-LRT** (true LRT χ²) / **edgeR-QL** (QL F-test) / **limma + voom** (moderated F) / **maSigPro** (time-course specific) |
| **Non-count / continuous** (log-TPM, AUC, qPCR Ct, methylation β, etc.) | **limma** (moderated F) / **GAM** / **GLM** |
| **0-1 proportion** | **Beta Regression** / **GLM** (Beta family) / **GAM** (Beta family) / **limma + logit** |

**Trend modeling for time-course** (choose when working with time-course data):
- **Parametric polynomial (2nd/3rd degree)**: DESeq2-LRT / edgeR-QL / limma / GLM / Beta Regression — all support switching to polynomial via `poly()` or `I()` in the UI
- **Non-parametric smooth**: **GAM** (spline, `s(time)`)
- **Time-course specialized**: **maSigPro** (built-in `degree`, stepwise selection)
""")

st.markdown("---")
st.markdown("##### DESeq2-LRT, beta regression can use polynomial terms that help time-course analysis")
# (The old 2-line caption was removed and consolidated into the expander above.)
st.markdown("##### See left sidebar for options")
st.write(" ")
use_upload = 'Yes'
if 'df' in st.session_state:
    if st.session_state.df is not None:
        use_upload = st.radio("Upload new file?", ('Yes','No'), index = 1)
    if use_upload == "No":
        df = st.session_state.df
        input_file_type = 'tsv'
        file_name_head = st.session_state.uploaded_file_name
        if "Row_name" in df.columns.to_list(): # When Row_name is included
            df = df.set_index('Row_name')
            df.index.name = "Gene"



if use_upload == 'Yes':
    st.markdown("##### Data format:")
    file_type = st.radio(
        "",    ('auto', 'Homer','tsv','csv','excel'), index = 0, label_visibility = 'collapsed',
        help=("auto: pandas auto-detects the delimiter + auto-detects Homer format (Annotation/Divergence)."
              " Falls back to reading as excel on failure"))


    uploaded_file = st.file_uploader("Choose a file", type=['txt','tsv', 'csv', 'xls','xlsx'])
    if uploaded_file is not None:
        if file_type == 'auto':
            try:
                df = read_csv(uploaded_file, sep=None)
                st.write("Uploaded file:")
                st.write(df.head())
                content = df.columns.tolist()
                if "Annotation/Divergence" in content:
                    search_word = '([^\ \(]*)\ \(.*'
                    for i in range(1, len(content)):
                        m = re.search(search_word, content[i])
                        if m:
                            content[i] = m.group(1).replace(' ', '_')
                    df.columns = content
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str)
                    repatter = re.compile("([^|]*)")
                    df.loc[:, 'Annotation/Divergence'] = df.loc[:, 'Annotation/Divergence'].apply(
                        lambda x: repatter.match(x).group(1))
                    df = df.loc[:, 'Annotation/Divergence':]
                    st.write("Converted Annotation/Divergence to gene symbols.")
                content = df.columns.tolist()
                content[0] = 'Gene'
                df.columns = content
            except Exception:   # excel fallback
                df = read_excel(uploaded_file)
                content = df.columns.tolist()
                if "Annotation/Divergence" in content:
                    search_word = '([^\ \(]*)\ \(.*'
                    for i in range(1, len(content)):
                        m = re.search(search_word, content[i])
                        if m:
                            content[i] = m.group(1).replace(' ', '_')
                    df.columns = content
                    df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str)
                    repatter = re.compile("([^|]*)")
                    df.loc[:, 'Annotation/Divergence'] = df.loc[:, 'Annotation/Divergence'].apply(
                        lambda x: repatter.match(x).group(1))
                    df = df.loc[:, 'Annotation/Divergence':]
                    content = df.columns.tolist()
                    content[0] = 'Gene'
                    df.columns = content
                    st.write("Converted Annotation/Divergence to gene symbols.")
                else:
                    cn = df.columns.tolist(); cn[0] = 'Gene'; df.columns = cn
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
                # Convert colnames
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
            df = read_excel(uploaded_file, index_col = 0)
            content = df.columns.tolist()
            if "Annotation/Divergence" in content:
                 # Convert colnames
                search_word = '([^\ \(]*)\ \(.*'

                for i in range(1, len(content)):
                    match = re.search(search_word, content[i])
                    if match:
                        content[i] = match.group(1).replace(' ', '_')
                df.columns = content # Temporarily rename
                df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # excel compatibility
                pattern = "([^|]*)"
                repatter = re.compile(pattern)
                f_annotation = lambda x: repatter.match(x).group(1)
                df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
                # Remove everything before annotation/divergence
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

############ Fix characters in sample names that are invalid in R
    def make_valid_r_names(names):
        """Function to convert to valid R variable names"""
        valid_names = []
        changes_made = False
        
        for name in names:
            original_name = name
            
            # 1. Replace special characters
            name = re.sub(r'[ ]+', '.', name)  # Spaces to .
            name = re.sub(r'[-]+', '_', name)  # Hyphens to _
            name = re.sub(r'[^\w.]', '_', name)  # Anything other than alphanumeric, period, underscore to _
            
            # 2. Prepend X if it starts with a digit
            if re.match(r'^\d', name):
                name = 'X' + name
            
            # 3. Prepend X if it starts with a period followed by a digit
            if re.match(r'^\.\d', name):
                name = 'X' + name
            
            # 4. Reserved word check (basic ones)
            r_reserved = ['if', 'else', 'repeat', 'while', 'function', 'for', 'in', 'next', 'break', 
                         'TRUE', 'FALSE', 'NULL', 'Inf', 'NaN', 'NA', 'NA_integer_', 'NA_real_', 
                         'NA_complex_', 'NA_character_']
            if name in r_reserved:
                name = name + '_'
            
            if original_name != name:
                changes_made = True
            
            valid_names.append(name)
        
        return valid_names, changes_made
    
    # Fix sample names
    new_columns, changes_made = make_valid_r_names(df.columns.tolist())
    if changes_made:
        st.write("Sample names have been converted to be R-compatible:")
        for old, new in zip(df.columns.tolist(), new_columns):
            if old != new:
                st.write(f"  '{old}' → '{new}'")
        df.columns = new_columns
############


    st.write('Original gene number:  ' + str(len(df)))

    # Convert to float
    df = df.astype(float)

    if (df.iloc[:50,:2] % 1 != 0).any().any():
        st.warning("Data contains non-integer values. If this is Salmon output, fractional counts are expected and will be rounded for DESeq2/edgeR. If this is normalized data (TPM, FPKM, etc.), please upload unnormalized raw counts instead.")

    if test_method == "DESeq2-LRT": #DESeq2 requires integers
        df = df.round(0)

    df = df.loc[~(df==0).all(axis=1)] #Remove rows that are all zero

########## excel compatibility?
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
############ If sample names contain -, convert to underscore; R would error otherwise
    if "-" in "".join(df.columns.values):
        st.write("Minus in sample name will be converted to _.")
        new_columns = [x.replace('-','_') for x in df.columns.values]
        df.columns = new_columns
############


  #  st.write(df.head())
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

        sample_threshold = 0

        if large_var:
            st.markdown("### Filter the samples <= counts:")
            sample_threshold = st.number_input("Minimum total cout", value = 0, label_visibility = 'collapsed')
            st.markdown("---")

        # results_alpha specifies the independent-filtering optimization
        # target (FDR), same as DE_count, also on the LRT path.
        results_alpha = 0.05
        if test_method == 'DESeq2-LRT':
            st.markdown("### Filter out weakly-expressed genes before multiple test correction:",help = "independentFiltering default: TRUE. Filters genes based on mean normalized counts, improving statistical power by reducing the multiple-testing correction burden")
            independentFiltering = st.checkbox('Yes', value=True)

            if independentFiltering:
                # alpha is the FDR target that the filter optimizes for. As with DE_count,
                # it's recommended to match "the FDR cutoff used to call DEGs" (stated explicitly in the vignette).
                results_alpha = st.number_input(
                    "FDR cutoff (alpha) for independent filtering",
                    value=0.05, max_value=0.20, min_value=0.00,
                    help="alpha for results(). The FDR cutoff used both to optimize "
                         "independent filtering and for the significance call in summary(). "
                         " The DESeq2 function default is 0.1; this app defaults to 0.05. "
                         " Vignette: 'if you use an adj.p cutoff other than 0.1, "
                         "set alpha to that value too' → if you change the significance threshold, adjust this too.")
            st.markdown("---")
        else:
            # For other methods, independentFiltering is not applicable
            independentFiltering = False

        # Default values (always define these)
        min_threshold = 0
        max_threshold = 0
        rowsums_threshold = 0
        use_generic_edgeR_filter = False
        fbe_min_count, fbe_min_total_count = 10, 15
        fbe_min_prop, fbe_large_n = 0.7, 10

        # For test_methods with a dedicated filterByExpr (limma+count / edgeR-QL),
        # if that checkbox is checked, hide Further filtering to avoid
        # double-application and confusion.
        _dedicated_fbe_active = (
            (test_method == 'limma eBayes'
             and locals().get('limma_count', False)
             and locals().get('use_edgeR_filter', False))
            or (test_method == 'edgeR-QL'
                and locals().get('use_edgeR_filter', False))
        )

        if _dedicated_fbe_active:
            st.markdown("### Further filtering of genes")
            st.info(
                "ℹ️ Because the dedicated **`Use edgeR::filterByExpr()`** above is checked, "
                " Further filtering here is disabled "
                "(to avoid double-application/confusion). The dedicated UI's settings are used instead."
            )
            filter_method = "None"
        else:
            st.markdown("### Further filtering of genes (choose only one)")
            st.markdown("""#### Removing low-expression genes improves the FDR calculation""")
            filter_method = st.radio(
                "Filter method",
                (
                    "None",
                    "min(all samples) >= N",
                    "max(any sample) >= N",
                    "rowSums(counts) >= N (recommended by the DESeq2 vignette)",
                    "filterByExpr (edgeR, CPM-based, group-aware)",
                ),
                index=0,
                label_visibility='collapsed',
                key='lrt_generic_filter_method',
                help=(
                    "None: no filtering (leave it entirely to DESeq2's independent filtering)\n"
                    "min/max >= N: a simple cross-sample threshold\n"
                    "rowSums >= N: recommended by Love et al. 2014 / the Bioconductor vignette. "
                    "A light pre-filter for speed/memory purposes (default 10)\n"
                    "filterByExpr: Chen, Lun, Smyth 2014 (F1000Res). "
                    "CPM-based, automatically accounts for library size and group; the most academically recommended"
                ),
            )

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
                        " Raise it (e.g. to n×5) when there are many samples (n≥10), "
                        "and also raise it when sequencing depth is high."
                    ),
                ))
            elif filter_method.startswith("filterByExpr"):
                use_generic_edgeR_filter = True
                fbe_min_count = int(st.number_input(
                    "min.count", value=10, min_value=0, step=1,
                    help="Minimum count per sample (default 10)"))
                fbe_min_total_count = int(st.number_input(
                    "min.total.count", value=15, min_value=0, step=1,
                    help="Minimum total count across all samples (default 15)"))
                fbe_min_prop = float(st.number_input(
                    "min.prop", value=0.7, min_value=0.0, max_value=1.0,
                    step=0.05, format="%.2f",
                    help="Proportion of the smallest group size (default 0.7)"))
                fbe_large_n = int(st.number_input(
                    "large.n", value=10, min_value=0, step=1,
                    help="Group size considered 'large' (default 10)"))

        st.markdown("---")

        if test_method == 'DESeq2-LRT':
            st.markdown("### Batch correction (latent factor):")
            lrt_latent = st.radio(
                'Latent factor method (unwanted variation removal):',
                ['None', 'SVA', 'iSVA', 'RUVs', 'RUVg', 'RUV-III'],
                index=0, key='lrt_latent_method',
                help="Estimates unknown batch effects / latent variables and adds them as covariates to both the full and reduced models before running the LRT."
                     "Loops over k=1..the specified number, letting you check each k's results separately.\n\n"
                     "- **SVA** (svaseq): general-purpose, first choice\n"
                     "- **iSVA** (DoISVA): ICA-based, suited to heterogeneous tissue\n"
                     "- **RUVs**: based on replicate structure\n"
                     "- **RUVg**: based on control genes\n"
                     "- **RUV-III**: replicate + control gene (most robust)\n\n"
                     "※ If you want to match the factors used for visualization in normalization, you can instead load "
                     "the same factors via 'Upload precomputed covariates' below.")
            # Default values for variables referenced later
            sva = (lrt_latent == 'SVA')
            sva_calc = True
            lrt_latent_method = None  # For calc_latent_LRT (isva/ruvs/ruvg/ruv3)
            isva_ncomp = 2; ruv_k_input = 2; ruvs_scidx_mode = 'all_groups'
            ruvg_ctl_source = 'empirical'; ruvg_species = 'mouse'
            if lrt_latent == 'SVA':
                sva_calc = st.checkbox('Calculate only 2 surrogate variables? Deselect to use the recommended number.', value=True)
            elif lrt_latent == 'iSVA':
                lrt_latent_method = 'isva'
                isva_ncomp = int(st.number_input('Number of ISVs (k)', min_value=1, max_value=10, value=2))
            elif lrt_latent == 'RUVs':
                lrt_latent_method = 'ruvs'
                ruv_k_input = int(st.number_input('Number of factors (k)', min_value=1, max_value=10, value=2, key='lrt_ruvs_k'))
                ruvs_scidx_mode = st.radio('Replicate structure', ['all_groups', 'control_only'], index=0,
                                           help="all_groups: use replicates across all groups (Risso 2014). control_only: reference group only (conservative).")
            elif lrt_latent == 'RUVg':
                lrt_latent_method = 'ruvg'
                ruv_k_input = int(st.number_input('Number of factors (k)', min_value=1, max_value=10, value=2, key='lrt_ruvg_k'))
                ruvg_ctl_source = st.selectbox('Control gene source', ['empirical', 'ribosomal', 'housekeeping'], index=0, key='lrt_ruvg_src')
                ruvg_species = st.radio('Species', ['mouse', 'human'], index=0, key='lrt_ruvg_sp')
            elif lrt_latent == 'RUV-III':
                lrt_latent_method = 'ruv3'
                ruv_k_input = int(st.number_input('Number of factors (k)', min_value=1, max_value=10, value=2, key='lrt_ruv3_k'))
                ruvg_ctl_source = st.selectbox('Control gene source', ['ribosomal', 'empirical', 'housekeeping'], index=0, key='lrt_ruv3_src')
                ruvg_species = st.radio('Species', ['mouse', 'human'], index=0, key='lrt_ruv3_sp')
            if lrt_latent != 'None':
                st.markdown("---")

    if any(df.sum() <= sample_threshold): # Remove columns with count 0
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
        st.caption(f"  rowSums >= {rowsums_threshold}: {_n_pre_filter} → {len(df)}")
        _n_pre_filter = len(df)
    if use_generic_edgeR_filter:
        # ※ PypeR's `r.assign(name, list_of_str)` crashes on Python 3.11 with
        #   `NameError: StringType`, so RBridge (rpy2 + TSV) is used instead.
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


    condition = [str(i) for i in df.columns.tolist()[:]] # error prevention
    group_condition = remove_common_suffix(condition) # Remove the common trailing element
  #  group_condition = [remove_after_space(x) for x in condition] # remove everything after the space
    group_condition = [remove_sample_num(x) for x in group_condition] # Remove the trailing number


    st.markdown("##### Add conditions other than group, such as genotype (comma, space, CR separated):")
    genes = st.text_input("genes",label_visibility = 'collapsed')
    gene_list = []
    if len(genes) > 0:
        gene_list = genes.split(' ') # First split on whitespace
        gene_list = list(filter(lambda a: a != '', gene_list)) # Remove whitespace-only elements
        if ',' in genes:
            gene_list = sum([x.split(',') for x in gene_list],[]) # Flatten with sum: sum(x, [])
        if '\t' in genes:
            gene_list = sum([x.split('\t') for x in gene_list],[])
        if '\n' in genes:
            gene_list = sum([x.split('\n') for x in gene_list],[])
        gene_list = [a for a in gene_list if a != ''] # Remove empty elements
    condition_col = sum([['Group'], gene_list], [] )

    with st.form("input_groups and batch"):
        df_e = pd.DataFrame(index = condition, columns = condition_col)
        for i in df_e.columns.values:
            df_e[i] = group_condition
        st.write('Set conditions:')
    #    edited_df_e = st.experimental_data_editor(df_e)
        df_e = st.data_editor(df_e)
        submitted = st.form_submit_button("Submit")

    condition = df_e.iloc[:,0].tolist()

    for i in df_e.columns.values:
        st.write(' '.join(df_e.loc[:,i].tolist()))

    # Section for selecting each variable's type
    st.write('Select variable types:')
    var_types = {}
    cols = st.columns(len(condition_col))
    for i, col in enumerate(condition_col):
        with cols[i]:
            var_types[col] = st.radio(
                f"{col}",
                options=["categorical", "continuous"],
                index=0,  # Default is categorical
                key=f"type_{col}"
            )
   
# Turn the elements for building the model into a list
    comb = [':'.join(x) for x in  list(itertools.combinations(condition_col, 2))]
# Using ':'.join(x) here would drop everything after ':' when the model is built later
    selections = selections = sum([condition_col, comb],[])

    # Blocking-variable selection for duplicateCorrelation (limma eBayes + RNA-seq count only)
    block_variable = None
    if test_method == 'limma eBayes' and limma_count and use_duplicate_correlation:
        st.markdown("---")
        st.markdown("### Select Blocking Variable for duplicateCorrelation:")
        st.markdown("""
**Important**: select the variable indicating the unit of repeated measurement (donor ID, subject ID, etc.).

**How to use**:
1. Confirm you've already added a donor ID column in the metadata input above
   - e.g. add "Donor" under "Add conditions other than group"
   - enter a donor ID for each sample in the metadata table
2. Select that column name below

**Note**:
- This variable is not included in the design matrix; it's used only for blocking
- Use this when there are multiple samples from the same donor (e.g. different subtypes)
- Include other variables (batch, subtype, sex, etc.) in the full model
        """)
        block_variable = st.selectbox(
            "Blocking variable (column name from metadata):",
            options=["None"] + list(df_e.columns),
            help="Select the name of the donor ID column entered in the metadata table. e.g. Donor, donor_id, patient_id, individual"
        )
        if block_variable == "None":
            block_variable = None
            st.warning("⚠️ Blocking variable not selected. duplicateCorrelation will not be used.")
        else:
            st.info(f"ℹ️ Will use duplicateCorrelation with blocking variable: **{block_variable}**")
            st.write(f"Selected column values: {', '.join(df_e[block_variable].unique())}")
        st.markdown("---")

    null_model = st.checkbox("Null model as reduced model?", value = False, help="Sets the null model as the reduced model — i.e. detects expression changes associated with any/all of the factors specified in the full model.")

    # --- (Optional) Upload precomputed covariates (SV/ISV/RUV, etc.) ---
    # Load the file exported from normalization's "Download latent covariates"
    # (rows=samples, columns=SV1..) and use the same latent factors used for visualization (batch removal) as DE covariates.
    # Works the same way not just for SVA but for any latent factor from iSVA / RUVs / RUVg / RUV-III.
    st.markdown("##### (Optional) Upload precomputed covariates (SV/ISV/RUV from normalization):")
    cov_file = st.file_uploader(
        "covariates", type=['tsv', 'txt', 'csv'], key='lrt_cov_upload',
        label_visibility='collapsed',
        help="A table with rows=samples (1st column), columns=SV1, SV2... The file exported "
             "from normalization's 'Download latent covariates'. Works for the latent factors "
             "of iSVA / RUVs / RUVg / RUV-III as well, not just SVA. Adding these as covariates to both "
             "full and reduced makes the visualization's batch removal consistent with the DE analysis correction (turn OFF the built-in SVA checkbox).")
    cov_df = None
    if cov_file is not None:
        try:
            _sep = ',' if cov_file.name.endswith('.csv') else '\t'
            cov_df = pd.read_csv(cov_file, sep=_sep, index_col=0)
            cov_df.columns = [re.sub(r'\W+', '_', str(c)) for c in cov_df.columns]
            cov_df = cov_df.apply(pd.to_numeric, errors='coerce')
            st.caption(f"Loaded covariates: {', '.join(cov_df.columns)} "
                       f"({cov_df.shape[0]} samples × {cov_df.shape[1]} factors)")
        except Exception as _e:
            st.error(f"Failed to load the covariates file: {_e}")
            cov_df = None

    # Integrate the uploaded covariates (SV/ISV/RUV) into df_e / model (as continuous covariates)
    if cov_df is not None and cov_df.shape[1] > 0:
        idx = [str(i) for i in df_e.index]
        aligned = cov_df.copy()
        aligned.index = [str(i) for i in aligned.index]
        # 1) First try matching by sample name
        res_align = aligned.reindex(idx)
        if res_align.isna().all(axis=1).any():
            # 2) Then try matching after normalizing to R-compatible names (non-alphanumeric → .)
            # Collapse delimiters ('-'/'_'/'.' etc.) to '_' to build the matching key (matching only — the output name
            # stays as-is). This matches an R-sanitized 'pre_1' (converted '-'→'_') with the raw 'pre-1'
            # by aligning both to 'pre_1'; using only '\W+' would fail to match.
            norm_map = {re.sub(r'[\W_]+', '_', str(i)): i for i in aligned.index}
            res_align = aligned.reindex(
                [norm_map.get(re.sub(r'[\W_]+', '_', s)) for s in idx])
            res_align.index = idx
        if res_align.isna().all(axis=1).any():
            # 3) If names don't match → align by order when row counts match; otherwise raise an error
            if len(aligned) == len(idx):
                res_align = aligned.copy()
                res_align.index = idx
                st.warning("Covariate sample names didn't match, so they were aligned by **row order** instead."
                           "Please make sure the sample order in the data and covariates is the same.")
            else:
                st.error("The covariate samples don't match the data, and the row counts also differ."
                         "Please align the sample names or order.")
                res_align = None
        if res_align is not None:
            for c in res_align.columns:
                df_e[c] = pd.to_numeric(res_align[c], errors='coerce').values
                if c not in condition_col:
                    condition_col.append(c)
                var_types[c] = "continuous"
                if c not in selections:
                    selections.append(c)
            st.success(f"Covariates {', '.join(res_align.columns)} were added as continuous covariates. "
                       "Please include it in **both full and reduced** to adjust for it "
                       "(e.g. full=`~poly(time,2)+SV1+SV2`, reduced=`~SV1+SV2`). Turn the built-in SVA OFF.")

    st.markdown("##### Select conditions for full model:")
    full = st.multiselect('fullmodel',selections, label_visibility = 'collapsed')

    # Save the first variable as the time variable
    time_var = None
    if len(full) > 0:
        time_var = full[0]
    #  st.write(time_var)

    if not null_model:
        st.markdown("##### Select conditions for reduced model:")
        reduced = st.multiselect('reducedmodel',selections, label_visibility = 'collapsed')
    else:
        reduced = []
    # Logic for applying the polynomial (when polynomial is True for DESeq2-LRT, limma, or GLM)
    polynomial_enabled = False
    if test_method == 'DESeq2-LRT' and add_polynomial and len(full) > 0 and time_var is not None:
        polynomial_enabled = True
        poly_degree = polynomial_degree
        poly_use_raw = use_raw
        poly_use_poly_function = use_poly_function
    elif test_method == 'limma eBayes' and limma_add_polynomial and len(full) > 0 and time_var is not None:
        polynomial_enabled = True
        poly_degree = limma_polynomial_degree
        poly_use_raw = limma_use_raw
        poly_use_poly_function = limma_use_poly_function
    elif test_method == 'Generalized Linear Model (GLM)' and glm_add_polynomial and len(full) > 0 and time_var is not None:
        polynomial_enabled = True
        poly_degree = glm_polynomial_degree
        poly_use_raw = glm_use_raw
        poly_use_poly_function = glm_use_poly_function
    elif test_method == 'edgeR-QL' and 'edger_add_polynomial' in locals() and edger_add_polynomial and len(full) > 0 and time_var is not None:
        polynomial_enabled = True
        poly_degree = edger_polynomial_degree
        poly_use_raw = edger_use_raw
        poly_use_poly_function = edger_use_poly_function
    
    # Whether to also polynomialize the standalone time term in the reduced model (to keep it consistent with the interaction × polynomial in the full model).
    #  - linear:     full=poly(time) vs reduced=time  → tests "non-linear deviation from a straight line"
    #  - polynomial: aligns both full and reduced to the same polynomial basis → for testing an interaction poly(time):group
    #                or a time effect adjusted for other factors (keeps the basis consistent between reduced and full)
    reduced_time_poly = True
    if polynomial_enabled and any(t.split(':') == [time_var] for t in reduced):
        reduced_time_mode = st.radio(
            f"Reduced model's '{time_var}' standalone-term handling",
            ["polynomial (test under interaction / adjustment for other factors; matches the same basis as full)",
             "linear (tests for non-linear deviation from a straight line)"],
            index=0,
            help="Setting full=poly(time) vs reduced=linear time tests for a 'non-linear deviation from a straight line'."
                 " When testing an interaction poly(time):group or a time effect adjusted for batch, "
                 " full and reduced must share the same polynomial basis, so choose polynomial.",
            key="reduced_time_mode",
        )
        reduced_time_poly = reduced_time_mode.startswith("polynomial")

    if polynomial_enabled:
        def _poly_basis(var, degree=None):
            # Return the polynomial-basis formula string (poly() or explicit I()) for the target variable.
            # When degree is omitted, uses the selected degree. degree=k gives the k-th degree basis (for the reduced model one degree lower).
            deg = poly_degree if degree is None else degree
            if poly_use_poly_function:
                raw_param = ", raw=TRUE" if poly_use_raw else ""
                return f"poly({var}, degree={deg}{raw_param})"
            if deg <= 1:
                return f"{var}"
            if deg == 2:
                return f"({var} + I({var}^2))"
            return f"({var} + I({var}^2) + I({var}^3))"

        def _transform_term(term, in_reduced=False):
            # If the term is the target variable alone or contains it in an interaction, substitute the polynomial basis.
            # Using the same basis for the main effect and the interaction keeps poly(x):group from collapsing to linear.
            parts = term.split(':')
            if parts == [time_var]:
                if in_reduced and not reduced_time_poly:
                    # Test for non-linearity: use the same basis one degree lower than full (even with orthogonal poly, the columns
                    # stay nested, satisfying DESeq2 LRT's nesting requirement. With ~time, the columns wouldn't
                    # match the orthogonal poly and could trigger "less than one df")
                    return _poly_basis(time_var, degree=poly_degree - 1)
                return _poly_basis(time_var)
            if time_var in parts:
                return ':'.join(_poly_basis(p) if p == time_var else p for p in parts)
            return term

        full = [_transform_term(t) for t in full]
        reduced = [_transform_term(t, in_reduced=True) for t in reduced]

        if poly_use_poly_function:
            basis_desc = f"{'raw' if poly_use_raw else 'orthogonal'} poly(degree={poly_degree})"
        else:
            basis_desc = f"explicit I() powers up to degree {poly_degree}"
        st.markdown(f"##### Polynomial basis applied to **{time_var}** ({basis_desc}). "
                    "The same basis is also expanded into the interaction term.")


    full = [x.replace(':','\:') for x in full] # Leaving it as : would drop the string
    reduced = [x.replace(':','\:') for x in reduced]

    if len(reduced) > 0 and not null_model:
        null_model = False

    full_model = "~ " + " + ".join(full)
    if null_model:
        reduced_model = "~ 1"
    elif len(reduced) == 0: #Use the null model when reduced isn't specified
        reduced_model = "~ 1"
        st.markdown("#### Null model is uses as reduced model.")
    else:
        reduced_model = "~ " + " + ".join(reduced)
    st.markdown("##### Full model:  " + full_model)
    st.markdown("##### Reduced model:  " + reduced_model)
    # If full and reduced are identical, the LRT degrees of freedom become 0, triggering "less than one degree of
    # freedom" (with SVA, this happens when the full SV count fails → fallback). Detected before running.
    if full_model.replace(" ", "") == reduced_model.replace(" ", ""):
        st.error("⚠️ The full model and reduced model are identical. Since the LRT tests the difference between them, "
                 "it cannot be tested when there is no difference (with SVA, this happens when the full SV count fails).\n\n"
                 "- To see the overall effect → set Reduced to the **null model (~1)**\n"
                 "- To see non-linearity (when using poly) → select the target variable in Reduced, then choose "
                 "**linear** below (full=poly(time,2) vs reduced=poly(time,1))")
    if polynomial_enabled and time_var is not None:
        st.caption(f"📐 Polynomial target variable = **{time_var}** (the 1st term of the full model, treated as a continuous covariate"
                   "(e.g. time, dose, concentration). To polynomialize a different variable, put it first in the full model.")
    st.markdown("""
time is used as the 1st term.\n
The difference between the full model and reduced model is tested.
For example, with genotype and time-series data, if you want to detect genes that change over time regardless of genotype,
this compares ~ time + genotype vs ~ genotype.\n
If you want to detect genes that change over time in a genotype-specific way,
this compares ~ time + genotype + genotype\:time vs ~ time + genotype.\n
\n
Setting the reduced model to the null model detects genes that change due to the factors in the full model.\n
For example, with only time-series data from WT cells, set time as the full model and the null model as the reduced model.\n
        """)

    if (len(condition) != len(df.columns)):
            st.write("The number of group name does not match the data.")

#    df_condition = pd.DataFrame(condition)
#    df_batch = pd.DataFrame(batch)

# Handling of mis-conversions such as 1-Mar
    check_excel_autoconversion(df)

    if len(df.index.values) != len(set(df.index.values)):
#        st.markdown("#### There are duplicated rows. Converting the names...")
#        st.write("The gene name of the second occurrence has _2 at the end.")
#        lis = df.index.values
#        df.index = [x + ['', '_2'][x in lis[0:i]] for i, x in enumerate(lis)]
        df = rename_duplicates(df)


    # When using a polynomial: numericize the time variable and reflect it in df_e (updating the actual data sent to R),
    # treating it as continuous. The old code only updated the local variable, never reaching R, so the message and
    # actual behavior were inconsistent ("6h" etc. would make coerce_coldata_types on the R side call stop()).
    _poly_active = False
    _poly_deg = 1
    if polynomial_enabled:
        _poly_active = True
        _poly_deg = poly_degree
    elif (test_method == 'Beta Regression' and 'beta_polynomial_degree' in locals()
          and beta_polynomial_degree > 1):
        _poly_active = True
        _poly_deg = beta_polynomial_degree

    if _poly_active and time_var is not None:
        if time_var not in df_e.columns:
            st.warning(f"Warning: polynomial target variable '{time_var}' was not found in the experimental design table.")
        else:
            time_col = df_e[time_var]
            numeric_values = pd.to_numeric(time_col, errors='coerce')
            if numeric_values.isna().any():
                # Extract a number from a string label (e.g. "6h")
                extracted = time_col.astype(str).str.extract(r'(-?\d+\.?\d*)')[0]
                numeric_values = pd.to_numeric(extracted, errors='coerce')
                if numeric_values.isna().any():
                    bad = sorted(set(time_col[numeric_values.isna()].astype(str)))
                    st.error(f"Error: a polynomial model requires a numeric covariate, but '{time_var}' has"
                             f"values that cannot be converted to numbers: {bad}")
                    st.error("Numericize the target variable (e.g. 0, 24, 72, 168 for time), or turn off the polynomial and"
                             "analyze it as a categorical variable instead.")
                    st.stop()
                mapping = (pd.DataFrame({time_var: time_col.astype(str).values,
                                         '-> numeric': numeric_values.values})
                           .drop_duplicates().reset_index(drop=True))
                st.info(f"Variable '{time_var}' was converted to numeric (this numeric value is used for the analysis). "
                        "Please double-check that the order/units are correct (e.g. '1w' is extracted as '1' and sorted "
                        "before 24h/72h — if it's in weeks you'll need to enter e.g. 168 manually):")
                st.dataframe(mapping, hide_index=True)
            # Overwrite df_e (which is sent to R) with the numeric values (this reflection was missing from the old code)
            df_e[time_var] = numeric_values.values
            # A polynomial requires a continuous variable → force it to be treated as continuous
            if var_types.get(time_var) != "continuous":
                var_types[time_var] = "continuous"
                st.info(f"Because a polynomial model is used, '{time_var}' is treated as continuous.")
            # Check that degree < number of unique time points
            unique_points = int(pd.Series(numeric_values).nunique())
            if _poly_deg >= unique_points:
                st.error(f"Error: the polynomial degree ({_poly_deg}) is greater than or equal to the number of unique time points ({unique_points}).")
                st.error(f"Maximum usable degree: {unique_points - 1}  time points: {sorted(pd.unique(numeric_values))}")
                st.stop()

    st.markdown("""
--------------------------------------------------------------------------
        """)

    # Collinearity check before running analysis (for limma eBayes)
    collinear_pairs = []
    if test_method == 'limma eBayes' and df_e is not None:
        import re
        from itertools import combinations
        # Extract variable names from formulas
        full_vars = re.findall(r'\b[a-zA-Z_]\w*\b', full_model.replace('~', '').replace(':', '_').replace('*', ' '))
        full_vars = [v for v in full_vars if v in df_e.columns]

        if len(full_vars) >= 2:
            for var1, var2 in combinations(full_vars, 2):
                if df_e[var1].dtype == 'object' and df_e[var2].dtype == 'object':
                    contingency = df_e.groupby([var1, var2]).size().unstack(fill_value=0)
                    row_sums = (contingency > 0).sum(axis=1)
                    col_sums = (contingency > 0).sum(axis=0)
                    var1_predicts_var2 = (row_sums == 1).all()
                    var2_predicts_var1 = (col_sums == 1).all()
                    if var1_predicts_var2 or var2_predicts_var1:
                        collinear_pairs.append((var1, var2, contingency))

    # Show collinearity warning and bypass option
    skip_collinearity_check = False
    if collinear_pairs:
        st.warning("⚠️ **Potential collinearity detected!**")
        for var1, var2, contingency in collinear_pairs:
            with st.expander(f"📊 {var1} vs {var2}"):
                st.dataframe(contingency)
        # Use session_state to persist checkbox state across reruns
        if 'skip_collinearity' not in st.session_state:
            st.session_state.skip_collinearity = False
        skip_collinearity_check = st.checkbox(
            "⚡ Proceed anyway (let R handle collinearity)",
            value=st.session_state.skip_collinearity,
            key="skip_collinearity"
        )

    if st.button('Run analysis'):
        # If leftover result files from a previous run remain in res_dir (the zip source),
        # stale files would get mixed into the new zip, so clear it and rebuild at the start of each run.
        try:
            if os.path.exists(res_dir):
                shutil.rmtree(res_dir)
            os.makedirs(res_dir, exist_ok=True)
        except Exception:
            os.makedirs(res_dir, exist_ok=True)
        #First convert to an R df
        if test_method == 'DESeq2-LRT':
            # Send df and df_e to the R side via RBridge (rpy2 + TSV).
            # Old: PypeR assign + saveRDS + rpy2 readRDS, a 2-stage bridge
            # New: rb.assign_df, one row at a time (via TSV, stable types/column names)
            from pages._r_bridge import RBridge
            _rb_lrt = RBridge(temp_dir=temp_dir)
            _rb_lrt.assign_df(df,   'cts')
            _rb_lrt.assign_df(df_e, 'coldata')

            # Pass variable type information to the R side
            continuous_vars = [col for col in condition_col if var_types[col] == "continuous"]
            r_continuous_vars = ro.StrVector(continuous_vars)
            ro.r.assign('continuous_vars', r_continuous_vars)
            #First convert to a vector
            r_condition =  ro.StrVector(condition)
            ro.r.assign('condition', r_condition)
            full_model = full_model.replace('\:',':')
            reduced_model = reduced_model.replace('\:',':')
            ro.r.assign('full_model', full_model)
            ro.r.assign('reduced_model', reduced_model)
            ro.r.assign('sva',sva)
            ro.r.assign('sva_calc', sva_calc)
            # Parameters for iSVA/RUV (for calc_latent_LRT)
            _lat = lrt_latent_method if 'lrt_latent_method' in locals() else None
            ro.r.assign('latent_method_lrt', _lat if _lat else '')
            ro.r.assign('isva_ncomp', int(isva_ncomp) if 'isva_ncomp' in locals() else 2)
            ro.r.assign('ruv_k_input', int(ruv_k_input) if 'ruv_k_input' in locals() else 2)
            ro.r.assign('ruvs_scidx_mode', ruvs_scidx_mode if 'ruvs_scidx_mode' in locals() else 'all_groups')
            ro.r.assign('ruvg_ctl_source', ruvg_ctl_source if 'ruvg_ctl_source' in locals() else 'empirical')
            ro.r.assign('ruvg_species', ruvg_species if 'ruvg_species' in locals() else 'mouse')
            ro.r.assign('ref_group', str(condition[0]) if len(condition) else '')
            ro.r.assign('independentFiltering', independentFiltering)
            ro.r.assign('results_alpha', float(results_alpha))
            ro.r.assign('res_dir', res_dir)
            ro.r.assign('temp_dir', temp_dir)
            # Pass the time variable name to R (used to reorder categorical time's factor levels into real chronological order)
            ro.r.assign('time_var', time_var if time_var is not None else '')

            if 'add_polynomial' in locals() and add_polynomial:
                # Pass the variable to R
                if len(full) > 0:
                    # Pass the original variable name (time_var). full[0] has already been
                    # converted to "poly(time,...)", and using this as polynomial_variable would fail
                    # column-name matching on the R side, leaving time un-numericized on the SVA path and causing a rank deficiency.
                    polynomial_variable = time_var if time_var is not None else full[0]
                    ro.r.assign('add_polynomial', True)
                    ro.r.assign('polynomial_degree', polynomial_degree)
                    ro.r.assign('polynomial_variable', polynomial_variable)
                    ro.r.assign('use_raw', use_raw)
                    ro.r.assign('use_poly_function', use_poly_function)
                    #counts_file = os.path.join(temp_dir, 'counts.tsv')
                    #df.to_csv(counts_file, sep='\t')

                else:
                    st.error("Cannot use polynomial terms: full model is empty")
                    ro.r.assign('add_polynomial', False)
            else:
                ro.r.assign('add_polynomial', False)

            with st.spinner('Calculating DESeq2...'):
                ro.r('calc_dds_LRT()')


            image = Image.open(res_dir + '/DispersionEstimates.png')
            st.image(image, caption='Despersion Estimates')

            res_df = pd.read_csv(res_dir + '/DESeq2_LRT_res.tsv', sep = '\t', index_col= 0)

            st.warning("""
            ⚠️ **Important note about log2FoldChange in LRT results:**
            The log2FoldChange column shows the coefficient of the last variable in the full model.
            This may not correspond to the effect being tested by the LRT.
            - **What the LRT tests**: improvement between models (may test multiple effects jointly)
            - **What log2FC shows**: only the effect of the last coefficient

            - baseMean: mean normalized count across all samples
            - log2FoldChange: effect size of the last variable in the design formula (may differ from what the LRT is testing!)
            - lfcSE: standard error of log2FoldChange
            - stat: LRT test statistic (chi-squared value)
            - pvalue: LRT p-value (test of full model vs reduced model)
            - padj: multiple-testing-corrected p-value

            """)

            if 'add_polynomial' in locals() and add_polynomial:
                st.warning(
                    "🧮 **Using a polynomial model:** log2FoldChange is the highest-degree"
                    "polynomial coefficient and does not have the usual meaning of a fold-change. Check the shape of the trend (monotonic/U-shaped/"
                    "transient) using the 'expression profile' heatmap below or the normalized counts.")

            # Create a Japanese-language explanation file
            with open(os.path.join(res_dir, 'READ_ME.txt'), 'w', encoding='utf-8') as f:
                f.write("""
            Important notes on the DESeq2 LRT results
            =====================================

            Meaning of each column in DESeq2_LRT_res.tsv:
            - baseMean: mean normalized count across all samples ✓
            - log2FoldChange: effect size of the last variable in the design formula (may differ from what the LRT is testing!)
            - lfcSE: standard error of log2FoldChange
            - stat: LRT test statistic (chi-squared value) ✓
            - pvalue: LRT p-value (test of full model vs reduced model) ✓
            - padj: multiple-testing-corrected p-value ✓

            [Note] log2FoldChange can differ from the effect the LRT is testing.

            Example:
            - if you're testing a time effect but genotype is the last variable,
              → the LRT tests the time effect, but log2FC shows the genotype effect

            To interpret this correctly:
            1. Check which models were compared (full vs reduced)
            2. That difference is what the LRT is testing
            3. log2FC is only a reference value and can be misleading

            [Recommendation]
            - If you need directionality (up/down), run a separate Wald test
            - Or rebuild the model with the variable of interest placed last
            """)

            st.write("FDR < 0.05: " + str(len(res_df.loc[(res_df['padj']<0.05),])))

            res_df= res_df.loc[(res_df['padj']<0.1),'padj']
            st.dataframe(res_df)
            # Run the latent-factor correction: SVA uses calc_svseq_LRT, iSVA/RUV use calc_latent_LRT
            _latent_prefix = None  # Prefix for result files (SVA/ISVA/RUVS/RUVG/RUVIII)
            if sva:
                st.markdown("#### ======= SVA =======")
                with st.spinner('Preparing SVAseq...'):
                    sva_n = ro.r("sv_n <- calc_sva_n()")
                st.write("Recommended number of SVA covariates: " + str(int(sva_n[0])))
                with st.spinner('Calculating SVAseq...'):
                    ro.r("calc_svseq_LRT()")
                _latent_prefix = "SVA"
            elif _lat:  # isva / ruvs / ruvg / ruv3
                _label  = {'isva':'iSVA','ruvs':'RUVs','ruvg':'RUVg','ruv3':'RUV-III'}[_lat]
                _latent_prefix = {'isva':'ISVA','ruvs':'RUVS','ruvg':'RUVG','ruv3':'RUVIII'}[_lat]
                st.markdown(f"#### ======= {_label} =======")
                with st.spinner(f'Calculating {_label} (k=1..)...'):
                    ro.r("calc_latent_LRT()")

            # Collect results from the normal analysis (No correction) and each k ({PREFIX}1,{PREFIX}2,..)
            import glob as _glob
            lrt_results = {}
            if os.path.exists(res_dir + "/DESeq2_LRT_res.tsv"):
                lrt_results["No correction"] = pd.read_csv(res_dir + "/DESeq2_LRT_res.tsv", sep='\t', index_col=0)
            sv_exports = {}  # "{PREFIX}k" -> latent factor matrix: for sharing with normalization
            if _latent_prefix:
                _pat = re.compile(rf'{_latent_prefix}(\d+)_')
                _files = sorted(
                    _glob.glob(res_dir + f"/{_latent_prefix}[0-9]*_DESeq2_LRT_res.tsv"),
                    key=lambda p: int(_pat.search(p).group(1)))
                for _f in _files:
                    _kn = _pat.search(_f).group(1)
                    _k = _latent_prefix + _kn
                    lrt_results[_k] = pd.read_csv(_f, sep='\t', index_col=0)
                    _cov_f = res_dir + f"/{_latent_prefix}{_kn}_covariates.tsv"
                    if os.path.exists(_cov_f):
                        sv_exports[_k] = pd.read_csv(_cov_f, sep='\t', index_col=0)
            st.session_state.deseq2lrt_sv_exports = sv_exports

            # Summary of the number of FDR<0.05 genes (normal analysis + each k)
            _summary = {k: int((v['padj'] < 0.05).sum())
                        for k, v in lrt_results.items() if 'padj' in v.columns}
            if _summary:
                st.markdown("##### Significant genes (FDR < 0.05) — normal analysis and each k")
                st.dataframe(pd.DataFrame.from_dict(
                    _summary, orient='index', columns=['FDR<0.05 genes']))

            # Default display: the largest k if a correction succeeded, otherwise No correction
            _lat_keys = [k for k in lrt_results if _latent_prefix and k.startswith(_latent_prefix)]
            if _latent_prefix and not _lat_keys:
                st.warning("⚠️ The model could not be fit for any k (rank deficiency, insufficient control genes, "
                           "insufficient replicates, etc.), so no corrected result could be produced. Showing the uncorrected result."
                           "(reducing k, dropping an interaction, or revisiting confounder/control-gene settings may help)")
            default_key = _lat_keys[-1] if _lat_keys else ("No correction" if "No correction" in lrt_results else None)
            st.session_state.deseq2lrt_all = lrt_results
            st.session_state.deseq2lrt_default_key = default_key
            st.session_state.deseq2lrt = lrt_results.get(default_key) if default_key else None

            # Keep the normalized counts (expression table) in session_state.
            # Stored as a DataFrame so it can still be downloaded after temp_dir is later cleared.
            norm_counts_path = res_dir + "/DESeq2_LRT_normalized_counts.tsv"
            if os.path.exists(norm_counts_path):
                st.session_state.deseq2lrt_norm_counts = pd.read_csv(
                    norm_counts_path, sep='\t', index_col=0)
            else:
                st.session_state.deseq2lrt_norm_counts = None

            # Keep the coldata (sample → time mapping) and time-variable name for the time-course profile plot
            try:
                st.session_state.deseq2lrt_coldata = df_e.copy()
            except Exception:
                st.session_state.deseq2lrt_coldata = None
            st.session_state.deseq2lrt_time_var = time_var


            file_name = file_name_head + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")

            # res_dir contains the result tsv + figures + latent factors (latent_covariates / {PREFIX}{k}_covariates),
            # so zip it all together. Keep the zip bytes in session_state so they survive re-runs.
            shutil.make_archive("res", format='zip',root_dir= res_dir)
            try:
                with open("res.zip", "rb") as _zf:
                    st.session_state.deseq2lrt_zip = _zf.read()
                st.session_state.deseq2lrt_zip_name = file_name + "_DESeq2-LRT.zip"
            except Exception:
                pass

        elif test_method == 'limma eBayes':
            # Check if collinearity was detected and user hasn't bypassed
            if 'collinear_pairs' in dir() and collinear_pairs and not skip_collinearity_check:
                st.error("⚠️ Collinearity detected. Check the bypass option above to proceed.")
                st.stop()

            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            # Save input to files for R import
            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)

            voom_plot_path = os.path.join(res_dir, 'voom_plot.png')
        #    if os.path.exists(voom_plot_path):
        #        os.remove(voom_plot_path)

            ro.r.assign('temp_dir', temp_dir)

            # Pass SVA-related variables to R
            if 'use_sva' in locals() and use_sva:
                ro.r.assign('use_sva', True)
                ro.r.assign('sva_n_sv', sva_n_sv)
            else:
                ro.r.assign('use_sva', False)
                ro.r.assign('sva_n_sv', 2)

            # Pass variable type information to the R side
            continuous_vars = [col for col in condition_col if var_types[col] == "continuous"]
            r_continuous_vars = ro.StrVector(continuous_vars)
            ro.r.assign('continuous_vars', r_continuous_vars)

            # Pass polynomial-related variables to R
            if 'limma_add_polynomial' in locals() and limma_add_polynomial and len(full) > 0:
                polynomial_variable = full[0]
                ro.r.assign('add_polynomial', True)
                ro.r.assign('polynomial_degree', limma_polynomial_degree)
                ro.r.assign('polynomial_variable', polynomial_variable)
                ro.r.assign('use_raw', limma_use_raw)
                ro.r.assign('use_poly_function', limma_use_poly_function)
            else:
                ro.r.assign('add_polynomial', False)

            if apply_logit:
                # For logit-transformed data, use this R code
                robust_param = "TRUE" if use_robust_ebayes else "FALSE"
                r_code = f"""
                sink()
                sink(paste0(temp_dir, "/limma_output.txt"))
                library(limma)
                counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\t')
                coldata <- read.table('{coldata_file}', header=TRUE, sep='\t')

                # For logit transformed data, apply the transformation in R instead
                eps <- 1e-6
                counts <- pmax(counts, eps)
                counts <- pmin(counts, 1-eps)
                counts <- log(counts/(1-counts))

                # Create design matrices
                design_full <- model.matrix(as.formula('{full_model}'), data=coldata)
                design_reduced <- model.matrix(as.formula('{reduced_model}'), data=coldata)

                svobj <- NULL  # SVA not implemented for logit-transformed data yet

                # Identify coefficients specific to the full model
                add_coefs <- setdiff(colnames(design_full), colnames(design_reduced))

                # For logit-transformed data, skip voom and directly fit with limma
                fit_full <- lmFit(counts, design_full)
                fit_full <- eBayes(fit_full, robust={robust_param})
                cat('Used eBayes with robust={robust_param} for logit-transformed data\\n')

                if (length(add_coefs) == 1) {{
                  res <- topTable(fit_full, coef=add_coefs, number=Inf, adjust.method='fdr')
                }} else {{
                  cm <- matrix(0, nrow=ncol(design_full), ncol=length(add_coefs))
                  colnames(cm) <- add_coefs
                  for (i in 1:length(add_coefs)) {{
                    cm[which(colnames(design_full) == add_coefs[i]), i] <- 1
                  }}

                  fit_contrast <- contrasts.fit(fit_full, cm)
                  fit_contrast <- eBayes(fit_contrast, robust={robust_param})

                  res <- topTable(fit_contrast, number=Inf, sort.by='F', adjust.method='fdr')
                }}
                output_file <- paste0('{res_dir}/', if(use_sva && !is.null(svobj)) 'sva{sva_n_sv}_' else '', 'limma_res.tsv')
                write.table(res, file=output_file, sep='\t', quote=FALSE, col.names=NA)
                cat('Results written to:', output_file, '\n')
                cat('SVA was', if(use_sva && !is.null(svobj)) 'applied' else 'NOT applied', '\n')
                sink()
                """
            elif limma_count:
                # For RNA-seq count data with advanced options
                log_file = f"{res_dir}/limma_debug.log"

                # Prepare block variable if duplicateCorrelation is used
                block_vector = None
                if use_duplicate_correlation and block_variable:
                    block_vector = df_e[block_variable].values
                    ro.r.assign('block_vector', StrVector(block_vector))
                    st.info(f"ℹ️ Using duplicateCorrelation with blocking variable: {block_variable}")

                # Build R code with conditional blocks
                r_code_parts = [f"""
                # Disable X11 graphics device
                options(bitmapType='cairo')
                pdf(NULL)

                # Redirect output to the log file
                sink('{log_file}', append=FALSE, split=TRUE)
                library(edgeR)
                library(limma)
                tryCatch({{
                    counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\t')
                    counts <- round(counts)
                    coldata <- read.table('{coldata_file}', header=TRUE, sep='\t')
                    y <- DGEList(counts=counts)
                """]

                # filterByExpr with custom parameters or no filtering
                if use_edgeR_filter:
                    r_code_parts.append(f"""
                    # Apply filterByExpr with custom parameters
                    design_temp <- model.matrix(as.formula('{full_model}'), data=coldata)
                    keep <- filterByExpr(y, design=design_temp,
                                        min.count={filter_min_count},
                                        min.total.count={filter_min_total_count},
                                        min.prop={filter_min_prop},
                                        large.n={filter_large_n})
                    y <- y[keep, , keep.lib.sizes=FALSE]
                    cat('Genes retained after filterByExpr:', sum(keep), 'out of', length(keep), '\\n')
                    """)
                else:
                    r_code_parts.append("""
                    # No filtering applied (user disabled filterByExpr)
                    cat('No gene filtering applied\\n')
                    """)

                r_code_parts.append("""
                    # Normalize
                    y <- calcNormFactors(y)

                    # Create initial design matrices
                    design_full_base <- model.matrix(as.formula('""" + full_model + """'), data=coldata)
                    design_reduced_base <- model.matrix(as.formula('""" + reduced_model + """'), data=coldata)
                    """)

                # Add SVA processing
                if use_sva:
                    r_code_parts.append(f"""
                    # SVA for batch correction
                    cat('\\n===== SVA ANALYSIS =====\\n')
                    suppressMessages(library(sva))

                    # Prepare data for SVA
                    # svaseq expects normalized count-like data (not log-transformed)
                    # Use TMM-normalized CPM values (cpm() uses normalization factors from calcNormFactors)
                    # This accounts for library size differences and TMM normalization
                    dat_for_sva <- cpm(y, log=FALSE)

                    # Estimate surrogate variables using TMM-normalized CPM data
                    cat('Estimating', {sva_n_sv}, 'surrogate variables...\\n')
                    cat('Input data range: min=', min(dat_for_sva), ' max=', max(dat_for_sva), '\\n')
                    svobj <- tryCatch({{
                        svaseq(dat_for_sva, design_full_base, design_reduced_base, n.sv={sva_n_sv})
                    }}, error = function(e) {{
                        cat('SVA estimation failed:', e$message, '\\n')
                        cat('Continuing without SVA\\n')
                        return(NULL)
                    }})

                    if (!is.null(svobj)) {{
                        cat('Successfully estimated', ncol(svobj$sv), 'surrogate variables\\n')

                        # Visualize SVs
                        png(paste0('{res_dir}/sva_plots.png'), width=1200, height=600)
                        par(mfrow=c(1, min(ncol(svobj$sv), 3)))
                        for (i in 1:min(ncol(svobj$sv), 3)) {{
                            # Get condition factor for coloring
                            cond_col <- 1
                            for (cname in colnames(coldata)) {{
                                if (length(unique(coldata[[cname]])) > 1 && length(unique(coldata[[cname]])) < nrow(coldata)) {{
                                    cond_col <- as.numeric(factor(coldata[[cname]]))
                                    break
                                }}
                            }}
                            plot(svobj$sv[,i], pch=19, col=cond_col,
                                 main=paste("SV", i),
                                 xlab="Sample", ylab="Surrogate Variable Value")
                        }}
                        dev.off()

                        # Add SVs to design matrices
                        design_full <- cbind(design_full_base, svobj$sv)
                        design_reduced <- cbind(design_reduced_base, svobj$sv)

                        sv_names <- paste0("SV", 1:ncol(svobj$sv))
                        colnames(design_full) <- c(colnames(design_full_base), sv_names)
                        colnames(design_reduced) <- c(colnames(design_reduced_base), sv_names)

                        cat('Added', ncol(svobj$sv), 'SVs to design matrices\\n')
                        cat('Design matrix columns (with SVs):', colnames(design_full), '\\n')
                    }} else {{
                        # SVA failed, use original designs
                        design_full <- design_full_base
                        design_reduced <- design_reduced_base
                        cat('Using original design matrices without SVs\\n')
                    }}
                    """)
                else:
                    r_code_parts.append("""
                    # No SVA - use base design matrices
                    design_full <- design_full_base
                    design_reduced <- design_reduced_base
                    svobj <- NULL  # Explicitly set to NULL when SVA is not used
                    """)

                r_code_parts.append("""
                    # Check design matrix rank
                    cat('\\n===== DESIGN MATRIX CHECK =====\\n')
                    cat('Full model formula:', '""" + full_model + """', '\\n')
                    cat('Full design matrix rank:', qr(design_full)$rank, '\\n')
                    cat('Full design matrix ncol:', ncol(design_full), '\\n')
                    cat('Full design matrix columns:', colnames(design_full), '\\n')

                    if (qr(design_full)$rank < ncol(design_full)) {
                        stop('Design matrix is not of full rank. Coefficients not estimable: ',
                             paste(colnames(design_full)[qr(design_full)$pivot[(qr(design_full)$rank+1):ncol(design_full)]], collapse=', '),
                             '\\nThis indicates collinearity between variables. Please check your experimental design.')
                    }

                    add_coefs <- setdiff(colnames(design_full), colnames(design_reduced))
                """)

                # Voom transformation
                if which_voom == 'voom':
                    r_code_parts.append(f"""
                    png('{res_dir}/voom_plot.png')
                    v <- voom(y, design_full, plot=TRUE)
                    dev.off()
                    """)
                elif which_voom == 'voomWithQualityWeights':
                    r_code_parts.append(f"""
                    png('{res_dir}/voom_plot.png')
                    v <- voomWithQualityWeights(y, design_full, plot=TRUE)
                    dev.off()
                    cat('Sample quality weights:', v$sample.weights, '\\n')
                    """)
                elif which_voom == 'voomLmFit':
                    sample_weights_param = "TRUE" if use_sample_weights else "FALSE"
                    r_code_parts.append(f"""
                    png('{res_dir}/voom_plot.png')
                    # voomLmFit combines voom and lmFit
                    """)

                # duplicateCorrelation and lmFit
                if use_duplicate_correlation and block_variable:
                    if which_voom == 'voomLmFit':
                        r_code_parts.append(f"""
                    fit_full <- voomLmFit(y, design_full, plot=TRUE, sample.weights={sample_weights_param}, block=block_vector)
                    dev.off()
                    cat('Used voomLmFit with sample.weights={sample_weights_param} and block variable\\n')
                    """)
                    else:
                        r_code_parts.append(f"""
                    # Estimate correlation for repeated measures
                    corfit <- duplicateCorrelation(v, design_full, block=block_vector)
                    cat('Consensus correlation:', corfit$consensus.correlation, '\\n')

                    # Re-run voom with correlation
                    png('{res_dir}/voom_plot_with_correlation.png')
                    v <- {which_voom}(y, design_full, plot=TRUE, block=block_vector, correlation=corfit$consensus)
                    dev.off()

                    # Re-estimate correlation with updated voom weights
                    corfit <- duplicateCorrelation(v, design_full, block=block_vector)
                    cat('Updated consensus correlation:', corfit$consensus.correlation, '\\n')

                    # Fit with correlation
                    fit_full <- lmFit(v, design_full, block=block_vector, correlation=corfit$consensus)
                    """)
                else:
                    # No duplicateCorrelation
                    if which_voom == 'voomLmFit':
                        r_code_parts.append(f"""
                    fit_full <- voomLmFit(y, design_full, plot=TRUE, sample.weights={sample_weights_param})
                    dev.off()
                    cat('Used voomLmFit with sample.weights={sample_weights_param}\\n')
                    """)
                    else:
                        r_code_parts.append("""
                    fit_full <- lmFit(v, design_full)
                    """)

                # eBayes
                robust_param = "TRUE" if use_robust_ebayes else "FALSE"
                r_code_parts.append(f"""
                    fit_full <- eBayes(fit_full, robust={robust_param})
                    cat('Used eBayes with robust={robust_param}\\n')

                    # Extract results
                    if (length(add_coefs) == 1) {{
                      res <- topTable(fit_full, coef=add_coefs, number=Inf, adjust.method='fdr')
                    }} else {{
                      cm <- matrix(0, nrow=ncol(design_full), ncol=length(add_coefs))
                      colnames(cm) <- add_coefs
                      for (i in 1:length(add_coefs)) {{
                        cm[which(colnames(design_full) == add_coefs[i]), i] <- 1
                      }}

                      fit_contrast <- contrasts.fit(fit_full, cm)
                      fit_contrast <- eBayes(fit_contrast, robust={robust_param})
                      res <- topTable(fit_contrast, number=Inf, sort.by='F', adjust.method='fdr')
                    }}
                    output_file <- paste0('{res_dir}/', if(use_sva && !is.null(svobj)) 'sva{sva_n_sv}_' else '', 'limma_res.tsv')
                    write.table(res, file=output_file, sep='\\t', quote=FALSE, col.names=NA)
                    cat('Results written to:', output_file, '\\n')
                    cat('SVA was', if(use_sva && !is.null(svobj)) 'applied' else 'NOT applied', '\\n')

                    }}, error = function(e) {{
                        cat("\\n===== ERROR =====\\n")
                        cat("Error in limma analysis:", conditionMessage(e), "\\n")
                        cat("Error occurred at:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\\n")
                        traceback()
                    }}, finally = {{
                        cat("\\n===== ANALYSIS COMPLETE =====\\n")
                        cat("Time:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\\n")
                        sink()
                    }})
                """)

                r_code = "".join(r_code_parts)

            else:
                # Non-count data
                robust_param = "TRUE" if use_robust_ebayes else "FALSE"

                sva_code = ""
                if use_sva:
                    sva_code = f"""
                # SVA for batch correction
                cat('\\n===== SVA ANALYSIS =====\\n')
                suppressMessages(library(sva))

                # Estimate surrogate variables using raw data
                cat('Estimating', {sva_n_sv}, 'surrogate variables...\\n')
                svobj <- tryCatch({{
                    sva(as.matrix(counts), design_full_base, design_reduced_base, n.sv={sva_n_sv})
                }}, error = function(e) {{
                    cat('SVA estimation failed:', e$message, '\\n')
                    cat('Continuing without SVA\\n')
                    return(NULL)
                }})

                if (!is.null(svobj)) {{
                    cat('Successfully estimated', ncol(svobj$sv), 'surrogate variables\\n')

                    # Visualize SVs
                    png(paste0('{res_dir}/sva_plots.png'), width=1200, height=600)
                    par(mfrow=c(1, min(ncol(svobj$sv), 3)))
                    for (i in 1:min(ncol(svobj$sv), 3)) {{
                        cond_col <- 1
                        for (cname in colnames(coldata)) {{
                            if (length(unique(coldata[[cname]])) > 1 && length(unique(coldata[[cname]])) < nrow(coldata)) {{
                                cond_col <- as.numeric(factor(coldata[[cname]]))
                                break
                            }}
                        }}
                        plot(svobj$sv[,i], pch=19, col=cond_col,
                             main=paste("SV", i),
                             xlab="Sample", ylab="Surrogate Variable Value")
                    }}
                    dev.off()

                    # Add SVs to design matrices
                    design_full <- cbind(design_full_base, svobj$sv)
                    design_reduced <- cbind(design_reduced_base, svobj$sv)

                    sv_names <- paste0("SV", 1:ncol(svobj$sv))
                    colnames(design_full) <- c(colnames(design_full_base), sv_names)
                    colnames(design_reduced) <- c(colnames(design_reduced_base), sv_names)

                    cat('Added', ncol(svobj$sv), 'SVs to design matrices\\n')
                }} else {{
                    design_full <- design_full_base
                    design_reduced <- design_reduced_base
                }}
                """
                else:
                    sva_code = """
                design_full <- design_full_base
                design_reduced <- design_reduced_base
                svobj <- NULL  # Explicitly set to NULL when SVA is not used
                """

                r_code = f"""
                # Disable X11 graphics device
                options(bitmapType='cairo')
                pdf(NULL)

                sink()
                sink(paste0(temp_dir, "/limma_output.txt"))
                library(limma)
                counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\t')
                coldata <- read.table('{coldata_file}', header=TRUE, sep='\t')

                # Create base design matrices
                design_full_base <- model.matrix(as.formula('{full_model}'), data=coldata)
                design_reduced_base <- model.matrix(as.formula('{reduced_model}'), data=coldata)

                {sva_code}

                add_coefs <- setdiff(colnames(design_full), colnames(design_reduced))

                # voom is skipped since this is non-count data
                fit_full <- lmFit(counts, design_full)
                fit_full <- eBayes(fit_full, robust={robust_param})
                cat('Used eBayes with robust={robust_param} for non-count data\\n')

                if (length(add_coefs) == 1) {{
                  res <- topTable(fit_full, coef=add_coefs, number=Inf, adjust.method='fdr')
                }} else {{
                  cm <- matrix(0, nrow=ncol(design_full), ncol=length(add_coefs))
                  colnames(cm) <- add_coefs
                  for (i in 1:length(add_coefs)) {{
                    cm[which(colnames(design_full) == add_coefs[i]), i] <- 1
                  }}

                  fit_contrast <- contrasts.fit(fit_full, cm)
                  fit_contrast <- eBayes(fit_contrast, robust={robust_param})

                  res <- topTable(fit_contrast, number=Inf, sort.by='F', adjust.method='fdr')
                }}
                output_file <- paste0('{res_dir}/', if(use_sva && !is.null(svobj)) 'sva{sva_n_sv}_' else '', 'limma_res.tsv')
                write.table(res, file=output_file, sep='\t', quote=FALSE, col.names=NA)
                cat('Results written to:', output_file, '\n')
                cat('SVA was', if(use_sva && !is.null(svobj)) 'applied' else 'NOT applied', '\n')
                sink()
                """

            # Save R code for debugging
            r_code_file = os.path.join(res_dir, 'generated_r_code.R')
            with open(r_code_file, 'w') as f:
                f.write(r_code)
            st.info(f"ℹ️ Generated R code saved to: {r_code_file}")

            ro.r(r_code)

            # Check for log file and display any errors
            # Try both possible log file locations
            log_file = os.path.join(res_dir, 'limma_debug.log')  # RNA-seq count
            if not os.path.exists(log_file):
                log_file = os.path.join(temp_dir, 'limma_output.txt')  # Non-count

            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    log_content = f.read()
                if 'ERROR' in log_content or 'Error' in log_content:
                    st.error("Error occurred during limma analysis:")
                    st.code(log_content)

                # Always show log in an expander for debugging
                with st.expander("📋 View analysis log"):
                    st.code(log_content)

            # Display SVA plots if they exist AND SVA was actually applied (check log)
            sva_plot_path = f"{res_dir}/sva_plots.png"
            sva_actually_applied = False
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    log_text = f.read()
                    sva_actually_applied = "===== SVA ANALYSIS =====" in log_text and "Successfully estimated" in log_text

            if sva_actually_applied and os.path.exists(sva_plot_path):
                st.success("✅ SVA analysis was performed!")
                st.image(sva_plot_path, caption='Surrogate Variables')
            elif use_sva and not sva_actually_applied:
                st.warning("⚠️ SVA was enabled but not applied. Check the log file for details.")

            # Display voom plot if it exists (only for RNA-seq count data)
            voom_plot_path = f"{res_dir}/voom_plot.png"
            if os.path.exists(voom_plot_path):
                st.image(voom_plot_path, caption='Voom mean-variance trend')

            # Check if result file exists before reading
            # Try SVA result file first if SVA was enabled
            sva_filename = f'sva{sva_n_sv}_limma_res.tsv'
            if use_sva and os.path.exists(os.path.join(res_dir, sva_filename)):
                limma_res_file = os.path.join(res_dir, sva_filename)
                st.info(f"📊 Reading SVA-corrected results (n_sv={sva_n_sv})")
            else:
                limma_res_file = os.path.join(res_dir, 'limma_res.tsv')
                if use_sva:
                    st.warning(f"⚠️ SVA was enabled but {sva_filename} not found. Using standard results.")

            if not os.path.exists(limma_res_file):
                st.error(f"Result file not found: {limma_res_file}")
                st.info("Checking log file for errors...")
                if os.path.exists(log_file):
                    with open(log_file, 'r') as f:
                        st.code(f.read())
                st.stop()

            res_df = pd.read_csv(limma_res_file, sep='\t', index_col=0)
            st.write(f"Significant (FDR<0.05): {(res_df['adj.P.Val']<0.05).sum()}")
            st.dataframe(res_df)

            sva_prefix = f"sva{sva_n_sv}_" if (use_sva and os.path.exists(os.path.join(res_dir, sva_filename))) else ""
            file_name = file_name_head + "_" + sva_prefix + "limma_" + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")

            shutil.make_archive("res", format='zip',root_dir= res_dir)


        elif test_method == 'edgeR-QL':
            # edgeR-QL for LRT-like analysis (RNA-seq count data)
            st.info(f"ℹ️ Starting edgeR-QL analysis with {len(df)} genes")

            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)

            ro.r.assign('temp_dir', temp_dir)

            log_file = f"{res_dir}/edger_debug.log"
            robust_param = "TRUE" if use_robust_edger else "FALSE"

            # Build R code
            r_code_parts = [f"""
            sink('{log_file}', append=FALSE, split=TRUE)
            library(edgeR)
            library(limma)
            tryCatch({{
                counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\\t')
                counts <- round(counts)
                coldata <- read.table('{coldata_file}', header=TRUE, sep='\\t')
                y <- DGEList(counts=counts)
            """]

            # filterByExpr
            if use_edgeR_filter:
                r_code_parts.append(f"""
                # Apply filterByExpr with custom parameters
                design_temp <- model.matrix(as.formula('{full_model}'), data=coldata)
                keep <- filterByExpr(y, design=design_temp,
                                    min.count={filter_min_count},
                                    min.total.count={filter_min_total_count},
                                    min.prop={filter_min_prop},
                                    large.n={filter_large_n})
                y <- y[keep, , keep.lib.sizes=FALSE]
                cat('Genes retained after filterByExpr:', sum(keep), 'out of', length(keep), '\\n')
                """)
            else:
                r_code_parts.append("""
                # No filtering applied
                cat('No gene filtering applied\\n')
                """)

            r_code_parts.append(f"""
                # Normalize and estimate dispersion
                y <- calcNormFactors(y, method="TMM")
                design_full <- model.matrix(as.formula('{full_model}'), data=coldata)
                design_reduced <- model.matrix(as.formula('{reduced_model}'), data=coldata)

                # Estimate dispersion and fit QL model
                y <- estimateDisp(y, design_full, robust={robust_param})
                fit <- glmQLFit(y, design_full, robust={robust_param})
                cat('Used robust={robust_param} for edgeR-QL\\n')

                # Identify coefficients to test (LRT-like: full vs reduced)
                add_coefs <- setdiff(colnames(design_full), colnames(design_reduced))
                cat('Testing coefficients:', paste(add_coefs, collapse=", "), '\\n')
                cat('Number of coefficients being tested:', length(add_coefs), '\\n')

                # Determine test type based on number of coefficients
                if (length(add_coefs) == 1) {{
                    cat('Single coefficient test: will use t-test (logFC direction available)\\n')
                }} else {{
                    cat('Multiple coefficient test: will use F-test (no logFC direction, total effect only)\\n')
                }}

                # Perform QL test
            """)

            if use_glmtreat:
                r_code_parts.append(f"""
                # glmTreat for minimum fold-change testing
                qlf <- glmTreat(fit, coef=add_coefs, lfc={treat_lfc})
                cat('Used glmTreat with lfc={treat_lfc}\\n')
                """)
            else:
                r_code_parts.append("""
                # glmQLFTest for standard testing
                qlf <- glmQLFTest(fit, coef=add_coefs)
                cat('Used glmQLFTest (standard)\\n')
                """)

            r_code_parts.append(f"""
                # Extract results
                res <- topTags(qlf, n=Inf, sort.by="PValue")$table

                # Add gene column name for compatibility with GSEA.py
                res_out <- cbind(gene=rownames(res), res)
                write.table(res_out, file='{res_dir}/edger_res.tsv', sep='\\t', quote=FALSE, row.names=FALSE)

                # Generate BCV plot
                png('{res_dir}/bcv_plot.png')
                plotBCV(y)
                dev.off()

                # Generate MD plot
                png('{res_dir}/md_plot.png')
                plotMD(qlf)
                abline(h=c(-1, 1), col="blue", lty=2)
                dev.off()

                }}, error = function(e) {{
                    cat("\\n===== ERROR =====\\n")
                    cat("Error in edgeR-QL analysis:", conditionMessage(e), "\\n")
                    traceback()
                }}, finally = {{
                    cat("\\n===== ANALYSIS COMPLETE =====\\n")
                    sink()
                }})
            """)

            r_code = "".join(r_code_parts)
            ro.r(r_code)

            # Display filtering and test type information from log
            try:
                log_content = open(log_file, 'r').read()

                # Filtering results
                if use_edgeR_filter:
                    if 'Genes retained after filterByExpr:' in log_content:
                        for line in log_content.split('\n'):
                            if 'Genes retained after filterByExpr:' in line:
                                st.info(f"ℹ️ {line}")
                                break

                # Test type information
                if 'Number of coefficients being tested:' in log_content:
                    for line in log_content.split('\n'):
                        if 'Testing coefficients:' in line:
                            st.write(f"**{line.strip()}**")
                        if 'Number of coefficients being tested:' in line:
                            st.write(f"**{line.strip()}**")
                        if 'Single coefficient test:' in line:
                            st.success("✓ Single coefficient test: logFC direction is available (t-test)")
                        if 'Multiple coefficient test:' in line:
                            st.warning("⚠️ Multiple coefficient test: F-test only (total effect, no logFC direction)")
            except:
                pass

            # Display BCV plot
            bcv_plot_path = f"{res_dir}/bcv_plot.png"
            if os.path.exists(bcv_plot_path):
                st.image(bcv_plot_path, caption='BCV (Biological Coefficient of Variation) Plot')

            # Display MD plot
            md_plot_path = f"{res_dir}/md_plot.png"
            if os.path.exists(md_plot_path):
                st.image(md_plot_path, caption='MD (Mean-Difference) Plot')

            # Display results
            # Read with 'gene' column as index (compatible with GSEA.py)
            res_df = pd.read_csv(os.path.join(res_dir, 'edger_res.tsv'), sep='\t', index_col='gene')
            st.markdown("### edgeR-QL Results:")
            st.write(f"**Total genes analyzed**: {len(res_df)}")
            st.write(f"**Significant (FDR<0.05)**: {(res_df['FDR']<0.05).sum()}")
            st.dataframe(res_df)

            file_name = file_name_head + "_edgeR-QL_" + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")
            shutil.make_archive("res", format='zip', root_dir=res_dir)


        elif test_method == 'Beta Regression':
            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            # File saving and settings are the same
            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)

            ro.r.assign('temp_dir', temp_dir)


            r_code = f"""
            sink()
            sink(paste0(temp_dir, "/beta_output.txt"))
            library(betareg)
            library(lmtest)
            library(parallel)

            counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\t')
            coldata <- read.table('{coldata_file}', header=TRUE, sep='\t')

            # Adjust the 0-1 boundary
            eps <- {epsilon}
            counts <- pmax(pmin(counts, 1-eps), eps)

            # Set up the parallel-processing cluster
            n_cores <- {n_cores}
            cl <- makeCluster(n_cores)

            # Load the packages needed for parallel processing into the cluster
            clusterEvalQ(cl, {{
              library(betareg)
              library(lmtest)
            }})

            time_var <- "{full[0]}"
            cat("time_var")
            cat(time_var)

            # Check and convert the time variable
            if(time_var %in% colnames(coldata)) {{
              cat("Time variable exists in coldata. Values:", "\\n")
              print(coldata[[time_var]])
              
              # Convert the time variable if it is not numeric
              # Bug fix: the old code used gsub("[^0-9.]", "", x) to strip everything
              # that isn't a numeral, but this also strips the minus sign (-) and exponent notation (e-),
              # corrupting the value (e.g. "-1.5" -> 1.5, "1.5e-3" -> 15.3).
              # as.numeric(as.character(x)) instead parses any parseable string as-is
              # and yields NA + a warning when it can't be parsed (same policy as
              # coerce_coldata_types in calc_dds_LRT).
              if(!is.numeric(coldata[[time_var]])) {{
                cat("Converting time variable to numeric\\n")
                coldata[[time_var]] <- suppressWarnings(
                    as.numeric(as.character(coldata[[time_var]]))
                )
                if (any(is.na(coldata[[time_var]]))) {{
                    stop("Non-numeric values in time variable '",
                         time_var, "'. Check the column for unparseable entries.")
                }}
                cat("After conversion:", "\\n")
                print(coldata[[time_var]])
              }}
            }} else {{
              cat("WARNING: Time variable not found in coldata!\\n")
            }}

            # Auto 0-1 normalize: only when beta_normalize_time is TRUE.
            # If OFF, keep the scale specified by the user.
            if ({"TRUE" if beta_normalize_time else "FALSE"}) {{
                coldata[[time_var]] <- coldata[[time_var]] / max(coldata[[time_var]])
                cat("Time variable normalized to [0, 1] (divided by max)\\n")
            }} else {{
                cat("Time variable kept as-is (no normalization)\\n")
            }}

            # Build terms based on the polynomial degree
            polynomial_terms <- ""
            if ({beta_polynomial_degree} >= 2) {{
              polynomial_terms <- paste0(polynomial_terms, " + I(", time_var, "^2)")
            }}
            if ({beta_polynomial_degree} >= 3) {{
              polynomial_terms <- paste0(polynomial_terms, " + I(", time_var, "^3)")
            }}

            # Send variables to the cluster
            clusterExport(cl, c("counts", "coldata", "eps", "time_var", "polynomial_terms"))

            # Processing start message
            cat("Starting parallel beta regression on", n_cores, "cores for", nrow(counts), "genes\\n")

            # Run a test model
            test_model_result <- tryCatch({{
              # Data for the test
              test_gene_data <- data.frame(y=as.numeric(counts[1,]), coldata)
              
              # Build the formula
              full_formula <- paste("{full_model.replace('~', '')}", polynomial_terms)
              
              # Try fitting the model
              test_fit <- betareg(as.formula(paste("y ~", full_formula)), data=test_gene_data)
              "success"
            }}, error=function(e) {{
              # Return the error message
              return(conditionMessage(e))
            }})

            # Initialize the error counter
            error_counter <- 0
            error_message <- ""

            # Parallel-processing function
            process_gene <- function(i) {{
              gene_data <- data.frame(y=as.numeric(counts[i,]), coldata)
              
              full_formula <- paste("{full_model.replace('~', '')}", polynomial_terms)
              reduced_formula <- "{reduced_model.replace('~', '')}"
              
              tryCatch({{
                # Fit the full and reduced models
                full_fit <- betareg(as.formula(paste("y ~", full_formula)), data=gene_data)
                reduced_fit <- betareg(as.formula(paste("y ~", reduced_formula)), data=gene_data)
                
                # Likelihood-ratio test
                lr_test <- lrtest(reduced_fit, full_fit)
                
                # Return the result
                c(statistic = lr_test$Chisq[2],
                  df = lr_test$Df[2],
                  p_value = lr_test$`Pr(>Chisq)`[2],
                  logLik_diff = lr_test$LogLik[2] - lr_test$LogLik[1])
              }}, error=function(e) {{
                # Return NA if an error occurs
                if (i <= 5) cat("Gene", i, "Error:", conditionMessage(e), "\\n")
                c(statistic = NA, df = NA, p_value = NA, logLik_diff = NA)
              }})
            }}

            # Run the parallel processing
            system.time(
              results_list <- parLapply(cl, 1:nrow(counts), process_gene)
            )

            # Shut down the cluster
            stopCluster(cl)

            # Convert the results to a matrix
            results_matrix <- do.call(rbind, results_list)
            rownames(results_matrix) <- rownames(counts)

            # Count the number of NULLs
            na_count <- sum(is.na(results_matrix[, "statistic"]))
            total_genes <- nrow(results_matrix)
            na_percent <- round(100 * na_count / total_genes, 2)

            # Append model info to the results file
            cat("\\n### Model convergence info ###\\n", file='{res_dir}/model_convergence_info.txt')
            cat("Polynomial degree:", {beta_polynomial_degree}, "\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
            cat("Full model formula:", paste("y ~", paste("{full_model.replace('~', '')}", polynomial_terms)), "\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
            cat("Reduced model formula:", paste("y ~", "{reduced_model.replace('~', '')}"), "\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)

            if (na_count > 0) {{
              cat("Warning: ", na_count, " genes (", na_percent, "%) failed to converge.\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
              
              if (na_count == total_genes) {{
                cat("All genes failed to converge. Consider lowering the polynomial degree, scaling the time variable (currently scaled by its maximum), or evening out unevenly spaced time points.\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
                cat("Test model error: ", test_model_result, "\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
              }} else {{
                cat(total_genes - na_count, " genes (", 100 - na_percent, "%) were analyzed successfully.\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
              }}
            }} else {{
              cat("All genes converged successfully.\\n", file='{res_dir}/model_convergence_info.txt', append=TRUE)
            }}

            # Multiple-testing correction
            results_matrix <- cbind(results_matrix, 
                                  adj.P.Val = p.adjust(results_matrix[, "p_value"], method="BH"))

            # Save the results
            res_df <- as.data.frame(results_matrix)
            res_df <- res_df[order(res_df$p_value), ]
            write.table(res_df, file='{res_dir}/betareg_res.tsv', sep='\\t', quote=FALSE, col.names=NA)
            sink()
            """

        elif test_method == 'Generalized Linear Model (GLM)':
            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            # File saving and settings
            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)

            ro.r.assign('temp_dir', temp_dir)
            
            # Pass variable type information to the R side
            continuous_vars = [col for col in condition_col if var_types[col] == "continuous"]
            r_continuous_vars = ro.StrVector(continuous_vars)
            ro.r.assign('continuous_vars', r_continuous_vars)
            
            # Pass polynomial-related variables to R
            if 'glm_add_polynomial' in locals() and glm_add_polynomial and len(full) > 0:
                polynomial_variable = full[0]
                ro.r.assign('add_polynomial', True)
                ro.r.assign('polynomial_degree', glm_polynomial_degree)
                ro.r.assign('polynomial_variable', polynomial_variable)
                ro.r.assign('use_raw', glm_use_raw)
                ro.r.assign('use_poly_function', glm_use_poly_function)
            else:
                ro.r.assign('add_polynomial', False)

            r_code = f"""
            sink()
            sink(paste0(temp_dir, "/glm_output.txt"))
            library(parallel)

            counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\t')
            coldata <- read.table('{coldata_file}', header=TRUE, sep='\t')

            # Process continuous variables
            if (exists("continuous_vars") && length(continuous_vars) > 0) {{
                cat("Processing continuous variables...\\n")
                for (col_name in continuous_vars) {{
                    if (col_name %in% colnames(coldata)) {{
                        cat(paste0("Treating '", col_name, "' as continuous variable\\n"))
                        if (!is.numeric(coldata[[col_name]])) {{
                            original_values <- coldata[[col_name]]
                            numeric_values <- as.numeric(gsub("[^0-9.]", "", as.character(original_values)))
                            if (any(is.na(numeric_values))) {{
                                warning(paste0("Cannot convert '", col_name, "' to numeric. Using as factor."))
                                coldata[[col_name]] <- factor(coldata[[col_name]])
                            }} else {{
                                coldata[[col_name]] <- numeric_values
                                cat(paste0("Converted '", col_name, "' to numeric values: ", 
                                         paste(head(numeric_values), collapse=", "), "...\\n"))
                            }}
                        }}
                    }}
                }}
            }}

            # Convert the remaining variables to factors (other than continuous ones)
            for (i in c(1:dim(coldata)[2])) {{
                col_name <- colnames(coldata)[i]
                if (!exists("continuous_vars") || !(col_name %in% continuous_vars)) {{
                    cat(paste0("Treating '", col_name, "' as categorical variable\\n"))
                    coldata[,i] <- factor(coldata[,i])
                }}
            }}

            # Data preprocessing depending on the distribution family
            if ("{glm_dist_short}" == "beta") {{
                # Adjust the 0-1 boundary
                eps <- {glm_epsilon}
                counts <- pmax(pmin(counts, 1-eps), eps)
            }} else if ("{glm_dist_short}" == "gaussian") {{
                # No special preprocessing needed for Gaussian
            }} else if ("{glm_dist_short}" == "poisson" || "{glm_dist_short}" == "nb") {{
                # Poisson and NB assume count data (round to integers)
                counts <- round(counts)
            }}

            # Function to configure the distribution family
            get_family <- function() {{
                if ("{glm_dist_short}" == "beta") {{
                    # Use the betareg package for Beta
                    library(betareg)
                    if ("{glm_link}" == "logit") {{
                        return(list(family = "beta", link = "logit"))
                    }} else if ("{glm_link}" == "probit") {{
                        return(list(family = "beta", link = "probit"))
                    }} else if ("{glm_link}" == "cloglog") {{
                        return(list(family = "beta", link = "cloglog"))
                    }}
                }} else if ("{glm_dist_short}" == "gaussian") {{
                    if ("{glm_link}" == "identity") {{
                        return(gaussian(link = "identity"))
                    }} else if ("{glm_link}" == "log") {{
                        return(gaussian(link = "log"))
                    }} else if ("{glm_link}" == "inverse") {{
                        return(gaussian(link = "inverse"))
                    }}
                }} else if ("{glm_dist_short}" == "poisson") {{
                    if ("{glm_link}" == "log") {{
                        return(poisson(link = "log"))
                    }} else if ("{glm_link}" == "identity") {{
                        return(poisson(link = "identity"))
                    }} else if ("{glm_link}" == "sqrt") {{
                        return(poisson(link = "sqrt"))
                    }}
                }} else if ("{glm_dist_short}" == "nb") {{
                    library(MASS)
                    if ("{glm_link}" == "log") {{
                        return(negative.binomial(theta = {glm_nb_theta if glm_nb_theta else 1}, link = "log"))
                    }} else if ("{glm_link}" == "identity") {{
                        return(negative.binomial(theta = {glm_nb_theta if glm_nb_theta else 1}, link = "identity"))
                    }} else if ("{glm_link}" == "sqrt") {{
                        return(negative.binomial(theta = {glm_nb_theta if glm_nb_theta else 1}, link = "sqrt"))
                    }}
                }}
            }}

            # Set up the parallel cluster
            n_cores <- {n_cores}
            cl <- makeCluster(n_cores)

            # Send the packages and data needed to the cluster
            clusterEvalQ(cl, {{
                library(MASS)
                if ("{glm_dist_short}" == "beta") {{
                    library(betareg)
                    library(lmtest)
                }}
            }})

            clusterExport(cl, c("counts", "coldata", "get_family"))

            # Processing function
            process_gene <- function(i) {{
                gene_data <- data.frame(y=as.numeric(counts[i,]), coldata)
                family_to_use <- get_family()
                
                result <- tryCatch({{
                    if ("{glm_dist_short}" == "beta") {{
                        # Use the betareg package for Beta regression
                        library(betareg)
                        full_fit <- betareg(as.formula("{full_model}"), 
                                          data=gene_data, 
                                          link=family_to_use$link)
                        reduced_fit <- betareg(as.formula("{reduced_model}"), 
                                             data=gene_data, 
                                             link=family_to_use$link)
                        
                        # Likelihood-ratio test
                        library(lmtest)
                        lr_test <- lrtest(reduced_fit, full_fit)
                        
                        # Return the result
                        c(statistic = lr_test$Chisq[2],
                          df = lr_test$Df[2],
                          p_value = lr_test$`Pr(>Chisq)`[2],
                          logLik_diff = lr_test$LogLik[2] - lr_test$LogLik[1])
                    }} else {{
                        # For a standard GLM
                        full_fit <- glm(as.formula("{full_model}"), family=family_to_use, data=gene_data)
                        reduced_fit <- glm(as.formula("{reduced_model}"), family=family_to_use, data=gene_data)
                        
                        # Likelihood-ratio test
                        anova_result <- anova(reduced_fit, full_fit, test="LRT")
                        
                        # Return the result
                        c(statistic = anova_result$Deviance[2],
                          df = anova_result$Df[2],
                          p_value = anova_result$`Pr(>Chi)`[2],
                          logLik_diff = logLik(full_fit) - logLik(reduced_fit))
                    }}
                }}, error=function(e) {{
                    # Return NA on error
                    if (i <= 5) cat("Gene", i, "Error:", conditionMessage(e), "\\n")
                    c(statistic = NA, df = NA, p_value = NA, logLik_diff = NA)
                }})
                
                return(result)
            }}

            # Run the parallel processing
            cat("Starting parallel GLM regression on", n_cores, "cores for", nrow(counts), "genes\\n")
            cat("Using distribution family:", "{glm_dist_family}", "\\n")
            system.time(
                results_list <- parLapply(cl, 1:nrow(counts), process_gene)
            )

            # Shut down the cluster
            stopCluster(cl)

            # Convert the results to a data frame
            results_matrix <- do.call(rbind, results_list)
            results <- as.data.frame(results_matrix)
            rownames(results) <- rownames(counts)

            # Count the number of NAs
            na_count <- sum(is.na(results$statistic))
            if (na_count > 0) {{
                cat("Warning:", na_count, "genes failed to converge (", 
                    round(100 * na_count / nrow(results), 2), "%)\\n")
            }}

            # Multiple-testing correction
            results$adj.P.Val <- p.adjust(results$p_value, method="BH")

            # Save model info
            cat("\\n### GLM model info ###\\n", file='{res_dir}/glm_model_info.txt')
            cat("Distribution family:", "{glm_dist_family}", "\\n", file='{res_dir}/glm_model_info.txt', append=TRUE)
            cat("Link function:", "{glm_link}", "\\n", file='{res_dir}/glm_model_info.txt', append=TRUE)
            cat("Full GLM model formula:", "{full_model}", "\\n", file='{res_dir}/glm_model_info.txt', append=TRUE)
            cat("Reduced GLM model formula:", "{reduced_model}", "\\n", file='{res_dir}/glm_model_info.txt', append=TRUE)

            # Save the results
            write.table(results[order(results$p_value), ], 
                        file='{res_dir}/glm_{glm_dist_short}_{glm_link}_res.tsv', 
                        sep='\\t', quote=FALSE, col.names=NA)

            cat("GLM regression analysis completed\\n")
            sink()
            """

        elif test_method == 'Generalized Additive Model (GAM)':
            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            ro.r.assign('beta_normalization', beta_normalization)
            ro.r.assign('spline_type', spline_type)
            if dist_short == "nb":
                ro.r.assign('nb_theta', nb_theta)
            ro.r.assign('dist_short', dist_short)
            # Save input to files for R import
            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)
            ro.r.assign('temp_dir', temp_dir)


            # Updated GAM R code
            r_code = f"""
                sink()
                sink(paste0({temp_dir}, "/GAM_output.txt"))
                library(mgcv)
                library(lmtest)
                library(parallel)

                counts <- read.table('{counts_file}', header=TRUE, row.names=1, sep='\\t')
                coldata <- read.table('{coldata_file}', header=TRUE, sep='\\t')

                # Data preprocessing depending on the distribution family
                if ("{dist_short}" == "beta") {{
                    # Adjust the 0-1 boundary
                    eps <- {epsilon}
                    counts <- pmax(pmin(counts, 1-eps), eps)
                }} else if ("{dist_short}" == "gaussian") {{
                    # No special preprocessing needed for Gaussian
                }} else if ("{dist_short}" == "poisson" || "{dist_short}" == "nb") {{
                    # Poisson and NB assume count data (round to integers)
                    counts <- round(counts)
                }}

                # Identify the time variable and build the formula
                time_var <- "{full[0]}"
                cat("Time variable:", time_var, "\\n")

                # Check and convert the time variable
                if(time_var %in% colnames(coldata)) {{
                  cat("Time variable exists in coldata. Values:", "\\n")
                  print(coldata[[time_var]])
                  
                  # Convert the time variable if it is not numeric
                  if(!is.numeric(coldata[[time_var]])) {{
                    cat("Converting time variable to numeric\\n")
                    coldata[[time_var]] <- as.numeric(gsub("[^0-9.]", "", as.character(coldata[[time_var]])))
                    cat("After conversion:", "\\n")
                    print(coldata[[time_var]])
                  }}
                }} else {{
                  cat("WARNING: Time variable not found in coldata!\\n")
                }}

                # Normalization (also usable for non-Beta distributions)
                if ({beta_normalization} == "TRUE"){{
                    coldata[[time_var]] <- coldata[[time_var]] / max(coldata[[time_var]])
                    cat("Time is normalized by max value.")
                }}

                # Build the GAM model formula
                gam_full_formula <- "{full_model.replace('~', '')}"
                gam_reduced_formula <- "{reduced_model.replace('~', '')}"

                # Add a smoothing term (for the time variable)
                if(time_var %in% colnames(coldata)) {{
                  if(length(unique(coldata[[time_var]])) >= 3) {{  # requires at least 3 distinct values
                    # Add the smoothing term only to the full model
                    if(grepl(time_var, gam_full_formula)) {{
                      gam_full_formula <- gsub(
                        paste0("\\\\b", time_var, "\\\\b"), 
                        paste0("s(", time_var, ", k={gam_k}, bs='{spline_type}')"), 
                        gam_full_formula
                      )
                    }} else {{
                      # Add it if time_var is not explicitly included
                      gam_full_formula <- paste(gam_full_formula, "+", paste0("s(", time_var, ", k={gam_k}, bs='{spline_type}')"))
                    }}
                    cat("Full GAM formula:", gam_full_formula, "\\n")
                    cat("Reduced GAM formula:", gam_reduced_formula, "\\n")
                  }} else {{
                    cat("Not enough unique time points for smoothing, using linear terms\\n")
                  }}
                }}

                cat("{dist_short}")

                # Function to configure the distribution family
                get_family <- function() {{
                    if ("{dist_short}" == "beta") {{
                        return(betar())
                    }} else if ("{dist_short}" == "gaussian") {{
                        return(gaussian())
                    }} else if ("{dist_short}" == "poisson") {{
                        return(poisson())
                    }} else if ("{dist_short}" == "nb") {{
                        library(mgcv)
                        # mgcv's nb function takes a theta parameter
                        return(negbin(theta = {nb_theta}))
                    }}
                }}

                # Set up the parallel cluster
                n_cores <- {n_cores}
                cl <- makeCluster(n_cores)

                # Send the packages and data needed to the cluster
                clusterEvalQ(cl, {{
                  library(mgcv)
                  library(lmtest)
                }})

                clusterExport(cl, c("counts", "coldata", "gam_full_formula", 
                                    "gam_reduced_formula", "get_family"))

                # Processing function
                process_gene <- function(i) {{
                  gene_data <- data.frame(y=as.numeric(counts[i,]), coldata)
                  family_to_use <- get_family()
                  
                  result <- tryCatch({{
                    # Fit the full and reduced models
                    full_fit <- gam(as.formula(paste("y ~", gam_full_formula)), 
                                    family=family_to_use, data=gene_data, method="{gam_method}")
                    
                    reduced_fit <- gam(as.formula(paste("y ~", gam_reduced_formula)), 
                                       family=family_to_use, data=gene_data, method="{gam_method}")
                    
                    # Likelihood-ratio test
                    lr_test <- lrtest(reduced_fit, full_fit)
                    
                    # Return the result
                    c(statistic = lr_test$Chisq[2],
                      df = lr_test$Df[2],
                      p_value = lr_test$`Pr(>Chisq)`[2],
                      logLik_diff = lr_test$LogLik[2] - lr_test$LogLik[1])
                  }}, error=function(e) {{
                    # Return NA on error
                    if (i <= 5) cat("Gene", i, "Error:", conditionMessage(e), "\\n")
                    c(statistic = NA, df = NA, p_value = NA, logLik_diff = NA)
                  }})
                  
                  return(result)
                }}

                # Run the parallel processing
                cat("Starting parallel GAM regression on", n_cores, "cores for", nrow(counts), "genes\\n")
                cat("Using distribution family:", "{dist_family}", "\\n")
                system.time(
                  results_list <- parLapply(cl, 1:nrow(counts), process_gene)
                )

                # Shut down the cluster
                stopCluster(cl)

                # Convert the results to a data frame
                results_matrix <- do.call(rbind, results_list)
                results <- as.data.frame(results_matrix)
                rownames(results) <- rownames(counts)

                # Save model info
                cat("\\n### Model info ###\\n", file='{res_dir}/gam_model_info.txt')
                cat("Distribution family:", "{dist_family}", "\\n", file='{res_dir}/gam_model_info.txt', append=TRUE)
                cat("GAM smoothing parameter k:", {gam_k}, "\\n", file='{res_dir}/gam_model_info.txt', append=TRUE)
                cat("Estimation method:", "{gam_method}", "\\n", file='{res_dir}/gam_model_info.txt', append=TRUE)
                cat("Full GAM model formula:", paste("y ~", gam_full_formula), "\\n", file='{res_dir}/gam_model_info.txt', append=TRUE)
                cat("Reduced GAM model formula:", paste("y ~", gam_reduced_formula), "\\n", file='{res_dir}/gam_model_info.txt', append=TRUE)

                # Count the number of NAs
                na_count <- sum(is.na(results$statistic))
                if (na_count > 0) {{
                  cat("Warning:", na_count, "genes failed to converge (", 
                      round(100 * na_count / nrow(results), 2), "%)  consider k, spline, or normalizing uneven time spacing", 
                      file='{res_dir}/gam_model_info.txt', append=TRUE)
                }}

                # Multiple-testing correction
                results$adj.P.Val <- p.adjust(results$p_value, method="BH")

                # Save the results
                write.table(results[order(results$p_value), ], 
                            file='{res_dir}/gam_{dist_short}_{spline_type}_res.tsv', 
                            sep='\\t', quote=FALSE, col.names=NA)

                cat("GAM regression analysis completed\\n")
                sink()
            """



        elif test_method == 'maSigPro':
            # Restore : in interaction terms (was escaped as \: for display)
            full_model = full_model.replace('\\:', ':')
            reduced_model = reduced_model.replace('\\:', ':')

            # File save settings
            counts_file = os.path.join(temp_dir, 'counts.tsv')
            df.to_csv(counts_file, sep='\t')
            coldata_file = os.path.join(temp_dir, 'coldata.tsv')
            df_e.to_csv(coldata_file, sep='\t', index=False)


            # R code to build an appropriate edesign data frame that includes time information
            r_code = f"""
            library(maSigPro)
            
            # Load the data
            cat("Loading data...\\n")
            counts <- read.table("{counts_file}", header=TRUE, row.names=1, sep="\\t")
            coldata <- read.table("{coldata_file}", header=TRUE, sep="\\t")
            print(coldata)

            # Create an appropriate design data frame for maSigPro
            cat("Creating proper design matrix for maSigPro...\\n")
            
            # Get the group information (the "Group" column)
            time_col <- as.character(coldata${full[0]})
            

            # Extract the time information (e.g. convert "0w", "1w", "4w" to numbers)
            time_values <- as.numeric(gsub("[^0-9.]", "", time_col))
            cat("time_values")
            cat(time_values)
            
            # Create the replicate information
            # Assign a unique number to samples that share the same time value
            replicates <- numeric(length(time_values))
            for (t in unique(time_values)) {{
                idx <- which(time_values == t)
                replicates[idx] <- 1:length(idx)
            }}
            
            # Create the correct edesign data frame for maSigPro
            edesign <- data.frame(
                Time = time_values,
                Replicate = replicates
            )
            rownames(edesign) <- colnames(counts)
            
      #      # Add other experimental conditions if present
      #      if (ncol(coldata) > 1) {{
      #          for (i in 2:ncol(coldata)) {{
      #              col_name <- colnames(coldata)[i]
      #              edesign[[col_name]] <- coldata[[i]]
      #          }}
      #      }}

            # Add Group column (all 1s for single condition)
            edesign$Group <- rep(1, nrow(edesign)) #set to all 1s, matching the tutorial
            
            # Check data types
            cat("Time values:", paste(time_values, collapse=", "), "\\n")
            cat("Time values are numeric:", is.numeric(edesign$Time), "\\n")
            cat("edesign")
            print(edesign)
            
            # Preprocessing
            """
            
            # Add processing depending on the data type
            if data_type == "0-1 data (logit transformation)":
                r_code += f"""
            # Processing for 0-1 data
            eps <- {epsilon}
            counts <- pmax(pmin(counts, 1-eps), eps)
            counts <- log(counts/(1-counts))
            use_counts_param <- FALSE
            cat("Applied logit transformation\\n")
            """
            elif data_type == "qPCR/continuous data (Gaussian)":
                r_code += f"""
            # Processing for qPCR/continuous data
            use_counts_param <- FALSE
            cat("Using Gaussian model for continuous data\\n")
            
            # Data preprocessing
            original_counts <- counts
            """
                
                # Log-transform option
                if log_transform:
                    r_code += """
            # Apply log2 transformation
            counts <- log2(counts + 1)  # add 1 to avoid zero values
            cat("Applied log2(x+1) transformation\\n")
            """
                
                # Normalization option
                if normalization:
                    r_code += """
            # Z-score normalization (across samples)
            counts <- t(scale(t(counts)))
            cat("Applied z-score normalization across samples\\n")
            """
                
                r_code += """
            cat("qPCR data preprocessing completed\\n")
            """
            else:  # RNA-seq count data
                r_code += """
            # Handling of RNA-seq data
            use_counts_param <- TRUE
            cat("Using GLM for count data\\n")
            """
            
            # Analysis using the design matrix
            r_code += f"""
            # Analyze using the design matrix
            cat("Running maSigPro analysis...\\n")
            
            # Create the design matrix with the specified degree
            design <- make.design.matrix(edesign, degree={degree})
            
            # Run the regression analysis
            cat("Running p.vector...\\n")
            fit <- p.vector(counts, design$edesign, Q={q_value}, MT.adjust="none", counts=use_counts_param)
           # fit <- p.vector(counts, design$edesign, Q={q_value}, MT.adjust="BH", counts=use_counts_param)
            
            # Check the number of significant genes
            sig_count <- sum(fit$p < {q_value}, na.rm=TRUE)
            cat("Genes with p <", {q_value}, ":", sig_count, "\\n")

            # After running p.vector() and finding no significant genes

            
            # Proceed to the next step only if there are significant genes
            if (sig_count > 0) {{
                cat("Running T.fit...\\n")
                tstep <- T.fit(fit, step.method="backward", alfa={q_value})
                
                cat("Getting significant genes...\\n")
                sigs <- get.siggenes(tstep, rsq={rsq}, vars="each")
                
                # Save the results
                if (!is.null(sigs) && !is.null(sigs$sig.genes) && !is.null(sigs$sig.genes$sig.profiles) && nrow(sigs$sig.genes$sig.profiles) > 0) {{
                    cat("Found", nrow(sigs$sig.genes$sig.profiles), "significant genes\\n")
                    
                    # Save the profiles and coefficients
                    write.table(sigs$sig.genes$sig.profiles, file="{res_dir}/maSigPro_sig_profiles.tsv", sep="\\t", quote=FALSE)
                    write.table(sigs$coefficients, file="{res_dir}/maSigPro_coefficients.tsv", sep="\\t", quote=FALSE)
                    
                    # Save summary information
                    cat("maSigPro Analysis Results\\n",
                        "------------------------\\n",
                        "Total genes analyzed: ", nrow(counts), "\\n",
                        "Significant genes (p <", {q_value}, "): ", sig_count, "\\n",
                        "Significant genes (rsq >", {rsq}, "): ", nrow(sigs$sig.genes$sig.profiles), "\\n",
                        file="{res_dir}/maSigPro_summary.txt")
                }} else {{
                    cat("No genes passed R-squared threshold\\n")
                    cat("No genes passed R-squared threshold of", {rsq}, "\\n", file="{res_dir}/maSigPro_summary.txt")
                }}
            }} else {{
                cat("No significant genes found\\n")
                cat("No significant genes found at Q-value", {q_value}, "\\n", file="{res_dir}/maSigPro_summary.txt")
            }}
            """
            
            # Execute the R code
            with st.spinner('Calculating maSigPro... This may take a while.'):
                try:
                    # Save the R code for debugging
                    with open(os.path.join(temp_dir, 'debug_maSigPro.R'), 'w') as f:
                        f.write(r_code)
                    
                    # Execute R code
                    ro.r(r_code)
                    
                    # Create an empty result data frame (to avoid errors)
                    res_df = pd.DataFrame()
                    
                    # Display the results
                    st.markdown("### maSigPro Analysis Results")
                    
                    # Check and display the result file
                    summary_file = os.path.join(res_dir, 'maSigPro_summary.txt')
                    if os.path.exists(summary_file):
                        with open(summary_file, 'r') as f:
                            summary = f.read()
                        st.text(summary)
                    
                    # Display the significant gene results
                    sig_profiles_file = os.path.join(res_dir, 'maSigPro_sig_profiles.tsv')
                    if os.path.exists(sig_profiles_file):
                        res_df = pd.read_csv(sig_profiles_file, sep='\t', index_col=0)
                        if not res_df.empty:
                            st.write("### Top significant genes:")
                            st.dataframe(res_df.head(10))
                            
                            # Display the coefficients
                            coef_file = os.path.join(res_dir, 'maSigPro_coefficients.tsv')
                            if os.path.exists(coef_file):
                                st.write("### Regression coefficients:")
                                coef = pd.read_csv(coef_file, sep='\t', index_col=0)
                                st.dataframe(coef.head(10))
                            
                            # Download the results
                            data_type_short = ""
                            if data_type == "RNA-seq count data (GLM)":
                                data_type_short = "RNAseq"
                            elif data_type == "qPCR/continuous data (Gaussian)":
                                data_type_short = "qPCR"
                            elif data_type == "0-1 data (logit transformation)":
                                data_type_short = "logit"
                            
                            file_name = file_name_head + f"_maSigPro_{data_type_short}"
                            shutil.make_archive("res", format='zip', root_dir=res_dir)
                    else:
                        st.info("No significant genes were found. Try adjusting the Q-value or R-squared threshold.")
                
                except Exception as e:
                    st.error(f"Error executing R code: {str(e)}")
                    # Create an empty DataFrame on error too
                    res_df = pd.DataFrame()
            
     
            
            # Generate the results ZIP
            data_type_short = ""
            if data_type == "RNA-seq count data (GLM)":
                data_type_short = "RNAseq"
            elif data_type == "qPCR/continuous data (Gaussian)":
                data_type_short = "qPCR"
            elif data_type == "0-1 data (logit transformation)":
                data_type_short = "logit"
            
            file_name = file_name_head + f"_maSigPro_{data_type_short}"
            shutil.make_archive("res", format='zip', root_dir=res_dir)

        # Display and save the results
        if test_method == 'Beta Regression':
            ro.r(r_code)
            res_df = pd.read_csv(os.path.join(res_dir, 'betareg_res.tsv'), sep='\t', index_col=0)
            st.write(f"Significant (FDR<0.05): {(res_df['adj.P.Val']<0.05).sum()}")
            st.dataframe(res_df)

            # Check and display model convergence information
            convergence_file = os.path.join(res_dir, 'model_convergence_info.txt')
            if os.path.exists(convergence_file):
                with open(convergence_file, 'r') as f:
                    convergence_info = f.read()
        
            # Check whether there are convergence issues
            if "warning" in convergence_info:
                st.warning(convergence_info)
            else:
                st.success(convergence_info)
                
            file_name = file_name_head + "_betareg_" + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")
            shutil.make_archive("res", format='zip',root_dir= res_dir)

        elif test_method == 'Generalized Linear Model (GLM)':
            ro.r(r_code)
            res_df = pd.read_csv(os.path.join(res_dir, f'glm_{glm_dist_short}_{glm_link}_res.tsv'), sep='\t', index_col=0)
            st.write(f"Significant (FDR<0.05): {(res_df['adj.P.Val']<0.05).sum()}")
            st.dataframe(res_df)
            
            # Display model information
            model_info_file = os.path.join(res_dir, 'glm_model_info.txt')
            if os.path.exists(model_info_file):
                with open(model_info_file, 'r') as f:
                    model_info = f.read()
                st.text(model_info)
            
            file_name = file_name_head + f"_glm_{glm_dist_short}_{glm_link}_" + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")
            shutil.make_archive("res", format='zip',root_dir= res_dir)

        elif test_method == 'Generalized Additive Model (GAM)':
            ro.r(r_code)
            res_df = pd.read_csv(os.path.join(res_dir, f'gam_{dist_short}_{spline_type}_res.tsv'), sep='\t', index_col=0)
            st.write(f"Significant (FDR<0.05): {(res_df['adj.P.Val']<0.05).sum()}")
            st.dataframe(res_df)
            
            file_name = file_name_head + "_gam_" + full_model.replace(" + ", "_").replace(" ", "") + "_vs_" + reduced_model.replace(" + ", "_").replace(" ", "")
            shutil.make_archive("res", format='zip',root_dir= res_dir)


            # Check and display model convergence information
            convergence_file = os.path.join(res_dir, 'gam_model_info.txt')
            if os.path.exists(convergence_file):
                with open(convergence_file, 'r') as f:
                    convergence_info = f.read()
        
            # Check whether there are convergence issues
            if "warning" in convergence_info:
                st.warning(convergence_info)
            else:
                st.success(convergence_info)

        if res_df is not None:
            with open("res.zip", "rb") as fp:
                btn = st.download_button(
                    label="Download Results",
                data=fp,
                file_name=file_name + "_DESeq2-LRT.zip",
                mime = "zip"
                )
            try:
                os.remove(file_name + "_DESeq2-LRT.zip")
                shutil.rmtree(temp_dir)
                os.mkdir(temp_dir)
            except:
                pass


# ============================================================================
# Download an expression table thresholded by adjusted P (padj/FDR)
# ----------------------------------------------------------------------------
# This section sits outside the "Run analysis" button block (at module level).
# That way, changing the cutoff or pressing the download button can trigger a re-run
# without re-running the DESeq2 computation — the expression table is built
# instantly from the result already kept in session_state.
# ============================================================================
if st.session_state.get("deseq2lrt_zip") is not None:
    st.markdown("---")
    st.download_button(
        "⬇️ Download Results (zip — result tsv + figures + latent factors)",
        data=st.session_state.deseq2lrt_zip,
        file_name=st.session_state.get("deseq2lrt_zip_name", "DESeq2-LRT.zip"),
        mime="application/zip", key="lrt_zip_persist")

if st.session_state.get("deseq2lrt") is not None:
    st.markdown("---")
    # Switch between normal analysis / SVA1 / SVA2 ... (lets you pick any result from the SVA loop)
    _all = st.session_state.get("deseq2lrt_all") or {}
    if len(_all) > 1:
        _keys = list(_all.keys())
        _default = st.session_state.get("deseq2lrt_default_key")
        _idx = _keys.index(_default) if _default in _keys else 0
        _sel = st.selectbox(
            "Result to display (normal analysis / each latent-factor count k)", _keys, index=_idx, key="lrt_result_sel",
            help="No correction = uncorrected. SVA/ISVA/RUVS/RUVG/RUVIII + a number = the corrected version with"
                 "that many of that latent factor added to both full and reduced.")
        res_full = _all[_sel]
        _sel_label = str(_sel)
        if "padj" in res_full.columns:
            st.caption(f"**{_sel}** — FDR<0.05: {int((res_full['padj']<0.05).sum())} genes")
        # The latent factors (SV/ISV/RUV) are already bundled into the Download Results (zip) above
        # as {PREFIX}{k}_covariates.tsv / latent_covariates.tsv,
        # so no separate download button is provided (use the file inside the zip to share with normalization, etc.).
    else:
        res_full = st.session_state.deseq2lrt
        _sel_label = str(st.session_state.get("deseq2lrt_default_key") or "")
    if "padj" in res_full.columns:
        st.markdown("### 🔎 Download expression table filtered by adjusted P")

        c1, c2 = st.columns([1, 1])
        with c1:
            padj_cutoff = st.number_input(
                "Adjusted P (padj / FDR) cutoff",
                min_value=0.0, max_value=1.0, value=0.05, step=0.01,
                format="%.3f", key="lrt_padj_cutoff",
            )

        # Exclude genes with NA padj, then extract those below the cutoff
        sig = res_full[res_full["padj"].notna() & (res_full["padj"] < padj_cutoff)].copy()

        # Build the expression table from expression data (normalized counts) only (exclude the statistics columns)
        norm_counts = st.session_state.get("deseq2lrt_norm_counts")
        if norm_counts is not None:
            expr_table = norm_counts.reindex(sig.index).dropna(how="all")
        else:
            expr_table = sig
            st.info("No normalized counts were found, so the table only contains statistics."
                    "(This may be an older result — recomputing will add the expression values.)")

        with c2:
            st.metric(f"Genes with padj < {padj_cutoff}", f"{len(sig)}")

        st.dataframe(expr_table)
        # Append the selected result name (No correction / SVA1 / RUVS2 etc.) to the file name
        _sel_tag = re.sub(r'[^A-Za-z0-9]+', '_', _sel_label).strip('_')
        _fname = (f"DESeq2-LRT_{_sel_tag}_padj{padj_cutoff:g}_expression.tsv"
                  if _sel_tag else f"DESeq2-LRT_padj{padj_cutoff:g}_expression.tsv")
        st.download_button(
            label="⬇️ Download filtered expression table (TSV)",
            data=convert_df(expr_table),
            file_name=_fname,
            mime="text/tab-separated-values",
            key="lrt_filtered_download",
        )

        # ---- Expression profile (heatmap by level of the 1st variable) ----
        # log2FoldChange only shows a single endpoint contrast, which can look monotonic-increasing.
        # Plotting the z-scored mean expression by level of the 1st variable (time/dose/group etc.)
        # also reveals non-monotonic/multi-group patterns such as U-shapes or transient peaks — useful beyond time-course too.
        norm_for_plot = st.session_state.get("deseq2lrt_norm_counts")
        coldata_plot = st.session_state.get("deseq2lrt_coldata")
        tvar = st.session_state.get("deseq2lrt_time_var")
        if (norm_for_plot is not None and coldata_plot is not None and tvar
                and tvar in getattr(coldata_plot, "columns", []) and len(sig) >= 2):
            with st.expander(f"📈 Expression profile ({tvar} levels, heatmap of significant genes)", expanded=False):
                st.caption(f"full model's 1st variable '{tvar}' — a per-gene z-scored heatmap of mean expression by level"
                           "A heatmap. Lets you check not just monotonic increases but also non-monotonic patterns like U-shapes"
                           "or transient peaks, and multi-group differences (the test is a shape-agnostic omnibus test, so these are also detected via padj).")
                top_n = st.slider("Number of genes to display (top by padj)", 5, 100, 30, key="lrt_profile_topn")
                try:
                    import re as _re
                    import numpy as _np
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as _plt
                    import seaborn as _sns

                    sig_sorted = sig.sort_values("padj")
                    genes = [g for g in sig_sorted.index if g in norm_for_plot.index][:top_n]
                    samples = [s for s in norm_for_plot.columns if s in coldata_plot.index]
                    if len(genes) < 2 or len(samples) < 2:
                        st.info("Not enough genes/samples available to plot.")
                    else:
                        expr = norm_for_plot.loc[genes, samples]
                        times = coldata_plot.loc[samples, tvar].astype(str)

                        # Sort levels in natural order (numeric order if numbers can be parsed, otherwise order of appearance)
                        def _tnum(x):
                            m = _re.search(r"-?\d+\.?\d*", str(x))
                            return float(m.group()) if m else _np.inf
                        uniq_sorted = sorted(dict.fromkeys(times.tolist()), key=_tnum)

                        if len(uniq_sorted) < 2:
                            st.info("Only one level exists, so a profile cannot be drawn.")
                        else:
                            # Mean expression by level (gene × level) → z-score per gene
                            prof = pd.DataFrame(
                                {t: expr.loc[:, (times == t).values].mean(axis=1)
                                 for t in uniq_sorted})
                            zmat = prof.sub(prof.mean(axis=1), axis=0)
                            zmat = zmat.div(prof.std(axis=1).replace(0, _np.nan), axis=0).fillna(0.0)

                            cg = _sns.clustermap(
                                zmat, col_cluster=False, cmap="vlag", center=0,
                                figsize=(max(4, 0.5 * len(uniq_sorted) + 2),
                                         max(4, 0.18 * len(genes) + 2)),
                                xticklabels=True, yticklabels=(len(genes) <= 60),
                                cbar_kws={"label": "z-score"})
                            cg.ax_heatmap.set_xlabel(f"{tvar}")
                            cg.ax_heatmap.set_ylabel("Genes (clustered)")
                            st.pyplot(cg.figure)
                            _plt.close(cg.figure)
                except ModuleNotFoundError as _e:
                    st.info(f"Plotting library not found ({_e}). Install seaborn/matplotlib to display this.")
                except Exception as _e:
                    st.warning(f"Failed to plot the expression profile: {_e}")


# Rows that are all zero should be removed before sending the data


# Adjust the file name when a ref is specified?
