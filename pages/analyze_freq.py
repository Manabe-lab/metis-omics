import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.othermod.betareg import BetaModel
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_linear_model import GLM
import plotly.express as px
from helper_func import remove_sample_num
import os
import re
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr

# rpy2 configuration
pandas2ri.activate()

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
    # Create a new list with the common suffix removed
    return [s[:-suffix_length] for s in strings]


def read_file_with_options(file, file_extension):
    """Function to read files"""
    try:
        file_extension = file_extension.lower()

        # For Excel files
        if file_extension in ['xlsx', 'xls']:
            df = pd.read_excel(file, index_col=0)
        # For other text files (csv, tsv, txt)
        else:
            try:
                # Try tab-delimited first
                df = pd.read_csv(file, sep='\t', index_col=0)
            except:
                # Auto-detect delimiter
                df = pd.read_csv(file, sep=None, engine='python', index_col=0)

        return df

    except Exception as e:
        st.error(f'File reading error: {str(e)}')
        return None


def analyze_logit_t(data, groups, df):
    """Logit transformation + Welch t-test (0/1 handled with Smithson-Verkuilen correction)"""
    data = np.asarray(data, dtype=float)
    column_sums = data.sum(axis=0)
    proportions = data / np.where(column_sums > 0, column_sums, 1)

    # Smithson-Verkuilen correction when 0/1 values are present:
    #   p' = (p x (n-1) + 0.5) / n   (n = number of samples; compresses proportions into the open interval (0,1))
    n_samples = proportions.shape[1]
    has_extreme = np.any((proportions <= 0) | (proportions >= 1))
    if has_extreme and n_samples > 1:
        proportions_adj = (proportions * (n_samples - 1) + 0.5) / n_samples
        st.caption("ℹ Logit-t: detected 0/1 values → applying Smithson-Verkuilen correction (p' = (p(n-1)+0.5)/n)")
    else:
        proportions_adj = proportions

    # Logit transformation (corrected values avoid 0/inf)
    logit_transformed = np.log(proportions_adj / (1 - proportions_adj))

    unique_groups = np.unique(groups)
    if len(unique_groups) != 2:
        st.error("Currently only supports comparison of 2 groups")
        return None

    group1, group2 = unique_groups
    group1_idx = np.where(groups == group1)[0]
    group2_idx = np.where(groups == group2)[0]

    group1_data = logit_transformed[:, group1_idx]
    group2_data = logit_transformed[:, group2_idx]

    t_stats = []
    p_values = []
    means_group1 = []
    means_group2 = []
    cell_types = df.index.tolist()

    for i in range(len(data)):
        # Welch t-test (equal_var=False) - group variances are not assumed to be equal
        t_stat, p_val = stats.ttest_ind(
            group1_data[i, :], group2_data[i, :], equal_var=False
        )
        t_stats.append(t_stat)
        p_values.append(p_val)
        means_group1.append(np.mean(proportions[i, group1_idx] * 100))
        means_group2.append(np.mean(proportions[i, group2_idx] * 100))

    # Multiple comparison correction
    rejected_holm, p_adjusted_holm, _, _ = multipletests(p_values, method='holm')
    rejected_bh, p_adjusted_bh, _, _ = multipletests(p_values, method='fdr_bh')
    rejected_by, p_adjusted_by, _, _ = multipletests(p_values, method='fdr_by')

    # Compile results into a dataframe
    results = pd.DataFrame({
        'Cell_Type': cell_types,
        f'Mean_{group1}': means_group1,
        f'Mean_{group2}': means_group2,
        't_statistic': t_stats,
        'p_value': p_values,
        'p_adjusted_Holm': p_adjusted_holm,
        'p_adjusted_BH': p_adjusted_bh,
        'p_adjusted_BY': p_adjusted_by
    })

    return results


def analyze_beta_regression(data, groups, df, ref_group=None):
    """Beta regression

    Supports 2+ groups comparison:
    - 2 groups: Single comparison (group2 vs ref_group)
    - 3+ groups: Multiple comparisons (each group vs ref_group) + overall LRT test
    """
    from scipy import stats as scipy_stats

    # Ensure data is treated as a numpy array
    data = np.asarray(data, dtype=float)

    # Calculate column sums and convert to proportions
    column_sums = data.sum(axis=0)
    proportions = data / np.where(column_sums > 0, column_sums, 1)

    # Beta regression requires y in the open interval (0,1). If 0/1 values
    # are present, compress them inward with the Smithson-Verkuilen (2006) correction.
    n_samples = proportions.shape[1]
    has_extreme = np.any((proportions <= 0) | (proportions >= 1))
    if has_extreme and n_samples > 1:
        proportions = (proportions * (n_samples - 1) + 0.5) / n_samples
        st.caption("ℹ Beta regression: detected 0/1 values → applying Smithson-Verkuilen correction (y' = (y(n-1)+0.5)/n)")

    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    if n_groups < 2:
        st.error("At least 2 groups are required")
        return None

    # Set the reference group
    if ref_group is None:
        ref_group = unique_groups[0]
    elif ref_group not in unique_groups:
        st.error(f"Reference group '{ref_group}' is not present in the data")
        return None

    # List of comparison groups (all groups other than the reference group)
    comparison_groups = [g for g in unique_groups if g != ref_group]

    # Prepare data for beta regression
    cell_types_beta = []
    group_values = []
    values = []

    for i in range(len(data)):
        cell_name = df.index[i]
        for j in range(data.shape[1]):
            cell_types_beta.append(cell_name)
            group_values.append(groups[j])
            values.append(proportions[i, j])

    beta_df = pd.DataFrame({
        'CellType': cell_types_beta,
        'Group': group_values,
        'Proportion': values
    })

    # Store the beta regression results
    beta_results = []

    for cell_type in np.unique(cell_types_beta):
        subset = beta_df[beta_df['CellType'] == cell_type].copy()

        # Create dummy variables relative to the reference group
        # Place the reference group first via pd.Categorical
        subset['Group'] = pd.Categorical(subset['Group'], categories=[ref_group] + comparison_groups)
        X = pd.get_dummies(subset['Group'], drop_first=True)
        X = sm.add_constant(X)
        X = np.asarray(X, dtype=float)

        y = np.asarray(subset['Proportion'], dtype=float)

        # Calculate the mean for each group
        mean_values = {}
        for g in unique_groups:
            mean_val = subset[subset['Group'] == g]['Proportion'].mean() * 100
            mean_values[f'Mean_{g}'] = mean_val

        try:
            # Full model (with group)
            model_full = BetaModel(y, X)
            results_full = model_full.fit(disp=False)

            result_row = {
                'Cell_Type': cell_type,
                **mean_values
            }

            # Add the coefficient for each comparison group
            for idx, comp_group in enumerate(comparison_groups):
                coef_idx = idx + 1  # index 0 is the constant
                result_row[f'Estimate_{comp_group}'] = results_full.params[coef_idx]
                result_row[f'Std_Error_{comp_group}'] = results_full.bse[coef_idx]
                result_row[f'z_value_{comp_group}'] = results_full.tvalues[coef_idx]
                result_row[f'p_value_{comp_group}'] = results_full.pvalues[coef_idx]

            # Add an LRT test when there are 3 or more groups
            if n_groups > 2:
                try:
                    # Null model (intercept only)
                    X_null = np.ones((len(y), 1))
                    model_null = BetaModel(y, X_null)
                    results_null = model_null.fit(disp=False)

                    # Likelihood Ratio Test
                    lrt_stat = 2 * (results_full.llf - results_null.llf)
                    lrt_df = n_groups - 1
                    lrt_pvalue = 1 - scipy_stats.chi2.cdf(lrt_stat, lrt_df)

                    result_row['LRT_statistic'] = lrt_stat
                    result_row['LRT_df'] = lrt_df
                    result_row['LRT_p_value'] = lrt_pvalue
                except Exception as e:
                    result_row['LRT_statistic'] = np.nan
                    result_row['LRT_df'] = np.nan
                    result_row['LRT_p_value'] = np.nan

            beta_results.append(result_row)

        except Exception as e:
            st.warning(f"Beta regression failed for {cell_type}: {str(e)}")
            result_row = {
                'Cell_Type': cell_type,
                **{k: np.nan for k in mean_values.keys()}
            }
            for comp_group in comparison_groups:
                result_row[f'Estimate_{comp_group}'] = np.nan
                result_row[f'Std_Error_{comp_group}'] = np.nan
                result_row[f'z_value_{comp_group}'] = np.nan
                result_row[f'p_value_{comp_group}'] = np.nan
            if n_groups > 2:
                result_row['LRT_statistic'] = np.nan
                result_row['LRT_df'] = np.nan
                result_row['LRT_p_value'] = np.nan
            beta_results.append(result_row)

    if beta_results:
        results = pd.DataFrame(beta_results)

        # FDR correction (for each comparison group's p-value)
        for comp_group in comparison_groups:
            p_col = f'p_value_{comp_group}'
            if p_col in results.columns:
                valid_pvalues = results[p_col].dropna()
                if len(valid_pvalues) > 0:
                    _, p_adjusted_bh_valid = multipletests(valid_pvalues, method='fdr_bh')[:2]
                    _, p_adjusted_by_valid = multipletests(valid_pvalues, method='fdr_by')[:2]

                    results[f'p_adjusted_BH_{comp_group}'] = np.nan
                    results[f'p_adjusted_BY_{comp_group}'] = np.nan
                    results.loc[results[p_col].notna(), f'p_adjusted_BH_{comp_group}'] = p_adjusted_bh_valid
                    results.loc[results[p_col].notna(), f'p_adjusted_BY_{comp_group}'] = p_adjusted_by_valid

        # FDR correction for the LRT p-value (when there are 3+ groups)
        if n_groups > 2 and 'LRT_p_value' in results.columns:
            valid_lrt_pvalues = results['LRT_p_value'].dropna()
            if len(valid_lrt_pvalues) > 0:
                _, lrt_adjusted_bh = multipletests(valid_lrt_pvalues, method='fdr_bh')[:2]
                results['LRT_p_adjusted_BH'] = np.nan
                results.loc[results['LRT_p_value'].notna(), 'LRT_p_adjusted_BH'] = lrt_adjusted_bh

        return results

    return None


def analyze_binomial_glm(data, groups, df, ref_group=None, use_robust_se=True, se_type='HC3'):
    """Binomial GLM (logistic regression) with robust standard errors

    Supports 2+ groups comparison:
    - 2 groups: Single comparison (group2 vs ref_group)
    - 3+ groups: Multiple comparisons (each group vs ref_group) + overall LRT test
    """
    # Ensure data is treated as a numpy array
    data = np.asarray(data, dtype=float)

    # Calculate column sums
    column_sums = data.sum(axis=0)

    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    if n_groups < 2:
        st.error("At least 2 groups are required")
        return None

    # Set the reference group
    if ref_group is None:
        ref_group = unique_groups[0]
    elif ref_group not in unique_groups:
        st.error(f"Reference group '{ref_group}' is not present in the data")
        return None

    # List of comparison groups (all groups other than the reference group)
    comparison_groups = [g for g in unique_groups if g != ref_group]

    # Store the results
    binomial_results = []

    for i in range(len(data)):
        cell_name = df.index[i]

        # Prepare count data (ensure numeric type)
        success_counts = np.asarray(data[i, :], dtype=float)
        total_counts = np.asarray(column_sums, dtype=float)
        failure_counts = total_counts - success_counts

        # Build the dataframe
        glm_df = pd.DataFrame({
            'success': success_counts,
            'failure': failure_counts,
            'group': groups
        })

        # Create dummy variables (excluding the reference group)
        group_dummies = pd.get_dummies(glm_df['group'], drop_first=False)
        # Drop the reference group's column
        if ref_group in group_dummies.columns:
            group_dummies = group_dummies.drop(columns=[ref_group])

        # Design matrix (constant + dummy variables)
        X_full = sm.add_constant(group_dummies, has_constant='add')
        X_full = np.asarray(X_full, dtype=float)

        # For the null model (intercept only)
        X_null = np.ones((len(glm_df), 1))

        # Response variable (success/failure count pairs)
        y = np.column_stack([
            np.asarray(glm_df['success'], dtype=float),
            np.asarray(glm_df['failure'], dtype=float)
        ])

        try:
            # Full model (with group effect)
            model_full = GLM(y, X_full, family=Binomial())
            # HC robust SE is obtained via fit(cov_type=...) (get_robustcov_results has
            # versions that fail on GLM, risking a silent fallback)
            if use_robust_se and se_type in ['HC0', 'HC1', 'HC2', 'HC3']:
                try:
                    result_full = model_full.fit(cov_type=se_type)
                except Exception:
                    # fit(cov_type) may be unavailable for GLM in some environments -> fall back to plain fit
                    result_full = model_full.fit()
                    st.warning(f"⚠ {se_type} robust SE could not be applied via fit(cov_type=...). "
                                "Falling back to the standard SE.")
            else:
                result_full = model_full.fit()

            # Null model (intercept only)
            model_null = GLM(y, X_null, family=Binomial())
            result_null = model_null.fit()

            # Overdispersion parameter (for quasi-binomial)
            dispersion = 1.0
            if se_type == 'quasi':
                pearson_chi2 = result_full.pearson_chi2
                df_resid_full = result_full.df_resid
                dispersion = pearson_chi2 / df_resid_full if df_resid_full > 0 else 1.0

            # Overall test (LRT or quasi-likelihood F-test)
            # quasi-binomial does not assume a full likelihood, so a standard LRT is inappropriate
            # -> use an F-test scaling the deviance difference by the dispersion
            lrt_df = n_groups - 1
            if se_type == 'quasi':
                # Quasi-likelihood F-test (McCullagh & Nelder 1989, §9.2.4)
                # F = (D_null - D_full) / (df_null - df_full) / phi
                # degrees of freedom: (df_diff, df_resid_full)
                deviance_diff = result_null.deviance - result_full.deviance
                df_diff = result_null.df_resid - result_full.df_resid
                df_resid_full = result_full.df_resid
                if df_diff > 0 and dispersion > 0:
                    f_stat = (deviance_diff / df_diff) / dispersion
                    p_lrt = 1 - stats.f.cdf(f_stat, df_diff, df_resid_full)
                    lrt_stat = f_stat  # column is named LRT_stat but this is actually the F-statistic
                    lrt_df = df_diff
                    overall_test_label = f'F-test (quasi-likelihood)'
                else:
                    lrt_stat = np.nan
                    p_lrt = np.nan
                    overall_test_label = 'F-test (failed)'
            else:
                # Standard binomial: standard LRT
                lrt_stat = -2 * (result_null.llf - result_full.llf)
                p_lrt = 1 - stats.chi2.cdf(lrt_stat, lrt_df)
                overall_test_label = 'LRT (chi-squared)'

            # Calculate the mean proportion for each group
            mean_props = {}
            for g in unique_groups:
                g_idx = groups == g
                mean_props[g] = (success_counts[g_idx] / total_counts[g_idx]).mean() * 100

            # Store the results for each comparison group
            for j, comp_group in enumerate(comparison_groups):
                coef_idx = j + 1  # index 0 is the intercept

                # Compute the standard error and p-value
                if use_robust_se and se_type in ['HC0', 'HC1', 'HC2', 'HC3']:
                    # result_full has already been made robust via fit(cov_type=...)
                    std_error = result_full.bse[coef_idx]
                    z_value = result_full.tvalues[coef_idx]
                    p_value = result_full.pvalues[coef_idx]
                    se_label = f'Std_Error_{se_type}'
                elif use_robust_se and se_type == 'quasi':
                    # Quasi-binomial: scale SE by sqrt(phi), compute the p-value from a **t-distribution** (df = df_resid)
                    # (more appropriate than normal since quasi-likelihood estimates the dispersion)
                    std_error = result_full.bse[coef_idx] * np.sqrt(dispersion)
                    t_stat = result_full.params[coef_idx] / std_error
                    z_value = t_stat  # stored as z_value for column-name compatibility (actually a t-statistic)
                    df_for_t = float(result_full.df_resid)
                    if df_for_t > 0:
                        p_value = 2 * stats.t.sf(abs(t_stat), df=df_for_t)
                    else:
                        p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))
                    se_label = 'Std_Error_quasi'
                else:
                    std_error = result_full.bse[coef_idx]
                    z_value = result_full.tvalues[coef_idx]
                    p_value = result_full.pvalues[coef_idx]
                    se_label = 'Std_Error'

                # Odds ratio and CI
                # quasi-binomial estimates a dispersion, so the CI also uses a t-distribution (df = df_resid)
                # otherwise normal (z = 1.96) is fine
                estimate = result_full.params[coef_idx]
                odds_ratio = np.exp(estimate)
                if se_type == 'quasi' and result_full.df_resid > 0:
                    crit = stats.t.ppf(0.975, df=result_full.df_resid)
                else:
                    crit = stats.norm.ppf(0.975)
                ci_low = np.exp(estimate - crit * std_error)
                ci_high = np.exp(estimate + crit * std_error)

                result_dict = {
                    'Cell_Type': cell_name,
                    'Comparison': f'{comp_group} vs {ref_group}',
                    f'Mean_{ref_group}': mean_props[ref_group],
                    f'Mean_{comp_group}': mean_props[comp_group],
                    'Estimate_logOR': estimate,
                    'Odds_Ratio': odds_ratio,
                    'OR_CI95_low': ci_low,
                    'OR_CI95_high': ci_high,
                    'z_value': z_value,
                    'p_value': p_value,
                    'LRT_stat': lrt_stat if j == 0 else np.nan,  # overall test statistic (LRT or F)
                    'LRT_df': lrt_df if j == 0 else np.nan,
                    'p_LRT': p_lrt if j == 0 else np.nan,
                    'Overall_test': overall_test_label if j == 0 else '',
                    'converged': result_full.converged
                }
                result_dict[se_label] = std_error

                if se_type == 'quasi':
                    result_dict['dispersion'] = dispersion

                # Add the mean proportion for every group
                for g in unique_groups:
                    if f'Mean_{g}' not in result_dict:
                        result_dict[f'Mean_{g}'] = mean_props[g]

                binomial_results.append(result_dict)

        except Exception as e:
            st.warning(f"Binomial GLM failed for {cell_name}: {str(e)}")
            for comp_group in comparison_groups:
                binomial_results.append({
                    'Cell_Type': cell_name,
                    'Comparison': f'{comp_group} vs {ref_group}',
                    'Estimate_logOR': np.nan,
                    'Odds_Ratio': np.nan,
                    'OR_CI95_low': np.nan,
                    'OR_CI95_high': np.nan,
                    'Std_Error': np.nan,
                    'z_value': np.nan,
                    'p_value': np.nan,
                    'LRT_stat': np.nan,
                    'LRT_df': np.nan,
                    'p_LRT': np.nan,
                    'converged': False
                })

    if binomial_results:
        results = pd.DataFrame(binomial_results)

        # FDR correction (for the individual comparison p-values)
        valid_pvalues = results['p_value'].dropna()
        if len(valid_pvalues) > 0:
            _, p_adjusted_bh_valid = multipletests(valid_pvalues, method='fdr_bh')[:2]
            _, p_adjusted_by_valid = multipletests(valid_pvalues, method='fdr_by')[:2]

            results['p_adjusted_BH'] = np.nan
            results['p_adjusted_BY'] = np.nan
            results.loc[results['p_value'].notna(), 'p_adjusted_BH'] = p_adjusted_bh_valid
            results.loc[results['p_value'].notna(), 'p_adjusted_BY'] = p_adjusted_by_valid

        # FDR correction for the LRT p-value too (one per cell type)
        lrt_pvalues = results[results['p_LRT'].notna()]['p_LRT']
        if len(lrt_pvalues) > 0:
            _, p_lrt_adjusted_valid = multipletests(lrt_pvalues, method='fdr_bh')[:2]
            results['p_LRT_adjusted'] = np.nan
            results.loc[results['p_LRT'].notna(), 'p_LRT_adjusted'] = p_lrt_adjusted_valid

    return results


def test_overdispersion(data, groups, df):
    """
    Simple overdispersion diagnostic (based on group-aware GLM Pearson dispersion)

    Fits a `binomial GLM(success ~ group)` for each cluster and computes the
    Pearson dispersion (Pearson chi-squared / df_resid). Including the group
    effect in the model prevents variance increases driven by group
    differences from being mistaken for overdispersion.

    Dispersion ratio (Pearson dispersion φ) = Pearson χ² / df_resid
    - Close to 1: the binomial distribution is adequate
    - > 1.5: possible overdispersion (consider Beta-binomial or quasi-binomial)
    - > 2.0: clear overdispersion (Beta-binomial recommended)

    ⚠ 1.5 / 2.0 are **empirical rules of thumb**, not fixed theoretical values.
    Also consider sample size, residual plots, and other diagnostics.
    """
    data = np.asarray(data, dtype=float)
    column_sums = data.sum(axis=0)
    proportions = data / np.where(column_sums > 0, column_sums, 1)

    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)

    # group factor → design matrix (intercept + group dummies)
    group_dummies = pd.get_dummies(pd.Series(groups), drop_first=True).values.astype(float)
    X_full = np.column_stack([np.ones(len(groups)), group_dummies]) if n_groups >= 2 else np.ones((len(groups), 1))

    results = []

    for i in range(len(data)):
        cell_name = df.index[i]
        success = data[i, :].astype(float)
        total = column_sums.astype(float)
        failure = np.maximum(total - success, 0)
        mean_prop = (success / np.where(total > 0, total, 1)).mean()

        try:
            y_resp = np.column_stack([success, failure])
            model = GLM(y_resp, X_full, family=Binomial())
            res = model.fit()
            phi = float(res.pearson_chi2 / res.df_resid) if res.df_resid > 0 else np.nan
            df_resid_val = int(res.df_resid)
        except Exception:
            phi = np.nan
            df_resid_val = np.nan

        if np.isnan(phi):
            status = "N/A"
        elif phi > 2.0:
            status = "⚠️ Clear overdispersion"
        elif phi > 1.5:
            status = "⚠️ Possible overdispersion"
        else:
            status = "✅ No issue"

        results.append({
            'Cluster': cell_name,
            'Mean_proportion': mean_prop * 100,
            'Pearson_dispersion_phi': phi,
            'df_resid': df_resid_val,
            'Variance_ratio': phi,  # legacy column name (kept for downstream compatibility)
            'Status': status,
        })

    results_df = pd.DataFrame(results)
    n_overdispersed = int((results_df['Variance_ratio'] > 1.5).sum())
    n_severe = int((results_df['Variance_ratio'] > 2.0).sum())

    return results_df, n_overdispersed, n_severe


def analyze_propeller(data, groups, df, ref_group=None, transform='logit', robust=True, trend=False):
    """
    Propeller method via R (speckle package)
    Supports both 2-group (t-test) and multi-group (ANOVA) comparisons.

    Parameters:
    -----------
    data : array-like
        Cell type count matrix (cell types x samples)
    groups : array-like
        Group labels for each sample
    df : pandas.DataFrame
        Original dataframe with cell type names as index
    ref_group : str, optional
        Reference group for comparison (used for 2-group only)
    transform : str
        Transformation to use: 'asin' or 'logit'
    robust : bool
        Use robust variance estimation (default: True)
    trend : bool
        Account for mean-variance trend (default: False)

    Returns:
    --------
    results : pandas.DataFrame
        Results with statistics for each cell type
    """
    try:
        # Load the R packages
        ro.r('suppressPackageStartupMessages(library(speckle))')
        ro.r('suppressPackageStartupMessages(library(limma))')

        # Ensure data is treated as a numpy array
        data = np.asarray(data, dtype=float)

        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        if n_groups < 2:
            st.error("At least 2 groups are required")
            return None

        # Prepare the data to pass to R
        cell_type_names = df.index.tolist()
        sample_names = [f'Sample_{i}' for i in range(data.shape[1])]

        # Manually pass the count data to R
        data_matrix = ro.r.matrix(ro.FloatVector(data.flatten(order='F')),
                                   nrow=len(cell_type_names),
                                   ncol=len(sample_names))

        # Convert to a data frame
        ro.globalenv['data_matrix'] = data_matrix
        ro.globalenv['cell_type_names'] = ro.StrVector(cell_type_names)
        ro.globalenv['sample_names'] = ro.StrVector(sample_names)
        ro.globalenv['group_vector'] = ro.StrVector(groups.tolist())
        ro.globalenv['transform_type'] = transform
        ro.globalenv['n_groups'] = n_groups
        ro.globalenv['use_robust'] = robust
        ro.globalenv['use_trend'] = trend

        if n_groups == 2:
            # 2-group comparison: use propeller.ttest() (convertDataToList based)
            group1, group2 = unique_groups

            # Set the reference group
            if ref_group is None:
                ref_group = group1
            elif ref_group not in unique_groups:
                st.error(f"Reference group '{ref_group}' is not present in the data")
                return None

            comparison_group = group2 if ref_group == group1 else group1
            ro.globalenv['ref_group'] = ref_group

            ro.r('''
                # Build the count data matrix (cell type x sample)
                # speckle::convertDataToList takes the count/proportion matrix directly and
                # internally returns a list of transformed proportions. No cell-level expansion is needed.
                counts_mat <- as.matrix(data_matrix)
                rownames(counts_mat) <- cell_type_names
                colnames(counts_mat) <- sample_names

                cat("\n=== Propeller (2-group t-test) ===\n")
                cat("Groups:", paste(unique(group_vector), collapse=", "), "\n")
                cat("Reference group:", ref_group, "\n")
                cat("Counts matrix:", nrow(counts_mat), "cell types x", ncol(counts_mat), "samples\n")
            ''')

            # Propeller analysis (convertDataToList -> propeller.ttest)
            try:
                ro.r('''
                    library(speckle)
                    library(limma)

                    # Build a list of transformed proportions from the counts matrix with convertDataToList
                    prop_list <- convertDataToList(
                        x = counts_mat,
                        data.type = "counts",
                        transform = transform_type,
                        scale.fac = colSums(counts_mat)
                    )

                    cat("convertDataToList completed.\n")
                    cat("Returned list elements:", paste(names(prop_list), collapse=", "), "\n")

                    # design matrix: fix the reference group as the first level
                    group_factor <- factor(group_vector,
                        levels = c(ref_group, setdiff(unique(group_vector), ref_group)))
                    design <- model.matrix(~ 0 + group_factor)
                    colnames(design) <- levels(group_factor)

                    # contrast: comparison vs reference
                    comparison_group <- setdiff(levels(group_factor), ref_group)[1]
                    contrast_str <- paste0(comparison_group, " - ", ref_group)
                    contrast_mat <- limma::makeContrasts(contrasts = contrast_str, levels = design)

                    cat("Design matrix columns:", paste(colnames(design), collapse=", "), "\n")
                    cat("Contrast:", contrast_str, "\n")

                    # Call propeller.ttest directly
                    # sort = FALSE preserves the input cell type order (sorted downstream)
                    props <- propeller.ttest(
                        prop.list = prop_list,
                        design = design,
                        contrasts = contrast_mat,
                        robust = use_robust,
                        trend = use_trend,
                        sort = FALSE
                    )

                    cat("Propeller t-test completed!\n")
                    cat("Options - robust:", use_robust, ", trend:", use_trend, "\n")
                    cat("Result columns:", paste(colnames(props), collapse=", "), "\n")
                ''')
            except Exception as e:
                st.error(f"Error while running Propeller: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                raise

            # Retrieve the results (2 groups)
            # propeller.ttest's output does not include BaselineProp.*, so compute the
            # baseline frequency (pooled proportion across all samples) directly from the counts matrix
            ro.r('''
                baseline_freq_vec <- rowSums(counts_mat) / sum(counts_mat)
                # Align to the cell type order of the propeller.ttest output (rownames(props))
                baseline_freq_aligned <- baseline_freq_vec[rownames(props)]

                result_list <- list(
                    cell_types = rownames(props),
                    baseline_prop = as.numeric(baseline_freq_aligned),
                    prop_mean_ctrl = props[[paste0("PropMean.", levels(group_factor)[1])]],
                    prop_mean_tac = props[[paste0("PropMean.", levels(group_factor)[2])]],
                    prop_ratio = props$PropRatio,
                    t_statistics = props$Tstatistic,
                    p_values = props$P.Value,
                    fdr = props$FDR
                )
            ''')

            # Retrieve the results from R
            result_cell_types = list(ro.r('result_list$cell_types'))
            result_baseline_prop = list(ro.r('result_list$baseline_prop'))
            result_prop_mean_ctrl = list(ro.r('result_list$prop_mean_ctrl'))
            result_prop_mean_tac = list(ro.r('result_list$prop_mean_tac'))
            result_prop_ratio = list(ro.r('result_list$prop_ratio'))
            result_t_stats = list(ro.r('result_list$t_statistics'))
            result_p_values = list(ro.r('result_list$p_values'))
            result_fdr = list(ro.r('result_list$fdr'))

            # Organize the results into a DataFrame
            results = pd.DataFrame()
            results['Cell_Type'] = result_cell_types
            results['BaselineProp'] = result_baseline_prop

            if ref_group == group1:
                results[f'Mean_{group1}'] = result_prop_mean_ctrl
                results[f'Mean_{group2}'] = result_prop_mean_tac
            else:
                results[f'Mean_{group1}'] = result_prop_mean_tac
                results[f'Mean_{group2}'] = result_prop_mean_ctrl

            results['Comparison'] = f'{comparison_group} vs {ref_group}'
            results['PropRatio'] = result_prop_ratio
            results['t_statistic'] = result_t_stats
            results['p_value'] = result_p_values
            results['p_adjusted_BH'] = result_fdr

        else:
            # 3 or more groups: use propeller.anova() (F-test, convertDataToList based)
            st.info(f"🔬 {n_groups}-group comparison: using propeller.anova() (F-test)")

            ro.r('''
                # Build the count data matrix
                counts_mat <- as.matrix(data_matrix)
                rownames(counts_mat) <- cell_type_names
                colnames(counts_mat) <- sample_names

                cat("\n=== Propeller ANOVA (multi-group F-test) ===\n")
                cat("Number of groups:", n_groups, "\n")
                cat("Groups:", paste(unique(group_vector), collapse=", "), "\n")
                cat("Counts matrix:", nrow(counts_mat), "cell types x", ncol(counts_mat), "samples\n")
            ''')

            # Propeller ANOVA analysis (convertDataToList -> propeller.anova)
            try:
                ro.r('''
                    library(speckle)
                    library(limma)

                    # Build a list of transformed proportions from the counts matrix with convertDataToList
                    prop_list <- convertDataToList(
                        x = counts_mat,
                        data.type = "counts",
                        transform = transform_type,
                        scale.fac = colSums(counts_mat)
                    )

                    cat("convertDataToList completed.\n")
                    cat("Returned list elements:", paste(names(prop_list), collapse=", "), "\n")

                    # group factor (preserving sample order)
                    group_for_design <- factor(group_vector)

                    # Design matrix (no intercept)
                    design <- model.matrix(~ 0 + group_for_design)
                    colnames(design) <- levels(group_for_design)

                    cat("Sample groups:", paste(group_vector, collapse=", "), "\n")
                    cat("Design matrix:\n")
                    print(design)

                    # Run propeller.anova
                    props_anova <- propeller.anova(
                        prop.list = prop_list,
                        design = design,
                        coef = 1:ncol(design),
                        robust = use_robust,
                        trend = use_trend,
                        sort = TRUE
                    )

                    cat("Propeller ANOVA completed successfully!\n")
                    cat("Options - robust:", use_robust, ", trend:", use_trend, "\n")
                    cat("Result columns:", paste(colnames(props_anova), collapse=", "), "\n")
                ''')
            except Exception as e:
                st.error(f"Error while running Propeller ANOVA: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                raise

            # Retrieve the results (ANOVA)
            ro.r('''
                # Get the PropMean column for each group
                group_levels <- levels(group_for_design)
                prop_means <- list()
                for(g in group_levels) {
                    col_name <- paste0("PropMean.", g)
                    if(col_name %in% colnames(props_anova)) {
                        prop_means[[g]] <- props_anova[[col_name]]
                    }
                }

                result_list <- list(
                    cell_types = rownames(props_anova),
                    f_statistics = props_anova$Fstatistic,
                    p_values = props_anova$P.Value,
                    fdr = props_anova$FDR,
                    group_levels = group_levels,
                    prop_means = prop_means
                )
            ''')

            # Retrieve the results from R
            result_cell_types = list(ro.r('result_list$cell_types'))
            result_f_stats = list(ro.r('result_list$f_statistics'))
            result_p_values = list(ro.r('result_list$p_values'))
            result_fdr = list(ro.r('result_list$fdr'))
            group_levels = list(ro.r('result_list$group_levels'))

            # Organize the results into a DataFrame
            results = pd.DataFrame()
            results['Cell_Type'] = result_cell_types

            # Add the PropMean for each group
            for g in group_levels:
                try:
                    prop_mean = list(ro.r(f'result_list$prop_means${g}'))
                    results[f'Mean_{g}'] = prop_mean
                except:
                    pass

            results['F_statistic'] = result_f_stats
            results['p_value'] = result_p_values
            results['p_adjusted_BH'] = result_fdr

        # Sort by cell type name
        return results.sort_values('Cell_Type').reset_index(drop=True)

    except Exception as e:
        st.error(f"Propeller analysis error: {str(e)}")
        st.info("The speckle package may not be installed. Please run BiocManager::install('speckle') in R.")
        import traceback
        st.code(traceback.format_exc())
        return None


def analyze_beta_binomial(data, groups, df, ref_group=None):
    """Beta-binomial regression via R (VGAM package)

    Supports 2+ groups comparison:
    - 2 groups: Single comparison (group2 vs ref_group)
    - 3+ groups: Multiple comparisons (each group vs ref_group) + overall LRT test
    """
    try:
        # Load the R package
        ro.r('suppressPackageStartupMessages(library(VGAM))')

        # Ensure data is treated as a numpy array
        data = np.asarray(data, dtype=float)

        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        if n_groups < 2:
            st.error("At least 2 groups are required")
            return None

        # Set the reference group
        if ref_group is None:
            ref_group = unique_groups[0]
        elif ref_group not in unique_groups:
            st.error(f"Reference group '{ref_group}' is not present in the data")
            return None

        # List of comparison groups (all groups other than the reference group)
        comparison_groups = [g for g in unique_groups if g != ref_group]

        # Calculate column sums
        column_sums = data.sum(axis=0)

        # Store the results
        bb_results = []

        for i in range(len(data)):
            cell_name = df.index[i]

            # Prepare count data (ensure integer type)
            success_counts = np.asarray(data[i, :], dtype=int)
            total_counts = np.asarray(column_sums, dtype=int)

            # Pass the data to R
            ro.globalenv['success'] = ro.IntVector(success_counts.tolist())
            ro.globalenv['total'] = ro.IntVector(total_counts.tolist())
            ro.globalenv['group'] = ro.StrVector(groups.tolist())
            ro.globalenv['ref_group'] = ref_group
            ro.globalenv['n_groups'] = n_groups
            ro.globalenv['cell_name_r'] = ro.StrVector([str(cell_name)])

            try:
                # Beta-binomial regression (supports 3+ groups)
                ro.r('''
                    # Build the data frame
                    df_r <- data.frame(
                        success = success,
                        total = total,
                        group = factor(group)
                    )

                    # Fix the reference group
                    df_r$group <- relevel(df_r$group, ref = ref_group)

                    # Null model (intercept only) for LRT
                    model_null <- vglm(cbind(success, total - success) ~ 1,
                                      family = betabinomial,
                                      data = df_r)

                    # Full model (with group)
                    model_full <- vglm(cbind(success, total - success) ~ group,
                                      family = betabinomial,
                                      data = df_r)

                    # Wald test results from full model
                    cs <- coef(summary(model_full))

                    # Get the row names of the group coefficients (rows starting with "group")
                    # NOTE: VGAM's coefficient naming depends on the family/version. fallback: also check the group level names
                    group_coef_names <- rownames(cs)[grep("^group", rownames(cs))]
                    if (length(group_coef_names) == 0) {
                        # If there is no ^group prefix, search again by the group factor level names
                        non_ref_levels <- setdiff(levels(df_r$group), levels(df_r$group)[1])
                        for (lv in non_ref_levels) {
                            hit <- grep(lv, rownames(cs), fixed = TRUE)
                            if (length(hit) > 0) group_coef_names <- c(group_coef_names, rownames(cs)[hit])
                        }
                        group_coef_names <- unique(group_coef_names)
                    }
                    n_coefs <- length(group_coef_names)
                    if (n_coefs == 0) {
                        warning(sprintf(
                            "VGAM beta-binomial: no group coefficients detected for cell '%s'. Available coef names: %s",
                            cell_name_r, paste(rownames(cs), collapse = ", ")
                        ))
                    }

                    # Store the coefficient info in a list
                    coef_info <- list()
                    for (j in seq_along(group_coef_names)) {
                        coef_name <- group_coef_names[j]
                        coef_info[[j]] <- list(
                            name = coef_name,
                            est = cs[coef_name, "Estimate"],
                            se = cs[coef_name, "Std. Error"],
                            z = cs[coef_name, "z value"],
                            p = cs[coef_name, "Pr(>|z|)"]
                        )
                    }

                    # Likelihood Ratio Test (LRT) - overall group effect
                    tryCatch({
                        lrt_stat <- 2 * (logLik(model_full) - logLik(model_null))
                        lrt_df <- n_groups - 1  # degrees of freedom
                        p_lrt <- pchisq(lrt_stat, df = lrt_df, lower.tail = FALSE)
                    }, error = function(e) {
                        lrt_stat <- NA
                        lrt_df <- NA
                        p_lrt <- NA
                    })

                    # Extract the overdispersion parameter (rho)
                    # VGAM's Coef():
                    #   - intercept-only model: the "rho" column is included directly on the natural scale
                    #   - with covariates: on the link scale as "(Intercept):k" / "groupX" etc.
                    # -> first try to see if names(Coef()) contains "rho"; if not, infer rho's
                    #   link function from family@blurb and apply the inverse link to
                    #   (Intercept):2 (rho's linear predictor).
                    rho <- NA_real_
                    tryCatch({
                        coef_nat <- Coef(model_full)
                        rho_idx <- grep("rho", names(coef_nat), ignore.case = TRUE)
                        if (length(rho_idx) > 0) {
                            # Path A: Coef() returns rho on the natural scale
                            rho <- as.numeric(coef_nat[rho_idx[1]])
                        } else {
                            # Path B: linear predictor scale -> infer the link from blurb
                            blurb_text <- paste(model_full@family@blurb, collapse = " ")
                            coefs_lp <- coef(model_full)
                            # rho's linear predictor is (Intercept):2 (the 2nd equation for the M=2 family)
                            rho_lp_idx <- grep("(Intercept):2", names(coefs_lp), fixed = TRUE)
                            if (length(rho_lp_idx) == 0 && length(coefs_lp) >= 2) {
                                rho_lp_idx <- 2  # fallback
                            }
                            if (length(rho_lp_idx) > 0) {
                                rho_lp <- as.numeric(coefs_lp[rho_lp_idx[1]])
                                # blurb example: "logitlink(rho)" or "logelink(rho)" or "loge(rho)"
                                # Extract the link associated with rho
                                rho_section <- sub(".*?(\\\\S+)\\\\(rho\\\\).*", "\\\\1", blurb_text)
                                if (grepl("logit", rho_section, ignore.case = TRUE)) {
                                    rho <- plogis(rho_lp)
                                } else if (grepl("loge|^log\\\\b", rho_section, ignore.case = TRUE)) {
                                    rho <- exp(rho_lp)
                                } else if (grepl("cloglog", rho_section, ignore.case = TRUE)) {
                                    rho <- 1 - exp(-exp(rho_lp))
                                } else {
                                    # link unknown: keep as is (for debugging)
                                    rho <- as.numeric(rho_lp)
                                }
                            }
                        }
                    }, error = function(e) {
                        rho <- NA_real_
                    })

                    # Calculate the mean proportion for each group
                    group_levels <- levels(df_r$group)
                    mean_props <- sapply(group_levels, function(g) {
                        idx <- df_r$group == g
                        mean(df_r$success[idx] / df_r$total[idx]) * 100
                    })
                    names(mean_props) <- group_levels
                ''')

                # Retrieve the results from R
                lrt_stat = float(ro.r('as.numeric(lrt_stat)')[0])
                lrt_df = int(ro.r('as.numeric(lrt_df)')[0])
                p_lrt = float(ro.r('as.numeric(p_lrt)')[0])
                rho_est = float(ro.r('as.numeric(rho)')[0])
                # Notify the user if the automatic extraction of the overdispersion parameter rho failed (e.g. coefficient name mismatch)
                # The coefficient estimation itself succeeded so the results are still shown, but rho cannot be interpreted
                if np.isnan(rho_est):
                    st.warning(
                        f"⚠ Beta-binomial: automatic extraction of the overdispersion parameter rho failed for {cell_name} "
                        "(possible VGAM coefficient name mismatch). Coefficient p-values are still usable, but rho cannot be interpreted."
                    )

                # Retrieve the mean proportion for each group
                mean_props_r = dict(zip(
                    list(ro.r('names(mean_props)')),
                    list(ro.r('as.numeric(mean_props)'))
                ))

                # Retrieve the coefficient info
                n_coefs = int(ro.r('n_coefs')[0])
                if n_coefs == 0:
                    # In addition to the R-side warning, also surface this explicitly in the Streamlit UI
                    available_coefs = list(ro.r('rownames(cs)'))
                    st.warning(
                        f"⚠ Beta-binomial ({cell_name}): could not detect a group coefficient among VGAM's coefficient rows."
                        f" Available row names: {', '.join(available_coefs)}."
                        " Only the fitted values will be stored in the results (Wald p-values etc. will be NaN)."
                    )

                for j in range(n_coefs):
                    coef_name = str(ro.r(f'coef_info[[{j+1}]]$name')[0])
                    estimate = float(ro.r(f'as.numeric(coef_info[[{j+1}]]$est)')[0])
                    std_error = float(ro.r(f'as.numeric(coef_info[[{j+1}]]$se)')[0])
                    z_wald = float(ro.r(f'as.numeric(coef_info[[{j+1}]]$z)')[0])
                    p_wald = float(ro.r(f'as.numeric(coef_info[[{j+1}]]$p)')[0])

                    # Extract the comparison group name (e.g. "groupTAC1W" -> "TAC1W")
                    comp_group = coef_name.replace('group', '')
                    comparison_name = f'{comp_group} vs {ref_group}'

                    odds_ratio = np.exp(estimate)

                    result_dict = {
                        'Cell_Type': cell_name,
                        'Comparison': comparison_name,
                        f'Mean_{ref_group}': mean_props_r.get(ref_group, np.nan),
                        f'Mean_{comp_group}': mean_props_r.get(comp_group, np.nan),
                        'Estimate_logOR': estimate,
                        'Odds_Ratio': odds_ratio,
                        'Std_Error': std_error,
                        'z_wald': z_wald,
                        'p_value_Wald': p_wald,
                        'LRT_stat': lrt_stat if j == 0 else np.nan,  # LRT is stored only on the first row
                        'LRT_df': lrt_df if j == 0 else np.nan,
                        'p_value_LRT': p_lrt if j == 0 else np.nan,
                        'rho': rho_est
                    }

                    # Add the mean proportion for every group
                    for g in unique_groups:
                        if f'Mean_{g}' not in result_dict:
                            result_dict[f'Mean_{g}'] = mean_props_r.get(g, np.nan)

                    bb_results.append(result_dict)

            except Exception as e:
                st.warning(f"Beta-binomial regression failed for {cell_name}: {str(e)}")
                for comp_group in comparison_groups:
                    bb_results.append({
                        'Cell_Type': cell_name,
                        'Comparison': f'{comp_group} vs {ref_group}',
                        'Estimate_logOR': np.nan,
                        'Odds_Ratio': np.nan,
                        'Std_Error': np.nan,
                        'z_wald': np.nan,
                        'p_value_Wald': np.nan,
                        'LRT_stat': np.nan,
                        'LRT_df': np.nan,
                        'p_value_LRT': np.nan,
                        'rho': np.nan
                    })

        if bb_results:
            results = pd.DataFrame(bb_results)

            # FDR correction - Wald test (individual comparisons)
            valid_pvalues_wald = results['p_value_Wald'].dropna()
            if len(valid_pvalues_wald) > 0:
                _, p_adjusted_bh_wald = multipletests(valid_pvalues_wald, method='fdr_bh')[:2]
                _, p_adjusted_by_wald = multipletests(valid_pvalues_wald, method='fdr_by')[:2]

                results['p_adjusted_BH_Wald'] = np.nan
                results['p_adjusted_BY_Wald'] = np.nan
                results.loc[results['p_value_Wald'].notna(), 'p_adjusted_BH_Wald'] = p_adjusted_bh_wald
                results.loc[results['p_value_Wald'].notna(), 'p_adjusted_BY_Wald'] = p_adjusted_by_wald

            # FDR correction - LRT (overall test, one per cell type)
            valid_pvalues_lrt = results[results['p_value_LRT'].notna()]['p_value_LRT']
            if len(valid_pvalues_lrt) > 0:
                _, p_adjusted_bh_lrt = multipletests(valid_pvalues_lrt, method='fdr_bh')[:2]

                results['p_adjusted_BH_LRT'] = np.nan
                results.loc[results['p_value_LRT'].notna(), 'p_adjusted_BH_LRT'] = p_adjusted_bh_lrt

        return results

    except Exception as e:
        st.error(f"Beta-binomial regression error: {str(e)}")
        st.info("The VGAM package may not be installed. Please run install.packages('VGAM') in R.")
        return None


def analyze_dirichlet_regression(data, groups, df, ref_group=None):
    """Dirichlet regression via R DirichletReg::DirichReg.

    NOTE: This is **Dirichlet regression** (Y_i ~ Dirichlet(α_i)) operating on
    proportions, NOT Dirichlet-multinomial regression. The total cell count N
    is used to compute proportions but does NOT enter the model as sampling
    precision. For N-aware inference on a single population, use Beta-binomial
    (which is the K=2 marginal of true DM regression). For Bayesian DM with
    reference cell type, see scCODA (METIS scRNA-seq tab).

    Characteristics:
    - Multivariate joint model on K-dim simplex (sum-to-1 constraint)
    - Captures negative correlation among populations (compensation)
    - Returns omnibus LRT + per-population coefficients
    - Effects are interpreted as relative composition changes
    - Useful for joint compositional modeling, but small-n inference can be
      unstable when the number of populations is large. Unlike Propeller,
      Dirichlet regression does NOT do empirical-Bayes variance shrinkage
      across populations. Check convergence and sensitivity to zero
      replacement / 0-1 clipping.

    Parameters
    ----------
    data : np.ndarray
        Counts matrix (populations × samples) — used only to compute proportions
    groups : array-like
        Group labels for each sample
    df : pd.DataFrame
        Original DataFrame (for index = population names)
    ref_group : str
        Reference group name

    Returns
    -------
    pd.DataFrame with per-population estimates + omnibus LRT
    """
    try:
        ro.r('suppressPackageStartupMessages(library(DirichletReg))')

        data = np.asarray(data, dtype=float)
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        if n_groups < 2:
            st.error("At least 2 groups are required")
            return None
        if data.shape[0] < 2:
            st.error("Dirichlet regression requires at least 2 populations")
            return None

        if ref_group is None:
            ref_group = unique_groups[0]
        elif ref_group not in unique_groups:
            st.error(f"Reference group '{ref_group}' is not present in the data")
            return None

        comparison_groups = [g for g in unique_groups if g != ref_group]

        # data: populations x samples -> transpose to samples x populations
        counts_t = data.T  # samples × populations
        column_sums = data.sum(axis=0)  # per-sample total

        # Proportion matrix (sum=1)
        proportions = counts_t / counts_t.sum(axis=1, keepdims=True)

        # Nudge 0/1 slightly apart (also handled inside DR_data, but do it defensively too)
        eps = 1e-6
        proportions = np.clip(proportions, eps, 1 - eps)
        proportions = proportions / proportions.sum(axis=1, keepdims=True)

        population_names = list(df.index)

        # Pass to R
        # Pass the matrix via rpy2
        from rpy2.robjects import numpy2ri
        numpy2ri.activate()
        ro.globalenv['Y_mat'] = ro.r.matrix(
            ro.FloatVector(proportions.flatten()),
            nrow=proportions.shape[0], ncol=proportions.shape[1],
            byrow=True
        )
        numpy2ri.deactivate()
        ro.globalenv['pop_names'] = ro.StrVector(population_names)
        ro.globalenv['group'] = ro.StrVector(list(groups))
        ro.globalenv['ref_group'] = ref_group
        ro.globalenv['n_samples'] = proportions.shape[0]

        ro.r('''
            colnames(Y_mat) <- pop_names
            rownames(Y_mat) <- as.character(seq_len(n_samples))

            df_r <- data.frame(group = factor(group))
            df_r$group <- relevel(df_r$group, ref = ref_group)

            Y_dr <- DR_data(Y_mat)

            # "common" parameterization: an independent (Intercept) and group coef for each population
            # (converges more easily and is easier to interpret than "alternative").
            # On convergence failure, raise iterlim, and if that still fails, fall back to the "alternative" parameterization
            ctrl  <- list(iterlim = 500,  reltol = 1e-6)
            ctrl2 <- list(iterlim = 2000, reltol = 1e-5)

            fit_full   <- NULL
            fit_null   <- NULL
            used_model <- "common"
            err_log    <- character(0)

            # NOTE: DirichletReg::summary() treats convergence != 0 as an unconditional error, but
            # the following codes from the internal optimizer (maxLik / nlm) are benign convergence:
            #   1 = relative gradient close to zero (gtol)
            #   2 = successive iterates within tolerance (xtol)
            #   8 = successive function values within reltol (DirichletReg-specific)
            # -> accept these; 4 (max iter) and 3 (step failed) are treated as failures.
            accept_codes <- c(0L, 1L, 2L, 8L)

            # Step 1: common + standard ctrl
            ok <- FALSE
            tryCatch({
                f_n <- DirichReg(Y_dr ~ 1,     data = df_r, model = "common", control = ctrl)
                f_f <- DirichReg(Y_dr ~ group, data = df_r, model = "common", control = ctrl)
                conv_f <- as.integer(f_f$optimization$convergence)
                conv_n <- as.integer(f_n$optimization$convergence)
                if (conv_f %in% accept_codes && conv_n %in% accept_codes) {
                    fit_null <- f_n; fit_full <- f_f; ok <- TRUE
                } else {
                    err_log[[1]] <<- sprintf("common(default): convergence code full=%d null=%d", conv_f, conv_n)
                }
            }, error = function(e) {
                err_log[[1]] <<- sprintf("common(default): %s", conditionMessage(e))
            })

            # Step 2: common + larger iterlim
            if (!ok) {
                tryCatch({
                    f_n <- DirichReg(Y_dr ~ 1,     data = df_r, model = "common", control = ctrl2)
                    f_f <- DirichReg(Y_dr ~ group, data = df_r, model = "common", control = ctrl2)
                    conv_f <- as.integer(f_f$optimization$convergence)
                    conv_n <- as.integer(f_n$optimization$convergence)
                    if (conv_f %in% accept_codes && conv_n %in% accept_codes) {
                        fit_null <- f_n; fit_full <- f_f; ok <- TRUE
                    } else {
                        err_log[[2]] <<- sprintf("common(iterlim=2000): convergence code full=%d null=%d", conv_f, conv_n)
                    }
                }, error = function(e) {
                    err_log[[2]] <<- sprintf("common(iterlim=2000): %s", conditionMessage(e))
                })
            }

            # Step 3: fall back to the alternative parameterization (μ + φ separation)
            if (!ok) {
                tryCatch({
                    f_n <- DirichReg(Y_dr ~ 1     | 1, data = df_r, model = "alternative", control = ctrl2)
                    f_f <- DirichReg(Y_dr ~ group | 1, data = df_r, model = "alternative", control = ctrl2)
                    conv_f <- as.integer(f_f$optimization$convergence)
                    conv_n <- as.integer(f_n$optimization$convergence)
                    if (conv_f %in% accept_codes && conv_n %in% accept_codes) {
                        fit_null <- f_n; fit_full <- f_f; ok <- TRUE
                        used_model <- "alternative"
                    } else {
                        err_log[[3]] <<- sprintf("alternative: convergence code full=%d null=%d", conv_f, conv_n)
                    }
                }, error = function(e) {
                    err_log[[3]] <<- sprintf("alternative: %s", conditionMessage(e))
                })
            }

            if (!ok) {
                stop(sprintf("DirichReg failed in all configurations: %s",
                             paste(err_log, collapse = " | ")))
            }

            # Omnibus LRT
            # DirichletReg::anova output columns: Deviance, N. par, Difference, df, Pr(>Chi)
            # The LRT statistic is the "Difference" column, degrees of freedom is the lowercase "df"
            anova_res <- anova(fit_null, fit_full)
            lrt_stat_omnibus <- as.numeric(anova_res$"Difference"[2])
            lrt_df_omnibus   <- as.numeric(anova_res$"df"[2])
            p_lrt_omnibus    <- as.numeric(anova_res$"Pr(>Chi)"[2])
            # Guard NA / NULL with 0
            if (length(lrt_stat_omnibus) == 0 || is.na(lrt_stat_omnibus)) lrt_stat_omnibus <- NA_real_
            if (length(lrt_df_omnibus) == 0 || is.na(lrt_df_omnibus)) lrt_df_omnibus <- NA_real_
            if (length(p_lrt_omnibus) == 0 || is.na(p_lrt_omnibus)) p_lrt_omnibus <- NA_real_

            # summary(fit_full) throws an error unconditionally when convergence != 0, so
            # build coef.mat directly from the coefficient vector and SE
            # (this way the coefficients are still usable even for code 8 = stopped within reltol)
            est_vec <- as.numeric(fit_full$coefficients)
            se_vec  <- as.numeric(fit_full$se)
            if (length(se_vec) != length(est_vec)) {
                # If SE is NA / NULL: fill with NA so downstream p_value becomes NA
                se_vec <- rep(NA_real_, length(est_vec))
            }
            z_vec <- est_vec / se_vec
            p_vec <- 2 * pnorm(-abs(z_vec))
            coef_mat <- cbind(Estimate = est_vec, "Std. Error" = se_vec,
                              "z value" = z_vec, "Pr(>|z|)" = p_vec)
            rownames(coef_mat) <- names(fit_full$coefficients)

            # Structure of coef.mat under the "common" parameterization:
            # each population's (Intercept) and groupX coefficients appear in sequence (n_pop x (1 + n_group_lvls))
            # rownames are ordered by population as "(Intercept)", "groupX", "(Intercept)", "groupX", ...
            n_pop <- length(pop_names)
            n_group_lvls <- nlevels(df_r$group) - 1  # number of comparison groups
            coef_per_pop <- 1 + n_group_lvls  # (Intercept) + each group coef

            # Mean proportion for each group
            group_levels <- levels(df_r$group)
            mean_props_per_pop <- list()
            for (p_idx in seq_along(pop_names)) {
                p_name <- pop_names[p_idx]
                mp <- sapply(group_levels, function(g) {
                    idx <- df_r$group == g
                    mean(Y_mat[idx, p_idx]) * 100
                })
                names(mp) <- group_levels
                mean_props_per_pop[[p_name]] <- mp
            }
        ''')

        def _r_scalar(name, default=np.nan, as_int=False):
            try:
                v = ro.r(name)
                if len(v) == 0:
                    return default
                val = float(v[0])
                if np.isnan(val):
                    return default
                return int(val) if as_int else val
            except Exception:
                return default

        lrt_stat = _r_scalar('lrt_stat_omnibus')
        lrt_df = _r_scalar('lrt_df_omnibus', as_int=True)
        p_lrt = _r_scalar('p_lrt_omnibus')

        # Which parameterization actually fit?
        used_model = str(ro.r('used_model')[0])

        coef_mat = ro.r('coef_mat')
        col_names = list(ro.r('colnames(coef_mat)'))
        n_pop = int(ro.r('n_pop')[0])
        coef_per_pop = int(ro.r('coef_per_pop')[0])

        n_rows_coef = n_pop * coef_per_pop
        n_cols_coef = len(col_names)
        coef_arr = np.array(coef_mat).reshape(n_rows_coef, n_cols_coef)

        # Per-population coefficient block (only valid under the common parameterization)
        # block i (population p_idx): rows [p_idx*coef_per_pop : (p_idx+1)*coef_per_pop]
        # row 0 = (Intercept), row 1+ = group coefficients in factor level order
        # Under the alternative parameterization the coefficient meaning and ordering follow
        # a μ + φ structure, so this block logic cannot be applied and per-population coefficients are not reported.
        group_levels_r = list(ro.r('group_levels'))
        comp_groups_ordered = [g for g in group_levels_r if g != ref_group]

        per_pop_coefs_valid = (used_model == "common")
        if not per_pop_coefs_valid:
            st.warning(
                "⚠ DirichReg: the 'common' parameterization did not converge and fell back to the "
                "'alternative' parameterization. The omnibus LRT (common to all populations) and mean "
                "proportions are still shown, but **per-population coefficients are not shown** "
                "(under 'alternative' the coefficient structure changes to a μ + φ separation, and the "
                "block-extraction logic for 'common' would assign coefficients to the wrong population)."
            )

        dm_results = []
        for p_idx, p_name in enumerate(population_names):
            # In a context where numpy2ri is active, list elements also become ndarrays and
            # lose .names. Extract names and values separately on the R side and assemble the dict.
            mp_names = list(ro.r(f'names(mean_props_per_pop[["{p_name}"]])'))
            mp_values = list(ro.r(f'as.numeric(mean_props_per_pop[["{p_name}"]])'))
            mean_props = dict(zip(mp_names, [float(v) for v in mp_values]))
            block_start = p_idx * coef_per_pop

            for cg_idx, cg in enumerate(comp_groups_ordered):
                if per_pop_coefs_valid:
                    row_idx = block_start + 1 + cg_idx  # +1 to skip (Intercept)
                    if row_idx >= n_rows_coef:
                        estimate = std_err = z_val = p_val = np.nan
                    else:
                        estimate = float(coef_arr[row_idx, 0])
                        std_err = float(coef_arr[row_idx, 1]) if n_cols_coef > 1 else np.nan
                        z_val = float(coef_arr[row_idx, 2]) if n_cols_coef > 2 else np.nan
                        p_val = float(coef_arr[row_idx, 3]) if n_cols_coef > 3 else np.nan
                else:
                    # alternative fallback: per-population coefficients are not reliable, so use NA
                    estimate = std_err = z_val = p_val = np.nan

                # The omnibus LRT is recorded only for the first (population, comparison) pair
                is_first = (p_idx == 0 and cg == comp_groups_ordered[0])
                result_dict = {
                    'Cell_Type': p_name,
                    'Comparison': f'{cg} vs {ref_group}',
                    f'Mean_{ref_group}': mean_props.get(ref_group, np.nan),
                    f'Mean_{cg}': mean_props.get(cg, np.nan),
                    'Dirichlet_Estimate': estimate,
                    'Dirichlet_Std_Error': std_err,
                    'Dirichlet_z': z_val,
                    'p_value_Dirichlet': p_val,
                    'LRT_stat_omnibus': lrt_stat if is_first else np.nan,
                    'LRT_df_omnibus': lrt_df if is_first else np.nan,
                    'p_value_LRT_omnibus': p_lrt if is_first else np.nan,
                    'Dirichlet_parameterization': used_model,
                }
                # Mean proportion for every group
                for g in unique_groups:
                    if f'Mean_{g}' not in result_dict:
                        result_dict[f'Mean_{g}'] = mean_props.get(g, np.nan)

                dm_results.append(result_dict)

        if dm_results:
            results = pd.DataFrame(dm_results)
            valid = results['p_value_Dirichlet'].dropna()
            if len(valid) > 0:
                _, p_bh = multipletests(valid, method='fdr_bh')[:2]
                results['p_adjusted_BH_Dirichlet'] = np.nan
                results.loc[results['p_value_Dirichlet'].notna(), 'p_adjusted_BH_Dirichlet'] = p_bh

        return results

    except Exception as e:
        st.error(f"Dirichlet regression error: {str(e)}")
        st.info("The R DirichletReg package is required. Please run install.packages('DirichletReg') in R.")
        return None


def main():
    st.title('Ratio/composition comparison')
    st.caption(
        '🧬 Group comparisons of scRNA-seq cluster proportions, FACS gated subset '
        'frequencies, and other compositional count data.'
    )

    # Analysis method selection
    st.markdown("### 🧮 Analysis Method")
    analysis_method = st.radio(
        "Select analysis method:",
        ["Logit-transformed t-test",
         "Beta regression",
         "Binomial GLM",
         "Beta-binomial regression",
         "Dirichlet regression",
         "Propeller (arcsin)",
         "Propeller (logit)"],
        index=3,  # default is Beta-binomial regression
        help="""
        **Logit-transformed t-test:** ⚠️ Simple method
        - Data: proportion data (0-1)
        - Method: logit transformation + t-test
        - Limitation: does not use the total cell count N, so it loses sampling
                precision information, and needs handling for 0/1 values
        - Roughly equivalent to Beta regression, but power tends to be somewhat lower
        - Support: mainly 2-group comparisons (LM/ANOVA on logit proportions can
                handle multiple groups, but this is not the recommended path)

        **Beta regression:** ✅ A strong standard choice for proportion-only data (Ferrari & Cribari-Neto 2004)
        - Data: proportion data (0-1) treated as a continuous variable
        - Method: continuous proportion regression via the Beta distribution
                (parameterized by mean and precision separately)
        - Characteristics:
            - A practical choice for proportion-only data (no N)
            - More flexible than Logit-t, treating the mean and the precision
              parameter φ separately (this "robust" is not about outlier-robust
              regression)
            - Appropriate for 2-group comparison of a single cluster
        - Note:
            - Has a precision parameter φ, but **does not directly model the
              sampling precision that comes from the binomial denominator N**
              -> with counts + N, Beta-binomial / Quasi-binomial make better use
              of the N information
            - Requires a zero-one inflated extension if 0/1 values are present
        - Support: ✅ also handles 3+ groups (LRT/Wald)

        **Binomial GLM:** ⚠️ Caution
        - Data: counts + totals (success/failure)
        - Method: logistic regression on the binomial distribution
        - Caution: **anti-conservative under overdispersion** (increased false positives)
        - Recommendation: prefer Quasi-binomial or Beta-binomial
        - Support: ✅ also handles 3+ groups
                - standard binomial -> LRT (chi-squared)
                - Quasi-binomial -> quasi-likelihood **F-test** (LRT not valid)

        **Quasi-binomial (an SE option for Binomial GLM):** ✅ Standard correction for overdispersion
        - Estimates an overdispersion parameter φ and scales the SE by sqrt(φ)
        - **Multi-group comparisons use an F-test (or Wald), not LRT**
          (quasi-likelihood is not a full likelihood, so LRT is invalid)
        - When total cell counts vary widely, rare populations are common, or
          likelihood-based inference is needed, prefer Beta-binomial

        **Beta-binomial regression:** ✅ Recommended
        - Data: requires count data
        - Method: Beta-binomial distribution (adds an overdispersion layer to the binomial)
        - Characteristics: explicitly models between-sample overdispersion, uses N as sampling precision
        - Support: ✅ also handles 3+ groups (LRT)
        - Requires: R VGAM

        **Dirichlet regression:** ✅ For joint analysis of multiple populations (compositional)
        - Data: counts or proportions (converted to proportions internally)
        - Method: jointly models all populations on the K-dimensional simplex
                Y_i ~ Dirichlet(α_i), explicitly handling the sum-to-1 constraint
        - Characteristics: treats compensation (one population up -> another down) as a correlation structure
        - Output: omnibus LRT (overall test) + per-population coefficients
        - Recommendation: **when you want to jointly evaluate the overall
          composition across multiple populations**. Useful for omnibus
          exploration even with small samples, but note that convergence,
          overfitting, and the effect of zero replacement become more of an
          issue as the number of populations grows. Unlike Propeller, it does
          NOT perform variance shrinkage across cell types.
        - Requires: R DirichletReg

        ⚠ **Dirichlet regression and Dirichlet-multinomial (DM) regression are not the same thing**:
        - **Dirichlet regression** (this implementation): a model on proportions, does not directly model N
        - **Dirichlet-multinomial regression** (true DM): counts y_i ~ DM(N_i, α_i),
          uses N as sampling precision
        - True DM is possible via R's MGLM::MGLMreg(dist="DM"), but is considered advanced due to convergence issues
        - If **N-aware inference** is needed:
          - single population: Beta-binomial (the K=2 marginal of DM)
          - Bayesian DM: scCODA (METIS scRNA-seq tab) - sparsity prior + reference cell type
          - outliers / group-specific variability: sccomp

        **Propeller (arcsin / logit):** ✅ The recommended method for **multiple clusters**
        - Data: input is counts, but internally it **computes per-sample
                  proportions** and analyzes the arcsin-square-root (or logit)
                  **transformed proportions**
        - Method: moderated t/F test on the transformed proportions via
                **limma's empirical Bayes** (this is **not** a count-likelihood
                model; Phipson et al. 2022)
        - Characteristics: **shares variance information across all cell types**
          -> stable with small samples, robust to outliers
        - Support: ✅ 2 groups (moderated t-test) & 3+ groups (moderated F-test/ANOVA)
        - Recommendation: arcsin -> n >= 10/group, logit -> small n (3-5/group)
        - Requires: R speckle

        ⚠ Not particularly recommended for a **single cluster**:
            - The essence of empirical-Bayes shrinkage is "sharing variance
              across multiple cell types"
            - With a single cluster there is only one shrinkage target, so the
              benefit is limited
            - For a single cluster, prefer **Beta regression** (proportions
              only) or **Beta-binomial** (counts)

        💡 **compositional analysis (Bayesian)**:
            scCODA (METIS's "scRNA-seq" section, Bayesian hierarchical DM)
        """
    )

    # Propeller options (sidebar)
    if "Propeller" in analysis_method:
        st.markdown("---")
        st.markdown("#### Propeller Options")

        propeller_robust = st.checkbox(
            "Robust variance estimation",
            value=True,
            help="Use robust variance estimation (robust to outliers). Default: ON"
        )

        propeller_trend = st.checkbox(
            "Mean-variance trend",
            value=False,
            help="Account for the trend between the mean and the variance. Default: OFF"
        )

        st.markdown("---")
        st.markdown("""
        **📖 Guide for choosing arcsin vs logit:**

        | Sample size | Recommended |
        |--------------|------|
        | n=3-5/group | **logit** |
        | n>=10/group | **arcsin** |
        | Outliers present | **arcsin** |
        | Rare cell type | **logit** |

        *Phipson et al., Bioinformatics 2022*
        """)
    else:
        propeller_robust = True
        propeller_trend = False

    # Method selection guide (collapsible expander)
    with st.expander("📌 Method selection guide (click to expand)", expanded=False):
        st.markdown("""
    📖 **Terminology**:
    - **Count (y)**: the number of cells/events for the cluster of interest (e.g. 452 cells in cluster A)
    - **N**: the total for that whole sample (the denominator, e.g. 1500 cells in the same sample)
    - **Count + N**: a format where the pair (y, N) is available
      - **Binomial GLM / Beta-binomial**: incorporates y and N **into the likelihood** (full likelihood)
      - **Quasi-binomial**: not a full likelihood; a quasi-likelihood that corrects
        the binomial variance structure Var(y)=φNp(1-p) with an overdispersion φ
        (R's quasi family returns AIC as NA)
    - **Proportions only**: a format with only the fraction `p = y/N`, without N
      -> continuous proportion models such as Beta regression / Logit-t / Dirichlet regression

    **Single cluster (1 proportion) x 2-group comparison:**

    | Method | Assessment | Notes |
    |------|------|------|
    | Beta regression | ✅ A strong standard choice for proportion-only data | Practical for single-proportion data without N. If N is available, prefer Beta-binomial etc. (Ferrari & Cribari-Neto 2004) |
    | Logit-t (Welch) | ⚠️ Simple method | 0/1 correction required. Simpler than Beta regression |
    | Binomial GLM | ⚠️ Caution | Count+N. Anti-conservative under overdispersion |
    | **Quasi-binomial / Beta-binomial** | ✅ **Recommended** | First choice when count+N is available. Beta-binomial incorporates N and overdispersion into the likelihood / Quasi-binomial corrects the variance structure (not a full likelihood) |
    | Propeller | △ Not generally recommended for a single cluster | Empirical-Bayes shrinkage assumes variance sharing across multiple clusters. For a single cluster, prefer Beta regression / Beta-binomial |

    💡 **On the sum-to-1 constraint (compositionality)**:
    Because cluster proportions are constrained to sum to 1 within each sample,
    clusters are not mathematically independent, and an increase in one
    cluster's proportion can arise not only from **that cluster's own relative
    increase** but also from **a relative decrease in other clusters**.

    ⚠️ **Limits of absolute abundance**: composition data can, in principle,
    only tell you about **relative proportion changes**. Whether the "absolute
    cell count / total cell count / tissue weight" increased cannot be
    determined without **external information** such as spike-ins, FACS
    absolute counts, or total cell yield (this is true whether you use
    per-cluster tests or a joint compositional model).

    - **Per-cluster independent tests** (Beta / Logit-t / Binomial GLM / Beta-binomial / Propeller):
      test each cluster individually as a 1-vs-rest proportion.
      Useful for exploring "which cluster's proportion changed between groups."
      However, because they do not jointly model the sum-to-1 constraint, an
      increase in one cluster's relative proportion cannot, on its own, be
      attributed to "that cluster's own increase" versus "a reflection of a
      decrease in other clusters."
      p-values across clusters may be correlated, but BH correction
      **guarantees FDR control under independence or PRDS (positive
      regression dependency)** (Benjamini & Yekutieli 2001), and is widely
      accepted in practice as an approximate correction. For conservative
      control under an arbitrary dependence structure, **BY correction** is an alternative

    - **Joint compositional model** (Dirichlet / scCODA / sccomp):
      jointly models the composition of multiple clusters and explicitly
      handles the sum-to-1 constraint. Incorporates compensation into the
      model as a correlation/constraint

    **Multiple clusters (independent test per cluster + multiple-testing correction):**

    | Method | Assessment | Notes |
    |------|------|------|
    | Beta regression | ⚠️ OK for proportions only | Independent per cluster + BH. Does not use N (only the precision φ) |
    | Logit-t (Welch) | ⚠️ Simple method | Independent per cluster + BH. Does not use N, slightly lower power (note: only handles 2-group comparisons; use another method for 3+ groups) |
    | Binomial GLM | ⚠️ Caution | Independent per cluster + BH. Anti-conservative under overdispersion |
    | Beta-binomial | ✅ Recommended | Independent per cluster + BH. Models overdispersion on a likelihood basis |
    | **Propeller** | ✅ **Recommended** | Analyzes the transformed proportions of each cluster under the same design, **sharing variance information across clusters via limma's empirical Bayes** -> stable with small samples (not a joint likelihood model) |

    **Multiple clusters (a compositional joint model that explicitly models the sum-to-1 constraint):**

    | Method | Assessment | Notes |
    |------|------|------|
    | **Dirichlet regression** | ○ | Joint model on proportions. Does not use N as sampling precision (this implementation) |
    | Dirichlet-multinomial regression (true DM) | ○-◎ | Count-based joint model. Implementable via MGLM etc., but watch for convergence |
    | **scCODA** (METIS scRNA-seq) | ◎ | Bayesian hierarchical DM, reference cell type + sparsity prior |
    | tascCODA | ○ | scCODA extension (lineage/hierarchy information) |
    | **sccomp** | ◎ | sum-constrained beta-binomial, also accounts for outliers and the mean-variance relationship |

    📊 **scCODA app**: a dedicated app is available in METIS's "scRNA-seq" section

    ---

    **🆕 Comparisons across 3 or more groups:**
    - ✅ **Propeller (arcsin/logit)**: handled via an F-test (ANOVA)
    - ✅ **Beta regression / Binomial GLM / Beta-binomial**: each group vs the reference group + LRT
    - ⚠️ Logit-transformed t-test: 2-group comparison only

    **Recommendation by sample size:**

    | Condition | Recommendation |
    |------|------|
    | Small samples (n=3-5/group) | Propeller (logit) or Beta-binomial |
    | Medium-to-large samples (n>=10/group) | Propeller (arcsin) or Beta-binomial |
    | Outliers are a concern | Propeller (arcsin) is robust |

    ⚠️ **Caution for rare populations / data with many zeros**:
    Beta-binomial estimation becomes unstable in the presence of **rare
    populations (mean proportion < 1-5%), all-zero columns, or complete
    separation** (rho sticking near the boundary, reduced identifiability,
    unstable SE, wide CI, convergence failure). Note that rho ≈ 0 by itself
    can also be a normal state meaning "no overdispersion, close to
    binomial," so rho's value alone is not sufficient to judge this. For such
    clusters, category merging, Propeller (empirical-Bayes shrinkage), and
    scCODA / sccomp (Bayesian hierarchical priors) tend to be more stable.

    ---

    **💡 Important notes:**
    1. **The independent unit is the sample (biological replicate)**, not the cell
    2. **When total cell counts vary widely**: prefer an analysis that retains the original count and denominator.
       - Single population: **Beta-binomial / Quasi-binomial**
         - **Beta-binomial**: incorporates N and overdispersion into a full likelihood model
         - **Quasi-binomial**: reflects N via the binomial variance structure Var(Y)=φnp(1-p), corrects the SE with overdispersion φ
           (a quasi-likelihood, not a full likelihood; multi-group tests use an F-test rather than LRT)
       - Multiple populations: **Propeller / Dirichlet-multinomial family / scCODA / sccomp**
       - ⚠️ Note that Propeller is not a count-likelihood method but transformed
         proportions + limma empirical Bayes, so it is not a method that
         "directly uses N as sampling precision in the likelihood"
    3. **Choosing by purpose**:
       - "Did the proportion of each cell type change?" (per-cluster individual tests) -> Propeller / Beta-binomial
       - "Which component of the composition changed?" (joint compositional model)
         -> **Dirichlet regression** (this implementation, does not use N) / **scCODA** / **sccomp** / **true DM family**
         - if a count-based joint model matters, prefer scCODA / sccomp / true DM

    ---

    **📊 Constraints by data format:**

    | Data format | Methods that are safe to use in the current implementation | Notes |
    |-----------|------------------------|------|
    | A mutually-exclusive, exhaustive count matrix | All methods | scRNA-seq clusters, exclusive FACS |
    | Proportion + total N | Count-based methods also work if y = pN can be recovered as an integer | Watch out for rounding error |
    | **Proportions only (a composition table with column sums = 1 or 100)** | Logit-t, Beta regression, Dirichlet regression | ⚠️ Even with proportion input, the column sums are internally renormalized to a denominator, so only tables where each column is a **composition (summing to 1 or 100)** are safe |
    | success/total of a single subset | (the current implementation would need an added success/total mode) | column-sum-based denominators lead to incorrect analysis |
    | Non-exclusive FACS gates | success/total analysis per gate | a composition model is generally not appropriate |

    ⚠️ **Important (assumptions about the input data)**:
    - This app **uses the sum of each column as that sample's denominator**
    - Even when using **proportion input**, this is limited to tables where
      each column is a composition (column sum = 1 or 100). If you enter a
      single subset's proportion as one row, it gets renormalized internally
      by the column sum and every sample is treated as 100% (or 1.0) — i.e.
      capturing no group difference at all
    - If **rows are not mutually exclusive** (overlapping FACS gates,
      different parent populations), the results of Binomial GLM /
      Beta-binomial / Propeller / Dirichlet regression will be **inaccurate**
    - For a single subset or non-exclusive gates, a separate analysis with
      explicit success/total is required
    - Use the original counts (a cluster-exhaustive count matrix) whenever possible
    """)

    # Explanation of the choice of standard error
    with st.expander("🔧 On the choice of standard error (important)"):
        st.markdown("""
        ## Choice of standard error

        ### Conclusion

        **Choosing the standard error for a binomial GLM:**

        1. **No overdispersion** -> **standard SE** (most efficient)
        2. **Overdispersion present** -> **Quasi-binomial** (target-specific and interpretable)
        3. **More rigorous** -> **Beta-binomial regression** (a different method)

        **HC sandwich (HC0-HC3) standard errors**:
        - ✅ A **valid asymptotic robust estimator** for GLMs in general (robust
          when the mean model is correct but the variance is misspecified)
        - ⚠️ However, for **overdispersion in proportions**, quasi-binomial /
          beta-binomial are more purpose-specific and interpretable
        - ⚠️ With small samples (scRNA-seq / FACS), HC3 **can be conservative and unstable**
        - 🟡 Best positioned as an alternative for **sensitivity analysis** or **large samples**

        ⚠ **Testing for multi-group comparisons**: with Quasi-binomial, use an
          **F-test rather than LRT**
          (quasi-likelihood does not assume a full likelihood; McCullagh & Nelder 1989).

        ---

        ## Details of each standard error

        ### 1. **Standard SE** (recommended: no overdispersion)

        - Standard inference for a binomial GLM, with Var(Y) = np(1-p) built in
        - Most efficient when there is no overdispersion
        - **Multi-group: an overall test is possible via LRT (chi-squared)**

        ### 2. **Quasi-binomial** (recommended: overdispersion present)

        - Estimates an overdispersion parameter φ: Var(Y) = φ x np(1-p)
        - Scales the SE by sqrt(φ); the coefficients stay the same
        - **Multi-group: F-test** (quasi-likelihood F-test, scaling the deviance difference by φ)
          - ⚠️ LRT is theoretically invalid (no full likelihood)
        - When total cell counts vary widely / rare populations are present /
          likelihood-based inference is needed, prefer Beta-binomial

        ### 3. **HC sandwich standard errors** (HC0/HC1/HC2/HC3)

        - **Theory**: the robust covariance of White (1980) / MacKinnon & White (1985)
        - **Applicability**: valid for GLMs in general (including binomial GLM)
        - **Strength**: an asymptotically correct SE under **misspecification of
          the variance structure (heteroskedasticity)**
          - note that "robust" here refers to variance misspecification, not outliers
        - **Weakness**:
          - HC3 can be conservative and unstable with small samples (leverage correction overshoots)
          - quasi-binomial is more interpretable for overdispersion in proportions
        - **Positioning**: sensitivity analysis, or an alternative for large samples with a complex variance structure

        ⚠ **Careful about mixing tests when using HC**:
          - individual coefficient p-values -> based on the HC robust SE (Wald)
          - the overall test `p_LRT` -> the standard binomial-likelihood LRT (not made robust)
          if a robust overall test is needed, running a separate **joint Wald
          test** on the coefficient set (`result.wald_test()`) is the rigorous approach.

        ---

        ## Recommended flow

        ```
        1. Overdispersion diagnostic (dispersion ratio φ = pearson_chi2 / df_resid)
           ├─ φ ≈ 1 (e.g. < 1.5, a rule of thumb)  → standard SE + LRT
           │
           ├─ φ > 1.5 (rule of thumb, possible overdispersion)
           │  ├→ Quasi-binomial + F-test (recommended)
           │  └→ Beta-binomial (more rigorous)
           │
           └─ Outliers / complex variance structure
              └→ HC0/HC1 (used together as a sensitivity analysis)
        ```

        ⚠ **The threshold of 1.5 is an "empirical rule of thumb,"** not a fixed
          theoretical value. Even φ ≈ 1 can have mild overdispersion, and φ > 5
          is judged severe — treat it as a range.
          Also evaluate the residual deviance, sample size, and observed Pearson residuals together.

        ---

        ## Comparison table

        | Method | Handles overdispersion | Positioning |
        |---|---|---|
        | Standard SE | x | Most efficient when there is no overdispersion |
        | Quasi-binomial | o | Standard overdispersion correction (F-test for multi-group) |
        | Beta-binomial | o | Explicitly models overdispersion on a likelihood basis |
        | HC0/HC1 | △ | For large samples / sensitivity analysis |
        | HC2/HC3 | △ | Leverage-corrected but conservative/unstable with small samples. Not recommended as the primary analysis |

        ⚠ The HC sandwich estimator is a **valid** asymptotic robust estimator
        **for GLMs in general**. "HC is theoretically inappropriate for
        binomial GLM" is a misconception — the real point is that, as a matter
        of purpose-specificity, **quasi-binomial / beta-binomial are more
        interpretable for overdispersion in proportions**.

        ---

        ## Why HC0/HC1 tend to be relatively mild

        - HC3's leverage correction (1-h_ii)^{-2} can be conservative and unstable with small samples
        - HC0/HC1 lack that correction (or apply it weakly), so they are often
          more stable than HC3 with the small samples typical of scRNA-seq
        - That said, if overdispersion is the main issue, quasi-binomial is more target-specific

        ---

        ## References

        - McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.).
          - Chapter 4: Quasi-likelihood and overdispersion (the direct basis for the binomial GLM here)
        - White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator. *Econometrica*.
          MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent
          covariance matrix estimators with improved finite sample properties. *J. Econometrics*.
          - the original sources for the HC0-HC3 sandwich estimator
        - Ver Hoef, J. M., & Boveng, P. L. (2007). Quasi-Poisson vs. negative binomial regression.
          *Ecology* 88(11):2766-2772.
          - Note: directly about the Poisson family; cited here as a **general reference** for choosing an overdispersion model
        - Zuur, A. F., et al. (2009). *Mixed Effects Models and Extensions in Ecology with R*.
          - practical guidance on choosing a GLM

        ---

        ## Conclusion

        **In this app:**

        1. Default: **Quasi-binomial** (when binomial GLM is selected)
           - the standard correction for overdispersion
           - multi-group comparisons use an **F-test** (LRT is not valid)
        2. No overdispersion: **standard SE**
           - most efficient, multi-group comparisons can use LRT
        3. Most rigorous: **Beta-binomial regression**
           - explicitly models overdispersion on a likelihood basis, offered as a separate method

        **HC sandwich (HC0-HC3) standard errors:**
        - A **valid asymptotic robust estimator** for GLMs in general
        - For overdispersion in proportions, quasi-binomial / beta-binomial are **more purpose-specific and interpretable**
        - With small samples (scRNA-seq / FACS), HC3 can be conservative and unstable
        - Positioning: an alternative for **sensitivity analysis** or **large samples**

        ---

        ## Selection guide for a single cluster (1 proportion) x 2-group comparison

        | Data type | Recommendation |
        |---|---|
        | Count + N (overdispersion present) | ✅ **Beta-binomial** or Quasi-binomial (first choice) |
        | Count + N (no overdispersion) | ⚠️ Binomial GLM |
        | Proportion only (no N) | ✅ Beta regression (a strong candidate. If N is available, prefer the above) |
        | Proportion only, extremely simple | ⚠️ Logit-t (roughly equivalent to Beta regression, slightly lower power) |
        | (reference) want variance shrinkage across multiple clusters | △ Propeller is generally not recommended for a single cluster |

        ⚠ **Propeller's empirical-Bayes shrinkage is a mechanism for "sharing
        variance information across multiple cell types."**
        With a single cluster there is only one shrinkage target, so the
        benefit is minimal; prefer Beta regression / Beta-binomial (Phipson et al. 2022).
        """)

    # Explanation of the data format
    with st.expander("📊 About the data format"):
        st.markdown("""
        #### Input data format

        Recommended data format for each method:

        | Method | Data format | Example |
        |------|-----------|-----|
        | Logit-t | Proportions or counts | Either works (converted internally) |
        | Beta regression | Proportions or counts | Either works (converted internally) |
        | **Binomial GLM** | **Counts** | Cell count per population |
        | **Beta-binomial** | **Counts required** | Cell count per population |
        | **Dirichlet regression** | Counts (converted to proportions internally; N is not used as precision) | proportion-based multivariate model |
        | **Propeller (arcsin/logit)** | **Counts required** | Cell count per population |

        #### File format

        Rows: population (cluster / FACS gate / subset) name
        Columns: sample name
        Values: counts (cell counts / events)

        **scRNA-seq example** (cluster cell counts):
        ```
        |          | Ctrl1 | Ctrl2 | TAC1 | TAC2 |
        |----------|-------|-------|------|------|
        | Cluster0 | 150   | 200   | 180  | 195  |
        | Cluster1 | 300   | 250   | 280  | 320  |
        | Cluster2 | 100   | 150   | 120  | 145  |
        ```

        **FACS example** (gated subset cell counts / events):
        ```
        |                       | Ctrl1 | Ctrl2 | TAC1  | TAC2  |
        |-----------------------|-------|-------|-------|-------|
        | Neutrophil (Ly6G+)    | 1200  | 800   | 5800  | 4200  |
        | Mono Ly6Chi           | 450   | 600   | 920   | 1100  |
        | Mono Ly6Clo           | 320   | 380   | 280   | 250   |
        | T cell (CD3+)         | 1500  | 1700  | 900   | 1050  |
        | B cell (B220+)        | 2000  | 2200  | 1100  | 1250  |
        ```

        ⚠️ **Important**:
        - For Binomial GLM, Beta-binomial, and Propeller, **always use count
          data** (event count / cell count) (Dirichlet regression converts to
          proportions internally, so either counts or proportions + N work).
          Using proportion data will give different results.
        - For hierarchical gating, upload **the fraction within the parent
          population you want to compare** as a single file (e.g. if you want
          everything as "% of CD45+", use the event counts of each subset
          within CD45+). If you need to cross hierarchy levels, analyze them
          as separate files.
        """)

    st.markdown(f'### Current method: {analysis_method}')
    
    uploaded_file = st.file_uploader(
        "File upload (txt, csv, tsv, excel)",
        type=['txt', 'csv', 'tsv', 'xlsx', 'xls']
    )

    transout = st.checkbox('Transpose the data?')

    if uploaded_file is not None:
        try:
            file_extension = uploaded_file.name.split('.')[-1]
            df = read_file_with_options(uploaded_file, file_extension)

            if df is not None:
                if transout:
                    df = df.T
                    st.markdown("#### Data are transposed.")

                st.subheader("Uploaded data")
                st.dataframe(df)

                condition = [str(i) for i in df.columns.tolist()]
                group_condition = remove_common_suffix(condition)
                group_condition = [remove_sample_num(x) for x in group_condition]
                group_condition = [x.replace('_', '.') for x in group_condition]

                # Build the dataframe for group configuration
                group_df = pd.DataFrame({
                    'Sample': df.columns,
                    'Group': group_condition
                })

                with st.form("Set_groups"):
                    edited_group_df = st.data_editor(
                        group_df,
                        column_config={
                            "Sample": st.column_config.TextColumn("Sample", disabled=True),
                            "Group": st.column_config.TextColumn("Group")
                        }
                    )
                    submitted = st.form_submit_button("Submit")

                # Select the reference group
                unique_groups_list = edited_group_df['Group'].unique().tolist()
                n_groups = len(unique_groups_list)

                st.markdown("---")
                if n_groups == 2:
                    st.markdown("### Select the reference group")
                    st.markdown("""
                    Choose which group should be the reference (baseline).
                    The results are expressed as the log(OR) of "comparison group vs reference group".
                    """)
                    ref_group = st.selectbox(
                        "Select the reference group (baseline):",
                        unique_groups_list,
                        index=0,
                        help="Select the group to use as the comparison baseline. The results are expressed as \"the other group vs this reference group\"."
                    )
                else:
                    st.markdown(f"### Multi-group comparison ({n_groups} groups)")
                    st.info(f"""
                    **{n_groups} groups were detected**: {', '.join(unique_groups_list)}

                    - **Propeller**: tests differences across all groups via an F-test (ANOVA)
                    - **Beta regression / Binomial GLM / Beta-binomial**: each group vs the reference group + LRT (overall effect)
                    - **Logit-transformed t-test**: 2-group comparison only
                    """)

                    # For methods that support multiple groups, select the reference group
                    # Propeller's multi-group handling is an F-test (ANOVA), so no reference group is needed
                    # Dirichlet regression is also a joint model, so the reference group is set automatically internally
                    if analysis_method in [
                        "Beta regression",
                        "Binomial GLM",
                        "Beta-binomial regression",
                        "Dirichlet regression",
                    ]:
                        ref_group = st.selectbox(
                            "Select the reference group (baseline):",
                            unique_groups_list,
                            index=0,
                            help="Select the group to use as the comparison baseline. The results are expressed as \"each group vs this reference group\"."
                        )
                    elif "Propeller" in analysis_method:
                        st.caption(
                            "Propeller's multi-group analysis is an F-test (ANOVA). No reference group selection is needed."
                        )
                        ref_group = None
                    else:
                        ref_group = None

                # ⚠️ Interpretation of the sign (estimate / t_stat / log(OR)) — differs by method, so make it explicit
                with st.expander("⚠️ Interpreting the sign of the results — please check", expanded=False):
                    st.markdown(f"""
**The reference group (ref_group) is `{ref_group if ref_group else '(not applicable)'}`**. The sign of each method's output column is determined by the direction **comp_group vs ref_group**.

| Method | Output column | Meaning of a positive value | Meaning of a negative value |
|------|--------|------------|------------|
| **Logit-transformed t-test** | `t_statistic` | logit(group1) > logit(group2)<br>= group1 has a higher proportion than ref | opposite |
| **Beta regression** | `Estimate_<comp_group>` | comp_group's proportion is **higher** than ref (coefficient = logit difference) | comp_group's proportion is lower than ref |
| **Binomial GLM** | `Estimate_logOR` / `Odds_Ratio` | comp_group's odds are **higher** than ref (log(OR)>0, OR>1) | comp_group's odds are lower than ref (log(OR)<0, OR<1) |
| **Beta-binomial regression** | `Estimate_logOR` / `Odds_Ratio` | same as above (log(OR) accounting for overdispersion) | same as above |
| **Dirichlet regression** | `Dirichlet_Estimate` | comp_group has a **higher** relative proportion than ref (parameterization-dependent; NaN under "alternative") | opposite |
| **Propeller (arcsin / logit)** | `PropRatio` (2 groups) / `F_statistic` (multi-group) | PropRatio > 1 = group2 has a higher proportion than ref. The F-statistic has no direction | PropRatio < 1 = group2 has a lower proportion than ref |

**Important**: ref_group is **"the comparison baseline (denominator)"**. The
sign of the output represents **"how comp_group compares to ref"** (the
direction `comp_group / ref`), not the absolute value of ref itself.

**Example**: with ref=`Control`, comp=`Treated`, `Estimate_Treated > 0` or
`log(OR) > 0` means "**Treated has a higher proportion than Control**". Be
careful not to interpret it in the opposite direction.

When passing results to downstream tools (decoupler, GSEApy, etc.), always
record the choice of ref_group and the sign direction.
""")

                # Selecting the standard error type (for Binomial GLM)
                if analysis_method == "Binomial GLM":
                    st.markdown("---")
                    st.markdown("### Standard error selection (Binomial GLM)")

                    se_option = st.radio(
                        "Standard error type:",
                        ["Standard SE (recommended)",
                         "Quasi-binomial (when overdispersion is present)",
                         "HC0 robust SE",
                         "HC1 robust SE (small samples)",
                         "HC2 robust SE",
                         "HC3 robust SE (most conservative)"],
                        index=1,  # default is Quasi-binomial
                        help="""
                        **Recommendation:**
                        1. First run the overdispersion test
                        2. No overdispersion -> standard SE
                        3. Overdispersion present -> Quasi-binomial

                        **HC robust SE:**
                        - An asymptotically valid robust estimator for GLMs in
                          general (robust when the mean model is correct but
                          the variance is misspecified)
                        - For overdispersion in proportions, quasi-binomial /
                          beta-binomial are more purpose-specific and interpretable
                        - With small samples, HC2/HC3's leverage correction
                          tends to be conservative and unstable
                          -> better suited to sensitivity analysis, or to large samples
                        """
                    )

                    # Map the option to a code
                    if se_option == "Standard SE (recommended)":
                        use_robust_se = False
                        se_type = 'normal'
                    elif se_option == "Quasi-binomial (when overdispersion is present)":
                        use_robust_se = True
                        se_type = 'quasi'
                    elif se_option == "HC0 robust SE":
                        use_robust_se = True
                        se_type = 'HC0'
                    elif se_option == "HC1 robust SE (small samples)":
                        use_robust_se = True
                        se_type = 'HC1'
                    elif se_option == "HC2 robust SE":
                        use_robust_se = True
                        se_type = 'HC2'
                    else:  # HC3
                        use_robust_se = True
                        se_type = 'HC3'

                    with st.expander("📖 Explanation of each standard error"):
                        st.markdown("""
                        ### 1. Standard SE (recommended)

                        **Conditions for use:**
                        - No overdispersion
                        - The binomial assumption is reasonable
                        - Sample size is sufficient (n >= 5 per group)

                        **Characteristics:**
                        - Simplest
                        - Standard inference for a binomial GLM
                        - Most efficient when there is no overdispersion

                        ---

                        ### 2. Quasi-binomial (when overdispersion is present)

                        **Conditions for use:**
                        - Overdispersion was detected by the overdispersion test
                        - Variation greater than the binomial variance

                        **Characteristics:**
                        - Estimates an overdispersion parameter φ: `Var(Y) = φ x np(1-p)`
                        - Scales the standard error by sqrt(φ)
                        - A natural extension of the binomial GLM
                        - **Theoretically most appropriate** when overdispersion is present

                        **Recommendation:**
                        - ✅ First choice when overdispersion is present
                        - ✅ Simpler to compute than Beta-binomial

                        ---

                        ### 3. HC robust SE (HC0, HC1, HC2, HC3)

                        **Theory:**
                        - The robust covariance of White (1980) / MacKinnon & White (1985)
                        - **A valid asymptotic robust estimator for GLMs in
                          general** (including binomial GLM) — returns an
                          asymptotically correct SE when the mean model is
                          correct but the variance structure is misspecified

                        **Positioning for overdispersion in proportions:**
                        - HC is a general-purpose correction: "OK even if the variance structure is misspecified"
                        - On the other hand, if overdispersion in grouped
                          binomial data is treated as the **primary issue**,
                          quasi-binomial or beta-binomial are more
                          **purpose-specific and interpretable** (φ can be
                          interpreted directly, and the presence of
                          overdispersion discussed directly)
                        - Therefore HC is better suited to the context of "sensitivity analysis" / "outlier robustness" than the primary analysis

                        **Differences between types:**
                        - **HC0**: the basic White standard error
                        - **HC1**: HC0 x sqrt(n/(n-k)) — a small-sample correction
                        - **HC2**: leverage (1-h_ii)^{-1} correction
                        - **HC3**: leverage (1-h_ii)^{-2} correction, most conservative

                        **When to use which:**
                        - Large samples / sensitivity analysis -> HC0/HC1
                        - Want leverage correction but small samples -> HC2 (milder than HC3)
                        - Small samples (scRNA-seq / FACS) with HC3 -> tends to become unstable; not recommended as the primary analysis

                        ---

                        ### Recommended flow

                        ```
                        1. Run the overdispersion test
                           ↓
                        2. No overdispersion
                           → standard SE
                           ↓
                        3. Overdispersion present (dispersion ratio > 1.5)
                           → Quasi-binomial
                           ↓
                        4. More rigorous inference needed
                           → Beta-binomial regression
                        ```

                        ---

                        ### Comparison: Quasi vs HC vs Beta-binomial

                        | Method | Handles overdispersion | Positioning |
                        |------|---|---|
                        | Standard SE | x | Most efficient when there is no overdispersion |
                        | Quasi-binomial | o | Standard overdispersion correction for grouped binomial (F-test for multi-group) |
                        | Beta-binomial | o | Explicitly models overdispersion on a likelihood basis |
                        | HC0/HC1 | △ | For large samples / sensitivity analysis |
                        | HC2/HC3 | △ | Leverage-corrected. Conservative/unstable with small samples; not recommended as the primary analysis |

                        OD = overdispersion

                        ---

                        ### References

                        - McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.).
                        - Ver Hoef, J. M., & Boveng, P. L. (2007). Quasi-Poisson vs. negative binomial regression.
                        - Zuur, A. F., et al. (2009). *Mixed Effects Models and Extensions in Ecology with R*.
                        """)
                else:
                    use_robust_se = False
                    se_type = 'normal'

                # Overdispersion test
                st.markdown("---")
                st.subheader("🔍 Overdispersion test")
                st.markdown("""
                Before running the analysis, you can check whether the data
                shows overdispersion. If overdispersion is detected, using
                Beta-binomial regression is recommended.
                """)

                if st.button("Diagnose overdispersion"):
                    groups = edited_group_df['Group'].values
                    data = df.values

                    with st.spinner('Diagnosing overdispersion...'):
                        overdispersion_results, n_overdispersed, n_severe = test_overdispersion(data, groups, df)

                    st.subheader("Simple overdispersion diagnostic results")
                    st.caption(
                        "Pearson dispersion φ = Pearson χ² / df_resid (group-aware binomial GLM fit)."
                        " φ ≈ 1 means no overdispersion, φ > 1.5 means possible overdispersion, φ > 2 means clear overdispersion."
                        " This is a diagnostic quantity, not a rigorous test."
                    )

                    # Summary display
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total clusters", len(overdispersion_results))
                    with col2:
                        st.metric("Possible overdispersion", n_overdispersed,
                                 delta="Caution" if n_overdispersed > 0 else None,
                                 delta_color="inverse")
                    with col3:
                        st.metric("Clear overdispersion", n_severe,
                                 delta="Warning" if n_severe > 0 else None,
                                 delta_color="inverse")

                    # Detailed results (formatted)
                    display_df = overdispersion_results.copy()
                    display_df['Mean_proportion'] = display_df['Mean_proportion'].apply(
                        lambda x: f"{x:.2f}%" if not pd.isna(x) else "N/A"
                    )
                    display_df['Pearson_dispersion_phi'] = display_df['Pearson_dispersion_phi'].apply(
                        lambda x: f"{x:.2f}" if not pd.isna(x) else "N/A"
                    )
                    display_df['df_resid'] = display_df['df_resid'].apply(
                        lambda x: f"{int(x)}" if not pd.isna(x) else "N/A"
                    )
                    # Variance_ratio is legacy alias for phi; drop to avoid duplicate column
                    if 'Variance_ratio' in display_df.columns:
                        display_df = display_df.drop(columns=['Variance_ratio'])
                    st.dataframe(display_df)

                    # Recommendation message (also accounting for sample size)
                    n_samples_per_group = pd.Series(groups).value_counts()
                    min_n = n_samples_per_group.min()

                    if n_severe > 0:
                        st.error(f"""
                        ⚠️ **Clear overdispersion was detected in {n_severe} cluster(s)!**

                        **Recommendation (handling overdispersion is required):**
                        """)

                        if min_n <= 5:
                            st.markdown("""
                            **With small samples (n<=5/group):**
                            - ✅ **Propeller (logit)** - most recommended (stabilizes variance via empirical Bayes, best for small samples)
                            - ✅ **Beta-binomial regression** - recommended (rigorously models overdispersion)
                            - ⚠️ Binomial GLM (quasi) - usable but unstable with small samples
                            - ❌ Binomial GLM (standard SE) - inappropriate (ignores overdispersion)
                            """)
                        else:
                            st.markdown("""
                            **With a sufficient sample size (n>5/group):**
                            - ✅ **Propeller (arcsin)** - most recommended (robust to outliers, stable variance estimation)
                            - ✅ **Beta-binomial regression** - recommended (rigorously models overdispersion)
                            - ✅ **Propeller (logit)** - recommended (higher power)
                            - ⚠️ Binomial GLM (quasi) - usable
                            - ❌ Binomial GLM (standard SE) - inappropriate (ignores overdispersion)
                            """)
                    elif n_overdispersed > 0:
                        st.warning(f"""
                        ⚠️ **Possible overdispersion was detected in {n_overdispersed} cluster(s).**

                        **Recommendation (handling overdispersion is advised):**
                        """)

                        if min_n <= 5:
                            st.markdown("""
                            **With small samples (n<=5/group):**
                            - ✅ **Propeller (logit)** - most recommended (stable even with small samples via empirical Bayes)
                            - ✅ **Beta-binomial regression** - recommended
                            - △ Binomial GLM (quasi) - usable but variance estimation may be unstable
                            - ⚠️ Binomial GLM (standard SE) - not recommended, ignores overdispersion
                            """)
                        else:
                            st.markdown("""
                            **With a sufficient sample size (n>5/group):**
                            - ✅ **Propeller (arcsin)** - most recommended (robust to outliers)
                            - ✅ **Propeller (logit)** - recommended (higher power)
                            - ✅ **Beta-binomial regression** - recommended
                            - ✅ Binomial GLM (quasi) - usable (corrects for overdispersion)
                            - ⚠️ Binomial GLM (standard SE) - not recommended, ignores overdispersion
                            """)
                    else:
                        st.success("""
                        ✅ **No overdispersion was detected.**

                        **Recommendation:**
                        """)

                        if min_n <= 5:
                            st.markdown("""
                            **With small samples (n<=5/group):**
                            - ✅ **Propeller (logit)** - most recommended (stabilizes variance estimation via empirical Bayes)
                            - ✅ Binomial GLM (standard SE) - usable
                            - ✅ Beta-binomial regression - usable (may be somewhat conservative)

                            💡 With small samples, Propeller's empirical-Bayes approach provides the most stable estimates.
                            """)
                        else:
                            st.markdown("""
                            **With a sufficient sample size (n>5/group):**
                            - ✅ **Propeller (arcsin/logit)** - recommended (stable variance estimation via empirical Bayes)
                            - ✅ Binomial GLM (standard SE) - recommended (most efficient)
                            - ✅ Beta-binomial regression - usable (nearly the same results)
                            - ✅ Binomial GLM (quasi) - usable (somewhat conservative)

                            💡 When there is no overdispersion, every method returns similar results, but Propeller has the most stable variance estimation.
                            """)


                    # Additional explanation
                    with st.expander("📖 What is overdispersion?"):
                        st.markdown("""
                        **Overdispersion** refers to a state where the variance
                        of the data is greater than the variance of the
                        theoretical distribution (here, the binomial distribution).

                        **Interpreting the variance ratio:**
                        - **Around 1.0**: the binomial assumption is reasonable -> Binomial GLM or Propeller
                        - **1.5 or higher**: possible overdispersion -> Beta-binomial or Propeller recommended
                        - **2.0 or higher**: clear overdispersion -> Beta-binomial or Propeller required

                        **Causes of overdispersion:**
                        - Large variability between samples
                        - Heterogeneity within a group
                        - Measurement error
                        - Biological variation

                        **How to address it:**
                        When overdispersion is detected, the following methods are recommended:

                        1. **Beta-binomial regression**: explicitly models the overdispersion parameter (ρ)
                           - the most rigorous modeling of overdispersion
                           - somewhat higher computational cost

                        2. **Propeller (arcsin/logit)**: stabilizes variance via empirical Bayes after transformation
                           - shares information across cell types (especially effective with >=3 cell types)
                           - stable estimation even with small samples (a benefit of empirical Bayes)
                           - arcsin is robust to outliers, logit has better Type I error control with small samples
                           - fast to compute

                        3. **Binomial GLM (quasi)**: corrects with an overdispersion parameter (φ)
                           - a simpler version of Beta-binomial
                           - usable when the sample size is sufficient

                        **Recommended priority order (with overdispersion):**
                        - Small samples (n<=5): **Propeller (logit)** > Beta-binomial > Binomial GLM (quasi)
                        - Large samples (n>5): **Propeller (arcsin)** ≈ Beta-binomial > Propeller (logit) > Binomial GLM (quasi)
                        """)

                st.markdown("---")

                if st.button("Run analysis"):
                    groups = edited_group_df['Group'].values
                    data = df.values

                    # Run according to the selected analysis method
                    with st.spinner(f'Running {analysis_method}...'):
                        if analysis_method == "Logit-transformed t-test":
                            results = analyze_logit_t(data, groups, df)
                        elif analysis_method == "Beta regression":
                            results = analyze_beta_regression(data, groups, df, ref_group=ref_group)
                        elif analysis_method == "Binomial GLM":
                            results = analyze_binomial_glm(data, groups, df, ref_group=ref_group, use_robust_se=use_robust_se, se_type=se_type)
                        elif analysis_method == "Beta-binomial regression":
                            results = analyze_beta_binomial(data, groups, df, ref_group=ref_group)
                        elif analysis_method == "Dirichlet regression":
                            results = analyze_dirichlet_regression(data, groups, df, ref_group=ref_group)
                        elif analysis_method == "Propeller (arcsin)":
                            results = analyze_propeller(data, groups, df, ref_group=ref_group, transform='asin',
                                                       robust=propeller_robust, trend=propeller_trend)
                        elif analysis_method == "Propeller (logit)":
                            results = analyze_propeller(data, groups, df, ref_group=ref_group, transform='logit',
                                                       robust=propeller_robust, trend=propeller_trend)

                    if results is not None:
                        unique_groups_arr = np.unique(groups)
                        n_groups = len(unique_groups_arr)

                        # Display the results
                        st.markdown("---")
                        st.subheader(f"📊 Results of {analysis_method}")

                        # Data summary
                        # For multi-group, results has one row per cluster x comparison, so
                        # len(results) is larger than the number of clusters. Use Cell_Type.nunique() instead.
                        if 'Cell_Type' in results.columns:
                            n_clusters_analyzed = results['Cell_Type'].nunique()
                        else:
                            n_clusters_analyzed = len(results)

                        if n_groups == 2:
                            group1, group2 = unique_groups_arr
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Clusters analyzed", n_clusters_analyzed)
                            with col2:
                                st.metric("Group 1", group1)
                            with col3:
                                st.metric("Group 2", group2)
                        else:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Clusters analyzed", n_clusters_analyzed)
                            with col2:
                                st.metric("Number of groups", n_groups)
                            st.write(f"**Groups:** {', '.join(unique_groups_arr)}")

                        st.markdown("---")

                        # Formatting for display
                        display_results = results.copy()

                        # Dynamically format the Mean columns
                        mean_cols = [col for col in display_results.columns if col.startswith('Mean_')]
                        for col in mean_cols:
                            display_results[col] = display_results[col].apply(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")

                        if 't_statistic' in display_results.columns:
                            display_results['t_statistic'] = display_results['t_statistic'].apply(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")

                        if 'F_statistic' in display_results.columns:
                            display_results['F_statistic'] = display_results['F_statistic'].apply(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")

                        for col in ['Estimate', 'Std_Error', 'z_value', 'z_wald', 'Estimate_logOR', 'Odds_Ratio', 'rho',
                                   'Std_Error_HC0', 'Std_Error_HC1', 'Std_Error_HC2', 'Std_Error_HC3', 'Std_Error_quasi',
                                   'OR_CI95_low', 'OR_CI95_high', 'fitted_p_ref', 'fitted_p_comp', 'dispersion', 'LRT_stat',
                                   'Dirichlet_Estimate', 'Dirichlet_Std_Error', 'Dirichlet_z',
                                   'LRT_stat_omnibus', 'LRT_df_omnibus']:
                            if col in display_results.columns:
                                display_results[col] = display_results[col].apply(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")

                        for col in ['p_value', 'Original p-value', 'p_adjusted_Holm',
                                   'p_adjusted_BH', 'p_adjusted_BY',
                                   'Holm p-value', 'BH FDR p-value', 'BY FDR p-value',
                                   'p_value_Wald', 'p_value_LRT',
                                   'p_adjusted_BH_Wald', 'p_adjusted_BY_Wald',
                                   'p_adjusted_BH_LRT', 'p_adjusted_BY_LRT',
                                   'p_value_Dirichlet', 'p_adjusted_BH_Dirichlet',
                                   'p_value_LRT_omnibus']:
                            if col in display_results.columns:
                                display_results[col] = display_results[col].apply(lambda x: f"{x:.4e}" if not pd.isna(x) else "N/A")

                        # Main results table
                        st.markdown("#### 📋 Analysis results table")
                        st.dataframe(display_results, use_container_width=True)

                        # Also make the original numeric data available
                        with st.expander("🔢 Show the original numeric data"):
                            st.dataframe(results, use_container_width=True)
                            st.caption("Note: this is the original numeric data. This numeric data is also what gets downloaded.")

                        # Show additional info for Binomial GLM
                        if analysis_method == "Binomial GLM":
                            st.markdown("---")
                            st.markdown("### 📊 Binomial GLM additional information")

                            # Explanation for the 3+ groups case
                            if 'LRT_stat' in results.columns and results['LRT_stat'].notna().any():
                                n_comparisons = results['Comparison'].nunique()
                                st.info(f"""
                                **Multi-group comparison mode** ({n_comparisons} comparisons)

                                **Two kinds of p-value:**
                                - **p_LRT (overall test)**: tests "is there a difference between groups" (equivalent to ANOVA)
                                - **p_value (individual comparison)**: comparison of each group with the reference group

                                **Recommended usage:**
                                1. First check the overall difference with p_LRT_adjusted
                                2. Then check the individual comparisons for cell types that are significant
                                """)

                            # Show the type of standard error
                            if 'dispersion' in results.columns:
                                # Quasi-binomial
                                dispersion_values = results['dispersion'].dropna()
                                if len(dispersion_values) > 0:
                                    st.success(f"""
                                    **Standard error used:** Quasi-binomial

                                    **Overdispersion parameter (φ):**
                                    - Mean: {dispersion_values.mean():.4f}
                                    - Range: {dispersion_values.min():.4f} - {dispersion_values.max():.4f}

                                    φ ≈ 1: the binomial assumption is reasonable
                                    φ > 1: overdispersion present (SE scaled by sqrt(φ))
                                    """)
                            elif any(col.startswith('Std_Error_HC') for col in results.columns):
                                # HC robust standard error
                                hc_type = [col.replace('Std_Error_', '') for col in results.columns if col.startswith('Std_Error_HC')][0]
                                st.info(f"""
                                **Standard error used:** {hc_type} robust standard error

                                **Note:**
                                - {hc_type} is robust to heteroskedasticity
                                - For binomial GLM, if overdispersion is present, Quasi-binomial is theoretically more appropriate
                                """)
                            else:
                                # Standard SE
                                st.success("""
                                **Standard error used:** standard SE

                                Most efficient when there is no overdispersion.
                                """)

                            # Explanation of the comparison
                            if 'Comparison' in results.columns:
                                comparisons = results['Comparison'].unique()
                                st.info(f"""
                                **Comparison:** {', '.join(comparisons)}

                                **Interpreting the results:**
                                - **Estimate_logOR**: log(odds ratio) - positive means the former is higher, negative means the latter is higher
                                - **Odds_Ratio**: the odds ratio - greater than 1 means the former is higher, less than 1 means the latter is higher
                                - **OR_CI95**: the 95% confidence interval of the odds ratio (significant if it does not include 1)
                                """)

                            # Check the convergence status
                            if 'converged' in results.columns:
                                n_converged = results['converged'].sum()
                                n_total = len(results)
                                if n_converged == n_total:
                                    st.success(f"✅ All models converged successfully ({n_converged}/{n_total})")
                                else:
                                    st.warning(f"⚠️ {n_total - n_converged} model(s) did not converge")

                        # Show additional info for Beta-binomial
                        elif analysis_method == "Beta-binomial regression" and 'rho' in results.columns:
                            st.markdown("---")
                            st.markdown("### 📊 Beta-binomial additional information")

                            # Explanation for the 3+ groups case
                            if 'LRT_df' in results.columns and results['LRT_df'].notna().any():
                                n_comparisons = results['Comparison'].nunique()
                                st.info(f"""
                                **Multi-group comparison mode** ({n_comparisons} comparisons)

                                **Two kinds of p-value:**
                                - **p_value_LRT (overall test)**: tests "is there a difference between groups" (LRT, equivalent to ANOVA)
                                - **p_value_Wald (individual comparison)**: comparison of each group with the reference group (Wald test)

                                **Recommended usage:**
                                1. First check the overall difference with p_adjusted_BH_LRT
                                2. Then check the individual comparisons for cell types that are significant
                                """)

                            # Summary statistics for rho
                            rho_values = results['rho'].dropna()
                            if len(rho_values) > 0:
                                st.markdown(f"""
                                **Overdispersion parameter (ρ):**
                                - Mean: {rho_values.mean():.4f}
                                - Range: {rho_values.min():.4f} - {rho_values.max():.4f}

                                ρ close to 0 -> the binomial distribution is adequate
                                ρ large -> substantial overdispersion (Beta-binomial is needed)
                                """)

                            # Explanation of the comparison
                            if 'Comparison' in results.columns:
                                comparisons = results['Comparison'].unique()
                                st.info(f"""
                                **Comparison:** {', '.join(comparisons)}

                                - **Estimate_logOR**: log(odds ratio) - positive means the former is higher, negative means the latter is higher
                                - **Odds_Ratio**: the odds ratio - greater than 1 means the former is higher, less than 1 means the latter is higher
                                """)

                        # Show additional info for Dirichlet regression
                        elif analysis_method == "Dirichlet regression":
                            st.markdown("---")
                            st.markdown("### 📊 Dirichlet regression additional information")
                            st.warning(
                                "⚠ **This is Dirichlet regression** (Y_i ~ Dirichlet(α_i)), "
                                "**not Dirichlet-multinomial (DM) regression**.\n\n"
                                "- It treats proportions as the input and does not model the total cell count N as a sampling precision\n"
                                "- It does not weight samples according to N\n"
                                "- If N-aware inference is needed:\n"
                                "  - **single population**: Beta-binomial (the K=2 marginal of DM)\n"
                                "  - **Bayesian DM**: scCODA (METIS's scRNA-seq tab)"
                            )

                            # Show the omnibus LRT (only the first row has a value)
                            if 'p_value_LRT_omnibus' in results.columns:
                                lrt_row = results['p_value_LRT_omnibus'].dropna()
                                if len(lrt_row) > 0:
                                    p_omnibus = lrt_row.iloc[0]
                                    lrt_stat = results['LRT_stat_omnibus'].dropna().iloc[0] if 'LRT_stat_omnibus' in results.columns else None
                                    lrt_df_val = results['LRT_df_omnibus'].dropna().iloc[0] if 'LRT_df_omnibus' in results.columns else None

                                    if p_omnibus < 0.001:
                                        sig_str = '🟢 *** highly significant'
                                    elif p_omnibus < 0.01:
                                        sig_str = '🟢 ** significant'
                                    elif p_omnibus < 0.05:
                                        sig_str = '🟢 * significant'
                                    else:
                                        sig_str = '🟡 not significant'

                                    st.success(f"""
                                    **Omnibus LRT (overall test):** {sig_str}
                                    - LRT statistic: {lrt_stat:.3f}
                                    - df: {int(lrt_df_val)}
                                    - p-value: {p_omnibus:.3e}

                                    **Meaning:** as a result of **jointly modeling** all populations,
                                    the overall composition **{('differs' if p_omnibus < 0.05 else 'does not differ')}** between groups.
                                    """)

                            n_pops = results['Cell_Type'].nunique()
                            n_comparisons = results['Comparison'].nunique()
                            st.info(f"""
                            **Multivariate compositional regression** ({n_pops} populations × {n_comparisons} comparison(s))

                            **Characteristics of Dirichlet regression:**
                            - **Jointly models** all populations on the K-dimensional simplex (sum-to-1 constraint)
                            - Treats the **compensation structure** as a correlation (one population up -> another down)
                            - Judges the difference in overall composition with a single p-value via the **Omnibus LRT**
                            - Effect sizes are interpreted as a **relative change with respect to the reference population**

                            **Recommended two-stage analysis strategy:**
                            1. First judge "does the overall composition differ" with the **omnibus LRT**
                            2. If significant, identify the responsible population(s) via **per-population p_value_DM** (BH-corrected)

                            **Differences from other methods:**
                            - Beta-binomial / Propeller: test each population **independently** (multiple-testing correction required)
                            - Dirichlet regression: all populations jointly (includes compensation, no N weighting)
                            - **scCODA (Bayesian DM)**: true DM + reference cell type + sparsity prior
                            """)

                            if 'Comparison' in results.columns:
                                comparisons = results['Comparison'].unique()
                                st.info(f"""
                                **Comparison:** {', '.join(comparisons)}

                                **Interpreting the result columns:**
                                - **Dirichlet_Estimate**: the coefficient on the log-link scale for each
                                  component (population)'s Dirichlet parameter α_k. **Not directly a
                                  proportion difference**.
                                - **Dirichlet_Std_Error / Dirichlet_z**: the standard error and z-value
                                - **p_value_Dirichlet**: the per-population Wald p-value
                                - **p_adjusted_BH_Dirichlet**: the BH-corrected p-value (per-population FDR)
                                - **Mean_X**: the mean proportion (%) for each group

                                ⚠ **Caution about direction**: even if Dirichlet_Estimate is positive, if
                                another component's α_j increases even more, the expected proportion
                                E[p_k] = α_k / Σα_j can still **decrease**. Check the direction and
                                magnitude against the **observed mean proportion per group (Mean_X)**.
                                """)

                        # Show additional info for Propeller
                        elif "Propeller" in analysis_method:
                            st.markdown("---")
                            st.markdown(f"### 📊 {analysis_method} additional information")

                            # Explanation of the transformation used
                            transform_type = "arcsin square-root transform" if "arcsin" in analysis_method else "logit transform"
                            robust_str = "ON" if propeller_robust else "OFF"
                            trend_str = "ON" if propeller_trend else "OFF"

                            # Show 2-group vs multi-group differently
                            is_anova = 'F_statistic' in results.columns

                            if is_anova:
                                st.success(f"""
                                **Transformation used:** {transform_type}
                                **Test method:** F-test (ANOVA) - multi-group comparison
                                **Options:** Robust={robust_str}, Trend={trend_str}

                                **Characteristics of Propeller ANOVA:**
                                - Uses an Empirical Bayes framework
                                - Stabilizes variance estimation by sharing information across cell types
                                - Tests differences across all groups simultaneously with an F-test
                                - Multiple-testing correction via FDR (False Discovery Rate)
                                - **Optimized for comparing cell type proportions in scRNA-seq**
                                """)
                            else:
                                st.success(f"""
                                **Transformation used:** {transform_type}
                                **Test method:** t-test - 2-group comparison
                                **Options:** Robust={robust_str}, Trend={trend_str}

                                **Characteristics of Propeller:**
                                - Uses an Empirical Bayes framework
                                - Stabilizes variance estimation by sharing information across cell types
                                - Especially effective: few replicates and >=3 cell types
                                - Multiple-testing correction via FDR (False Discovery Rate)
                                - **Optimized for comparing cell type proportions in scRNA-seq**
                                """)

                            st.info("""
                            💡 **If you are working with scRNA-seq data:**

                            Also consider **scCODA**, which can analyze h5ad files directly.
                            - METIS's "scRNA-seq" section -> "scCODA compositional analysis"
                            - A hierarchical Bayesian model that properly handles the compositional constraint
                            - Automatically aggregates from cell-level data to samples
                            """)

                            # Sample size information
                            n_samples_per_group = pd.Series(groups).value_counts()
                            sample_info = "\n".join([f"                            - {idx}: {val} samples" for idx, val in n_samples_per_group.items()])
                            st.info(f"""
                            **Sample size:**
{sample_info}

                            **Recommended transformation:**
                            - Small samples (n=3-5): logit transform - good Type I error control
                            - Large samples (n>=10): arcsin transform - best balance of power and Type I error control
                            - Outliers present: arcsin transform - more robust
                            """)

                            # Explanation of the comparison
                            if is_anova:
                                st.info(f"""
                                **Test:** tests the difference across all {len(n_samples_per_group)} groups

                                **Interpreting the results:**
                                - **F_statistic**: the F-statistic (ANOVA)
                                - **p_value**: the p-value (variance stabilized via empirical Bayes)
                                - **p_adjusted_BH**: the FDR-corrected p-value (Benjamini-Hochberg method)

                                ⚠️ **Note:** the F-test tests whether "there is a difference between
                                at least one pair of groups." To identify which groups differ, a
                                post-hoc test is needed.
                                """)
                            elif 'Comparison' in results.columns:
                                comparison = results['Comparison'].iloc[0]
                                st.info(f"""
                                **Comparison:** {comparison}

                                **Interpreting the results:**
                                - **t_statistic**: the t-statistic (moderated test)
                                - **p_value**: the p-value (variance stabilized via empirical Bayes)
                                - **p_adjusted_BH**: the FDR-corrected p-value (Benjamini-Hochberg method)
                                """)

                        # Show the number of significant results
                        st.subheader("Number of significant results (α = 0.05)")

                        def _count_sig(col):
                            try:
                                return int((results[col] < 0.05).sum())
                            except Exception:
                                return 0

                        # For Beta-binomial, show both p-values
                        if 'p_value_Wald' in results.columns and 'p_value_LRT' in results.columns:
                            st.write(f"**Wald test p-value:** {_count_sig('p_value_Wald')}")
                            st.write(f"**LRT p-value (recommended):** {_count_sig('p_value_LRT')}")
                        else:
                            p_col = 'p_value' if 'p_value' in results.columns else 'Original p-value'
                            if p_col in results.columns:
                                st.write(f"Original p-value: {_count_sig(p_col)}")

                        if 'p_adjusted_Holm' in results.columns:
                            st.write(f"Holm-adjusted: {_count_sig('p_adjusted_Holm')}")
                        if 'p_adjusted_BH' in results.columns:
                            st.write(f"BH FDR: {_count_sig('p_adjusted_BH')}")
                        if 'p_adjusted_BY' in results.columns:
                            st.write(f"BY FDR: {_count_sig('p_adjusted_BY')}")

                        # Beta-binomial FDR
                        if 'p_adjusted_BH_Wald' in results.columns:
                            st.write(f"BH FDR (Wald): {_count_sig('p_adjusted_BH_Wald')}")
                        if 'p_adjusted_BH_LRT' in results.columns:
                            st.write(f"**BH FDR (LRT, recommended):** {_count_sig('p_adjusted_BH_LRT')}")
                        if 'p_adjusted_BY_Wald' in results.columns:
                            st.write(f"BY FDR (Wald): {_count_sig('p_adjusted_BY_Wald')}")
                        if 'p_adjusted_BY_LRT' in results.columns:
                            st.write(f"**BY FDR (LRT, recommended):** {_count_sig('p_adjusted_BY_LRT')}")

                        # per-comparison-group columns for Beta regression / Binomial GLM etc.
                        _group_pcols = sorted(
                            c for c in results.columns
                            if c.startswith("p_value_") and c not in (
                                "p_value_Wald", "p_value_LRT"
                            )
                        )
                        for pcol in _group_pcols:
                            _grp = pcol[len("p_value_"):]
                            st.write(f"**vs {_grp}** — Original p: {_count_sig(pcol)}, "
                                     f"BH FDR: {_count_sig(f'p_adjusted_BH_{_grp}')}, "
                                     f"BY FDR: {_count_sig(f'p_adjusted_BY_{_grp}')}")

                        # LRT (omnibus for 3+ groups): Beta regression / Dirichlet etc.
                        if 'LRT_p_value' in results.columns:
                            st.write(f"**LRT (omnibus) p-value:** {_count_sig('LRT_p_value')}")
                            if 'LRT_p_adjusted_BH' in results.columns:
                                st.write(f"**LRT BH FDR:** {_count_sig('LRT_p_adjusted_BH')}")

                        # Proportion distribution for each population
                        st.subheader("Population proportion visualization")

                        # Per-group color settings (palette selection + per-group color picker)
                        _unique_groups = list(dict.fromkeys(groups))  # unique while preserving order
                        _palette_options = {
                            'Plotly (default)': px.colors.qualitative.Plotly,
                            'D3':       px.colors.qualitative.D3,
                            'Set1':     px.colors.qualitative.Set1,
                            'Set2':     px.colors.qualitative.Set2,
                            'Set3':     px.colors.qualitative.Set3,
                            'Pastel':   px.colors.qualitative.Pastel,
                            'Pastel1':  px.colors.qualitative.Pastel1,
                            'Bold':     px.colors.qualitative.Bold,
                            'Vivid':    px.colors.qualitative.Vivid,
                            'Dark24':   px.colors.qualitative.Dark24,
                            'Safe':     px.colors.qualitative.Safe,
                            'Antique':  px.colors.qualitative.Antique,
                            'Prism':    px.colors.qualitative.Prism,
                        }
                        with st.expander("🎨 Per-group color settings (WT/KO, etc.)", expanded=False):
                            _palette_name = st.selectbox(
                                "Color palette",
                                list(_palette_options.keys()),
                                index=0,
                                key="freq_palette_name",
                                help=(
                                    "Assigns each group's default color from the selected palette."
                                    " Can be overridden individually with the color pickers below."
                                ),
                            )
                            _palette = _palette_options[_palette_name]
                            _color_cols = st.columns(min(len(_unique_groups), 4))
                            group_color_map = {}
                            for _gi, _g in enumerate(_unique_groups):
                                with _color_cols[_gi % len(_color_cols)]:
                                    group_color_map[_g] = st.color_picker(
                                        f"Color: {_g}",
                                        value=_palette[_gi % len(_palette)],
                                        key=f"freq_color_group_{_g}__{_palette_name}",
                                    )

                        # Calculate column sums and convert to proportions
                        column_sums = data.sum(axis=0)
                        proportions = data / column_sums

                        # === Stacked bar: each sample's compositional structure ===
                        st.markdown("##### Stacked bar (composition per sample)")
                        sb_data = []
                        for j in range(data.shape[1]):
                            sample_name = df.columns[j] if hasattr(df, 'columns') else f'Sample{j+1}'
                            for i in range(len(data)):
                                sb_data.append({
                                    'Sample': str(sample_name),
                                    'Population': df.index[i],
                                    'Proportion (%)': proportions[i, j] * 100,
                                    'Group': groups[j],
                                })
                        sb_df = pd.DataFrame(sb_data)

                        # A list collecting all figures for download (name, fig)
                        _all_figs = []

                        # Sort by group order, then sample order
                        sample_order = (sb_df.drop_duplicates('Sample')
                                          .sort_values(['Group', 'Sample'])['Sample']
                                          .tolist())
                        fig_sb = px.bar(
                            sb_df,
                            x='Sample', y='Proportion (%)',
                            color='Population',
                            title='Composition per sample (sorted by group)',
                            category_orders={'Sample': sample_order},
                            hover_data=['Group'],
                        )
                        fig_sb.update_layout(
                            barmode='stack',
                            yaxis_range=[0, 100],
                            xaxis_tickangle=-45,
                            height=500,
                        )
                        st.plotly_chart(fig_sb, use_container_width=True)
                        _all_figs.append(("composition_stacked_bar", fig_sb))

                        # === Box plot: group comparison for each population ===
                        st.markdown("##### Box plot (group comparison for each population)")

                        # Prepare the data for plotting
                        plot_data = []
                        for i in range(len(data)):
                            cell_name = df.index[i]
                            for j in range(data.shape[1]):
                                plot_data.append({
                                    'Population': cell_name,
                                    'Group': groups[j],
                                    'Proportion': proportions[i, j] * 100
                                })
                        plot_df = pd.DataFrame(plot_data)

                        # If there are 2 or more populations, always show the combined plot first
                        if plot_df['Population'].nunique() >= 2:
                            st.markdown("**📊 All populations shown together**")
                            fig_all = px.box(
                                plot_df,
                                x='Population',
                                y='Proportion',
                                color='Group',
                                color_discrete_map=group_color_map,
                                title='All populations — box plot by group',
                                points='all',
                            )
                            fig_all.update_layout(
                                yaxis_title='Proportion (%)',
                                xaxis_title='Population',
                                boxmode='group',
                                xaxis_tickangle=-45,
                                height=max(450, 25 * plot_df['Population'].nunique() + 300),
                                showlegend=True,
                            )
                            st.plotly_chart(fig_all, use_container_width=True)
                            _all_figs.append(("box_combined_all_populations", fig_all))
                            st.markdown("**📊 Box plot per population**")

                        # Always show the individual box plots
                        for cluster in plot_df['Population'].unique():
                            cluster_data = plot_df[plot_df['Population'] == cluster]
                            fig = px.box(
                                cluster_data,
                                x='Group',
                                y='Proportion',
                                color='Group',
                                color_discrete_map=group_color_map,
                                title=f'{cluster} proportion distribution (%)',
                                points='all'
                            )
                            # Each individual plot has only 1 box per x -> drop boxmode='group' to tighten the spacing
                            fig.update_layout(
                                yaxis_title='Proportion (%)',
                                showlegend=False,
                                boxmode='overlay',
                            )
                            fig.update_traces(width=0.4)  # box width
                            st.plotly_chart(fig, use_container_width=True)
                            # Make the cluster name file-safe
                            _safe_name = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(cluster))[:60]
                            _all_figs.append((f"box_{_safe_name}", fig))

                        # Download the results
                        st.subheader("Download the results")

                        file_name_head = os.path.splitext(uploaded_file.name)[0]
                        method_suffix = analysis_method.replace(' ', '_').replace('-', '_')

                        from io import BytesIO
                        import zipfile

                        # Excel
                        xlsx_buf = BytesIO()
                        with pd.ExcelWriter(xlsx_buf, engine='openpyxl') as writer:
                            results.to_excel(writer, sheet_name='results', index=False)

                        # Render all figures to PDF and zip them up
                        _pdf_export_failed = []
                        zip_buf = BytesIO()
                        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
                            z.writestr(f"{file_name_head}_{method_suffix}_results.xlsx",
                                       xlsx_buf.getvalue())
                            for _name, _fig in _all_figs:
                                try:
                                    _pdf_bytes = _fig.to_image(format="pdf",
                                                                width=900, height=600,
                                                                scale=1)
                                    z.writestr(f"{_name}.pdf", _pdf_bytes)
                                except Exception as _e:
                                    _pdf_export_failed.append((_name, str(_e)[:200]))
                                # Also include a PNG as a fallback
                                try:
                                    _png_bytes = _fig.to_image(format="png",
                                                                width=900, height=600,
                                                                scale=2)
                                    z.writestr(f"{_name}.png", _png_bytes)
                                except Exception:
                                    pass

                        col_dl1, col_dl2 = st.columns(2)
                        with col_dl1:
                            st.download_button(
                                label="📋 Results Excel",
                                data=xlsx_buf.getvalue(),
                                file_name=f'{file_name_head}_{method_suffix}_results.xlsx',
                                mime='application/vnd.ms-excel',
                                use_container_width=True,
                            )
                        with col_dl2:
                            st.download_button(
                                label=f"📦 All (Excel + {len(_all_figs)} plots PDF+PNG) ZIP",
                                data=zip_buf.getvalue(),
                                file_name=f'{file_name_head}_{method_suffix}_all.zip',
                                mime='application/zip',
                                use_container_width=True,
                            )
                        if _pdf_export_failed:
                            with st.expander("⚠️ Some PDF exports failed (PNG is OK)"):
                                for _n, _e in _pdf_export_failed:
                                    st.text(f"{_n}: {_e}")

        except Exception as e:
            st.error(f'An error occurred: {str(e)}')
            import traceback
            st.code(traceback.format_exc())

if __name__ == '__main__':
    main()
