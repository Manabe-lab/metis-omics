import streamlit as st
import decoupler as dc
import pandas as pd
import numpy as np
import sys
import os
import re
from jellyfish import jaro_winkler_similarity
import plotly.express as px
from helper_func import clear_old_directories
from helper_func import clear_old_files
from helper_func import check_species_index
from helper_func import calc_rank
from term_format import format_term_label
import time
import shutil
import matplotlib.pyplot as plt
from io import StringIO

# Custom component temporarily disabled due to module loading issues in dynamic navigation
# import streamlit.components.v1 as components
#
# import os
#
# # Initialize the component as a global variable
# if 'pathway_summary' not in st.session_state:
#     # Get the directory of the current script
#     current_dir = os.path.dirname(os.path.abspath(__file__))
#     # Build the absolute path to the components directory
#     components_dir = os.path.join(os.path.dirname(current_dir), 'components', 'pathway_summary')
#
#     # Custom component definition - use components directly
#     st.session_state.pathway_summary = components.declare_component(
#         "pathway_summary",
#         path=components_dir,
#         url=None  # explicitly set url to None
#     )
#
# # Retrieve from session state
# pathway_summary = st.session_state.pathway_summary

import os

st.set_page_config(page_title="decoupleR_pathway_analysis", page_icon="⛖",
    layout="wide")

st.sidebar.title("Options")


def get_tf_databases(species):
    """Return the TF database definitions.

    data_kind:
      - binary:          simple gene set (no weights, symbols only)
      - weighted:        gene set + continuous weight (positive only)
      - signed:          gene set + sign (+/-, activation/inhibition)
      - signed_weighted: both sign and weight
    The UI filters to the appropriate algorithm based on data_kind
    """
    msigdb_dir = "db/mSigDB_mouse" if species == "mouse" else "db/mSigDB"
    enrichr_dir = "db/enrichr_gmt_mouse" if species == "mouse" else "db/enrichr_gmt"

    return [
        {'name': 'DoRothEA A', 'path': 'db', 'file': f'dorothea.{species}.tsv', 'filter': {'confidence': ['A']},
         'source': 'tf', 'target': 'target', 'type': 'dorothea', 'data_kind': 'signed'},
        {'name': 'DoRothEA B', 'path': 'db', 'file': f'dorothea.{species}.tsv', 'filter': {'confidence': ['A', 'B']},
         'source': 'tf', 'target': 'target', 'type': 'dorothea', 'data_kind': 'signed'},
         {'name': 'CollecTRI', 'path': 'db', 'file': f'TRI.{species}.tsv',
         'source': 'source', 'target': 'target', 'type': 'collecTRI', 'data_kind': 'signed'},
        {'name': 'ChEA 2022', 'path': enrichr_dir, 'file': 'ChEA_2022.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
        {'name': 'ENCODE and ChEA', 'path': enrichr_dir, 'file': 'ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
        {'name': 'ARCHS4 TF Coexp', 'path': enrichr_dir, 'file': 'ARCHS4_TFs_Coexp.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
        {'name': 'TRRUST 2019', 'path': enrichr_dir, 'file': 'TRRUST_Transcription_Factors_2019.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
        {'name': 'TRANSFAC and JASPAR PWMs', 'path': enrichr_dir, 'file': 'TRANSFAC_and_JASPAR_PWMs.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'}
    ]

def _resolve_msigdb_file(directory: str, prefix: str, fallback: str) -> str:
    """Find the latest {prefix}.v*.symbols.gmt file (for DB Manager integration).
    fallback is the original string used when no file is found."""
    import glob
    matches = sorted(glob.glob(os.path.join(directory, f"{prefix}.v*.symbols.gmt")))
    if matches:
        return os.path.basename(matches[-1])
    # Also search for ortholog-converted versions (_orth)
    matches = sorted(glob.glob(os.path.join(directory, f"{prefix}.v*_orth.symbols.gmt")))
    if matches:
        return os.path.basename(matches[-1])
    return fallback


def get_pathway_databases(species):
    """Return the pathway database definitions.
    All GMTs are binary (gene set only, no weight/sign).
    DB file names are auto-detected to the latest version (chosen among all v* files updated via the DB Manager).
    """
    msigdb_dir = "db/mSigDB_mouse" if species == "mouse" else "db/mSigDB"
    enrichr_dir = "db/enrichr_gmt_mouse" if species == "mouse" else "db/enrichr_gmt"
    sp = "Hs" if species == "human" else "Mm"
    cat_prefix = "c" if species == "human" else "m"
    # mSigDB files: auto-detect the latest version. Fallback is hardcoded to v2023.2 (for backward compatibility)
    f_hallmark = _resolve_msigdb_file(msigdb_dir, "h.all" if species=="human" else "mh.all",
                                      "h.all.v2023.2.Hs.symbols.gmt" if species=="human" else "mh.all.v2023.2.Mm.symbols.gmt")
    f_cp       = _resolve_msigdb_file(msigdb_dir, f"{cat_prefix}2.cp",
                                      f"{cat_prefix}2.cp.v2023.2.{sp}.symbols.gmt")
    f_gobp     = _resolve_msigdb_file(msigdb_dir, f"{cat_prefix}5.go.bp",
                                      f"{cat_prefix}5.go.bp.v2023.2.{sp}.symbols.gmt")
    f_react    = _resolve_msigdb_file(msigdb_dir, f"{cat_prefix}2.cp.reactome",
                                      f"{cat_prefix}2.cp.reactome.v2023.2.{sp}.symbols.gmt")
    f_kegg     = _resolve_msigdb_file(msigdb_dir, "c2.cp.kegg_legacy" if species=="human" else "c2.cp.kegg_legacy",
                                      "c2.cp.kegg_legacy.v2023.2.Hs.symbols.gmt" if species=="human" else "m2.cp.kegg_legacy.v2023.2.Hs.symbols2Mouse.txt")

    return [
            {'name': 'MSigDB Hallmark', 'path': msigdb_dir, 'file': f_hallmark,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'MSigDB CP', 'path': msigdb_dir, 'file': f_cp,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'MSigDB GOBP', 'path': msigdb_dir, 'file': f_gobp,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'MSigDB Reactome', 'path': msigdb_dir, 'file': f_react,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'Enrichr Reactome 2022', 'path': enrichr_dir, 'file': 'Reactome_2022.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'Enrichr GOBP 2023', 'path': enrichr_dir, 'file': 'GO_Biological_Process_2023.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'MSigDB KEGG legacy', 'path': msigdb_dir, 'file': f_kegg,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'Enrichr KEGG 2021', 'path': enrichr_dir, 'file': 'KEGG_2021_Human.gmt' if species=='human' else 'KEGG_2021.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'}
        ]

def get_celltype_databases(species):
    """Return the pathway database definitions"""
    msigdb_dir = "db/mSigDB_mouse" if species == "mouse" else "db/mSigDB"
    enrichr_dir = "db/enrichr_gmt_mouse" if species == "mouse" else "db/enrichr_gmt"

    sp = "Hs" if species == "human" else "Mm"
    cat_prefix = "c" if species == "human" else "m"
    f_c8 = _resolve_msigdb_file(msigdb_dir, f"{cat_prefix}8.all",
                                f"{cat_prefix}8.all.v2023.2.{sp}.symbols.gmt")
    return [
            {'name': 'MSigDB cell type signature', 'path': msigdb_dir, 'file': f_c8,
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'CellMarker 2024', 'path': enrichr_dir, 'file': 'CellMarker_2024.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
            {'name': 'CellMarker augmented 2021', 'path': enrichr_dir, 'file': 'CellMarker_Augmented_2021.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
         {'name': 'Tabula Sapiens', 'path': enrichr_dir, 'file': 'Tabula_Sapiens.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
         {'name': 'Tabula Muris', 'path': enrichr_dir, 'file': 'Tabula_Muris.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'},
         {'name': 'PanglaoDB augmented', 'path': enrichr_dir, 'file': 'PanglaoDB_Augmented_2021.gmt',
         'source': 'source', 'target': 'target', 'type': 'gmt', 'data_kind': 'unweighted'}
        ]

def run_summary_analysis(databases, gene_list, n_background):
    """
    Shared analysis-execution function
    """
    all_results = {}
    progress_bar = st.progress(0)

    # Create a 2-column layout
    col1, col2 = st.columns(2)

    # Run the analysis for each database
    for idx, db in enumerate(databases):
        try:
            filepath = os.path.join(db['path'], db['file'])
            source = db['source']
            target = db['target']

            if db.get('type') == 'dorothea':
                net = pd.read_csv(filepath, sep='\t')
                net = net[net['confidence'].isin(db['filter']['confidence'])]

            elif db.get('type') == 'CollecTRI':
                net = pd.read_csv(filepath, sep='\t')

            else:
                net = dc.read_gmt(filepath)

            # Use the cached function to run the analysis
            ora_res = run_single_database_analysis(
                filepath,
                gene_list,
                source,
                target,
                n_background,
                db_type=db.get('type'),
                filter_dict=db.get('filter')
            )

            if ora_res is not None:
                # Save the result
                all_results[db['name']] = ora_res
                progress_bar.progress((idx + 1) / len(databases))

                # Display the plot (split across 2 columns)
                with col1 if idx % 2 == 0 else col2:
                    if len(ora_res) > 0:
                        display_results(db, ora_res)
            else:
                st.warning(f"Database file not found: {filepath}")

        except Exception as e:
            st.error(f"Error processing {db['name']}: {str(e)}")

    progress_bar.empty()
    return all_results

def display_results(db, ora_res):
    """
    Shared result-display function
    """
    with st.expander(f"📊 {db['name']}", expanded=True):
        # Create the plot
        fig, ax = plt.subplots(figsize=(6, 4))

        # Take the top 5 and sort by -log10(FDR)
        plot_data = ora_res.head(5).copy()
        plot_data['neg_log10_fdr'] = -np.log10(plot_data['FDR p-value'])
        plot_data = plot_data.sort_values('neg_log10_fdr', ascending=True)

        # Create the bar plot and colorize it
        y_pos = range(len(plot_data))
        scores = plot_data['neg_log10_fdr']
        cmap = plt.cm.Reds
        colors = cmap(scores / scores.max())
        bars = ax.barh(y_pos, scores)

        for bar, color in zip(bars, colors):
            bar.set_color(color)

        ax.set_yticks(y_pos)
        # Term-name tidying (opt-in), aimed at ORA (pathway) results. Default OFF
        # because it can mangle gene symbols in TF-activity results.
        # Tidying only affects the display label; the results table is unchanged.
        if st.checkbox("Tidy term names (strip prefix / acronym-aware Title Case)",
                       value=False, key=f"fmt_terms_{db['name']}"):
            ax.set_yticklabels([format_term_label(str(t))[:50] for t in plot_data['Term']])
        else:
            ax.set_yticklabels(plot_data['Term'].str[:50])
        ax.set_xlabel('-log10(FDR)')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Detail-view button
        if st.button(f"Analyze {db['name']} in detail"):
            display_detailed_analysis(ora_res)

def display_detailed_analysis(ora_res):
    """
    Shared detailed-analysis-display function
    """
    try:
        fig = create_enrichment_plot(ora_res, '')
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error creating enrichment plot: {str(e)}")

    try:
        fig_dotplot = create_dotplot(ora_res)
        st.pyplot(fig_dotplot)
    except Exception as e:
        st.error(f"Error creating dot plot: {str(e)}")

    # Display the results table
    st.markdown("### Results Table")
    # Display directly instead of using .style (to avoid a jinja2 error)
    display_df = ora_res[['Term', 'FDR p-value', 'Features']].copy()
    display_df['FDR p-value'] = display_df['FDR p-value'].apply(lambda x: f'{x:.2e}')
    st.dataframe(display_df)

@st.cache_data
def run_single_database_analysis(filepath, gene_list, source, target, n_background, db_type=None, filter_dict=None):
    """Cache the analysis for a single database"""
    if not os.path.exists(filepath):
        return None

    try:
        if db_type == 'dorothea':
            net = pd.read_csv(filepath, sep='\t')
            if filter_dict:
                for key, values in filter_dict.items():
                    net = net[net[key].isin(values)]

        elif db_type == "collecTRI":
            net = pd.read_csv(filepath, sep='\t')
        else:
            net = dc.read_gmt(filepath)

        ora_res = dc.get_ora_df(gene_list, net, source=source, target=target,
                               n_background=n_background, verbose=False)

        return ora_res.sort_values('FDR p-value', ascending=True)
    except Exception as e:
        st.error(f"Error in run_single_database_analysis: {str(e)}")
        return None

@st.cache_data
def create_enrichment_plot(ora_res_detail, title):
    """Generate and cache the enrichment plot"""
    enr_pvals = ora_res_detail[['FDR p-value']]
    enr_pvals.index = ora_res_detail['Term']
    enr_pvals.values[enr_pvals.values == 0] = np.min(enr_pvals.values[enr_pvals.values != 0])
    enr_pvals = -np.log10(enr_pvals)

    g = dc.plot_barplot(enr_pvals.T, 'FDR p-value', vertical=True, top=15,
                       figsize=(8, 6), return_fig=True)
    g.gca().invert_yaxis()
    return g

@st.cache_data
def create_dotplot(ora_res_detail):
    """Generate and cache the dot plot"""
    ora_res_detail = ora_res_detail.copy()
    ora_res_detail['count'] = ora_res_detail['Features'].str.split(';').str.len()

    max_count = ora_res_detail['count'].max()
    scale = 4 / max_count if max_count <= 10 else (2 / max_count if max_count <= 50 else 1 / max_count)

    dotplot = dc.plot_dotplot(
        ora_res_detail.sort_values('Combined score', ascending=False).head(15),
        x='Combined score',
        y='Term',
        s='count',
        c='FDR p-value',
        scale=scale,
        figsize=(8, 6),
        return_fig=True
    )
    return dotplot

@st.cache_data
def run_pathway_analysis(gene_list, net, source, target, n_background):
    """Run and cache the pathway analysis"""
    ora_res_detail = dc.get_ora_df(gene_list, net, source=source, target=target,
                                  n_background=n_background, verbose=False)
    return ora_res_detail.sort_values('FDR p-value', ascending=True)


# Function to set the plot style
def set_plot_style():
    plt.style.use('default')  # Reset to the default style
    plt.rcParams['figure.facecolor'] = 'white'  # Set the figure background color to white
    plt.rcParams['axes.facecolor'] = 'white'    # Set the plot-area background color to white
#    sns.set_style("white")                      # Set the seaborn style to a white background

# Call before generating graphs
set_plot_style()


def delete_file(file_list):
    for i in file_list:
        if os.path.exists(i):
            os.remove(i)

@st.cache_data
def read_xl(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_excel(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_csv(file, index_col=None, sep=',', header=0):
    df_c = pd.read_csv(file, index_col = index_col, header = header, sep = sep, engine='python')
    return df_c


#@st.cache_data
#def read_csv(file, index_col=None, sep=',', header = 0):
#    df_xl = pd.read_csv(file, index_col = index_col, header = header, sep = sep)
#    return df_xl

@st.cache_data
def run_method(method, mat, net, source, target, weight, verbose=True, min_n = 0):
    norm = None
    corr = None
    if method == 'ulm':
        score, pvalue = dc.run_ulm(mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
    elif method == 'consensus':
        score, pvalue = dc.run_consensus(mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
    elif method == 'mlm':
        score, pvalue = dc.run_mlm(mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
    elif method == 'wsum_norm':
        score, norm, corr, pvalue = dc.run_wsum(mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
        score = norm # use the wsum z-score
    elif method == 'viper':
        score, pvalue = dc.run_viper(mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
    if method == 'wsum_norm':
        return score, pvalue, norm, corr
    else:
        return score, pvalue

@st.cache_data
def run_GSEA_df(mat, stat='stat', net = 'net', source='source', target='target', min_n=5, seed=42):
    GSEA_res = dc.get_gsea_df(mat, stat=stat, net = net, source=source, target=target, min_n=min_n, seed=seed)
    return GSEA_res




def set_back_func():
    input_file_type = st.radio(
        "Data format of the file containing all gene names (e.g., DESeq2 output):",
        ('tsv','csv', 'excel'))
    uploaded_file = st.file_uploader("Upload a file containing gene names (e.g., gene list, DESeq2, Homer)", type=['txt','tsv','csv','xls','xlsx'])
    if uploaded_file is not None:
        if input_file_type == "csv":
            df = read_csv(uploaded_file, header = None, index_col = None)
        elif input_file_type == 'tsv':
            df = read_csv(uploaded_file, sep = '\t', header=None, index_col = None)
        else:
            df = read_excel(uploaded_file, index_col = None, header = None)

        # In case it's single-column data and the first entry isn't "Gene"
        if df.shape[1] == 1:
            bk_genes = df.iloc[:,1].values
            if bk_genes[0] == "Gene" or bk_genes[0] == "GENE":
                bk_genes = bk_genes[1:]

        else:
            df.columns = df.iloc[0,:].tolist()  # Transposing garbles things, so decide columns after transposing
            df = df.drop(0, axis = 0) # Use the first row as column names, then drop it

            st.write(df.head())
            content = df.columns.tolist()
            Gene_column = content[0]
            if "Annotation/Divergence" in content:
                  # Convert the column names
                search_word = '([^\ \(]*)\ \(.*'

                for i in range(1, len(content)):
                    match = re.search(search_word, content[i])
                    if match:
                        content[i] = match.group(1).replace(' ', '_')
                df.columns = content # Rename temporarily
                df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for excel compatibility

                pattern = "([^|]*)"
                repatter = re.compile(pattern)
                f_annotation = lambda x: repatter.match(x).group(1)
                df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
        #       df.loc[:,'Annotation/Divergence'] = df.apply(lambda x: re.sub(r'([^|]*).*', r'\1', x['Annotation/Divergence']), axis=1)
                # Drop everything before Annotation/Divergence
                df = df.loc[:,'Annotation/Divergence':]
                content = df.columns.tolist()
                content[0] = 'Gene'
                df.columns = content
                Gene_column = "Gene"
                st.write("Converted Annotation/Divergence to gene symbols.")

            elif "Gene" in content:
                Gene_column =  "Gene"
            else:
                Gene_column =  st.selectbox(
                'Select gene column',
                content)

            bk_genes = df[Gene_column].values
        n_background = len(set(df[Gene_column].to_list()))
        st.write('Background gene number: ' + str(n_background))
        return n_background

#####
# --- Initialising SessionState ---
if "decouplercalc" not in st.session_state:
      st.session_state.decouplercalc = False
if "ORA" not in st.session_state:
      st.session_state.ORA = False

# Save inside temp
# --- Initialising SessionState ---
if "dc_temp_dir" not in st.session_state:
    st.session_state.dc_temp_dir = True
    dc_temp_dir = "temp/" + str(round(time.time()))
    if not os.path.exists('temp'):
        os.mkdir('temp')
    else:
        clear_old_directories("temp")
        clear_old_files("temp")
    os.mkdir(dc_temp_dir)
    st.session_state.dc_temp_dir = dc_temp_dir
else:
    dc_temp_dir = st.session_state.dc_temp_dir

# Control for loading progeny

if "net" not in st.session_state:
    st.session_state.net = None

if "num_progeny" not in st.session_state:
    st.session_state.num_progeny = "500"

if 'up_list' not in st.session_state:
    st.session_state.up_list = None
if 'down_list' not in st.session_state:
    st.session_state.down_list = None
if 'P_column' not in st.session_state:
    st.session_state.P_column = None
if 'rank_source' not in st.session_state:
    st.session_state.rank_source = None
if 'Loading_column' not in st.session_state:
    st.session_state.Loading_column = None
# Sign-inversion flag — stores the state of the inv_switch checkbox during rank/score
# calculation, referenced later in the results section (activity display and output zip name).
if 'dc_inverted' not in st.session_state:
    st.session_state.dc_inverted = False

#############################


st.markdown('''## Signal pathway and TF activity inference using decoupleR
##### For rank mode, upload DEG result file, PCA loading result file, or rank file
###### e.g.) FD-unshrunk DESeq2 file or PCA loadings file
###### decoupler originally uses stat values from DESeq2 or t vaslue from limma. PCA loadings can be used to identify pathways associated with specific PCs.
---
''')

use_upload = "No"

Analysis_mode = st.radio(
    "##### Analysis mode:",
    ('Rank','Over-representation'), key='Rank')
st.markdown("---")


if Analysis_mode == "Rank":
    input_file_type = st.radio(
    "Data format of DESeq2, PCA loading result or rank file:",
    ('tsv','csv', 'excel', 'rank'), index = 0)
    st.write("DESeq2/PCA loading results: tsv, csv, excel; rank file: rank")

    rnk_input = False

    uploaded_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx','rnk','rank'])
    if uploaded_file is not None:
        if input_file_type == "csv":
            df = read_csv(uploaded_file, index_col = 0)
        elif input_file_type == 'tsv':
            df = read_csv(uploaded_file, sep = '\t', index_col = 0)
        elif input_file_type == 'rank':
            rnk_input = True
            df = read_csv(uploaded_file, sep = '\t', index_col = 0, header = None)
        else:
            df = read_xl(uploaded_file, index_col = 0)

        down_file_name = os.path.basename(uploaded_file.name)

        df.iloc[0:3,:]

else: #ORA
    ORA_mode = st.radio(
    "##### How to provide gene list:",
    ('DEG/PCA loading file','Cluster info file', "Input genes"), key='DEG result file')
    n_background = None
    set_back = False

    if ORA_mode == 'Cluster info file':
        cluster_file_type = st.radio(
            "Data from:",
            ('auto', 'tsv', 'csv', 'excel'))
        cluster_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx'])
        if cluster_file is not None:
            if cluster_file_type == 'auto':
                try:
                    df_cluster = read_csv(cluster_file, sep = None)
                except:# excel
                    df_cluster = read_excel(cluster_file)
            if cluster_file_type == "csv":
                df_cluster = read_csv(cluster_file)
            elif cluster_file_type == 'tsv':
                df_cluster = read_csv(cluster_file, sep = '\t')
            elif cluster_file_type == 'excel':
                df_cluster = read_xl(cluster_file)


            st.write("Preview of uploaded data:")
            st.dataframe(df_cluster.head())


            if "cluster_submitted" not in st.session_state:
            	st.session_state.cluster_submitted = False


            # Roughly auto-detect the gene / cluster columns. Common column names are
            # matched in priority order, ignoring case and separators; if none match,
            # fall back to a substring match, then to column 0. The user can still
            # override via the selectbox.
            def _guess_col_index(columns, candidates):
                norm = [re.sub(r'[^a-z0-9]', '', str(c).lower()) for c in columns]
                cand = [re.sub(r'[^a-z0-9]', '', c.lower()) for c in candidates]
                # 1) Prefer an exact match after normalization, in priority order
                for cn in cand:
                    if cn in norm:
                        return norm.index(cn)
                # 2) Column names containing a candidate (e.g. 'seurat_clusters'->'cluster', 'Gene.symbol'->'gene')
                for cn in cand:
                    for i, n in enumerate(norm):
                        if cn and cn in n:
                            return i
                return 0

            _gene_cands = ["gene", "genesymbol", "genename", "gene_symbol",
                           "gene_name", "symbol", "genes", "geneid", "gene_id",
                           "feature", "featurename", "name", "names"]
            _cluster_cands = ["cluster", "clusters", "seuratclusters", "louvain",
                              "leiden", "celltype", "cell_type", "annotation",
                              "ident", "module", "group", "groups", "subtype",
                              "class", "category", "label"]
            _gene_idx = _guess_col_index(df_cluster.columns, _gene_cands)
            _cluster_idx = _guess_col_index(df_cluster.columns, _cluster_cands)

            with st.form("Set column"):
                # Allow user to select column names
                gene_column = st.selectbox("Select the column containing gene names:", df_cluster.columns, index=_gene_idx)
                cluster_column = st.selectbox("Select the column containing cluster information:", df_cluster.columns, index=_cluster_idx)

                # Get unique clusters
                clusters = sorted(df_cluster[cluster_column].unique())
                column_submitted = st.form_submit_button("Set gene and cluster columns")

            with st.form("Choose cluster"):
                selected_cluster = st.multiselect("Cluster:", clusters)
                cluster_submitted = st.form_submit_button("Select clusters")
                st.session_state.cluster_submitted = True


            if st.session_state.cluster_submitted:
#                cluster_genes = df_cluster[df_cluster[cluster_column] == selected_cluster][gene_column].tolist()
                cluster_genes = df_cluster[df_cluster[cluster_column].isin(selected_cluster)][gene_column].tolist()
                gene_list = list(set(cluster_genes))
                st.write(f"{len(gene_list)} genes in cluster {selected_cluster}:")
                st.write('Gene list: ' + ' '.join(gene_list[:10]))
                st.markdown("By default, all genes in the gene sets are used as background. However, all genes in the DEG analysis are a better background. To do this, define background genes.")

                set_back = st.checkbox('Set background genes?', value=False)
                if set_back:
                    n_background = set_back_func()

    elif ORA_mode == 'Input genes':
        st.markdown("##### Or input genes (comma, semicolon, space, CR separated):")
        genes = st.text_input("genes",label_visibility = 'collapsed')
        gene_list = []
        if len(genes) > 0:
#            if ',' not in genes:
#                gene_list = genes.split(' ')
#            else:
#                genes =  ''.join(genes.split()) # remove whitespace
#                gene_list = genes.split(',')
            raw_genes = re.split(r'[,;\s]+', genes)
            # Remove spaces from each gene name and filter out empty strings
            gene_list = [re.sub(r'\s', '', gene) for gene in raw_genes if gene.strip()]

            genes = list(filter(lambda x: x != "", genes)) # remove whitespace
            gene_list =sorted(set(gene_list), key=gene_list.index)
            st.write(gene_list[:3])
            st.markdown("By default, all genes in the gene sets are used as background. However, all genes in the DEG analysis are a better background. To do this, define background genes.")

            set_back = st.checkbox('Set background genes?', value=False)
            if set_back:
                n_background = set_back_func()


    else: # use DEG file

        if "up" not in st.session_state:
            st.session_state.up = None
        if "down" not in st.session_state:
            st.session_state.down = None

        use_upload = 'Yes' # Yes when there is no deseq2 result yet
        df_res = None
        if 'deseq2' in st.session_state:
            st.write("There is a deseq2 result in the cache. If you use it, do not upload a new file.")
            if st.session_state.deseq2 is not None:
                use_upload = st.radio("Upload new file?", ('Yes','No'), index = 1)
            if use_upload == "No" and "df_res" not in st.session_state: # build df_res
                if 'df_res' not in st.session_state:
                    df_res = st.session_state.deseq2
                    df_res['Gene'] = df_res.index
                    if  "deseq2_uploaded_file_name" in st.session_state:
                        file_name_head = st.session_state.deseq2_uploaded_file_name
                    else:
                        file_name_head = "res"
                    input_file_type = 'tsv'
                    if "Row_name" in df_res.columns.to_list(): # when Row_name is present
                        df_res = df_res.set_index('Row_name')
                        df_res.index.name = "Gene"
                    st.session_state.df_res = df_res # record into df_res
            elif "df_res" in st.session_state:
                df_res = st.session_state.df_res
            else:
                st.write("something is wrong...")



        if use_upload == 'Yes': # when using DEG results, df_res
    #        st.session_state.deseq2 = None
            input_file_type = st.radio(
                "Data from:",
                ('auto', 'tsv', 'csv', 'excel'))
            uploaded_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx'])
            if uploaded_file is not None:
                if input_file_type == 'auto':
                    try:
                        df_res = read_csv(uploaded_file, sep = None)
                    except:# excel
                        df_res = read_excel(uploaded_file)


                if input_file_type == "csv":
                    df_res = read_csv(uploaded_file)
                elif input_file_type == 'tsv':
                    df_res = read_csv(uploaded_file, sep = '\t')
                elif input_file_type == 'excel':
                    df_res = read_xl(uploaded_file)
            #    st.session_state.deseq2 = df_res
                st.session_state.df_res = df_res
                file_name_head = os.path.splitext(uploaded_file.name)[0]
                st.session_state.deseq2_uploaded_file_name = file_name_head
            #    if 'seurat_res' not in st.session_state: # True once seurat processing has been done
            #        st.session_state.seurat_res = False

            else:
                sys.exit(1)
           ##### file upload

        if df_res is not None:
            if 'gene_list' not in st.session_state:
                st.session_state.gene_list = None

            st.write(df_res.head(3))


#            if use_upload == 'Yes': # when Seurat is clicked
    #        if 'seurat_res' not in st.session_state: # True once seurat processing has been done
    #            st.session_state.seurat_res = False
    #        elif not st.session_state.seurat_res: # when seurat processing hasn't been done yet
            seurat = st.checkbox('Seurat resuls?', value=False)
            if seurat:
#                df_res.columns = ['col', 'p_val','avg_log2FC','pct.1','pct.2','p_val_adj','cluster','gene']
#                df_res = df_res.drop("col", axis = 1)

            #    st.write(df_res.head())

                # Identify the unique clusters
                clusters = df_res['cluster'].unique()
                #clusters = list(set(df_res['cluster']))
            #    st.write(clusters)
            #    st.write(f"Unique clusters: {clusters}")

                # Create a list to hold each cluster's DataFrame
                cluster_dfs = []

                for cluster in clusters:
                    # Filter the data for this cluster
                    cluster_data = df_res[df_res['cluster'] == cluster].copy()

            #        st.write(f"Processing cluster {cluster}, shape: {cluster_data.shape}")
                    # Set the 'gene' column as the index
                    cluster_data = cluster_data.set_index('gene')
                    # Drop the 'cluster' column
                    cluster_data = cluster_data.drop('cluster', axis=1)
                    # Rename columns, prefixing with the cluster number
                    new_columns = [f'{cluster}_{col}' for col in cluster_data.columns]
                    cluster_data.columns = new_columns
                    # Add to the list of cluster DataFrames
                    cluster_dfs.append(cluster_data)

                # Merge all cluster DataFrames
                result_df = pd.concat(cluster_dfs, axis=1)

#                # Reorder columns so 'gene' comes first
#                cols = ['gene'] + [col for col in result_df.columns if col != 'gene']
#                result_df = result_df[cols]
                df_res = result_df
                df_res["Gene"] = df_res.index.to_list()
                st.write(df_res.head(3))
                #st.session_state.seurat_res = True — doing this breaks re-entry when coming back from the start

            content = df_res.columns.tolist()
            p_patterns = ['p.val', 'pvalue', 'p-val', 'p val', 'p_val', 'pval']
            pvalue = [i for i in content if any(p in i.lower() for p in p_patterns)] #and 'adj.pval' not in i.lower()]
            fc_patterns = ['log2fc', 'fold change', 'log2foldchange', 'coef', 'logfc']
            fc = [i for i in content if any(pattern in i.lower() for pattern in fc_patterns)]

            # Auto-detection of PCA loadings
            loading_patterns = ['pc', 'loadings', 'component']
            loadings_cols = [i for i in content if any(p in i.lower() for p in loading_patterns)]

            # If there is no P-value/FDR column but there is a PC column, treat it as PCA loadings
            is_pca_loading = (len(pvalue) == 0 and len(loadings_cols) > 0)

            if is_pca_loading:
                st.info("🔍 PCA loadings file detected (no p-value columns found, PC columns present)")
                ora_mode_auto = 'PCA loadings'

                # If none are found, use all numeric columns as candidates
                if not loadings_cols:
                    loadings_cols = df_res.select_dtypes(include=[np.number]).columns.tolist()

                Loading_column = st.selectbox('Select PCA loading column', loadings_cols)
                file_name_add = Loading_column
                P_column = None  # P_column is not used
                FC_column = None
            else:
                st.info("📊 DEG result file detected (p-value columns found)")
                ora_mode_auto = 'DEG'

                gene = [i for i in content if (i not in pvalue) and (i not in fc)]
                P_column = st.selectbox(
                    'Select adjusted P-value column',
                    pvalue)
                # Jaro-Winkler distance method
                #JW_dist = [Levenshtein.jaro_winkler(P_column, x) for x in fc]

                JW_dist = [jaro_winkler_similarity(P_column, x) for x in fc]
                try:
                    FC_column = st.selectbox(
                        'Select FC column',
                        fc, index = JW_dist.index(max(JW_dist)))
                except:
                    FC_column = st.selectbox(
                        'Select FC column', fc)

                file_name_add = P_column
                file_name_add = file_name_add.replace('.adj.pvalue','')
                file_name_add = file_name_add.replace(' adj. p-value','')

            file_name = file_name_add

            set_gene = st.checkbox("Specify gene column?", value=False)

            if set_gene:
                if is_pca_loading:
                    gene_for_selection = [i for i in content if i not in loadings_cols]
                else:
                    gene_for_selection = gene
                Gene_column =  st.selectbox(
                'Select gene column',
                gene_for_selection)
            else:

                if "Annotation/Divergence" in content:
                    pattern = "([^|]*)"
                    Gene_column = 'Annotation/Divergence'
                    df_res.loc[:,'Annotation/Divergence'] = df_res.apply(lambda x: re.sub(r'([^|]*).*', r'\1', x['Annotation/Divergence']), axis=1)
                    st.write("Converted Annotation/Divergence to gene symbols.")
                elif "Gene" in content:
                    Gene_column =  "Gene"
                else:
                    if is_pca_loading:
                        gene_for_selection = [i for i in content if i not in loadings_cols]
                    else:
                        gene_for_selection = gene
                    Gene_column =  st.selectbox(
                    'Select gene column',
                    gene_for_selection)

            if use_upload == 'Yes':
                # Make the index the Gene column
                df_res.index = df_res[Gene_column].tolist()

            if 'df_res' in st.session_state:
                st.session_state.df_res = df_res

            with st.form("Basic settings:"):
                if is_pca_loading:
                    # PCA loadings mode: top N selection only
                    st.info("📊 PCA loadings mode: Select top N genes by loading values")
                    up_or_down = st.radio("Positive or negative loadings:", ('Positive','Negative'))
                    top_n = st.number_input('Number of top genes', min_value =1, step = 1, value=50)
                    set_back = st.checkbox('Set background genes?', value=False)
                    st.markdown("By default, all genes in the gene sets are used as background. However, all genes in the analysis are a better background.")
                    ssubmitted_basic = st.form_submit_button("Change the parameters")
                    up=None
                    down=None
                    df_thre  = None

                    # PCA loadings-mode processing
                    df_thre = df_res.copy(deep=True)
                    df_thre = df_thre.dropna(subset=[Loading_column])  # remove NA

                    # Sort by absolute value
                    df_thre = df_thre.sort_values(Loading_column, ascending=False, key=abs)

                    # Split by Positive or Negative loadings
                    if up_or_down == 'Positive':
                        up = df_thre[df_thre[Loading_column] > 0].index.to_list()
                        down = []
                    else:
                        down = df_thre[df_thre[Loading_column] < 0].index.to_list()
                        up = []

                else:
                    # DEG mode: original behavior
                    p_or_top = st.radio(
                        "P threshold or top/bottom:",
                        ('P_threshold','top', 'both'),
                        help="P_threshold: Select all genes meeting thresholds | top: Select top N genes (ignores P-value) | both: Apply thresholds then select top N | Note: FC threshold (default=0) applies to all modes when set >0"
                    )
                    up_or_down = st.radio("Up or down genes:", ('Up','Down'))
                    sort_val = sort_val = st.radio("Top based on:", ('FC','P value'), index = 0,
                        help="This setting is only used when 'top' or 'both' mode is selected")
                    p_thre = st.number_input('Threshold for adjusted P', min_value =0.000, max_value=1.000,
                    step =0.002, value=0.050)
                    FC_thre = st.number_input('Threshold for log FC', min_value =0.0, step =0.1, value=0.0)

                    top_n = st.number_input('Number of top genes', min_value =1, step = 1, value=50)

                    st.write("Top genes include only those that meet the adjusted P-value threshold.")
                    set_back = st.checkbox('Set background genes?', value=False)
                    st.markdown("By default, all genes in the gene sets are used as background. However, all genes in the DEG analysis are a better background. To do this, define background genes.")
                    ssubmitted_basic = st.form_submit_button("Change the parameters")
                    up=None
                    down=None
                    df_thre  = None

                    if p_or_top == 'top': # force p_thre to 1 when only 'top' is used
                        p_thre = 1


                    # Added after the "Basic settings:" form, before building df_thre
                    # Check for and exclude genes with FC=0 and p=0
                    problematic_mask = (df_res[FC_column] == 0) & (df_res[P_column] == 0)
                    if any(problematic_mask):
                        st.warning(f"Found {sum(problematic_mask)} genes with FC=0 and p=0 in the DEG results.")
                        excluded_genes = df_res.loc[problematic_mask, Gene_column].tolist()
                        st.write("These genes will be excluded from ORA analysis:", ', '.join(excluded_genes[:10]),
                                 "..." if len(excluded_genes) > 10 else "")

                        # Exclude from df_res
                        df_res = df_res[~problematic_mask]

                    df_thre = df_res.copy(deep=True)
                    df_thre = df_thre[df_thre[P_column] < p_thre]
                    df_thre = df_thre[abs(df_thre[FC_column]) > FC_thre]
                    if sort_val == "P value":
                        df_thre =df_thre.sort_values(P_column, ascending=True)
                        up = df_thre[df_thre[FC_column]>0].index.to_list()
                        down = df_thre[df_thre[FC_column]<0].index.to_list()
                    else:
                        df_thre = df_thre.sort_values(FC_column, ascending=False)
                        up = df_thre[df_thre[FC_column]>0].index.to_list()
                        df_thre = df_thre.sort_values(FC_column, ascending=True)
                        down = df_thre[df_thre[FC_column]<0].index.to_list()
                # Top N selection (DEG mode only)
                if not is_pca_loading and p_or_top in ["top",  "both"]:
                    up = up[:top_n]
                    down = down[:top_n]

                # Top N selection for PCA loadings mode (already filtered above, just limit here)
                if is_pca_loading:
                    up = up[:top_n]
                    down = down[:top_n]

                up = sorted(set(up), key=up.index) # remove duplicates
                down = sorted(set(down), key=down.index)

                st.session_state.up = up
                st.session_state.down = down
            try:
                if len(df_thre) > 0:
                    # For PCA loadings mode, handle Positive/Negative
                    if is_pca_loading:
                        if up_or_down == "Positive":
                            st.write(','.join(st.session_state.up))
                            st.write("Number of genes: " + str(len(up)))
                            gene_list = st.session_state.up
                        else:
                            st.write(','.join(st.session_state.down))
                            st.write("Number of genes: " + str(len(down)))
                            gene_list = st.session_state.down
                    else:
                        # DEG mode
                        if up_or_down == "Up":
                            st.write(','.join(st.session_state.up))
                            st.write("Number of genes: " + str(len(up)))
                            gene_list = st.session_state.up
                        else:
                            st.write(','.join(st.session_state.down))
                            st.write("Number of genes: " + str(len(down)))
                            gene_list = st.session_state.down
                    st.session_state.gene_list = gene_list
            except:
                pass



        if set_back:
            #bk_genes = df_res[Gene_column].values
            n_background = len(set(df_res[Gene_column].to_list()))
            st.write('Background gene number: ' + str(n_background))

        gene_list = st.session_state.gene_list

        # Generate the file name
        if is_pca_loading:
            gene_list_file = Loading_column + "." + up_or_down + "-" + str(top_n) + '.txt'
        else:
            if p_or_top == 'top':
                gene_list_file = P_column + "." + up_or_down + "-" + str(top_n) + '.txt'
            else:
                gene_list_file = P_column + "." + up_or_down + ".p" + str(p_thre) + '.txt'

        tsv_string = '\n'.join(gene_list)


        st.download_button(
            label="Download the gene list",
            data=tsv_string,
            file_name=gene_list_file,
            mime="text/tsv"
        )



if 'df' in locals()  or 'gene_list' in locals() or 'df_res' in locals(): # when a df or genes have been entered


    if Analysis_mode == "Rank":
        generated_rnk = False
        use_stat = False
        rank_calc = False
        rank_metric = None
        if not rnk_input:
            # Copy the index into a Gene column
            df['Gene'] = df.index
            # Remove the index name
            df.index.name = None
            content = df.columns.tolist()

            # Auto-detection logic
            p_patterns = ['p.val', 'pvalue', 'p-val', 'p val', 'p_val', 'pval']
            pvalue = [i for i in content if any(p in i.lower() for p in p_patterns) and 'adj.pval' not in i.lower()]
            loading_patterns = ['pc', 'loadings', 'component']
            loadings_cols = [i for i in content if any(p in i.lower() for p in loading_patterns)]

            # If there is no P-value/FDR column but there is a PC column, treat it as PCA loadings
            is_pca_loading = (len(pvalue) == 0 and len(loadings_cols) > 0)

            if is_pca_loading:
                st.info("🔍 PCA loadings file detected (no p-value columns found, PC columns present)")
                rank_source = 'PCA loadings'
            else:
                st.info("📊 DEG result file detected (p-value columns found)")
                rank_source = 'P values (DEA results)'

            if rank_source == 'P values (DEA results)':
                rank_metric = st.radio(
                    "Ranking metric:",
                    ('sign(LFC) x -log10(P)', 'LFC x -log10(p)', "DESeq2 stat/limma t"), index = 0)
                    # calculate stat value
        if rank_metric ==  "DESeq2 stat/limma t" and not rnk_input and rank_source == 'P values (DEA results)':
            # Bug fix: a substring match ('stat' in i) or ('t' in i) would pick up
            # any column containing 't', so restrict to a trailing `.stat`/`_stat`
            # suffix, or an exact match to `stat`/`t`.
            def _is_stat_col(c):
                cl = c.lower()
                return (cl.endswith('.stat') or cl.endswith('_stat')
                        or cl in ('stat', 't'))
            statvalue = [i for i in content if _is_stat_col(i)]
            if not statvalue:
                st.info("Auto-detection found no stat-like column "
                        "(expected `<comp>.stat`, `stat`, or `t`). "
                        "Showing all columns — pick manually.")
                statvalue = content
            stat_column = st.selectbox('Select stat column', statvalue)
            inv_switch = st.checkbox(
                'Invert the sign', key='inv_switch_stat',
                help="When ON, inverts the sign of stat (stat -> -stat). This flips "
                     "the positive/negative direction of the downstream activity "
                     "(e.g. positive = activation becomes suppression in the original "
                     "data). If the original comparison is `A vs B`, this is "
                     "effectively an analysis in the `B vs A` direction.")
            if inv_switch:
                st.warning(
                    "🔁 **Sign inverted**: the sign of stat will be inverted."
                    " Interpret the resulting activity as **positive = suppressed "
                    "in the original data, negative = activated in the original "
                    "data**. The output zip name will also get an `_inverted` suffix.")
            st.session_state.dc_inverted = bool(inv_switch)

        elif not rnk_input and rank_source == 'P values (DEA results)':
            generated_rnk = True # when decoupler built the rnk file internally
            st.write("Select pvalue and logFC")
            # pvalue was already defined via auto-detection
            fc = [i for i in content if ('log2FC' in i) or ('Fold Change' in i) or ('log2FoldChange' in i) or ('coef' in i) or ('logFC' in i)]
            gene = [i for i in content if (i not in pvalue) and (i not in fc)]
            P_column = st.selectbox('Select P-value column', pvalue)
            stat_column = re.match(r'([^\.]+)', P_column).group(1) # rename it
            # Jaro-Winkler distance method
            JW_dist = [jaro_winkler_similarity(P_column, x) for x in fc]
            try:
                FC_column = st.selectbox(
                    'Select FC column',
                    fc, index = JW_dist.index(max(JW_dist)))
            except:
                FC_column = st.selectbox(
                    'Select FC column', fc)

            if "Gene" in content:
                Gene_column =  "Gene"
            elif "Symbol" in content:
                Gene_column =  "Symbol"
            else:
                Gene_column =  st.selectbox(
                'Select gene column',
                gene)

            inv_switch = st.checkbox(
                'Invert the sign', key='inv_switch_pfc',
                help="When ON, inverts the sign of the score "
                     "(sign(LFC) x -log10(P), etc.). This flips the "
                     "positive/negative direction of the downstream activity "
                     "(e.g. positive = activation becomes suppression in the "
                     "original data). If the original comparison is `A vs B`, "
                     "this is effectively an analysis in the `B vs A` direction.")
            if inv_switch:
                st.warning(
                    "🔁 **Sign inverted**: the sign of the score (P-value + FC) "
                    "will be inverted. Interpret the resulting activity as "
                    "**positive = suppressed in the original data, negative = "
                    "activated in the original data**. The output zip name will "
                    "also get an `_inverted` suffix.")
            st.session_state.dc_inverted = bool(inv_switch)

            df_sub = df[[P_column, FC_column]]
            df_score = calc_rank(df, P_column, FC_column, rank_metric, Gene_column, inv_switch)
            stat_column = 'score'
            mat = df_score.transpose()
            rank_calc = True
            st.write(mat.iloc[:,:10])
            df = df_score

            # If P_column changed, wipe the files
            if st.session_state.P_column != P_column:
                shutil.rmtree(dc_temp_dir)
                os.mkdir(dc_temp_dir)
                st.session_state.P_column = P_column

            # Save to session state (for later reference)
            st.session_state.rank_source = 'P values (DEA results)'

        elif not rnk_input and rank_source == 'PCA loadings':
            # PCA loadings mode
            generated_rnk = True
            st.write("Select PCA loadings column")

            # Patterns for loadings columns (PC1, PC2, etc.)
            loading_patterns = ['pc', 'loadings', 'component']
            loadings_cols = [i for i in content if any(p in i.lower() for p in loading_patterns)]

            # If none are found, use all numeric columns as candidates
            if not loadings_cols:
                loadings_cols = df.select_dtypes(include=[np.number]).columns.tolist()

            Loading_column = st.selectbox('Select PCA loading column', loadings_cols)
            stat_column = Loading_column

            # Select the Gene column
            gene = [i for i in content if i not in loadings_cols]
            if "Gene" in content:
                Gene_column = "Gene"
            elif "Symbol" in content:
                Gene_column = "Symbol"
            else:
                Gene_column = st.selectbox('Select gene column', gene)

            inv_switch = st.checkbox(
                'Invert the sign', key='inv_switch_pca_load',
                help="When ON, inverts the sign of the PCA loading "
                     "(loading -> -loading). The downstream activity's "
                     "positive/negative direction should then be interpreted as "
                     "involvement of TFs/pathways in the direction opposite the "
                     "original PC axis.")
            if inv_switch:
                st.warning(
                    "🔁 **Sign inverted (PCA loading)**: the sign of the loading "
                    "will be inverted. Interpret the resulting activity as "
                    "**positive = TF/pathway contributing in the negative "
                    "direction on the original PC axis**, **negative = "
                    "contributing in the positive direction**. The output zip "
                    "name will also get an `_inverted` suffix.")
            st.session_state.dc_inverted = bool(inv_switch)

            # Convert the loadings values into a rank file
            df_score = df[[Gene_column, Loading_column]].copy()
            df_score = df_score.dropna()  # remove NA
            df_score.columns = ['Gene', 'score']
            df_score = df_score.set_index('Gene')

            # Invert if needed
            if inv_switch:
                df_score['score'] = -1 * df_score['score']

            # Sort by score (descending)
            df_score = df_score.sort_values('score', ascending=False)
            stat_column = 'score'
            mat = df_score.transpose()
            rank_calc = True
            st.write(mat.iloc[:,:10])
            df = df_score

            # If Loading_column changed, wipe the files
            if st.session_state.P_column != Loading_column:
                shutil.rmtree(dc_temp_dir)
                os.mkdir(dc_temp_dir)
                st.session_state.P_column = Loading_column  # store in P_column for PCA loadings mode too

            # Save to session state (for later reference)
            st.session_state.rank_source = 'PCA loadings'
            # Unified into P_column (for PCA loadings this holds the Loading_column name)

        else: # rank file
            stat_column = 'Rank'
            df.columns = ['Rank']
            # Direct .rnk upload has no invert UI, so explicitly clear the flag
            st.session_state.dc_inverted = False

        if not rank_calc:

            if list(df.index.duplicated()).count(True) > 0:
                st.markdown("#### There are duplicated genes.")
                st.write('Dupliated genes:' +  ', '.join(list(df[df.index.duplicated()].index)))
                st.write("The first instances will be kept.")
                st.markdown("---")
                df = df[~df.index.duplicated(keep='first')]


            try:
                mat = df[[stat_column]].T
                # Apply inversion if inv_switch is set (for DESeq2 stat/limma t)
                if 'inv_switch' in dir() and inv_switch:
                    mat = mat * -1
                st.write(mat.iloc[:,:10])
            except:
                st.markdown("#### Error. Prerank file?")
                sys.exit(1)


#--------------------------------------
    st.markdown("---")

    # ===== DB type × algorithm correspondence table (always-visible expander) =====
    with st.expander("📖 DB type × algorithm correspondence table (click to expand)"):
        st.markdown("""
**The input type × DB type combination determines the appropriate algorithm** (the UI filters automatically):

| DB type | Examples | Recommended for Rank (★ = primary reference) | Recommended for ORA |
|-----------|-----|----------------|----------------|
| 🔵 **Unweighted** | mSigDB Hallmark / KEGG / Reactome / GO BP, standard Enrichr GMTs | **GSEA ★** (Subramanian 2005), ulm, consensus | **Fisher's** (Hypergeometric) |
| ⚖️ **Weighted** (+only) | Enrichr ChIP-seq, Epigenomics_Roadmap | **mlm ★ / ulm ★ / wsum_norm ★** (decoupler benchmark top 3) | (weight ignored — not recommended) |
| ⚡ **Signed** (±) | CollecTRI, DoRothEA, OmniPath core | **ulm ★** (Müller-Dott 2023), viper (alt) | (sign is lost — not recommended) |
| ⚡⚖️ **Signed-Weighted** | PROGENy | **mlm ★** (PROGENy tutorial primary), ulm/wsum_norm (benchmark top), consensus | (not recommended) |

💡 Once a DB is selected, only the appropriate algorithm choices are shown automatically.

**Primary references**:
- decoupler benchmark top 3 (mlm/ulm/wsum) → Badia-i-Mompel et al. *Bioinformatics Advances* 2022
- CollecTRI recommends ulm → Müller-Dott et al. *NAR Genom Bioinform* 2023
- PROGENy mlm tutorial → Schubert et al. *Nat Commun* 2018 + the official decoupler PROGENy tutorial
- GSEA → Subramanian et al. *PNAS* 2005
""")

    if Analysis_mode == 'Rank':
        species = st.radio("Species:", ('mouse','human'), index = check_species_index(df.index.to_list()[:50]))
        path = st.radio(
        "Pathway:",
        ('PROGENy', 'CollecTRI', 'DoRothEA', 'OmniPath',
         'Enrichr (Weighted)',
         'mSigDB', 'Enrichr (Unweighted)', 'Homemade', 'Your own GMT file'))
        st.write("""
        PROGENy [⚡⚖️ Signed-Weighted]: signaling pathway\n
        CollecTRI [⚡ Signed]: TF targets (signed: activation/inhibition)\n
        DoRothEA [⚡ Signed]: TF targets (legacy, with confidence A-D)\n
        OmniPath [⚡ Signed]: signaling network — DB Manager cache (auto-converted for Human+Mouse)\n
        mSigDB / Enrichr (Unweighted) [🔵 Unweighted]: standard gene sets\n
        Enrichr (Weighted) [⚖️ Weighted]: ChIP-seq / Epigenomics scoring (4 libs)
        """)

        with st.expander("📖 Dataset details"):
            st.markdown("""
### ⚡⚖️ Signed-Weighted (sign + continuous weight)

| Dataset | Content | Scale (Human) | Source |
|---------|------|------------|------|
| **PROGENy** | 14 signaling pathways × top N footprint genes (with regression weight) | top=500 -> 7,000 rows | Schubert et al. *Nat Commun* 2018 |

### ⚡ Signed (±1; activation/inhibition)

| Dataset | Content | Scale (Human) | Source |
|---------|------|------------|------|
| **CollecTRI** | TF->target, integrating 22 source DBs (successor to DoRothEA, ★ recommended) | 64,516 (1,201 TFs) | Müller-Dott et al. *NAR Genom Bioinform* 2023 |
| **DoRothEA** | TF->target legacy (integrating ChEA/HTRIdb etc.), A-D confidence | A-D all: 278,677 / A: 6,125 | Holland et al. *Genome Res* 2020 |
| **OmniPath omnipath** (core) | All curated signaling network integration (literature-derived) | ~85k interactions | Türei et al. *Nat Methods* 2016, 2021 |
| **OmniPath pathwayextra** | Pathway interactions beyond core | ~48k | OmniPath |
| **OmniPath kinaseextra** | Kinase-substrate (PhosphoSitePlus, etc.) | ~25k | OmniPath |
| **OmniPath ligrecextra** | Ligand-receptor pairs beyond core | ~7k | OmniPath |
| **OmniPath tf_target** | General TF-target beyond core | ~70k | OmniPath |
| **OmniPath annotations** | Gene-level annotations (cell location, function, etc.) | ~32M rows | OmniPath |
| **OmniPath complexes** | Protein complex composition (binary, no sign) | ~37k | OmniPath |

### ⚖️ Weighted (continuous weight, positive only)

| Dataset | Content | Scale (Human) | Source |
|---------|------|------------|------|
| **Enrichr ENCODE_TF_ChIP-seq_2014** | TF binding (ChIP-seq) + binding score | ~500 terms | ENCODE |
| **Enrichr Epigenomics_Roadmap_HM_ChIP-seq** | Histone mark ChIP-seq + signal | ~384 terms | NIH Roadmap |
| **Enrichr TF-LOF_Expression_from_GEO** | TF loss-of-function expression score | ~270 terms | GEO meta-analysis |
| **Enrichr Mouse_Gene_Atlas** | Mouse tissue expression scores | ~96 terms | BioGPS |

### 🔵 Unweighted (gene set membership only)

| Dataset | Content | Scale (Human) | Source |
|---------|------|------------|------|
| **mSigDB Hallmark** (h.all) | 50 hallmark biological states | 50 terms | Liberzon et al. *Cell Syst* 2015 |
| **mSigDB Reactome** (c2.cp.reactome) | Reactome pathways | ~1,700 terms | Reactome.org |
| **mSigDB GOBP** (c5.go.bp) | GO Biological Process | ~7,600 terms | Gene Ontology |
| **mSigDB KEGG legacy / medicus** | KEGG pathways | ~200 / 600 terms | KEGG |
| **mSigDB WikiPathways** | Community-curated pathways | ~700 terms | WikiPathways |
| **mSigDB c8.all** | Cell type signature | ~700 terms | mSigDB |
| **Enrichr (Unweighted)** | 254 gene set libraries (TF, drug, disease, cell type, etc.) | varies | maayanlab.cloud/Enrichr |
| **Homemade** | User-defined gmt | varies | manually placed |

💡 The **DB Manager** (Pathway Analysis section) can auto-update all data; Mouse is auto-converted via MGI 1:1 orthologs.
""")
    else:
        species = st.radio("Species:", ('mouse','human'), index = check_species_index(gene_list[:50]))

        # ORA mode: only Unweighted (binary) is shown
        # signed (CollecTRI/DoRothEA/OmniPath) and weighted lose their meaning in ORA
        # -> Rank mode should be used instead
        path = st.radio(
            "Pathway:",
            ( 'Pathway_summary','TF_summary', 'Celltype_summary',
              'mSigDB', 'Enrichr (Unweighted)', 'Homemade', 'Your own GMT file'),
            index = 0)
        st.write("""
        🔵 ORA mode only supports **Unweighted (binary)** gene sets\n
        Pathway/TF/Celltype_summary: run ORA across multiple DBs at once\n
        mSigDB / Enrichr (Unweighted): standard gene sets\n
        To analyze ⚡ Signed (CollecTRI/DoRothEA/OmniPath) or ⚖️ Weighted data, switch to **Rank mode**
        """)

    if path == 'PROGENy':
        # Read from the OmniPath cache (DB Manager): progeny_top{N}__{org}__YYYYMMDD.parquet
        import glob
        org = "human" if species == "human" else "mouse"
        # Search for available top-N values
        avail = {}
        for n in [100, 300, 500, 1000]:
            files = sorted(glob.glob(f"./db/OmniPath_cache/progeny_top{n}__{org}__*.parquet"))
            if files:
                avail[str(n)] = files[-1]
        if not avail:
            st.error(f"PROGENy cache not found ({org}).\n"
                    "Please fetch it from DB Manager -> OmniPath tab.")
            st.stop()
        num_progeny = st.radio("Number of top genes per pathway:",
                              list(avail.keys()),
                              index=min(2, len(avail)-1),  # default 500
                              help="500 is recommended (high reliability + sample size). Higher values include more low-weight genes.")
        net = pd.read_parquet(avail[num_progeny])
        source='source'
        target='target'
        weight = 'weight'
        st.session_state.net = net
        st.session_state.num_progeny = num_progeny
        st.caption(f"📁 {os.path.basename(avail[num_progeny])} ({len(net):,} interactions, "
                  f"{net['source'].nunique()} pathways)")

    elif path == 'CollecTRI':
        # Read from the OmniPath cache (latest version auto-fetched via DB Manager)
        import glob
        org = "human" if species == "human" else "mouse"
        ct_files = sorted(glob.glob(f"./db/OmniPath_cache/collectri__{org}__*.parquet"))
        if not ct_files:
            st.error(f"CollecTRI cache not found ({org}).\n"
                    "Please fetch it from DB Manager (Pathway Analysis section) -> OmniPath tab.")
            st.stop()
        op_df = pd.read_parquet(ct_files[-1])
        op_df['weight'] = (op_df['is_stimulation'].astype(int) - op_df['is_inhibition'].astype(int)).astype(float)
        op_df = op_df[op_df['weight'] != 0]
        # Use the gene symbol columns for source/target
        if 'source_genesymbol' in op_df.columns:
            op_df['source'] = op_df['source_genesymbol']
            op_df['target'] = op_df['target_genesymbol']
        net = (op_df[['source', 'target', 'weight']]
               .drop_duplicates(['source', 'target'])
               .reset_index(drop=True))
        st.caption(f"📁 {os.path.basename(ct_files[-1])} ({len(net):,} interactions)")
        source, target, weight = 'source', 'target', 'weight'

    elif path == 'DoRothEA':
        # Read from the OmniPath cache (fetched via DB Manager with A-D + dorothea_level column)
        import glob
        org = "human" if species == "human" else "mouse"
        d_files = sorted(glob.glob(f"./db/OmniPath_cache/dorothea__{org}__*.parquet"))
        if not d_files:
            st.error(f"DoRothEA cache not found ({org}).\n"
                    "Please fetch it from DB Manager -> OmniPath tab (all A-D levels).")
            st.stop()
        op_df = pd.read_parquet(d_files[-1])
        # Select the minimum confidence level (B or higher is recommended)
        conf = st.selectbox("Minimal confidence level:", ("A","B","C","D"), index=1)
        st.write("B is recommended (high quality).")
        conf_levels_map = {'A': ['A'],
                          'B': ['A','B'],
                          'C': ['A','B','C'],
                          'D': ['A','B','C','D']}
        conf_levels = conf_levels_map[conf]
        # Filter on the dorothea_level column (multi-level entries like "B;D" are split)
        if 'dorothea_level' in op_df.columns:
            op_df['_levels'] = op_df['dorothea_level'].astype(str).str.split(';')
            op_df = op_df[op_df['_levels'].apply(lambda lvls: any(l in conf_levels for l in lvls))]
        else:
            st.warning("⚠️ No dorothea_level column — fetch all A-D levels via DB Manager and regenerate")
        # signed weight
        op_df['weight'] = (op_df['is_stimulation'].astype(int) - op_df['is_inhibition'].astype(int)).astype(float)
        op_df = op_df[op_df['weight'] != 0]
        if 'source_genesymbol' in op_df.columns:
            op_df['source'] = op_df['source_genesymbol']
            op_df['target'] = op_df['target_genesymbol']
        net = (op_df[['source', 'target', 'weight']]
               .drop_duplicates(['source', 'target'])
               .reset_index(drop=True))
        st.caption(f"📁 {os.path.basename(d_files[-1])} (level≤{conf}: {len(net):,} interactions)")
        source, target, weight = 'source', 'target', 'weight'

    elif path == 'OmniPath':
        # Load from the DB Manager (db/OmniPath_cache/*.parquet)
        import glob
        op_dir = "./db/OmniPath_cache"
        if not os.path.isdir(op_dir):
            st.error(f"OmniPath cache not found: {op_dir}\n"
                    "Please fetch it from DB Manager (Pathway Analysis section).")
            st.stop()
        # Available datasets (CollecTRI/DoRothEA are excluded since they're offered as separate path options)
        OP_DATASETS = {
            'omnipath':     'Curated signaling network (causal, ±)',
            'pathwayextra': 'Extra pathway interactions',
            'kinaseextra':  'Kinase-substrate interactions',
            'ligrecextra':  'Ligand-receptor pairs',
            'tf_target':    'General TF-target',
            'complexes':    'Protein complexes (binary, no sign; Human only)',
        }
        # By species: human -> __human__, mouse -> __mouse__ (orth)
        # complexes/annotations are shared across organisms (Human only exists)
        org_suffix = "human" if species == "human" else "mouse"
        # Search for the latest parquet for each dataset
        available = {}
        for ds in OP_DATASETS:
            # Human-only datasets (complexes/annotations)
            if ds in ("complexes", "annotations") and species == "mouse":
                continue
            search_org = "human" if ds in ("complexes", "annotations") else org_suffix
            files = sorted(glob.glob(os.path.join(op_dir, f"{ds}__{search_org}__*.parquet")))
            # Also fall back to the legacy format (no organism suffix)
            if not files and species == "human":
                files = sorted([f for f in glob.glob(os.path.join(op_dir, f"{ds}__*.parquet"))
                               if "__human__" not in f and "__mouse__" not in f])
            if files:
                available[ds] = files[-1]
        if species == "mouse":
            st.caption("🔄 Mouse: auto-converted from Human via MGI 1:1 orthologs (through DB Manager)")
        if not available:
            st.error("No OmniPath parquet files found in the cache. Please fetch them via DB Manager.")
            st.stop()

        op_choice = st.selectbox(
            "OmniPath dataset:",
            list(available.keys()),
            format_func=lambda x: f"{x} — {OP_DATASETS[x]}",
        )
        op_file = available[op_choice]
        st.caption(f"📁 {os.path.basename(op_file)}")
        try:
            op_df = pd.read_parquet(op_file)
        except Exception as e:
            st.error(f"Error reading parquet: {e}")
            st.stop()

        # Reshape into decoupler net format (source/target/weight)
        if op_choice == 'complexes':
            # complexes has a components column with ';'-separated members
            if 'components_genesymbols' in op_df.columns:
                rows = []
                for _, r in op_df.iterrows():
                    name = str(r.get('name', ''))
                    members = str(r['components_genesymbols']).split('_')
                    for m in members:
                        if m:
                            rows.append({'source': name, 'target': m, 'weight': 1.0})
                net = pd.DataFrame(rows)
            else:
                st.error("Unexpected complexes parquet format")
                st.stop()
            source, target, weight = 'source', 'target', 'weight'
        else:
            # interactions parquet: source/target + is_stimulation/is_inhibition (boolean)
            if 'is_stimulation' in op_df.columns and 'is_inhibition' in op_df.columns:
                # weight = +1 if stimulation, -1 if inhibition, 0 if both/neither
                op_df['weight'] = (op_df['is_stimulation'].astype(int)
                                  - op_df['is_inhibition'].astype(int)).astype(float)
                # exclude weight=0 (both/unknown)
                op_df = op_df[op_df['weight'] != 0]
            else:
                op_df['weight'] = 1.0
            net = op_df[['source', 'target', 'weight']].copy()
            # Remove duplicate edges (decoupler does not allow duplicates)
            # When multiple weights exist for the same source-target pair, keep the one with max |weight|
            n_before = len(net)
            net['abs_w'] = net['weight'].abs()
            net = (net.sort_values('abs_w', ascending=False)
                      .drop_duplicates(subset=['source', 'target'], keep='first')
                      .drop(columns='abs_w')
                      .reset_index(drop=True))
            n_dedup = n_before - len(net)
            source, target, weight = 'source', 'target', 'weight'

        st.caption(f"Loaded {len(net):,} interactions ({(net['weight']>0).sum():,} stimulation, "
                  f"{(net['weight']<0).sum():,} inhibition)")
        if 'n_dedup' in locals() and n_dedup > 0:
            st.caption(f"⚠️ {n_dedup:,} duplicate edges removed (kept max |weight|)")


    elif path in ['TF_summary', 'Pathway_summary', 'Celltype_summary']:
        source = 'source'
        target = 'target'
        weight = None

        if path == 'TF_summary':
            st.write("### Transcription Factor Activity Summary")
            databases = get_tf_databases(species)  # TF database definitions
            all_results = run_summary_analysis(databases, gene_list, n_background)
            st.stop()

        elif path == 'Pathway_summary':
            st.write("### Pathway Enrichment Summary")
            databases = get_pathway_databases(species)  # pathway database definitions
            all_results = run_summary_analysis(databases, gene_list, n_background)
            st.stop()

        elif path == 'Celltype_summary':
            st.write("### Cell Type Summary")
            databases = get_celltype_databases(species)
            all_results = run_summary_analysis(databases, gene_list, n_background)
            st.stop()


    elif path == 'mSigDB' or path.startswith('Enrichr') or path == 'Homemade':
        source='source'
        target='target'
        weight = None
        if path == 'mSigDB':
            if species == 'mouse':
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "mSigDB_mouse")
            else:
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "mSigDB")
        elif path.startswith('Enrichr'):
            if species == 'mouse':
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "enrichr_gmt_mouse")
            else:
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "enrichr_gmt")
        elif path == 'Homemade':
            if species == 'mouse':
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "custum_gmt_mouse")
            else:
                dir_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "custum_gmt")

        files_file = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        files_file.sort()

        # Filter the multiselect candidates for Enrichr (Unweighted)/(Weighted)
        if path.startswith('Enrichr'):
            _ENRICHR_WEIGHTED = {
                "ENCODE_TF_ChIP-seq_2014.gmt",
                "Epigenomics_Roadmap_HM_ChIP-seq.gmt",
                "Mouse_Gene_Atlas.gmt",
                "TF-LOF_Expression_from_GEO.gmt",
            }
            # Note: 'Unweighted' contains 'weighted' as a substring -> use endswith for a strict check
            if path.endswith('(Weighted)'):
                files_file = [f for f in files_file if f in _ENRICHR_WEIGHTED]
            else:  # Unweighted
                files_file = [f for f in files_file if f not in _ENRICHR_WEIGHTED]

        key_index = None
        net_list = []
        if path == 'mSigDB':
            key_index = [item for item in files_file if "h.all" in item]
        elif files_file:
            key_index = files_file[0]
        GO_name = st.multiselect('Select gene sets',files_file, default = key_index)
        if len(GO_name) > 0:
            for i in GO_name:
                fpath = os.path.join(dir_path, i)
                # decoupler's read_gmt splits on whitespace and doesn't support the
                # gene,score format, so parse tab-separated fields ourselves (this
                # supports term names containing spaces / the weighted format).
                rows = []
                with open(fpath) as f:
                    for line in f:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 3 or not parts[0].strip():
                            continue
                        term = parts[0]
                        for tok in parts[2:]:
                            tok = tok.strip()
                            if not tok:
                                continue
                            if "," in tok:
                                gene, _, w = tok.partition(",")
                                gene = gene.strip()
                                try:
                                    w_val = float(w) if w else 1.0
                                except ValueError:
                                    w_val = 1.0
                            else:
                                gene, w_val = tok, 1.0
                            if gene:
                                rows.append([term, gene, w_val])
                df_one = pd.DataFrame(rows, columns=['source', 'target', 'weight'])
                # Remove duplicates (for the same source-target pair, keep max |weight|)
                df_one['_abs'] = df_one['weight'].abs()
                df_one = (df_one.sort_values('_abs', ascending=False)
                                 .drop_duplicates(['source', 'target'], keep='first')
                                 .drop(columns='_abs')
                                 .reset_index(drop=True))
                net_list.append(df_one)
            net = pd.concat(net_list, ignore_index=True)
            # There can still be duplicates after merging multiple GMTs, so do a final dedup
            if 'weight' in net.columns:
                net['_abs'] = net['weight'].abs()
                net = (net.sort_values('_abs', ascending=False)
                          .drop_duplicates(['source', 'target'], keep='first')
                          .drop(columns='_abs')
                          .reset_index(drop=True))
            # If all weight values are 1.0 (unweighted), pass weight=None
            if path.startswith('Enrichr') and not path.endswith('(Weighted)'):
                weight = None
                source = 'source'
                target = 'target'
            else:
                weight = 'weight' if 'weight' in net.columns else None
                source = 'source'
                target = 'target'

    else:
        uploaded_gmt = st.file_uploader("Upload GMT file", type=['txt','gmt'])
        if uploaded_gmt is not None:
            source='source'
            target='target'
            weight = None
            GO_name = uploaded_gmt.name
            path = uploaded_gmt.name.replace('.gmt','')
            stringio = StringIO(uploaded_gmt.getvalue().decode("utf-8"))
            s = stringio.read()
            # Spaces cause an error
            s = s.replace(' ', '_')

            with open('temp.gmt', mode='w') as f:
                f.write(s)
            net = dc.read_gmt('temp.gmt')
    #        os.remove("temp.gmt")

        else:
            st.stop()

    if "net" in locals():
        st.write('Pathway data:')
        st.write(net.head(2))
    #-------------------------------------
        if Analysis_mode == 'Rank':
            # ----- Determine the data_kind of the selected DB and auto-filter the algorithm -----
            # Fall back at the path level; for Enrichr/mSigDB check the specific DB's data_kind
            _kind_by_path = {
                'PROGENy':              'signed_weighted',
                'CollecTRI':            'signed',
                'DoRothEA':             'signed',
                'OmniPath':             'signed',  # anything other than complexes is signed
                'Enrichr (Weighted)':   'weighted',
                'mSigDB':               'unweighted',
                'Enrichr (Unweighted)': 'unweighted',
                'Homemade':             'unweighted',
                'Your own GMT file':    'unweighted',
            }
            db_kind = _kind_by_path.get(path, 'unweighted')
            # Only OmniPath complexes is unweighted
            if path == 'OmniPath' and 'op_choice' in locals() and op_choice == 'complexes':
                db_kind = 'unweighted'
            # Prefer the data_kind read from the individual DB if available
            if 'GO_name' in locals() and isinstance(GO_name, list) and len(GO_name) > 0:
                # When multiple items are selected via multiselect, prefer the "heaviest" kind
                _rank = {'unweighted': 0, 'weighted': 1, 'signed': 2, 'signed_weighted': 3}
                # We'd like to look up each individual db's data_kind from files_file etc., but
                # the current implementation doesn't expose it explicitly
                # -> keep deciding at the path level

            # Candidate algorithms and recommendation marks based on data_kind
            # ★ marks the official recommendation based on the primary reference:
            #   - unweighted (GMT):      GSEA ★ (Subramanian 2005 PNAS, the original GSEA paper)
            #   - weighted (positive):   decoupler benchmark top 3: mlm/ulm/wsum
            #                            (Badia-i-Mompel 2022 BiB, ★ roughly equivalent)
            #   - signed (CollecTRI):    ulm ★ (Müller-Dott 2023 NAR Genom Bioinform benchmark)
            #   - signed_weighted:       mlm ★ (decoupler PROGENy tutorial primary;
            #                            ulm/wsum are also benchmark top, consensus recommended)
            # The first entry in each list is the radio's default selection
            ALGO_BY_KIND = {
                'unweighted':      [('GSEA', '★'), ('ulm', ''), ('consensus', ''), ('mlm', ''), ('wsum_norm', '')],
                'weighted':        [('ulm', '★ benchmark top'), ('mlm', '★ benchmark top'),
                                    ('wsum_norm', '★ benchmark top (= wmean)'), ('consensus', '(mlm+ulm+wsum)')],
                'signed':          [('ulm', '★ recommended'), ('viper', '(alternative)'),
                                    ('wsum_norm', ''), ('mlm', ''), ('consensus', '')],
                'signed_weighted': [('mlm', '★ tutorial primary'), ('ulm', '★ benchmark top'),
                                    ('wsum_norm', '★ benchmark top'), ('consensus', '(mlm+ulm+wsum)'), ('viper', '')],
            }
            # UI mapping: label -> internal method name
            # Aligned with the existing method names ("ulm", "consensus", "mlm", "wsum_norm", "viper", "GSEA")
            _ALIAS = {}

            options = ALGO_BY_KIND.get(db_kind, ALGO_BY_KIND['unweighted'])
            labels = [f"{m} {mark}".strip() if mark else m for m, mark in options]
            method_names = [_ALIAS.get(m, m) for m, _ in options]

            st.markdown(
                f"##### Selected DB type: **{db_kind}** "
                f"→ algorithm choices are limited accordingly (★ = recommended)"
            )
            choice = st.radio("Analytical model:", labels, index=0)
            method = method_names[labels.index(choice)]
            st.write('https://decoupler-py.readthedocs.io/en/latest/api.html#methods')
            st.write("Consensus score is calculated from ulm, mlm and wsum_norm.")


            min_n = 5
            min_n = int(st.number_input('Minimum number of targets per TF/set', min_value =0, step =1, value=5))
            st.write("Gene sets that have fewer genes in the uploaded data than this number will be ignored.")



            if method != 'GSEA':
                if 'dc_res' not in st.session_state:
                    st.session_state.dc_res = None
                    st.session_state.dc_score = None

                if st.button('Run analysis'): # or not st.session_state.decouplercalc:
                    try:
                        if method == 'wsum_norm':
                            score, pvalue, norm, corr  = run_method(method= 'wsum_norm', mat=mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
                            score = norm # use the wsum z-score
                        else:
                            score, pvalue = run_method(method= method, mat=mat, net=net, source=source, target=target, weight=weight, verbose=True, min_n = min_n)
                    except ValueError as e:
                        msg = str(e)
                        if "multivariate linear model" in msg or "matrix rank" in msg:
                            st.error(
                                "❌ MLM cannot run: the number of sources (TF/pathway) exceeds the "
                                "number of unique targets (input genes), or collinearity prevents "
                                "the linear model from converging.\n\n"
                                "**Workarounds**:\n"
                                "- Switch the algorithm to **ULM** (univariate) (recommended)\n"
                                "- Raise min_n (currently {min_n}) — this excludes small gene sets\n"
                                "- Increase the number of genes in the input data (e.g. use the full DEA result)\n"
                                "- consensus calls MLM internally, so it will fail the same way"
                                .format(min_n=min_n)
                            )
                            st.stop()
                        elif "repeated edges" in msg:
                            st.error(f"❌ The network has duplicate edges: {msg}\n"
                                    "Please refresh the DB Manager and regenerate.")
                            st.stop()
                        else:
                            st.error(f"❌ Algorithm execution error: {msg}")
                            st.stop()

                    res = score.T
                    res['p-value'] = pvalue.iloc[0,:]
                    res['adj.p_value'] = dc.p_adjust_fdr(pvalue.iloc[0,:])
                    res.columns = ['Score','p-value','adj.p_value']

                    res = res.sort_values('Score', ascending=False)
                    st.dataframe(res.head())
                    st.session_state.dc_res = res
                    st.session_state.dc_score = score

                st.markdown("##### You must run the analysis again if the parameters are changed.")
                # For a sign-inverted run, clarify the interpretation direction of the activity
                if st.session_state.get('dc_inverted', False):
                    st.warning(
                        "🔁 **This analysis used a sign-inverted score**.\n\n"
                        "- For the activity scores below, **positive = suppressed in "
                        "the original data** (even if the NES/score is positive, it "
                        "is on the suppression side in the original comparison "
                        "direction)\n"
                        "- **Negative = activated in the original data**\n\n"
                        "All visualizations (barplot, heatmap, dotplot, etc.) are "
                        "based on the inverted score. The output zip name will also "
                        "get an `_inverted` suffix.")
                st.markdown("---")

                if st.session_state.dc_res is not None:
                    res = st.session_state.dc_res
                    score = st.session_state.dc_score
                    with st.sidebar:
                        st.markdown("#### Barplot parameters")
                        if path == 'mSigDB' or path.startswith('Enrichr') or path == 'Homemade':
                            if path == 'Homemade':
                                GO_file_name = '.'.join(GO_name)
                            else:
                                GO_file_name = '-'.join([''.join(i.replace('.gmt','').replace('txt','').split('.')[:3]) for i in GO_name])
                            bar_name_org =  GO_file_name + '_barplot'
                        elif path == 'DoRothEA':
                            bar_name_org =  path + '-' + conf + '_barplot'
                        else:
                            bar_name_org =  path + '_barplot'
                        bar_name_head = st.text_input("Barplot file name: ", value = bar_name_org)
                        bar_name = bar_name_head + ".pdf"

                        # Filtering method selection
                        bar_filter_method = st.radio(
                            "Filter by:",
                            ('Top N', 'Adjusted P-value threshold'),
                            index=0,
                            help="Choose how to filter terms for the barplot"
                        )

                        if bar_filter_method == 'Top N':
                            bar_top = int(st.number_input('How many top terms to show', min_value=1, step=1, value=15))
                            bar_adjp_threshold = None
                        else:
                            bar_adjp_threshold = st.number_input(
                                'Adjusted P-value threshold',
                                min_value=0.0,
                                max_value=1.0,
                                step=0.01,
                                value=0.05,
                                help="Show terms with adj.p_value <= threshold"
                            )
                            bar_top = None

                        bar_vertical = st.checkbox("Vertical plot?", value=True)
                        bar_vc = st.checkbox("Change center value?", value=False)
                        if bar_vc:
                            bar_v_center = st.number_input('Center value', value=0.0)
                        else:
                            bar_v_center = None
                        bar_x_size = st.number_input('X size', min_value =1, value=8)
                        bar_y_size = st.number_input('Y size', min_value =1, value=6)

                    bar_plot_name = dc_temp_dir + "/" + bar_name

                    # Filter score based on adj.p_value if threshold is set
                    if bar_adjp_threshold is not None and 'adj.p_value' in res.columns:
                        significant_terms = res[res['adj.p_value'] <= bar_adjp_threshold].index.tolist()
                        if len(significant_terms) == 0:
                            st.warning(f"No terms with adj.p_value <= {bar_adjp_threshold}. Showing top 15 instead.")
                            bar_top = 15
                            score_filtered = score
                        else:
                            score_filtered = score[[col for col in score.columns if col in significant_terms]]
                            bar_top = len(significant_terms)  # Set bar_top to number of significant terms
                            st.info(f"Found {len(significant_terms)} terms with adj.p_value <= {bar_adjp_threshold}")
                    else:
                        score_filtered = score

                    # Check if there are enough terms to plot (need at least 2 for color normalization)
                    n_terms = score_filtered.shape[1] if bar_top is None else min(bar_top, score_filtered.shape[1])
                    if n_terms < 2:
                        st.warning(f"Only {n_terms} term(s) found. Need at least 2 terms for barplot with color scale.")
                        # Simple display of the single term
                        st.dataframe(score_filtered.T)
                    else:
                        fig_bar = dc.plot_barplot(score_filtered, stat_column, top=bar_top, vertical=bar_vertical, figsize = (bar_x_size, bar_y_size),
                            vcenter = bar_v_center,  return_fig=True) # save = dc_temp_dir + "/" + bar_name,
                        fig_bar.gca().invert_yaxis()
                        fig_bar.savefig(dc_temp_dir + "/" + bar_name,bbox_inches='tight')
                        st.pyplot(fig_bar)
                    #        dc.plot_barplot(score, stat_column, top=bar_top, vertical=bar_vertical, figsize = (bar_x_size, bar_y_size),
                    #            vcenter = bar_v_center, save = dc_temp_dir + "/" + bar_name)


                        # Create the plot via DECOUPLER (FDR coloring)
                        fig = dc.plot_barplot(score_filtered, stat_column, top=bar_top, vertical=bar_vertical,
                                             figsize=(bar_x_size, bar_y_size), vcenter=bar_v_center, return_fig=True)

                        # Remove the existing colorbar
                        # Get all the axes
                        axes = fig.axes
                        # Remove the last axes (the colorbar)
                        if len(axes) > 1:  # if there are axes besides the main plot
                            fig.delaxes(axes[-1])

                        # Get the main axes
                        ax = axes[0]

                        # Get the pathway names shown on the bar plot (in display order)
                        displayed_pathways = [label.get_text() for label in ax.get_yticklabels()]

                        # Get adj.p_value in the same display order
                        log_padj = -np.log10(res.loc[displayed_pathways, 'adj.p_value'])

                        # Build the colormap
                        cmap = plt.cm.Reds

                        # Change the bar colors
                        for i, bar in enumerate(ax.containers[0]):
                            bar.set_color(cmap(log_padj.iloc[i] / log_padj.max()))

                        # Add the new colorbar
                        sm = plt.cm.ScalarMappable(cmap=cmap)
                        sm.set_array(log_padj)
                        cbar = fig.colorbar(sm, ax=ax)
                        cbar.set_label('-log10(adj P-value)')

                        ax.invert_yaxis()

                        # Save and display the plot
                        plt.tight_layout()
                        fig.savefig(dc_temp_dir + "/FDR_" + bar_name, bbox_inches='tight')
                        st.pyplot(fig)

                    if path == 'PROGENy' or path == 'CollecTRI':
                        tf_list = score.columns.to_list()
                        tf = st.selectbox('Select pathway to visualize', tf_list)
     #                   st.set_option('deprecation.showPyplotGlobalUse', False)

                        with st.sidebar:
                            st.markdown("#### Pathway plot parameters")
                            tf_name_head = st.text_input("TF file name: ", value = tf + '_targets')
                            tf_name = tf_name_head + ".pdf"
                            tf_top = int(st.number_input('How many top TFs to show', min_value =1, step =1, value=15))
                            tf_x_size = st.number_input('TF X size', min_value =1, value=8)
                            tf_y_size = st.number_input('TF Y size', min_value =1, value=6)


                        fig_targets = dc.plot_targets(df, stat=stat_column, source_name=tf, net=net, top=tf_top, figsize = (tf_x_size, tf_y_size),
                        save = dc_temp_dir + "/" + tf_name, return_fig=True)
                        st.pyplot(fig_targets)
                        if path == 'CollecTRI':
                            st.write("Weight shows positive/negative targets of the TF")

                    if generated_rnk:
                        # P_column holds the Loading_column name when in PCA loadings mode
                        add_head = st.session_state.P_column + '.' # name for the rank file
                    else:
                        add_head = ""
                    if path == 'mSigDB' or path.startswith('Enrichr') or path == "Homemade":
                        if path == 'Homemade':
                            GO_file_name = ''.join(GO_name)
                        else:
                            GO_file_name = '-'.join([''.join(i.replace('.gmt','').replace('txt','').split('.')[:3]) for i in GO_name])
                        out_file_name = dc_temp_dir + "/" + down_file_name + "." + method + "." + GO_file_name + '.tsv'
                        zip_name = down_file_name+ "." + add_head +  method + "." + GO_file_name
                    else:
                        out_file_name = dc_temp_dir + "/" + down_file_name + "." + method+ "." + path + '.tsv'
                        zip_name = down_file_name + "." +add_head +  method + "." + path
                    # Add a suffix so a sign-inverted run can be identified from the archive alone
                    if st.session_state.get('dc_inverted', False):
                        zip_name += '_inverted'

                    if st.button('Prepare enrichment files to download'):
                        res.to_csv(out_file_name, sep = '\t')
                        shutil.make_archive('temp' + "/" + zip_name, format='zip',root_dir= dc_temp_dir)

                        with open('temp' + "/" + zip_name + '.zip', "rb") as fp:
                            btn = st.download_button(
                                label="Download Results of enrichment",
                            data=fp,
                            file_name=zip_name + ".zip",
                            mime = "zip"
                            )

            else: # GSEA
                if 'dc_gsea' not in st.session_state:
                    st.session_state.dc_gsea = None

                if st.button('Run GSEA analysis'):
                    GSEA_res = run_GSEA_df(mat.T, stat_column, net = net, source=source, target=target, min_n=min_n, seed=42)
                    st.session_state.dc_gsea = GSEA_res

                st.markdown("##### You must run the analysis again if the parameters are changed.")
                if st.session_state.get('dc_inverted', False):
                    st.warning(
                        "🔁 **Sign inverted run** — the NES interpretation is based "
                        "on the inverted rank. **Positive NES = enriched toward the "
                        "Down direction in the original data**, **negative NES = "
                        "enriched toward the Up direction in the original data**. "
                        "The output zip name will also get an `_inverted` suffix.")
                st.markdown("---")

                if st.session_state.dc_gsea is not None:
                    GSEA_res = st.session_state.dc_gsea

                    GO_terms = GSEA_res["Term"].to_list()
                    GSEA_res = GSEA_res.sort_values("FDR p-value", ascending = True)
                    nes_show = st.selectbox('Select term to visualize', GO_terms)

                    with st.sidebar:
                        st.markdown("#### GSEA enrichment plot parameters")
                        gsea_title_size = st.number_input('GSEA: title font size', min_value =1, value=14)
                        gsea_legend_size = st.number_input('GSEA: legend font size', min_value =1, value=12)
                        gsea_legend_x = st.number_input('GSEA: legend X pos', min_value =0.00, max_value = 1.00, value=0.2)
                        gsea_legend_y = st.number_input('GSEA: legend y pos', min_value =0.00, max_value = 1.00, value=0.5)
                        st.write('The left bottom is (0, 0). (0-1)')
                        gsea_x_size = st.number_input('GSEA: X size', min_value =1, value=5)
                        gsea_y_size = st.number_input('GSEA: Y size', min_value =1, value=5)

                    fig, d =  dc.plot_running_score(mat.T, stat_column, net = net, source=source, target=target,
                        set_name=nes_show, cmap='RdBu_r', figsize=(gsea_x_size, gsea_y_size), dpi=100, return_fig=True, save=None)
                    # A (fig, ax) tuple object is returned; d is the gene names

                    nes = GSEA_res[GSEA_res['Term']==nes_show]['NES'].iloc[-1]
                    fdr = GSEA_res[GSEA_res['Term']==nes_show]['FDR p-value'].iloc[-1]

                    s = "NES: " + str(nes) + "\nFDR:" + str(fdr)
                    #plt.text(len(mat.T)/10, 18, s, fontsize=14)
                    plt.figtext(gsea_legend_x, gsea_legend_y, s, fontsize = gsea_legend_size) # written using coordinates within the plot, from the bottom-left. 0-1
                    # Retrieve the axis and fix the title
                    gsea_title = nes_show.replace("_", " ")
                    fig.axes[0].set_title(gsea_title, wrap=True, fontsize= gsea_title_size)
                    fig.axes[0].set_ylabel("Enrichment Score")

                    st.pyplot(fig)
                    fig.savefig(dc_temp_dir + "/"+ nes_show + '.pdf', format='pdf')

                    st.dataframe(GSEA_res)
                    if generated_rnk:
                        # P_column holds the Loading_column name when in PCA loadings mode
                        add_head = st.session_state.P_column + '.' # name for the rank file
                    else:
                        add_head = ""
                    if path == 'mSigDB' or path.startswith('Enrichr') or path == "Homemade":
                        if path == 'Homemade':
                            GO_file_name = ''.join(GO_name)
                        else:
                            GO_file_name = '-'.join([''.join(i.replace('.gmt','').replace('txt','').split('.')[:3]) for i in GO_name])
                        out_file_name = dc_temp_dir + "/" + down_file_name + "." + method + "." + GO_file_name + '.tsv'
                        zip_name = down_file_name+ "." + add_head +  method + "." + GO_file_name
                    else:
                        out_file_name = dc_temp_dir + "/" + down_file_name + "." + method+ "." + path + '.tsv'
                        zip_name = down_file_name + "." +add_head +  method + "." + path
                    # Add a suffix so a sign-inverted run can be identified from the archive alone
                    if st.session_state.get('dc_inverted', False):
                        zip_name += '_inverted'

                    if st.button('Prepare GSEA files to download'):
                        GSEA_res.to_csv(out_file_name, sep = '\t')
                        shutil.make_archive('temp' + "/" + zip_name, format='zip',root_dir= dc_temp_dir)
                        with open('temp' + "/" + zip_name + '.zip', "rb") as fp:
                            btn = st.download_button(
                                label="Download GSEA Results",
                            data=fp,
                            file_name=zip_name + ".zip",
                            mime = "zip"
                            )


        else: # ORA

            if "ORA" not in st.session_state:
                st.session_state.ORA = False
            if "ORA_res" not in st.session_state:
                st.session_state.ORA_res = None

            if st.button('Run ORA analysis') or not st.session_state.ORA: # Don't recompute if the button hasn't been pressed.
                try:
                    ORA_res = dc.get_ora_df(gene_list, net, source=source, target=target, n_background=n_background, verbose=False)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.markdown("#### Error. Possible wrong choice of gene sets or species.")
                    sys.exit(1)
                ORA_res = ORA_res.sort_values('FDR p-value', ascending = True)
                st.session_state.ORA = True
                st.session_state.ORA_res = ORA_res

            st.markdown("##### You must run the analysis again if the parameters are changed.")
            st.markdown("---")

            if st.session_state.ORA_res is not None and st.session_state.ORA:
                ORA_res = st.session_state.ORA_res

                # Set 0s to min p-value
                enr_pvals = ORA_res[['FDR p-value']]
                enr_pvals.index = ORA_res['Term']
                enr_pvals.values[enr_pvals.values == 0] = np.min(enr_pvals.values[enr_pvals.values != 0])
                enr_pvals = -np.log10(enr_pvals)

                with st.sidebar:
                    st.markdown("#### ORA barplot parameters")
                    if path == 'mSigDB' or path.startswith('Enrichr') or path == 'Homemade':
                        if path == 'Homemade':
                            GO_file_name = '-'.join(GO_name)
                        else:
                            GO_file_name = '-'.join([''.join(i.replace('.gmt','').replace('txt','').split('.')[:3]) for i in GO_name])
                        bar_name_org =  GO_file_name + '_barplot'
                    elif path == 'DoRothEA':
                        bar_name_org =  path + '-' + conf + '_barplot'
                    else:
                        bar_name_org =  path + '_barplot'

                    if ORA_mode == 'Cluster info file' and st.session_state.cluster_submitted:
                        bar_name_org = bar_name_org + "." + "_".join(map(str, selected_cluster))
                    bar_name_head = st.text_input("ORA: Barplot file name: ", value = bar_name_org)
                    bar_name = bar_name_head + ".pdf"

                    # ORA: Filtering method selection
                    ora_bar_filter_method = st.radio(
                        "ORA: Filter by:",
                        ('Top N', 'FDR threshold'),
                        index=0,
                        help="Choose how to filter terms for the barplot"
                    )

                    if ora_bar_filter_method == 'Top N':
                        bar_top = int(st.number_input('ORA: How many top terms to show', min_value=1, step=1, value=15))
                        ora_fdr_threshold = None
                    else:
                        ora_fdr_threshold = st.number_input(
                            'ORA: FDR threshold',
                            min_value=0.0,
                            max_value=1.0,
                            step=0.01,
                            value=0.05,
                            help="Show terms with FDR p-value <= threshold"
                        )
                        bar_top = None

                    bar_vertical = st.checkbox("ORA: Vertical plot?", value=True)
                    bar_vc = st.checkbox("ORA: Change center value?", value=False)
                    if bar_vc:
                        bar_v_center = st.number_input('ORA: Center value', value=0.0)
                    else:
                        bar_v_center = None
                    bar_x_size = st.number_input('ORA: X size', min_value =1, value=8)
                    bar_y_size = st.number_input('ORA: Y size', min_value =1, value=6)

                # Filter ORA results based on FDR threshold if set
                if ora_fdr_threshold is not None:
                    significant_terms = ORA_res[ORA_res['FDR p-value'] <= ora_fdr_threshold]['Term'].tolist()
                    if len(significant_terms) == 0:
                        st.warning(f"No terms with FDR p-value <= {ora_fdr_threshold}. Showing top 15 instead.")
                        bar_top = 15
                        enr_pvals_filtered = enr_pvals
                    else:
                        enr_pvals_filtered = enr_pvals.loc[enr_pvals.index.isin(significant_terms)]
                        bar_top = len(significant_terms)
                        st.info(f"Found {len(significant_terms)} terms with FDR p-value <= {ora_fdr_threshold}")
                else:
                    enr_pvals_filtered = enr_pvals

                # Check if there are enough terms to plot
                n_ora_terms = len(enr_pvals_filtered) if bar_top is None else min(bar_top, len(enr_pvals_filtered))
                if n_ora_terms < 2:
                    st.warning(f"Only {n_ora_terms} term(s) found. Need at least 2 terms for barplot with color scale.")
                    st.dataframe(enr_pvals_filtered)
                else:
                    try:
                        fig_bar2 = dc.plot_barplot(enr_pvals_filtered.T, 'FDR p-value', vertical=bar_vertical, top=bar_top,
                            figsize = (bar_x_size, bar_y_size), vcenter = bar_v_center, return_fig=True)
                        fig_bar2.gca().invert_yaxis()
                        st.pyplot(fig_bar2)
                        st.markdown("#### Activity = -log10(adjP)")
                        st.markdown("###### -log10(0.05) = 1.301")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.write("Probably little difference in FDR.")
                        st.markdown("#### The following graph likely has no use!")
                        st.markdown("##### -log10(0.05) = 1.301")
                        st.write(enr_pvals_filtered)
                        vmn = enr_pvals_filtered['FDR p-value'].min()
                        vmx = enr_pvals_filtered['FDR p-value'].max()
                        vc = enr_pvals_filtered['FDR p-value'].mean()
                        fig_bar3 = dc.plot_barplot(enr_pvals_filtered.T, 'FDR p-value', vertical=bar_vertical, top=bar_top,
                            figsize = (bar_x_size, bar_y_size), vmin = vmn, vmax=vmx, vcenter =vc, return_fig=True)
                        fig_bar3.gca().invert_yaxis()
                        st.pyplot(fig_bar3)
                        st.markdown("##### Activity = -log10(adjP)")




                # Log-transform
                enr_pvals = -np.log10(enr_pvals)
                # Add a count column
                ORA_res['count'] = ORA_res['Features'].str.split(';').str.len()
                st.dataframe(ORA_res)

                # Compute the scale based on the maximum count value
                max_count = ORA_res['count'].max()

                # Rule of thumb: use a larger scale for small counts, a smaller scale for large counts
                if max_count <= 10:
                    scale = 4 / max_count  # larger scale for small counts
                elif max_count <= 50:
                    scale = 2 / max_count
                else:
                    scale = 1 / max_count   # smaller scale for large counts


                # dot plot
                try:
                    fig_dotplot2 = dc.plot_dotplot(
                        ORA_res.sort_values('Combined score', ascending=False).head(bar_top),
                        x='Combined score',
                        y='Term',
                        s='count',
                        c='FDR p-value',
                        scale = scale,
                        figsize = (bar_x_size, bar_y_size),  return_fig=True
                    )
                    st.pyplot(fig_dotplot2)
                    st.write("Combined score = -log10(P)")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.write("Cannnot generate the dot plot")


                if use_upload == "Yes": # add to file_name
                    file_name_head = os.path.splitext(uploaded_file.name)[0]
                    file_name_add = file_name_head[:12] + "__"
                else:
                    file_name_add = ""
                if path == 'mSigDB' or path.startswith('Enrichr') or path == 'Homemade':
                    if path == 'Homemade':
                        GO_file_name = '-'.join(GO_name)
                    else:
                        GO_file_name = '-'.join([''.join(i.replace('.gmt','').replace('txt','').split('.')[:3]) for i in GO_name])
                    out_file_name = dc_temp_dir + "/ORA_" + file_name_add + GO_file_name + '.tsv'
                    zip_name = "ORA_" +file_name_add +  GO_file_name
                else:
                    out_file_name = dc_temp_dir + "/ORA_" + file_name_add + path + '.tsv'
                    zip_name = "ORA_" + file_name_add + path

                if ORA_mode == 'Cluster info file' and st.session_state.cluster_submitted:
                    out_file_name =  os.path.splitext(out_file_name)[0] + "." + "_".join(map(str, selected_cluster)) + '.tsv'

                st.write(out_file_name)
                st.write(zip_name)


                if st.button('Prepare ORA files to download'):
                    # Save figures
                    bar_name = "ORA_barplot.pdf"
                    try:
                        fig_bar3.savefig(dc_temp_dir + "/" + bar_name, bbox_inches='tight')
                    except:
                        st.warning("Bar plot not available to save")
                    try:
                        fig_dotplot2.savefig(dc_temp_dir + "/dot_" + bar_name, bbox_inches='tight')
                    except:
                        st.warning("Dot plot not available to save")
                    ORA_res.to_csv(out_file_name, sep = '\t')
                    shutil.make_archive('temp' + "/" + zip_name, format='zip',root_dir= dc_temp_dir)
                    with open('temp' + "/" + zip_name + '.zip', "rb") as fp:
                        btn = st.download_button(
                            label="Download Results of ORA",
                        data=fp,
                        file_name=zip_name + ".zip",
                        mime = "zip",
                        on_click = delete_file([out_file_name, dc_temp_dir + "/" + bar_name])# delete the file once downloaded
                        )

            else:
                st.write("Click 'Run ORA analysis' to proceed.")
