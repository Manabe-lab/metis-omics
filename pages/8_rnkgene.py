import streamlit as st
import pandas as pd
import numpy as np
import re
import csv
import Levenshtein
import sys
import os
from helper_func import (list_latent_prefixes, filter_columns_by_latent,
                         calc_rank)

st.set_page_config(page_title="GSEA ranking file (.rnk)", page_icon="⇅")

def load_m2h():
    import pickle
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "mouse2human.dic"), mode='rb') as f:
        data = pickle.load(f)
    return data

def mouse_human_conversion(dic, x):
    try:
        y = dic[x]
        return y
    except:
        return None

@st.cache_data
def convert_df(df):
   return df.to_csv(index=False, sep='\t', header = None).encode('utf-8')

@st.cache_data
def read_excel(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_csv(file, index_col=None, sep=','):
    df_c = pd.read_csv(file, index_col = index_col, header = 0, sep = sep)
    return df_c

#st.write(st.session_state.deseq2)

use_upload = 'Yes'
if 'deseq2' in st.session_state:
    if st.session_state.deseq2 is not None:
        use_upload = st.radio("Upload new file?", ('Yes','No'))
    if use_upload == "No":
        df = st.session_state.deseq2
        input_file_type = 'TSV'

if use_upload == 'Yes':
    input_file_type = st.radio(
        "Data from:",
        ('TSV', 'CSV', 'Seurat', 'iDEP','excel'))

    uploaded_file = st.file_uploader("Choose a file", type=['txt','csv','tsv', 'xls','xlsx'])
    if uploaded_file is not None:
        if input_file_type == "iDEP":
            df = read_csv(uploaded_file)
        elif input_file_type == "CSV":
            df = read_csv(uploaded_file)
        elif input_file_type == "excel":
            df = read_excel(uploaded_file)
        elif input_file_type == "TSV":
            df = read_csv(uploaded_file, sep = '\t')
        st.session_state.deseq2= df
    else:
        sys.exit(1)

if df is not None:

    # If the index exists, use it as the Gene column
    if type(df.index) != pd.RangeIndex:
        df['Gene'] = df.index.to_list()

    df.iloc[0:3,:]

    content = df.columns.tolist()

    # Choose P values vs PCA loadings
    rank_source = st.radio(
        "Rank source:",
        ('P values (DEA results)', 'PCA loadings'), index=0,
        help="P values: standard differential expression analysis results\nPCA loadings: use PCA loading values for ranking")

    if rank_source == 'P values (DEA results)':
        p_patterns = ['p.value', 'pvalue', 'p-val', 'p val', 'p_val', 'pval']
        pvalue = [i for i in content if any(p in i.lower() for p in p_patterns) and 'adj.pval' not in i.lower()]
        fc_patterns = ['log2fc', 'fold change', 'log2foldchange', 'coef', 'logfc']
        fc = [i for i in content if any(pattern in i.lower() for pattern in fc_patterns)]
        gene = [i for i in content if (i not in pvalue) and (i not in fc)]

        # Latent factor filter: when DE_count.py used SVA/iSVA/RUVs, columns
        # carry a SVA{x}_/ISVA{x}_/RUVS{k}_ prefix, so narrow down by prefix.
        _latent_prefixes = list_latent_prefixes(pvalue + fc)
        if len(_latent_prefixes) > 1:
            _label_map = {p: ("(base, no latent)" if p == "" else p) for p in _latent_prefixes}
            _latent_pick = st.radio(
                "Latent factor filter",
                _latent_prefixes,
                format_func=lambda p: _label_map[p],
                horizontal=True, key="rnkgene_latent_filter",
                help="Using SVA/iSVA/RUVs in DE_count.py adds a "
                     "SVA{x}_/ISVA{x}_/RUVS{k}_ prefix to the columns. "
                     "**base** is the result without latent-factor correction")
            pvalue = filter_columns_by_latent(pvalue, _latent_pick)
            fc     = filter_columns_by_latent(fc,     _latent_pick)

        if input_file_type != "iDEP":
            P_column = st.selectbox(
                'Select nomilal p-value column (Don not use adjusted P values)',
                pvalue, index = 0)
            # Jaro-Winkler distance method
            JW_dist = [Levenshtein.jaro_winkler(P_column, x) for x in fc]
            try:
                FC_column = st.selectbox(
                    'Select FC column',
                    fc, index = JW_dist.index(max(JW_dist)))
            except:
                FC_column = st.selectbox(
                    'Select FC column',
                    fc)
        else:
            FC_column = st.selectbox(
                    'Select FC column',
                    fc)

        if "Annotation/Divergence" in content:
            pattern = "([^|]*)"
            Gene_column = 'Annotation/Divergence'
            df.loc[:,'Annotation/Divergence'] = df.apply(lambda x: re.sub(r'([^|]*).*', r'\1', x['Annotation/Divergence']), axis=1)
            st.write("Converted Annotation/Divergence to gene symbols.")
        elif "Gene" in content:
            Gene_column =  "Gene"
        elif "Symbol" in content:
            Gene_column =  "Symbol"
        else:
            Gene_column =  st.selectbox(
            'Select gene column',
            gene)

    else:  # PCA loadings mode
        st.write("Select PCA loadings column")
        # loadings column pattern (PC1, PC2, etc.)
        loading_patterns = ['pc', 'loadings', 'component']
        loadings_cols = [i for i in content if any(p in i.lower() for p in loading_patterns)]

        # If none found, use all numeric columns as candidates
        if not loadings_cols:
            loadings_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        Loading_column = st.selectbox('Select PCA loading column', loadings_cols)

        # Select the Gene column
        gene = [i for i in content if i not in loadings_cols]
        if "Annotation/Divergence" in content:
            pattern = "([^|]*)"
            Gene_column = 'Annotation/Divergence'
            df.loc[:,'Annotation/Divergence'] = df.apply(lambda x: re.sub(r'([^|]*).*', r'\1', x['Annotation/Divergence']), axis=1)
            st.write("Converted Annotation/Divergence to gene symbols.")
        elif "Gene" in content:
            Gene_column = "Gene"
        elif "Symbol" in content:
            Gene_column = "Symbol"
        else:
            Gene_column = st.selectbox('Select gene column', gene)

    with st.form("Basic settings:"):

	    m2h = st.checkbox('Convert to human homologues')

	    m2cap = st.checkbox('Simply capitalize the gene symbols')

	    if m2h & m2cap:
	        st.write('Cannot select the both')
	    elif m2h:
	        # Convert gene names to human
	        # Missing ones are converted to uppercase
	        m2h_dic = load_m2h()
	        gene_names = df.loc[:, Gene_column]
	        human_genes = []
	        only_cap = []
	        multi_gene = []
	        for i in gene_names:
	            try:
	                res = mouse_human_conversion(m2h_dic, i)
	                if res != None and res != set():
	                    human_genes.append(list(res)[0])
	                    if len(res) > 1:
	                        multi_gene.append([i, ":", res])
	                else:
	                    Loss = True
	                    human_genes.append(i.upper())
	                    only_cap.append(i)
	            except:
	                pass
	        df.loc[:, Gene_column] = human_genes
	        st.write("Multiple human homologs: use only the 1st gene.")
	        df_multi = pd.DataFrame(multi_gene, columns = ["Mouse", "drop", "Human homologs"])
	        df_multi = df_multi.drop('drop', axis =1)
	        st.write(df_multi)
	        st.write("")
	        st.write("No human homolog: only capitalized.")
	        df_cap = pd.DataFrame(only_cap)
	        st.write(df_cap)
	    elif m2cap:
	        gene_names = df.loc[:, Gene_column]
	        human_genes = [i.upper() for i in gene_names]
	        df.loc[:, Gene_column] = human_genes

	    inv_switch = st.checkbox('Invert the sign')
	    inv_parameter = 1
	    if inv_switch:
	        inv_parameter = -1

	    if rank_source == 'PCA loadings':
	        file_name = st.text_input('Rank file name', Loading_column + '.rnk')
	        rank_metric = None  # PCA loadings mode doesn't use rank_metric
	    elif input_file_type == "iDEP":
	        file_name = st.text_input('Rank file name', FC_column + '.rnk')
	        rank_metric = st.radio(
	            "Ranking metric:",
	            ('sign(LFC) x -log10(P)', 'LFC x -log10(p)'), index = 0)
	    else:
	        file_name = st.text_input('Rank file name', P_column + '.rnk')
	        rank_metric = st.radio(
	            "Ranking metric:",
	            ('sign(LFC) x -log10(P)', 'LFC x -log10(p)'), index = 0)

	    submitted_basic = st.form_submit_button("Set the parameters")


    if st.button('Make rank file'):
        # check for missing gene names
        na_count = df[Gene_column].isnull().sum()
        if na_count > 0:
            st.write(str (na_count) + " gene names are null. They will be removed.")
            df = df.dropna(subset=[Gene_column])

        if rank_source == 'PCA loadings':
            # PCA loadings mode: use the loadings value directly as the score
            df = df[[Gene_column, Loading_column]].copy()
            df = df.dropna()  # remove NA
            df.columns = [Gene_column, 'score']

            # Invert if needed
            if inv_switch:
                df.loc[:, 'score'] = -1 * df.loc[:, 'score']

            # Sort by score (descending)
            df = df.sort_values(by=["score"], ascending=False)
            st.write('Ranking scores are PCA loadings')

        else:
            # P values mode (original behavior)
            # Remove rows where FC or p are NA
            df = df[np.isfinite(df[FC_column])]
            if input_file_type != "iDEP":
                # Standard mode: delegate to the shared calc_rank (identical logic to
                # GSEApy/decoupleR). Internally handles the p=0 (FC≠0) edge clamp,
                # FC=0 & P=0 → score 0, duplicate-gene removal, tie-breaking, and
                # the final descending sort.
                _src = df[np.isfinite(df[P_column])].dropna(subset=[Gene_column]).copy()
                _src.index = _src[Gene_column].astype(str)
                _ranked = calc_rank(_src, P_column, FC_column, rank_metric, Gene_column, inv_switch)
                df = _ranked.reset_index(drop=False)
                df.columns = [Gene_column, 'score']
            else:
                df.loc[:, 'score'] = df.loc[:,FC_column]
                st.write('Ranking scores are log2FC')
                # when the gene symbol is missing
                df[Gene_column][df['Symbol'].isna()] = df['Row-names'][df['Symbol'].isna()]
                # tie-breaking by FC has been removed (equal-score ties are left as plain ties)
        # When FC > 0
        #    df.loc[(p_0 & df.loc[:,FC_column]>0),'score'] = max_score
        #    # When FC <0
        #    df.loc[(p_0 & df.loc[:,FC_column]<0),'score'] = max_score * -1

        # Remove NaN
        # df = df[np.isfinite(df['score'])]

        #sort
        df = df.sort_values(by=["score"], ascending=False)

        rnk = df.loc[:, [Gene_column, 'score']]
        rnk[:10]

        csv = convert_df(rnk)

        st.session_state.rnk = rnk

        st.download_button(
               "Press to Download",
               csv,
               file_name,
               "text/csv",
               key='download-csv'
            )
