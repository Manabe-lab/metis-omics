
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import shutil
import plotly
import os
import re
import Levenshtein
import sys
from helper_func import (mk_temp_dir, guess_species_from_genes,
                          list_latent_prefixes, filter_columns_by_latent,
                          strip_latent_prefix)
from pdf2jpg import pdf2jpg
import math

st.set_page_config(page_title="Volcano_Plot", page_icon="🌋")
st.markdown("### Volcano plot")

@st.cache_data
def convert_df(df):
   return df.to_csv(index=False, sep='\t', header = None).encode('utf-8')

@st.cache_data
def read_xl(file, index_col=None, header = 0):
    df_xl = pd.read_excel(file, index_col = index_col, header = header)
    return df_xl

@st.cache_data
def read_csv(file, index_col=None, sep=','):
    df_xl = pd.read_csv(file, index_col = index_col, header = 0, sep = sep, engine='python')
    return df_xl

def hex2rgb(hex_color, c_alpha):
    rgb = 'rgba' + plotly.colors.convert_colors_to_same_type(hex_color, colortype='rgb')[0][0][3:-1] + ", " + str(c_alpha)  + ")"
    return rgb

def pyhex2rgb(hex_color, c_alpha):
    t = plotly.colors.convert_colors_to_same_type(hex_color, colortype='rgb')[0][0][4:-1].split(', ')
    a = [float(x)/255 for x in t]
    a.append(c_alpha)
    return np.array([a])

def plotly_rgba_to_mpl(c):
    """Convert the 'rgba(r, g, b, a)' string returned by hex2rgb into a matplotlib RGBA tuple.
    Hex strings (e.g. '#D3D3D3') are returned unchanged (matplotlib can interpret them directly)."""
    if isinstance(c, str) and c.startswith('rgba'):
        vals = [float(x) for x in c[c.find('(') + 1:c.rfind(')')].split(',')]
        return (vals[0] / 255, vals[1] / 255, vals[2] / 255,
                vals[3] if len(vals) > 3 else 1.0)
    return c


# Function to read gene lists from files
@st.cache_data
def read_gene_list(file_path):
    try:
        with open(file_path, 'r') as f:
            # Read lines and strip whitespace
            genes = [line.strip() for line in f.readlines() if line.strip()]
        return genes
    except FileNotFoundError:
        st.warning(f"File not found: {file_path}")
        return []


st.sidebar.title("Options")
st.markdown("##### Options are displayed at the bottom of the left side panel")
goi = None
# Save into the temp directory
# --- Initialising SessionState ---
if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = True
    temp_dir, res_dir = mk_temp_dir("Volcano")
    st.session_state.temp_dir = temp_dir
else:
    temp_dir = st.session_state.temp_dir
    temp_dir, res_dir = mk_temp_dir("Volcano", temp_dir)


use_upload = 'Yes'
if 'deseq2' in st.session_state:
    if st.session_state.deseq2 is not None:
        use_upload = st.radio("Upload new file?", ('Yes','No'), index = 1)
    if use_upload == "No":
        df = st.session_state.deseq2
        df['Gene'] = df.index
        if  "deseq2_uploaded_file_name" in st.session_state:
            file_name_head = st.session_state.deseq2_uploaded_file_name
        else:
            file_name_head = "res"
        input_file_type = 'tsv'
        if "Row_name" in df.columns.to_list(): # When a Row_name column is present
            df = df.set_index('Row_name')
            df.index.name = "Gene"

if "inv" not in st.session_state:
    st.session_state.inv = False # Inversion switch: True while inverted

input_file_type = st.radio(
    "Data format:",
    ('auto', 'tsv','csv', 'excel'), index = 0)


if use_upload == 'Yes':
    uploaded_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx'])
    if uploaded_file is not None:
        try:
            if input_file_type == "csv":
                df = read_csv(uploaded_file)
            elif input_file_type == "auto":
                df = read_csv(uploaded_file, sep = None)
            elif input_file_type == 'tsv':
                df = read_csv(uploaded_file, sep = '\t')
            else:
                df = read_xl(uploaded_file)
        except:
            df = read_xl(uploaded_file)
        st.session_state.deseq2 = df
        file_name_head = os.path.splitext(uploaded_file.name)[0]
        st.session_state.deseq2_uploaded_file_name = file_name_head

    else:
        sys.exit(1)
   ##### file upload

if df is not None:

    df.iloc[0:3,:]

    content = df.columns.tolist()
    pvalue = [i for i in content if ('pvalue' in i) or ('p-val' in i) or ('p val' in i) or ('padj' in i) or ('p_val' in i)  or ('adj' in i)]
    fc = [i for i in content if ('log2FC' in i) or ('Fold Change' in i) or ('log2FoldChange' in i) or ('logFC' in i) or ('coef' in i)]
    gene = [i for i in content if (i not in pvalue) and (i not in fc)]

    # Latent factor filter: outputs from DE_count.py's calc_svseq / calc_isvaseq /
    # calc_ruvs_deseq have columns prefixed with SVA{x}_/ISVA{x}_/RUVS{k}_,
    # which clutters the UI dropdown. Filter by prefix first.
    _latent_prefixes = list_latent_prefixes(pvalue + fc)
    if len(_latent_prefixes) > 1:
        _label_map = {p: ("(base, no latent)" if p == "" else p) for p in _latent_prefixes}
        _latent_pick = st.radio(
            "Latent factor filter",
            _latent_prefixes,
            format_func=lambda p: _label_map[p],
            horizontal=True, key="volcano_latent_filter",
            help="When SVA/iSVA/RUVs were used in DE_count.py, column names carry a "
                 "SVA{x}_/ISVA{x}_/RUVS{k}_ prefix. Filtering here restricts "
                 "the dropdown below to columns from the matching latent step. "
                 "**base** is the raw result with no latent-factor correction.")
        pvalue = filter_columns_by_latent(pvalue, _latent_pick)
        fc     = filter_columns_by_latent(fc,     _latent_pick)
        if _latent_pick:
            st.caption(f"Filter: **{_latent_pick}** ({len(pvalue)} p-value cols, "
                       f"{len(fc)} FC cols)")

    P_column = st.selectbox(
        'Select adjusted P-value column',
        pvalue)
    # Jaro-Winkler distance method
    JW_dist = [Levenshtein.jaro_winkler(P_column, x) for x in fc]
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

    # Modified section for the inversion handling
    # Store original data when loading new file or initializing
    if "original_fc_data" not in st.session_state or use_upload == 'Yes':
        st.session_state.original_fc_data = df[FC_column].copy()
        st.session_state.inv = False  # Reset inversion state for new file

    inv_switch = st.checkbox('Flip reference (Reverse comparison)?', value=st.session_state.inv)
    if inv_switch:
        file_name = file_name + "_ReferenceFlipped"

    # Handle sign inversion
    if inv_switch != st.session_state.inv:  # Only update when switch changes
        if inv_switch:
            df[FC_column] = -st.session_state.original_fc_data
        else:
            df[FC_column] = st.session_state.original_fc_data.copy()  # Use copy to avoid reference issues
        st.session_state.inv = inv_switch

 #   st.write(st.session_state.inv)

    df.iloc[0:3,:]
 #   st.write(st.session_state.inv)



    set_gene = st.checkbox("Specify gene column?", value=False)

    if set_gene:
        Gene_column =  st.selectbox(
        'Select gene column',
        gene)
    else:

        if "Annotation/Divergence" in content:
            pattern = "([^|]*)"
            Gene_column = 'Annotation/Divergence'
            df.loc[:,'Annotation/Divergence'] = df.apply(lambda x: re.sub(r'([^|]*).*', r'\1', x['Annotation/Divergence']), axis=1)
            st.write("Converted Annotation/Divergence to gene symbols.")
        elif "Gene" in content:
            Gene_column =  "Gene"
        else:
            Gene_column =  st.selectbox(
            'Select gene column',
            gene)



    if use_upload == 'Yes':
        # Set index to Gene
        df.index = df[Gene_column].tolist()
        # Save a copy with index set for subset creation later
        st.session_state.deseq2_original = df.copy()

    enhanced = st.checkbox('Use R EnhancedVolcano')
    if not enhanced:
        transform = st.radio(
            "Y axis transformation:",
            ('-Log10','-Log2', 'As is'), index =0)

        if (P_column is not None) & (FC_column is not None):
            if transform == "-Log10":
                df["Y_data"] = -np.log10(df[P_column])
                ylabel = '-Log10 P'

            elif transform == "-Log2":
                df["Y_data"] = -np.log2(df[P_column])
                ylabel = '-Log2 P'
            else:
                df["Y_data"] = df[P_column]
                ylabel = 'P'

        # Handle cases where p-value is 0
        zero_adj = "No"
        if min(df[P_column]) == 0:
            st.markdown("##### There are zeros in P values.")
            zero_adj = st.radio(
                "Assing a minimal value (transformed miniman value + 1) to zeros for visualization?",
                ('Yes','No'))

        if zero_adj == "Yes":
            if (P_column is not None) & (FC_column is not None):
                # Using max would give inf, so first convert to nan, then use np.nanmax
                df.replace([np.inf, -np.inf], np.nan, inplace=True)
                min_val = np.nanmax(df["Y_data"])
                if transform in ("-Log10", "-Log2"):
                    df.loc[(df[P_column]==0),"Y_data"] = min_val + 1
                    st.markdown("###### Minimal P values have been converted to :" + str(min_val + 1))
                else:
                    df["Y_data"] = df[P_column]
                    ylabel = 'P'

    blue_c = '#D3D3D3'
    up_c = '#ef553b'
    down_c = '#636efa'
#    red_c = "#ef553b"
    Pt_size = 4
    Pt_alpha = 1
    blue_alpha = 0.8
    up_alpha = 1
    down_alpha = 1

    if enhanced:
        with st.sidebar:
            st.markdown("#### EnhancedVolcano option")
            graph_format = st.radio('Output format', ['png', 'pdf'])
            num_label = str(int(st.number_input('Max number of genes to label',min_value=0, value = 50)))
            EV_X_size = str(st.number_input("Plot X size", min_value=1.0, value=10.0))
            EV_Y_size = str(st.number_input("Plot Y size", min_value=1.0, value=11.0))
            change_limit = st.checkbox('Change axis limits?', value = False)
            if change_limit:
                EV_X_min = str(st.number_input("Min of X axis ", value=-5.0))
                EV_X_max = str(st.number_input("Max of X axis ", value=5.0))
                EV_Y_min = str(st.number_input("Min of Y axis ",  value=0.0))
                EV_Y_max = str(st.number_input("Max of Y axis ", value=5.0))
                EV_limits = ", xlim = c(" + EV_X_min + ", " + EV_X_max + "), ylim = c(" + EV_Y_min + ", " + EV_Y_max + ")"
            dConnectors = st.checkbox('Draw connectors for gele labels?', value = True)
            if dConnectors:
                wConnectors = str(st.number_input("Connector width", min_value=0.10, value=0.40))
            st.markdown("##### Gene point attributes")
            pSize = str(st.number_input("Point size", min_value=0.5, value=2.0))
            cAlpha = str(st.number_input("Point transparency (alpha)", min_value=0.0, value=1.0, max_value =1.0))
            lSize = str(st.number_input("Gene label size", min_value=0.5, value=5.0))
            EV_color = st.checkbox('Change point colors?', value = False)
            if EV_color:
                bg_gray = st.checkbox('Set all backgroud gray?', value = False)
                if not bg_gray:
                    B_c = st.color_picker('Positive point color', '#ee0000')
                    P_c = st.color_picker('Only P positive color', '#4169e1')
                    FC_c = st.color_picker('Only FC positive color', '#228b22')
                    NS_c = st.color_picker('Background point color', '#4d4d4d')
                else:
                    B_c = st.color_picker('Positive point color', '#ee0000')
                    NS_c = st.color_picker('Background point color', '#D3D3D3')
                    P_c = NS_c
                    FC_c = NS_c
                color_codes = "col = c('" + NS_c + "', '"  +  FC_c  + "', '"  +  P_c + "', '"  + B_c + "')"
                st.write(color_codes)
            st.markdown("##### Legend attributes")
            lLabSize = str(st.number_input("Legend font size", min_value=1.0, value=12.0))
            lIconSize = str(st.number_input("Legend icon size", min_value=1.0, value=6.0))


    else:
        with st.sidebar:

            st.markdown("##### Modify point size, color, transparency?")
            Mod_point = st.checkbox('mod point', label_visibility = 'collapsed')
            if Mod_point:
                Pt_size = float(st.text_input("Point size:", value = 4))
                st.markdown("##### NS point color:")
                blue_c = st.color_picker('', '#D3D3D3', label_visibility="collapsed")
                st.write("ex: gray #808080  light gray #D3D3D3  blue gray #7393B3  sage green #8A9A5B")
                blue_alpha = st.slider('NS point transparency (alpha) 0-1:', 0.0, 1.0, 0.8, 0.05)
                st.markdown("##### Significantly upregulated point color:")
                up_c = st.color_picker('Significant point color', '#ef553b', label_visibility="collapsed")
                st.write("ex: burgandy #800020  bordeaux #4C0013")
                up_alpha = st.slider('Upregulated point transparency (alpha) 0-1:', 0.0, 1.0, 1.0, 0.05)
                st.markdown("##### Significant point color:")
                down_c = st.color_picker('Significantly downregulated point color', '#636efa', label_visibility="collapsed")
                st.write("ex: cobalt blue #0047AB  blue #0000FF")
                down_alpha = st.slider('Downregulated point transparency (alpha) 0-1:', 0.0, 1.0, 1.0, 0.05)
                st.markdown("---")
            st.markdown("##### Modify plot ranges?")

            Mod_range = st.checkbox('range', label_visibility = 'collapsed')
            x_min = -float("inf")
            x_max = float("inf")
            y_max = float("inf")
            x_axis_mod = False
            y_axis_mod = False
            if Mod_range:
                x_min = float(st.text_input("X-min:", value = math.floor(min(df[FC_column]))-1))
                x_max = float(st.text_input("X-max:", value = math.floor(max(df[FC_column]))+1))
                y_max = float(st.text_input("Y-max:", value = float("inf")))
                x_axis_mod = True
                if  y_max != float("inf"):
                    y_axis_mod = True
                st.markdown("---")

            blue_rgb =  hex2rgb(blue_c, blue_alpha)
            up_rgb = hex2rgb(up_c, up_alpha)
            down_rgb = hex2rgb(down_c, down_alpha)

            st.markdown("##### Figure size (px):")
            _xcol, _ycol = st.columns(2)
            with _xcol:
                X_size = int(st.text_input("Width", value = 700))
            with _ycol:
                Y_size = int(st.text_input("Height", value = 700))
            st.caption("Preview is shown at this exact size so the on-screen aspect ratio and font size match the exported PDF/SVG.")

    with st.sidebar:
        st.markdown("##### Coloring thresholds:")
        P_threshold = float(st.text_input("P threshold:", value = '0.05'))
        FC_threshold = float(st.text_input("LFC threshold:", value = '1'))

        # Restrict which genes get colored (independent of the labeling / highlight gene specs)
        # Thresholds are always in effect: only genes that both pass the threshold AND are specified here get the up/down color
        color_sp_only = False
        color_gene_set_lower = set()
        if not enhanced:
            color_sp_only = st.checkbox(
                'Color only specified genes?',
                help='Only genes that pass the Coloring thresholds AND are specified here get the '
                     'up/down color. All other points get the NS color even if significant. Independent '
                     'of the label / highlight gene specification. The specified-genes size/color '
                     'attribute below will overwrite this result.')
            if color_sp_only:
                st.markdown("###### Genes to color (comma or space or tab separated):")
                color_genes_txt = st.text_input("genes to color", label_visibility='collapsed',
                                                key='color_only_genes')
                if len(color_genes_txt) > 0:
                    _cg = color_genes_txt.replace("'", "").replace('"', "")
                    _cg_list = _cg.split(' ')
                    _cg_list = list(filter(lambda a: a != '', _cg_list))
                    if ',' in _cg:
                        _cg_list = sum([x.split(',') for x in _cg_list], [])
                    if '\t' in _cg:
                        _cg_list = sum([x.split('\t') for x in _cg_list], [])
                    if '\n' in _cg:
                        _cg_list = sum([x.split('\n') for x in _cg_list], [])
                    color_gene_set_lower = set(str(x).lower() for x in _cg_list if x != '')
    L_P_threshold = P_threshold
    L_FC_threshold = FC_threshold

   # if not enhanced:
    with st.sidebar:
        st.markdown("##### Gene Name Labeling thresholds:")
        L_P_threshold = float(st.text_input("Labeling P threshold:", value = '0.05'))
        L_FC_threshold = float(st.text_input("Labeling LFC threshold:", value = '1'))
        st.markdown("---")

    df['Color2'] = '#D3D3D3'
    if not enhanced:
        with st.sidebar:
            Font_size = 12
            Font_color = "#000000"
            Font_alpha = 1
            Font_position = 'top center'
            Font_italic = True  # Default is italic
            Mod_label = st.checkbox('Modify gene label attributes?')
            if Mod_label:
                Font_size = int(st.text_input("Gene label size:", value = 12))
                Font_alpha = st.slider('Gene label transparency (alpha) 0-1:', 0.0, 1.0, 1.0, 0.05)
                Font_color = st.color_picker('Gene label color', '#000000')
                Font_italic = st.checkbox('Italic font?', value=True)  # Add italic option
                Font_position = st.radio("Label position:", ('top center','top left', 'top right'))
                st.markdown("---")
            Font_rgb = hex2rgb(Font_color, Font_alpha)
            # Font family setting
     #       Font_family = "Arial Italic, Times New Roman Italic" if Font_italic else "Arial, Times New Roman"


            # NS color also reflects the user's blue_c / blue_alpha settings
            df['Color2'] = blue_rgb
            df['Color2'][(df[P_column] < P_threshold) & (df[FC_column] > FC_threshold)] = up_rgb
            df['Color2'][(df[P_column] < P_threshold) & (df[FC_column] < -FC_threshold)] = down_rgb

            # Color only specified genes: even if thresholds are met, revert non-specified genes to the NS color
            # (this result will be overwritten by the specified-genes attribute change below)
            if color_sp_only and len(color_gene_set_lower) > 0:
                _color_target = df[Gene_column].map(
                    lambda x: x is not None and str(x).lower() in color_gene_set_lower)
                df.loc[~_color_target, 'Color2'] = blue_rgb

            # Sort data order according to color
            df2 = df.copy()
         #   st.write("Before sort:" + str(len(df2)))
            up_rows = df2.loc[df2['Color2'] == up_rgb]
          #  st.write(up_rows.head())
            df2.drop(up_rows.index, inplace=True)
            df2 = pd.concat([df2, up_rows])
         #   st.write("After up:" + str(len(df2)))
            down_rows = df2.loc[df2['Color2'] == down_rgb]
            df2.drop(down_rows.index, inplace=True)
            df2 = pd.concat([df2, down_rows])
          #  st.write("After sort:" + str(len(df2)))

            df = df2



            P_line = 0
            FC_line = 0
            PFC_width = 0.4
            PFC_color = '#000000'
            PFC_lines = st.checkbox('Plot P and FC threshold lines?')
            if  PFC_lines:
                P_line = float(st.text_input("P line (set 0 to remove):", value = str(P_threshold)))
                FC_line = float(st.text_input("FC line (set 0 to remove):", value = str(FC_threshold)))
                PFC_width = float(st.text_input("Line width:", value = 0.4))
                PFC_color = st.color_picker('Line color', '#000000', key='pfc_line_color')
                if transform == "-Log10":
                    P_line = -np.log10(P_line)
                elif transoform == "-Log2":
                    P_line = -np.log2(P_line)
                st.markdown("---")


    text_label = df[Gene_column].copy()
 #   text_label[(df[P_column] >= L_P_threshold) | (np.abs(df[FC_column]) <= L_FC_threshold)] = None

    text_label[((L_P_threshold > 0) & (df[P_column] >= L_P_threshold)) |
           ((L_FC_threshold > 0) & (np.abs(df[FC_column]) <= L_FC_threshold))] = None


    # Many entries have NA for adj_p
    text_label[ np.isnan(df[P_column])] = None
    gene_list = [x for x in text_label if x is not None]

    # --- Category/Gene-set + Manual gene specification (sidebar) ---
    with st.sidebar:
        st.markdown("---")

        # A single enable toggle + Source radio (Functional class / GMT) selects between the
        # two exclusively. Sp_genes (manual input) remains independent below and can be
        # combined via a union.
        use_label = st.checkbox("Highlight genes by category or gene set?",
                                value=False,
                                key='volcano_use_label')
        goi = None
        gmt_genes = []
        gmt_term_label = ""
        use_goi = False           # downstream backward-compat
        use_gmt_goi = False       # downstream backward-compat
        species = 'mouse'         # default for downstream when toggle is off
        if use_label:
            # species is shared between Functional class and GMT. Auto-detected from df.index (gene names).
            try:
                _det_sp, _det_id, _det_reason = guess_species_from_genes(df.index.tolist())
            except Exception:
                _det_sp, _det_id, _det_reason = None, "UNKNOWN", "auto-detect failed"
            _sp_idx = 1 if _det_sp == 'human' else 0  # default mouse on None
            species = st.radio(
                "Species (for label sources)", ['mouse', 'human'], index=_sp_idx,
                key='volcano_label_species',
                help=(f"🔍 auto: {_det_sp or 'unknown'} ({_det_reason}). "
                      "Species used for both Functional class / GMT (can be overridden manually)"))
            if _det_id == 'ENSEMBL':
                st.caption(f"⚠️ ENSEMBL ID detected — functional class / GMT assume gene symbols, "
                           "so please convert to symbols beforehand")
            elif _det_id == 'ENTREZ':
                st.caption(f"⚠️ Entrez ID detected — functional class / GMT assume gene symbols")

            # Source: choose exclusively between Functional class and GMT via radio
            label_source = st.radio(
                "Source", ('Functional class', 'GMT'), index=0,
                key='volcano_label_source',
                horizontal=True,
                help="Functional class: predefined lists (TF/Cytokine etc.) under db/functionalclass/. "
                     "GMT: select a single term from mSigDB/Enrichr/Homemade/your own GMT file.")

            if label_source == 'Functional class':
                use_goi = True
                # --- Functional class selectbox ---
                if species == 'mouse':
                    class_options = ["TF", "Epigenetic regulator", "Cytokine-GF Ligand", "Cytokine-GF Receptor",
                                   "NicheNet Ligand", "NicheNet Receptor", "CellChat Ligand", "CellChat Receptor",
                                   "Homemade LR-pair Ligand", "Homemade LR-pair Receptor", "Secreted factor"]
                    functional_classes = {
                        "TF": "Mus_musculus_TF_llst.txt",
                        "Epigenetic regulator": "Mus_musculus_epigenetic_factors_list.txt",
                        "Cytokine-GF Ligand": "CytokineGF_mouse_ligand.txt",
                        "Cytokine-GF Receptor": "CytokineGF_mouse_receptor.txt",
                        "NicheNet Ligand": "NicheNet_ligand.txt",
                        "NicheNet Receptor": "NicheNet_receptor.txt",
                        "CellChat Ligand": "CellChat_mouse_ligand.txt",
                        "CellChat Receptor": "CellChat_mouse_receptor.txt",
                        "Homemade LR-pair Ligand": "Homemade_mouse_ligand.txt",
                        "Homemade LR-pair Receptor": "Homemade_mouse_receptor.txt",
                        "Secreted factor": "secreted.mouse.list.txt"
                    }
                else:
                    class_options = ["TF", "Epigenetic regulator", "Cytokine-GF",
                                   "NicheNet Ligand", "NicheNet Receptor", "CellChat Ligand", "CellChat Receptor",
                                   "Homemade LR-pair Ligand", "Homemade LR-pair Receptor"]
                    functional_classes = {
                        "TF": "Homo_sapiens_TF_list.txt",
                        "Epigenetic regulator": "Human_epigenetic_factors_list.txt",
                        "Cytokine-GF": "CytokineGF_human.txt",
                        "NicheNet Ligand": "NicheNet_ligand.txt",
                        "NicheNet Receptor": "NicheNet_receptor.txt",
                        "CellChat Ligand": "CellChat_human_ligand.txt",
                        "CellChat Receptor": "CellChat_human_receptor.txt",
                        "Homemade LR-pair Ligand": "Homemade_human_ligand.txt",
                        "Homemade LR-pair Receptor": "Homemade_human_receptor.txt"
                    }
                    st.write("Human secreted factor list is not available yet")
                selected_class = st.selectbox("Functional class", class_options, index=0)
                file_path = "db/functionalclass/" + functional_classes[selected_class]
                goi = read_gene_list(file_path)
                if goi is not None and len(goi) > 0:
                    gene_list_str = "\n".join(goi)
                    st.download_button(
                        label=f"Download {selected_class} gene list ({len(goi)} genes)",
                        data=gene_list_str,
                        file_name=f"{species}_{selected_class.replace(' ', '_')}_genes.txt",
                        mime="text/plain"
                    )
                # L-R pair download buttons
                lr_pair_file = None
                if "Cytokine-GF" in selected_class:
                    if species == 'mouse':
                        lr_pair_file = "db/cytokineGF_LR_pairs_mouse.tsv"
                        lr_pair_label = "Download Cytokine-GF L-R pairs (mouse)"
                        lr_pair_filename = "cytokineGF_LR_pairs_mouse.tsv"
                        with open(lr_pair_file, 'r') as f:
                            lr_data = f.read()
                        st.download_button(label=lr_pair_label, data=lr_data, file_name=lr_pair_filename, mime="text/tab-separated-values")
                elif "NicheNet" in selected_class:
                    lr_pair_file = "db/nichenet.tsv"
                    with open(lr_pair_file, 'r') as f:
                        lr_data = f.read()
                    st.download_button(label="Download NicheNet L-R pairs", data=lr_data, file_name="nichenet_LR_pairs.tsv", mime="text/tab-separated-values")
                elif "CellChat" in selected_class:
                    if species == 'mouse':
                        lr_pair_file = "db/cellchat_mouse.tsv"
                        lr_pair_label = "Download CellChat L-R pairs (mouse)"
                        lr_pair_filename = "cellchat_LR_pairs_mouse.tsv"
                    else:
                        lr_pair_file = "db/cellchat.tsv"
                        lr_pair_label = "Download CellChat L-R pairs (human)"
                        lr_pair_filename = "cellchat_LR_pairs_human.tsv"
                    with open(lr_pair_file, 'r') as f:
                        lr_data = f.read()
                    st.download_button(label=lr_pair_label, data=lr_data, file_name=lr_pair_filename, mime="text/tab-separated-values")
                elif "Homemade LR-pair" in selected_class:
                    if species == 'mouse':
                        lr_pair_file = "db/homemade_LR_pairs_mouse.tsv"
                        lr_pair_label = "Download Homemade L-R pairs (mouse)"
                        lr_pair_filename = "homemade_LR_pairs_mouse.tsv"
                    else:
                        lr_pair_file = "db/homemade_LR_pairs_human.tsv"
                        lr_pair_label = "Download Homemade L-R pairs (human)"
                        lr_pair_filename = "homemade_LR_pairs_human.tsv"
                    with open(lr_pair_file, 'r') as f:
                        lr_data = f.read()
                    st.download_button(label=lr_pair_label, data=lr_data, file_name=lr_pair_filename, mime="text/tab-separated-values")

            elif label_source == 'GMT':
                use_gmt_goi = True
                import pickle as _pickle
                from io import StringIO as _StringIO
                gmt_db = st.radio(
                    "DB", ('mSigDB', 'Enrichr', 'Homemade', 'Your own GMT file'),
                    key='volcano_gmt_db')
                _gmt_dict = {}   # term name -> [genes]
                _gmt_loaded = False
                if gmt_db == 'mSigDB':
                    _dir = 'db/mSigDB_mouse' if species == 'mouse' else 'db/mSigDB'
                elif gmt_db == 'Enrichr':
                    _dir = ('db/enrichr_database_mouse'
                            if species == 'mouse' else 'db/enrichr_database')
                elif gmt_db == 'Homemade':
                    _dir = ('db/custum_gmt_mouse'
                            if species == 'mouse' else 'db/custum_gmt')
                else:
                    _dir = None  # Your own GMT file - upload

                if _dir is not None:
                    try:
                        _files = sorted([f for f in os.listdir(_dir)
                                         if os.path.isfile(os.path.join(_dir, f))])
                    except Exception as _e:
                        st.error(f"GMT directory not accessible: {_dir} ({_e})")
                        _files = []
                    if _files:
                        # For mSigDB, default to the most recent file
                        _key_idx = len(_files) - 1 if gmt_db == 'mSigDB' else 0
                        _gmt_file = st.selectbox(
                            'GMT file', _files, index=_key_idx,
                            key='volcano_gmt_file')
                        _gmt_path = os.path.join(_dir, _gmt_file)
                        try:
                            if gmt_db in ('mSigDB', 'Homemade'):
                                # plain GMT (term \t description \t genes...)
                                with open(_gmt_path) as _f:
                                    _t = _f.read().split('\n')
                                for _row in _t:
                                    _parts = _row.split('\t')
                                    if len(_parts) >= 3 and _parts[0]:
                                        _gmt_dict[_parts[0]] = [g for g in _parts[2:] if g]
                            else:
                                # Enrichr: pickle of {term: [genes]}
                                with open(_gmt_path, 'rb') as _f:
                                    _gmt_dict = _pickle.load(_f)
                            _gmt_loaded = bool(_gmt_dict)
                        except Exception as _e:
                            st.error(f"Failed to parse GMT: {_e}")
                else:
                    # Your own GMT file: file_uploader
                    _uploaded = st.file_uploader("Upload GMT file",
                                                  type=['txt', 'gmt'],
                                                  key='volcano_gmt_upload')
                    if _uploaded is not None:
                        try:
                            _t = _StringIO(_uploaded.getvalue().decode('utf-8')).read().split('\n')
                            for _row in _t:
                                _parts = _row.split('\t')
                                if len(_parts) >= 3 and _parts[0]:
                                    _gmt_dict[_parts[0]] = [g for g in _parts[2:] if g]
                            _gmt_loaded = bool(_gmt_dict)
                        except Exception as _e:
                            st.error(f"Failed to parse uploaded GMT: {_e}")

                if _gmt_loaded:
                    # Only a single term can be selected, shown with its gene count (multi-term is not supported)
                    _term_keys = sorted(_gmt_dict.keys())
                    _term_labels = [f"{t}  ({len(_gmt_dict[t])} genes)"
                                    for t in _term_keys]
                    _term_idx = st.selectbox(
                        'Term', range(len(_term_keys)),
                        format_func=lambda i: _term_labels[i],
                        key='volcano_gmt_term')
                    _term = _term_keys[_term_idx]
                    gmt_genes = list(_gmt_dict.get(_term, []))
                    gmt_term_label = _term
                    if gmt_genes:
                        st.caption(f"✓ {_term}: {len(gmt_genes)} genes loaded")
                        # Download button (same UX as functional class)
                        st.download_button(
                            label=f"Download {_term} gene list ({len(gmt_genes)} genes)",
                            data="\n".join(gmt_genes),
                            file_name=f"{_term}.txt",
                            mime="text/plain",
                            key='volcano_gmt_download')
                    else:
                        st.warning(f"Term '{_term}' has no genes.")
                elif _dir is not None and not _files:
                    st.warning(f"No GMT files found in {_dir}")

        st.markdown("---")
        Sp_genes = st.checkbox('Specify additional genes to label?',
                               help='Manually specify genes you always want labeled, ignoring '
                                    'thresholds. Can be combined with the Functional class / GMT '
                                    'selection above (union).')
        genes = ""
        if Sp_genes:
            st.markdown("##### Genes (comma or space or tab separated):")
            genes = st.text_input("",label_visibility = 'collapsed')

    # --- Build combined target gene set ---
    # Parse manual gene input
    gene_list_sp = []
    if Sp_genes and len(genes) > 0:
        genes_clean = genes.replace("'","").replace('"',"")
        gene_list_sp = genes_clean.split(' ')
        gene_list_sp = list(filter(lambda a: a != '', gene_list_sp))
        if ',' in genes_clean:
            gene_list_sp = sum([x.split(',') for x in gene_list_sp],[])
        if '\t' in genes_clean:
            gene_list_sp = sum([x.split('\t') for x in gene_list_sp],[])
        if '\n' in genes_clean:
            gene_list_sp = sum([x.split('\n') for x in gene_list_sp],[])

    # Determine target gene set
    # functional class (goi) and GMT (gmt_genes) are **mutually exclusive**: whichever is
    # active is stored in class_or_gmt, and only genes passing the thresholds become label targets.
    # gene_list_sp (manual input) is always a label target regardless of thresholds (always independent).
    if use_goi and goi is not None:
        class_or_gmt = list(goi)
    elif use_gmt_goi and gmt_genes:
        class_or_gmt = list(gmt_genes)
    else:
        class_or_gmt = []
    has_class_or_gmt = len(class_or_gmt) > 0
    has_sp = Sp_genes and len(gene_list_sp) > 0

    # Reflect the label source (functional class / GMT term) in the output filename
    if use_goi and goi is not None and has_class_or_gmt:
        file_name = file_name + "_" + re.sub(r'[^0-9A-Za-z_-]+', '_', selected_class).strip('_')
    elif use_gmt_goi and gmt_genes:
        _term_tag = re.sub(r'[^0-9A-Za-z_-]+', '_', gmt_term_label).strip('_')[:60]
        file_name = file_name + "_" + _term_tag

    if has_class_or_gmt:
        goi_passing = list(set(gene_list) & set(class_or_gmt))
    else:
        goi_passing = []

    if has_class_or_gmt or has_sp:
        # Build the combined target set (union)
        if has_class_or_gmt and has_sp:
            # Union of class/GMT genes (threshold-filtered) and manual genes
            combined_target_lower = set(str(x).lower() for x in goi_passing) | set(str(x).lower() for x in gene_list_sp)
        elif has_class_or_gmt:
            combined_target_lower = set(str(x).lower() for x in goi_passing)
        else:
            combined_target_lower = set(str(x).lower() for x in gene_list_sp)

        gene_set_lower = list(combined_target_lower)

        # Rebuild text_label to only include target genes
        text_label = df[Gene_column].copy(deep=True)
        text_label_dat = []
        for x in text_label:
            if x is not None and str(x).lower() in gene_set_lower:
                text_label_dat.append(x)
            else:
                text_label_dat.append(None)
        text_label.iloc[:] = text_label_dat
        gene_list_all = [x for x in text_label if x is not None]

    # --- Point size / color attributes (applies to functional class, GMT, or manual genes) ---
    with st.sidebar:
        if has_class_or_gmt or has_sp:
            Sp_point_size = st.number_input("Point size multiplier for specified genes:", min_value=1.0, value=1.2, step=0.1)
            Sp_sig_point_size = st.number_input("Additional size multiplier for significant specified genes:", min_value=1.0, value=1.4, step=0.1)
            st.markdown("*Final size for significant specified genes will be: Base size × First multiplier × Second multiplier*")

            # Create point size array
            point_sizes = [Pt_size] * len(df)
            for idx, x in enumerate(df[Gene_column]):
                if x is not None and str(x).lower() in gene_set_lower:
                    point_sizes[idx] = Pt_size * Sp_point_size
                    if df.iloc[idx][P_column] < P_threshold and abs(df.iloc[idx][FC_column]) > FC_threshold:
                        point_sizes[idx] = point_sizes[idx] * Sp_sig_point_size
            df['Point_Size'] = point_sizes

            text_label_color = text_label.copy()
            text_label_color[(df[P_column] >= P_threshold) | (np.abs(df[FC_column]) <= FC_threshold)] = None
            gene_list_color = [x for x in text_label_color if x is not None]

            # Apply labeling thresholds
            text_label[(df[P_column] >= L_P_threshold) | (np.abs(df[FC_column]) <= L_FC_threshold)] = None
            text_label[np.isnan(df[P_column])] = None
            gene_list = [x for x in text_label if x is not None]

            Sp_attribute = st.checkbox('Change the point color of the specified genes?')
            Sp_alpha = 1
            Sp_color = "#ef553b"

            if Sp_attribute:
                Sp_all = st.checkbox('Color all specified genes irrespective of FDR/FC thresholds?')
                if Sp_all:
                    gene_list_color = gene_list_all
                Sp_c = st.color_picker('Color:', '#4C0013', label_visibility="collapsed")
                Sp_alpha = st.slider('NS point transparency:', 0.0, 1.0, 1.0, 0.05)
                Sp_sig_alpha = 1.0

                Sp_rgb_ns = hex2rgb(Sp_c, Sp_alpha)
                Sp_rgb_sig = hex2rgb(Sp_c, Sp_sig_alpha)

                for i in gene_list_color:
                    is_significant = (df.loc[i, P_column] < P_threshold) and (abs(df.loc[i, FC_column]) > FC_threshold)
                    df.loc[df[Gene_column] == i, 'Color2'] = Sp_rgb_sig if is_significant else Sp_rgb_ns

                df2 = df.copy()
                sig_rows = df2.loc[(df2['Color2'] == Sp_rgb_sig)]
                df2.drop(sig_rows.index, inplace=True)
                df2 = pd.concat([df2, sig_rows])
                ns_rows = df2.loc[(df2['Color2'] == Sp_rgb_ns)]
                df2.drop(ns_rows.index, inplace=True)
                df2 = pd.concat([df2, ns_rows])

                text_label = df2[Gene_column].copy()
                text_label_dat = []
                for x in text_label:
                    if x is not None and str(x).lower() in gene_set_lower:
                        text_label_dat.append(x)
                    else:
                        text_label_dat.append(None)
                text_label.iloc[:] = text_label_dat
                text_label[(df[P_column] >= L_P_threshold) | (np.abs(df[FC_column]) <= L_FC_threshold)] = None
                text_label[np.isnan(df[P_column])] = None
                gene_list = [x for x in text_label if x is not None]
                df = df2.copy()

            st.markdown("---")

    if enhanced:
        with st.sidebar:
            Hl_gene_option = st.checkbox('Highlight specific genes?')
            if Hl_gene_option:
                st.markdown("##### Genes (comma or space  or tab separated):")
                Hl_genes = st.text_input("highlight genes",label_visibility = 'collapsed')
                Hl_gene_list_sp = []
                if len(Hl_genes) > 0:
                    Hl_genes = Hl_genes.replace("'","")
                    Hl_genes = Hl_genes.replace('"',"")
                    st.write(Hl_genes)
                    Hl_gene_list_sp = Hl_genes.split(' ') # First split on whitespace
                    Hl_gene_list_sp = list(filter(lambda a: a != '', Hl_gene_list_sp)) # Remove empty strings only
                    if ',' in Hl_genes:
                        Hl_gene_list_sp = sum([x.split(',') for x in Hl_gene_list_sp],[]) # Flatten with sum: sum(x, [])
                    if '\t' in Hl_genes:
                        Hl_gene_list_sp = sum([x.split('\t') for x in Hl_gene_list_sp],[])
                    if '\n' in Hl_genes:
                        Hl_gene_list_sp = sum([x.split('\n') for x in Hl_gene_list_sp],[])
              #      st.write(text_label)
         #           text_label[-text_label.isin(gene_list)] = None
                    Hl_gene_set_lower = [x.lower() for x in set(Hl_gene_list_sp)] # Case-insensitive search
                    Hl_text_label_dat = []
                    for x in df[Gene_column]:
                        if x != None:
                            if x.lower() in Hl_gene_set_lower:
                                Hl_text_label_dat.append(x)
                            else:
                                Hl_text_label_dat.append(None)
                        else:
                            Hl_text_label_dat.append(None)
                    Hl_gene_list = [x for x in Hl_text_label_dat if x is not None]
                    Hl_pSize = str(st.number_input("Highlighted point size", min_value=0.5, value=float(pSize) + 4.0))



    if not enhanced:
        with st.sidebar:
            Axis_size = 16
            Tick_size = 12
            Axis_color = '#000000'
            Tick_color = '#000000'
            Mod_label = st.checkbox('Modify legend and tick fonts?')
            if Mod_label:
                Axis_size = int(st.text_input("Axis font size:", value = 16))
                Tick_size = int(st.text_input("Tick font size:", value = 12))
                Axis_color = st.color_picker('Axis font color', '#000000', key='axis_font_color')
                Tick_color = st.color_picker('Tick font color', '#000000', key='tick_font_color')


            repel = st.checkbox('Make a figure with gene name position adusted?')
            if repel:
                st.markdown("#### This may take a long time for many genes. Advised for <30 genes.")
                # Width/height/size follow the main figure (Width/Height px) → same aspect ratio and scale
                py_x_size = X_size / 100.0
                py_y_size = Y_size / 100.0
                st.caption(f"Figure size follows the main plot above: {X_size}×{Y_size} px ({py_x_size:.1f}×{py_y_size:.1f} inch).")

                st.markdown("###### Gene label placement")
                label_method = st.radio(
                    "Method", ['adjustText', 'textalloc'],
                    help=("adjustText: force-based repel (fine control, slower). "
                          "textalloc: candidate-based (much faster, good for many labels)."))
                # Simple usage guide (based on empirical measurements)
                st.caption(
                    "💡 Rule of thumb: for **~30 genes**, adjustText is fast and clean (~1 sec). "
                    "Beyond that, adjustText doesn't converge and uses the full time_lim "
                    "(results still look clean, but crowding near the top tends to remain). "
                    "**For many labels (50+), textalloc is recommended** (instant even for hundreds).")
                # Only expose the main parameters
                at_force = at_expand = at_time = None
                at_prevent_crossings = at_ensure_inside = True
                ta_margin = ta_mindist = ta_maxdist = ta_lw = None
                ta_avoid_crossing = True
                if label_method == 'adjustText':
                    at_force  = st.number_input(
                        "Repel strength (force_text)", min_value=0.0, value=0.5, step=0.1,
                        help="Strength of repulsion between labels and points. Larger values push things farther apart, but excessive values make arrows longer. Default 0.5.")
                    at_expand = st.number_input(
                        "Label padding (expand)", min_value=1.0, value=1.15, step=0.05,
                        help="Factor by which each label's hitbox is expanded for overlap detection. Larger values increase the spacing between labels. 1.0 = no padding. Default 1.15.")
                    at_time   = st.number_input(
                        "Max time (sec, time_lim)", min_value=1, max_value=60, value=3,
                        help=("Maximum time (seconds) for placement optimization. Converges in under 1 second for ~30 genes. "
                              "Beyond that it won't converge and uses up the full time allotted. Empirically it plateaus around 60 seconds (same result at 120 seconds), so the cap is 60."))
                    at_prevent_crossings = st.checkbox(
                        "Prevent arrow crossings", value=True,
                        help="Suppresses crossing of leader lines (arrows) between labels (an adjustText 1.x feature). Improves readability but slightly reduces placement freedom.")
                    at_ensure_inside = st.checkbox(
                        "Keep labels inside axes", value=True,
                        help="Keeps labels within the axes bounds so they don't spill outside the frame. Helps prevent clipping of gene labels crowded near the top.")
                else:
                    st.caption("margin / distances are fractions of the axis size (0–1).")
                    ta_margin  = st.number_input(
                        "Margin", min_value=0.0, max_value=0.2, value=0.010, step=0.005, format="%.3f",
                        help="Minimum margin reserved around each label (as a fraction of the axis). Larger values push labels farther from points and other labels. Default 0.01.")
                    ta_mindist = st.number_input(
                        "Min distance", min_value=0.0, max_value=0.2, value=0.010, step=0.005, format="%.3f",
                        help="Minimum distance a label is placed from its corresponding point (as a fraction of the axis). Smaller values keep labels close to the point. Default 0.010.")
                    ta_maxdist = st.number_input(
                        "Max distance", min_value=0.0, max_value=1.0, value=0.050, step=0.05, format="%.3f",
                        help="Maximum distance a label may be placed from its point (as a fraction of the axis). Larger values let labels move farther away, making overlap avoidance easier but leader lines longer. Default 0.05.")
                    ta_lw      = st.number_input(
                        "Connector line width", min_value=0.0, value=0.5, step=0.1,
                        help="Width of the leader line connecting a point to its label. 0 = no line. Default 0.5.")
                    ta_avoid_crossing = st.checkbox(
                        "Avoid crossing connector lines", value=True,
                        help="Places labels so as to avoid crossing leader lines. Improves readability but adds a bit of extra computation.")



    st.markdown("---")
    st.write("Number of genes to label: " + str(len(gene_list)))

    # Download options
    download_subset = st.checkbox("Include labeled DEG data subset in download?", value=False)

    if st.button('Make plot'):
        if not enhanced:

            fig = go.Figure()
            data_o = go.Scatter(
             x=df[FC_column],
             y=df['Y_data'],
             name='test',
             hovertext=list(df[Gene_column]),
            mode='markers',
            marker_color=df['Color2'],
            marker_size=df['Point_Size'] if 'Point_Size' in df.columns else Pt_size
            )


            fig.add_trace(data_o)
            if FC_line != 0:
                fig.add_vline(x=FC_line, line_width=PFC_width, line_color = PFC_color)
                fig.add_vline(x=-FC_line, line_width=PFC_width, line_color = PFC_color)
            if P_line != 0:
                fig.add_hline(y=P_line, line_width=PFC_width, line_color = PFC_color)

            fig.update_layout(width=X_size, height=Y_size) # Set the size
            fig.update_layout(xaxis=dict(title=FC_column, titlefont = dict(size = Axis_size, color=Axis_color), tickfont=dict(size=Tick_size, color=Tick_color)),yaxis = dict(title =ylabel , titlefont = dict(size = Axis_size, color=Axis_color), tickfont=dict(size=Tick_size, color=Tick_color)))
            if x_axis_mod:
                fig.update_layout(xaxis_range = [x_min,x_max])
            if y_axis_mod:
                fig.update_layout(yaxis_range = [0,y_max])

            if not repel:
                st.plotly_chart(fig, use_container_width=False)


            fig3 = go.Figure()

            # Font family setting (changed to Arial only) and added style-italic
            if Font_italic:
                text_label = [f'<i>{label}</i>' if label is not None else None for label in text_label]

            data = go.Scatter(
                x=df[FC_column],
                y=df['Y_data'],
                name='test',
                hovertext=list(df[Gene_column]),
                text=text_label,
                textfont=dict(
                    size=Font_size,
                    color=Font_rgb,
                    family="Arial"
                ),
                mode='markers+text',
                marker_color=df['Color2'],
                marker_size=df['Point_Size'] if 'Point_Size' in df.columns else Pt_size
            )


            fig3.add_trace(data)
            fig3.update_traces(textposition=Font_position)
            if FC_line != 0:
                fig3.add_vline(x=FC_line, line_width=PFC_width, line_color = PFC_color)
                fig3.add_vline(x=-FC_line, line_width=PFC_width, line_color = PFC_color)
            if P_line != 0:
                fig3.add_hline(y=P_line, line_width=PFC_width, line_color = PFC_color)


            fig3.update_layout(width=X_size, height=Y_size) # Set the size
            fig3.update_layout(xaxis=dict(title=FC_column, titlefont = dict(size = Axis_size, color=Axis_color), tickfont=dict(size=Tick_size, color=Tick_color)),yaxis = dict(title =ylabel , titlefont = dict(size = Axis_size, color=Axis_color), tickfont=dict(size=Tick_size, color=Tick_color)))
            if x_axis_mod:
                fig3.update_layout(xaxis_range = [x_min,x_max])
            if y_axis_mod:
                fig3.update_layout(yaxis_range = [0,y_max])

            if not repel:
                st.plotly_chart(fig3, use_container_width=False)

            fig.write_image(res_dir + "/" +  file_name + "_Volcano_no_label.pdf")
            fig3.write_image(res_dir + "/" +  file_name + "_Volcano.pdf")
            # Also bundle SVG: plotly/kaleido PDFs get broken apart into individual characters
            # in Illustrator, but SVG keeps each label as a single <text> element = an editable object
            fig.write_image(res_dir + "/" +  file_name + "_Volcano_no_label.svg")
            fig3.write_image(res_dir + "/" +  file_name + "_Volcano.svg")

            if repel:
                import matplotlib.pyplot as plt
                from adjustText import adjust_text
                if True:  # The gene-count cap has been removed. See the guide above when there are many labels.
                    fig4 = plt.figure(figsize=(py_x_size, py_y_size), dpi=100)
                    # Match the relative font size sense of the plotly version:
                    # compute a point size with the same ratio as Plotly's Font_size(px) / figure width (X_size px)
                    repel_font_pt = Font_size * 72.0 * py_x_size / float(X_size)
                    # Draw using the same Color2 / Point_Size as the plotly figure
                    # (reflects specified-genes size/color changes, Color only specified genes,
                    #  and NS color settings. df has colored points at the end = drawn on top)
                    point_colors = [plotly_rgba_to_mpl(c) for c in df['Color2']]
                    if 'Point_Size' in df.columns:
                        point_sizes = [float(s) * 1.5 for s in df['Point_Size']]
                    else:
                        point_sizes = float(Pt_size) * 1.5
                    plt.scatter(df[FC_column], df['Y_data'], c=point_colors,
                                edgecolor=(1, 1, 1, 0), s=point_sizes)
                    ax = plt.gca()
                    if len(gene_list) > 0:
                        xl = [df.loc[i, FC_column] for i in gene_list]
                        yl = [df.loc[i, 'Y_data']  for i in gene_list]

                        if label_method == 'adjustText':
                            texts = [plt.text(x, y, l, size=repel_font_pt,
                                              color=Font_color, alpha=Font_alpha,
                                              fontstyle=('italic' if Font_italic else 'normal'),
                                              fontfamily='sans-serif')
                                     for x, y, l in zip(xl, yl, gene_list)]
                            adjust_text(texts, ax=ax,
                                        arrowprops=dict(arrowstyle="-", color='k', lw=0.4),
                                        force_text=(at_force, at_force),
                                        expand=(at_expand, at_expand),
                                        min_arrow_len=5,
                                        prevent_crossings=at_prevent_crossings,
                                        ensure_inside_axes=at_ensure_inside,
                                        time_lim=at_time)
                        else:
                            import textalloc as ta
                            # Pass all point coordinates so labels avoid the points
                            allx = np.asarray(df[FC_column], dtype=float)
                            ally = np.asarray(df['Y_data'], dtype=float)
                            ta.allocate(ax, list(xl), list(yl), list(gene_list),
                                        x_scatter=allx, y_scatter=ally,
                                        textsize=repel_font_pt, textcolor=Font_color,
                                        margin=ta_margin, min_distance=ta_mindist,
                                        max_distance=ta_maxdist,
                                        draw_lines=True, linecolor='k', linewidth=ta_lw,
                                        avoid_crossing_label_lines=ta_avoid_crossing)
                            # textalloc doesn't accept fontstyle/alpha, so apply them afterward
                            for t in ax.texts:
                                t.set_alpha(Font_alpha)
                                if Font_italic:
                                    t.set_fontstyle('italic')
                    plt.gca().spines['right'].set_visible(False)
                    plt.gca().spines['top'].set_visible(False)
                    plt.xlabel(FC_column)
                    plt.ylabel(ylabel)
                    if x_axis_mod:
                        plt.xlim([x_min,x_max])
                    if y_axis_mod:
                        plt.ylim([0,y_max])

                    if FC_line != 0:
                        plt.axvline(x=FC_line, ymin=0, ymax=1, lw=PFC_width, color = PFC_color )
                        plt.axvline(x=-FC_line, ymin=0, ymax=1, lw=PFC_width, color = PFC_color)
                    if P_line != 0:
                        plt.axhline(y=P_line, xmin=0, xmax=1, lw=PFC_width, color = PFC_color)
                    # Streamlit's st.pyplot defaults to dpi=200 → left as-is, it would render at figsize×200 px,
                    # twice the size of the Plotly figure (width=X_size px). Explicitly set dpi=100 to match the pixel scale.
                    st.pyplot(fig4, use_container_width=False, dpi=100)

                    fig4.savefig(res_dir + "/" +  file_name + "_Volcano_arrow_labels.pdf")
                    # Also bundle SVG (svg.fonttype='none' keeps text editable)
                    import matplotlib as _mpl
                    with _mpl.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42}):
                        fig4.savefig(res_dir + "/" +  file_name + "_Volcano_arrow_labels.svg")

        if enhanced:
            if use_upload == 'Yes' or "pyper" not in st.session_state:
                st.session_state.pyper = False
            if not st.session_state.pyper:
                st.session_state.pyper = True
                df.to_csv('pyper_temp.csv')
            import pyper
            r = pyper.R(use_pandas='True')
            r("library(EnhancedVolcano)")
            st.session_state.pyper = True
#                r.assign("p_df", df)
            r('options(ggrepel.max.overlaps = Inf)')
            r("p_df <- read.csv('pyper_temp.csv', row.names =1, check.names = FALSE)")
            r.assign('graph_format', graph_format)
            r.assign('EV_Y_size', str(EV_Y_size))
            r.assign('EV_X_size', str(EV_X_size))

            if len(gene_list) > int(num_label):
                df=df.sort_values(P_column, ascending=True)
                gene_list = df.index.tolist()[:int(num_label)]

            select_genes =  ", " +  "selectLab = c(" + '"' + '", "'.join(gene_list) +  '")'
#            st.write(select_genes)


            r_enhanced_command_head = "p <- EnhancedVolcano(p_df, lab = rownames(p_df), x = '" + FC_column + "', y = '" + P_column + "'" + select_genes
            EV_options = ""

            xlab =  ", xlab = bquote(~Log[2]~ 'fold change')"
            pCutoff = ", pCutoff = " + str(P_threshold)
            FCCutoff =  ", FCcutoff = " + str(FC_threshold)
            if Hl_gene_option:
                pt_size_list =  [Hl_pSize if x in Hl_gene_list else pSize for x in df.index.to_list()]
                pt_size_list_str = "c("+ ", ".join(pt_size_list)+ ")"
#                r.assign('pt_size_list', pt_size_list)
                pointSize = ", pointSize = " + pt_size_list_str
            else:
                pointSize = ", pointSize = " + pSize
            labSize  = ", labSize = " + lSize
            colAlpha =  ", colAlpha = " +  cAlpha
            legendLabSize =  ", legendLabSize = " + lLabSize
            legendIconSize =  ", legendIconSize = " + lIconSize
            if dConnectors:
                drawConnectors =  ", drawConnectors = TRUE"
                widthConnectors =  ", widthConnectors = " + wConnectors
            else:
                drawConnectors =  ", drawConnectors = FALSE"
                widthConnectors = ""
            if EV_color:
                EV_options = EV_options + ", " + color_codes

            if change_limit:
                EV_options = EV_options + EV_limits

            r_enhanced_command = r_enhanced_command_head + xlab + pCutoff + FCCutoff + pointSize + labSize + colAlpha + legendLabSize + legendIconSize + drawConnectors + widthConnectors + EV_options + ")"
            ev_r_output = r(r_enhanced_command)

            # First save and display PNG
            png_command = "ggsave(filename = '" + res_dir + "/" + file_name + "_EnhancedVolcano.png', plot = p, device = 'png', width = " + EV_X_size + ", height = " + EV_Y_size + ", dpi = 300)"
            ev_r_output += r(png_command)
            # pyper swallows R errors, so surface an R-side failure here by checking whether the PNG exists
            if not os.path.exists(res_dir + "/" + file_name + "_EnhancedVolcano.png"):
                st.error("EnhancedVolcano failed in R. R output:")
                st.code(ev_r_output)
                st.stop()
            st.image(res_dir + "/" + file_name + "_EnhancedVolcano.png")

            # Also save PDF
            pdf_command = "ggsave(filename = '" + res_dir + "/" + file_name + "_EnhancedVolcano.pdf', plot = p, device = 'pdf', width = " + EV_X_size + ", height = " + EV_Y_size + ")"
            r(pdf_command)

        # Save labeled gene subset if requested
        if download_subset and len(gene_list) > 0:
            # Create subset dataframe with labeled genes from original data
            if 'deseq2_original' in st.session_state and st.session_state.deseq2_original is not None:
                subset_df = st.session_state.deseq2_original.loc[gene_list].copy()
            else:
                # Fallback to current df if original not available
                subset_df = df.loc[gene_list].copy()
            subset_filename = file_name_head + ".subset.tsv"
            subset_df.to_csv(res_dir + "/" + subset_filename, sep='\t')
            st.write(f"Labeled genes subset: {len(gene_list)} genes")

        # Create and save the zip file
        shutil.make_archive(temp_dir + "/Volcano", format='zip', root_dir=res_dir)
        with open(temp_dir + "/Volcano.zip", "rb") as fp:
            btn = st.download_button(
                label="Download plots" + (" with labeled DEG subset" if download_subset else ""),
                data=fp,
                file_name=file_name_head + "_" + file_name + "_Volcano.zip",
                mime="zip"
            )

        # Clean up the temp directory
        shutil.rmtree(temp_dir)
        os.mkdir(temp_dir)
