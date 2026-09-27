import streamlit as st
import csv
import pickle
import sys
import os
from io import StringIO
import pandas as pd
import numpy as np

@st.cache_data
def mouse_converter(GO,h2m_data):
    Mouse_list = []
#    progress_text = "Operation in progress. Please wait."
#    my_bar = st.progress(0, text=progress_text)
    percent_complete = 0
    fraction_complete = 1/len(GO)
    for i in GO:
        new_row = []
        GS_name = i[0]
        Genes = i[2:]
        Mouse_genes = []
#        percent_complete =  percent_complete + fraction_complete
#        my_bar.progress(percent_complete, text=progress_text)
        for j in Genes:
            try:
                res = h2m_data[j]
                Mouse_genes.extend(res)
            except:
                pass
        new_row.append(i[0])
        new_row.extend([i[1]])
        new_row.extend(list(set(Mouse_genes)))
        Mouse_list.append(new_row)
    return Mouse_list

@st.cache_data
def nichenetr_converter(GO, method):
    Mouse_list = []
#    progress_text = "Operation in progress. Please wait."
#    my_bar = st.progress(0, text=progress_text)
    percent_complete = 0
    fraction_complete = 1/len(GO)

    for i in GO:
        new_row = []
        GS_name = i[0]
        Genes = i[2:]
        Mouse_genes = []
        percent_complete =  percent_complete + fraction_complete
#        my_bar.progress(percent_complete, text=progress_text)
        if species == 'Mouse':
            if method == 'Nicehnetr v1':
                converted_genes = convert_mouse_to_human_symbols(Genes, version=1)

            else:
                converted_genes = convert_mouse_to_human_symbols(Genes, version=2)

        else:
            if method == 'Nicehnetr v1':
                converted_genes = convert_human_to_mouse_symbols(Genes, version=1)

            else:
                converted_genes = convert_human_to_mouse_symbols(Genes, version=2)


        converted_list = [x for x in converted_genes if not pd.isna(x)] # Remove NA_character_

        new_row.append(i[0])
        new_row.extend([i[1]])
        new_row.extend(list(set(converted_list)))
        Mouse_list.append(new_row)
    return Mouse_list


def convert_human_to_mouse_symbols(symbols, version=1):
    if not isinstance(symbols, (list, pd.Series)):
        raise ValueError("symbols should be a list or pandas Series of human gene symbols")
    if version == 1:
        geneinfo = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "nichenetr.db", "geneinfo_human.tsv"), sep = '\t')
    elif version == 2:
        geneinfo = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "nichenetr.db", "geneinfo_2022.tsv"), sep = '\t')
    else:
        raise ValueError("version must be 1 or 2")
    unambiguous_mouse_genes = (
        geneinfo.dropna()
        .groupby('symbol_mouse').size()
        .reset_index(name='count')
        .query('count < 2')['symbol_mouse']
        .tolist()
    )
    ambiguous_mouse_genes = (
        geneinfo.dropna()
        .groupby('symbol_mouse').size()
        .reset_index(name='count')
        .query('count >= 2')['symbol_mouse']
        .tolist()
    )
    geneinfo_ambiguous_solved = geneinfo[
        (geneinfo['symbol_mouse'].isin(ambiguous_mouse_genes)) &
        (geneinfo['symbol'] == geneinfo['symbol_mouse'].str.upper())
    ]
    geneinfo = pd.concat([
        geneinfo[geneinfo['symbol_mouse'].isin(unambiguous_mouse_genes)],
        geneinfo_ambiguous_solved
    ]).dropna()
    humansymbol2mousesymbol = dict(zip(geneinfo['symbol'], geneinfo['symbol_mouse']))
    converted_symbols = [humansymbol2mousesymbol.get(symbol, np.nan) for symbol in symbols]
    return converted_symbols

@st.cache_data
def load_mgi_ortholog_map(direction="human2mouse", mode="1:1"):
    """Load MGI ortholog mapping.
    direction: "human2mouse" or "mouse2human"
    mode: "1:1" (same-name priority, then unique pairs) or "1:all" (all orthologs)
    """
    mgi_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "HOM_MouseHumanSequence.rpt")
    df = pd.read_csv(mgi_path, sep='\t')

    human_rows = df[df['Common Organism Name'] == 'human'][['DB Class Key', 'Symbol']].rename(columns={'Symbol': 'human'})
    mouse_rows = df[df['Common Organism Name'] == 'mouse, laboratory'][['DB Class Key', 'Symbol']].rename(columns={'Symbol': 'mouse'})
    orthologs = human_rows.merge(mouse_rows, on='DB Class Key')

    if direction == "human2mouse":
        src_col, tgt_col = 'human', 'mouse'
    else:
        src_col, tgt_col = 'mouse', 'human'

    if mode == "1:all":
        # Return dict: {source: [target1, target2, ...]}
        result = {}
        for _, row in orthologs.iterrows():
            result.setdefault(row[src_col], []).append(row[tgt_col])
        # deduplicate
        return {k: list(set(v)) for k, v in result.items()}
    else:
        # 1:1 with same-name priority
        result = {}
        # Group by source
        groups = {}
        for _, row in orthologs.iterrows():
            groups.setdefault(row[src_col], []).append(row[tgt_col])

        for src, targets in groups.items():
            targets_unique = list(set(targets))
            if len(targets_unique) == 1:
                result[src] = targets_unique[0]
            else:
                # Same-name priority: e.g. CXCL2 → Cxcl2 if exists
                same_name = [t for t in targets_unique
                             if t.upper() == src.upper() or t.capitalize() == src.capitalize()]
                if same_name:
                    result[src] = same_name[0]
                else:
                    # If target has only one source mapping, it's unambiguous
                    # Otherwise skip (truly many-to-many)
                    for t in targets_unique:
                        reverse_srcs = [s for s, ts in groups.items() if t in set(ts)]
                        if len(reverse_srcs) == 1:
                            result[src] = t
                            break
        return result


@st.cache_data
def mgi_converter(GO, direction="human2mouse", mode="1:1"):
    """Convert gene sets using MGI ortholog table"""
    mapping = load_mgi_ortholog_map(direction, mode)
    converted_list = []
    for i in GO:
        new_row = [i[0], i[1]]
        genes = i[2:]
        if mode == "1:all":
            converted_genes = []
            for g in genes:
                targets = mapping.get(g, [])
                converted_genes.extend(targets)
            new_row.extend(list(set(converted_genes)))
        else:
            converted_genes = []
            for g in genes:
                target = mapping.get(g)
                if target and not pd.isna(target):
                    converted_genes.append(target)
            new_row.extend(list(set(converted_genes)))
        if len(new_row) > 2:
            converted_list.append(new_row)
    return converted_list


@st.cache_data
def onetoone_converter(GO, mapping_dict):
    """Convert gene sets using a 1:1 mapping dict"""
    converted_list = []
    for i in GO:
        new_row = [i[0], i[1]]
        genes = i[2:]
        converted_genes = []
        for g in genes:
            target = mapping_dict.get(g)
            if target and not pd.isna(target):
                converted_genes.append(target)
        new_row.extend(list(set(converted_genes)))
        if len(new_row) > 2:
            converted_list.append(new_row)
    return converted_list


@st.cache_data
def load_corrected_nichenetr(version=1):
    """Load corrected NicheNet geneinfo and build mapping dicts"""
    base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "nichenetr.db")
    if version == 1:
        geneinfo = pd.read_csv(os.path.join(base_dir, "nichenetr_geneinfo_human_corrected.csv"))
    else:
        geneinfo = pd.read_csv(os.path.join(base_dir, "nichenetr_geneinfo_2022_corrected.csv"))
    unambiguous = geneinfo.dropna().groupby('symbol_mouse').size().reset_index(name='count').query('count < 2')['symbol_mouse'].tolist()
    ambiguous = geneinfo.dropna().groupby('symbol_mouse').size().reset_index(name='count').query('count >= 2')['symbol_mouse'].tolist()
    solved = geneinfo[(geneinfo['symbol_mouse'].isin(ambiguous)) & (geneinfo['symbol'] == geneinfo['symbol_mouse'].str.upper())]
    geneinfo = pd.concat([geneinfo[geneinfo['symbol_mouse'].isin(unambiguous)], solved]).dropna()
    h2m = dict(zip(geneinfo['symbol'], geneinfo['symbol_mouse']))
    m2h = dict(zip(geneinfo['symbol_mouse'], geneinfo['symbol']))
    return h2m, m2h


@st.cache_data
def load_consensus_mapping(corrected=False):
    """Load consensus ortholog mapping"""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    fname = "consensus_orthologs_one_to_one_corrected.csv" if corrected else "consensus_orthologs_one_to_one.csv"
    df = pd.read_csv(os.path.join(data_dir, fname))
    h2m = dict(zip(df['human_symbol'], df['mouse_symbol']))
    m2h = dict(zip(df['mouse_symbol'], df['human_symbol']))
    return h2m, m2h


def convert_mouse_to_human_symbols(symbols, version=1):
    if not isinstance(symbols, (list, pd.Series)):
        raise ValueError("symbols should be a list or pandas Series of mouse gene symbols")
    if version == 1:
        geneinfo = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "nichenetr.db", "geneinfo_human.tsv"), sep = '\t')
    elif version == 2:
        geneinfo = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "nichenetr.db", "geneinfo_2022.tsv"), sep = '\t')
    else:
        raise ValueError("version must be 1 or 2")
    unambiguous_mouse_genes = (
        geneinfo.dropna()
        .groupby('symbol_mouse').size()
        .reset_index(name='count')
        .query('count < 2')['symbol_mouse']
        .tolist()
    )
    ambiguous_mouse_genes = (
        geneinfo.dropna()
        .groupby('symbol_mouse').size()
        .reset_index(name='count')
        .query('count >= 2')['symbol_mouse']
        .tolist()
    )
    geneinfo_ambiguous_solved = geneinfo[
        (geneinfo['symbol_mouse'].isin(ambiguous_mouse_genes)) &
        (geneinfo['symbol'] == geneinfo['symbol_mouse'].str.upper())
    ]
    geneinfo = pd.concat([
        geneinfo[geneinfo['symbol_mouse'].isin(unambiguous_mouse_genes)],
        geneinfo_ambiguous_solved
    ]).dropna()
    mousesymbol2humansymbol = dict(zip(geneinfo['symbol_mouse'], geneinfo['symbol']))
    converted_symbols = [mousesymbol2humansymbol.get(symbol, np.nan) for symbol in symbols]
    return converted_symbols


species = st.radio(
    "Species from",
    ('Human','Mouse', 'Check format'))

if species != 'Check format':
    method = st.radio(
        "Conversion method",
        ('MGI 1:1 (recommended)', 'MGI 1:all', 'in-house',
         'Nicehnetr v1', 'Nichenetr v2',
         'Nicehnetr v1 (corrected)', 'Nichenetr v2 (corrected)',
         'Consensus', 'Consensus (corrected)'), index=0)

    st.markdown("##### Methods:")
    st.markdown("""
- **MGI 1:1 (recommended)**: MGI (Jackson Lab) curated ortholog table. Same-name priority 1:1 mapping (e.g. CXCL2→Cxcl2). 97.4% coverage
- **MGI 1:all**: includes all MGI orthologs (e.g. CXCL2→Cxcl1, Cxcl2, Cxcl3)
- **in-house**: one to all orthologs mapping (legacy)
- **NicheNet v1/v2**: one to one (sequence-homology based). Some discrepancies in the CXCL family
- **Consensus**: HomoloGene + Ensembl Compara consensus mapping
- **(corrected)**: manually corrected version
""")
else:
    st.write("Format will be corrected.")

st.markdown("---")

uploaded_file = st.file_uploader("Choose a file", type=['txt','gmt'])
if uploaded_file is not None:
    go = []
        # To convert to a string based IO:
    stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
    reader = csv.reader(stringio, delimiter = '\t') #stringio can be used like a file
    for row in reader:
        if len(row) > 2:
            go.append(row)

    st.write('Number of gene sets: ' + str(len(go)))

    # Remove duplicate GO sets
    GO_names = [ x[0] for x in go ] # List of GO names

    # Build a dictionary of GO counts
    GO_count_dic = dict.fromkeys(GO_names)

    # Preserve the original order and remove duplicates
    new_go = []
    for i in range(len(go)):
        if GO_count_dic[go[i][0]] == None:
            GO_count_dic[go[i][0]] = 1
            new_go.append(go[i])

    if species != 'Check format':
        go = new_go

        if method.startswith('MGI'):
            direction = "human2mouse" if species == "Human" else "mouse2human"
            mgi_mode = "1:1" if "1:1" in method else "1:all"
            Mouse_list = mgi_converter(go, direction=direction, mode=mgi_mode)
        elif method == 'in-house':
            # Load the human2mouse conversion dictionary
            _data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
            if species == "Human":
                with open(os.path.join(_data_dir, "human2mouse.dic"), mode='rb') as f:
                    h2m = pickle.load(f)
            else:
                with open(os.path.join(_data_dir, "mouse2human.dic"), mode='rb') as f:
                    h2m = pickle.load(f)
            Mouse_list = mouse_converter(go, h2m)
        elif 'corrected' in method and 'Nich' in method:
            ver = 1 if 'v1' in method else 2
            h2m, m2h = load_corrected_nichenetr(version=ver)
            mapping = h2m if species == "Human" else m2h
            Mouse_list = onetoone_converter(go, mapping)
        elif method.startswith('Consensus'):
            corrected = 'corrected' in method
            h2m, m2h = load_consensus_mapping(corrected=corrected)
            mapping = h2m if species == "Human" else m2h
            Mouse_list = onetoone_converter(go, mapping)
        else:
            Mouse_list = nichenetr_converter(go, method)

        if species == 'Mouse':
            to_species = 'Human'
        else:
            to_species = 'Mouse'

        OutDataName = os.path.splitext(uploaded_file.name)[0] + '.' + to_species + '.gmt'
    else:
        Mouse_list = go
        OutDataName = uploaded_file.name

# Replace spaces with underscores
# Remove duplicates once more
    for i in range(len(Mouse_list)):
        n=[]
        n.append(Mouse_list[i][0].replace(' ','_'))
        n.append(Mouse_list[i][1].replace(' ','_'))
        n.extend(list(set(Mouse_list[i][2:])))
        Mouse_list[i] = n

    # Convert the list to a string and save
    for i in range(len(Mouse_list)):
        row_str = '\t'.join(Mouse_list[i])
        if i == 0:
            down_str = row_str
        else:
            down_str = down_str + '\n' + row_str

    st.download_button(
       "Press to download the converted file",
       down_str,
       OutDataName,
       "text/csv",
       key='download-csv'
    )
