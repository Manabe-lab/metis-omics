import streamlit as st
import pandas as pd
import csv
import re
import os
import numpy as np
import pickle

from io import StringIO

st.set_page_config(page_title="Count to TPM", page_icon="√")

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


def remove_sample_num(i):
    i = re.sub('[_-][^-_]*\d+$', '', i)
    i = re.sub('\d+$', '', i)
    return i

def remove_after_space(i):
    m = re.match(r'([^\ ]+)(\ )+.+',i)
    if m is not None:
        return m.group(1)
    else:
        return i


st.markdown("## Convert count data to TPM based on gene symbols")

# --- Data first: the file (and its contents) determines species, the
# correct length source, etc., so the upload comes before any setting. ---
input_file_type = st.radio(
    "**Data format:**",
    ('auto','tsv','csv', 'excel', 'Homer'), key='auto')

uploaded_file = st.file_uploader(" ", type=['txt','tsv','csv','xls','xlsx'])

species = st.radio(
    "**Species:**",
    ('mouse','human'), index =0)

version = None  # transcript-database version; only set when length source = DB table


if species == 'human':
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "human_synonym2symbol.pkl"), "rb") as tf:
        dic = pickle.load(tf)

else:
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "mouse_synonym2symbol.pkl"), "rb") as tf:
        dic = pickle.load(tf)

isoform_method = st.radio(
    "**How to determine the length of the transcript of genes with multiple isoforms?**",
    ('max', 'mean'), index = 1
)

st.markdown(
    "**Duplicate gene symbols**: their *counts* are summed (the standard "
    "for RNA-seq gene-level aggregation) before TPM is computed. "
    "Duplicates mainly arise when the synonym update collapses different "
    "IDs onto the same symbol."
)

LS_EMBEDDED = ('Embedded Length column from the input '
               '(featureCounts counts.txt / HOMER Raw.txt) — recommended; '
               'the length then matches the exact gene model the counts '
               'were generated with')
LS_DBTABLE = 'Transcript-database table (select species/version below)'
length_source = st.radio(
    "**Gene length source:**",
    (LS_EMBEDDED, LS_DBTABLE),
    index=0, key='length_source'
)
st.markdown(
    "**Which file to upload (fastq2rna outputs):**\n"
    "- **featureCounts** → `counts.txt` (raw counts; has a `Length` column). "
    "Use the *Embedded Length* source.\n"
    "- **HOMER** → `Homer/Raw.txt` (`analyzeRepeats.pl -noadj` raw counts; "
    "has a `Length` column + `Annotation/Divergence`). Use *Embedded Length*.\n"
    "- **Salmon** → do **NOT** use this app: the pipeline already outputs "
    "`tpm_salmon.tsv` (tximport `lengthScaledTPM`, per-sample effective "
    "length) — use that directly.\n"
    "- A plain count matrix (no Length column) → use the "
    "*Transcript-database table* source."
)

if length_source == LS_DBTABLE:
    if species == "mouse":
        version = st.radio(
            "**Transcript database:**",
            ('Ensembl_GRCm38.p6', 'Ensembl_GRCm39', 'Ensembl_GRCm38.p3(2015)',
             'APPRIS_vm25', 'APPRIS_vm23'), index=0)
    else:
        version = st.radio(
            "**Transcript database:**",
            ('Ensembl_GRCh38', 'APPRIS_hg38'), index=0)
    st.write("APPRIS principal transcript databases do not cover all the "
             "genes. Probably most mRNA transcripts.")


if uploaded_file is not None:
    embedded_length = None  # gene length carried inside the input file
    is_homer = False        # HOMER Raw.txt (has Annotation/Divergence)

    def _basename_cols(cols):
        return [os.path.splitext(os.path.basename(str(c)))[0] for c in cols]

    # --- featureCounts counts.txt: 1st line "# Program:featureCounts ..." ---
    _peek = uploaded_file.readline()
    uploaded_file.seek(0)
    _peek = _peek.decode('utf-8', 'replace') if isinstance(_peek, (bytes, bytearray)) else str(_peek)
    is_featurecounts = _peek.lstrip().startswith('#') and 'featureCounts' in _peek

    if is_featurecounts:
        df = pd.read_csv(uploaded_file, sep='\t', comment='#',
                         index_col=0, engine='python')
        df.index = df.index.astype(str)
        if 'Length' in df.columns:
            embedded_length = pd.to_numeric(df['Length'], errors='coerce')
            embedded_length.index = df.index
        # keep only the per-sample count columns
        df = df.drop(columns=[c for c in ['Chr', 'Start', 'End', 'Strand', 'Length']
                              if c in df.columns])
        df.columns = _basename_cols(df.columns)   # .sam path -> sample name
        Gene_column = df.index.name or 'Geneid'
    else:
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

        content = df.columns.tolist()
        Gene_column = content[0]

        if "Annotation/Divergence" in content:
            is_homer = True
             # rename the column names
            search_word = '([^\ \(]*)\ \(.*'

            for i in range(1, len(content)):
                match = re.search(search_word, content[i])
                if match:
                    content[i] = match.group(1).replace(' ', '_')
            df.columns = content # rename the columns first
            df['Annotation/Divergence'] = df['Annotation/Divergence'].astype(str) # for Excel compatibility
            pattern = "([^|]*)"
            repatter = re.compile(pattern)
            f_annotation = lambda x: repatter.match(x).group(1)
            df.loc[:,'Annotation/Divergence'] = df.loc[:,'Annotation/Divergence'].apply(f_annotation)
            # HOMER Raw.txt (analyzeRepeats -noadj): capture Length col BEFORE
            # the columns left of Annotation/Divergence are dropped below
            if 'Length' in df.columns:
                embedded_length = pd.Series(
                    pd.to_numeric(df['Length'], errors='coerce').values,
                    index=df['Annotation/Divergence'].astype(str).values)
            # drop everything before Annotation/Divergence
            df = df.loc[:,'Annotation/Divergence':]
            content = df.columns.tolist()
            content[0] = 'Gene'
            df.columns = [str(content[0])] + _basename_cols(content[1:])
            st.write("Converted Annotation/Divergence to gene symbols.")
            df.set_index("Gene", inplace = True)


    # --- classify the uploaded file (drives the length-source choice) ---
    _has_len = (embedded_length is not None
                and pd.to_numeric(embedded_length, errors='coerce').notna().any())
    if is_featurecounts:
        st.success(f"Detected: **featureCounts counts.txt** "
                   f"({df.shape[0]} genes x {df.shape[1]} samples) — embedded "
                   f"`Length` {'captured' if _has_len else 'NOT found'} "
                   f"(matches the gene model the counts were made with).")
    elif is_homer:
        st.success(f"Detected: **HOMER Raw.txt** — embedded `Length` "
                   f"{'captured' if _has_len else 'NOT found'}.")
    else:
        st.info("Detected: **plain expression/count table** (no featureCounts "
                "header, no HOMER `Annotation/Divergence`, no `Length` "
                "column). This file carries no gene length → set **Gene "
                "length source = Transcript-database table**; *Embedded "
                "Length* cannot be used for it.")
    if length_source == LS_EMBEDDED and not _has_len:
        st.warning("**Gene length source = Embedded Length column** is "
                   "selected, but this file has no usable `Length`. Switch "
                   "to *Transcript-database table* — otherwise **Calc TPM** "
                   "will stop with an error.")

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
    st.write(df.head())

    original_gene_order = df.index.tolist()

    if st.button('**Calc TPM**'):

        st.write("The number of genes: " + str(len(df)))

        use_embedded = (length_source == LS_EMBEDDED
                        and embedded_length is not None
                        and pd.to_numeric(embedded_length, errors='coerce').notna().any())
        if length_source == LS_EMBEDDED and not use_embedded:
            st.error(
                "**Gene length source = Embedded Length column**, but the "
                "uploaded file has no usable `Length` column. This source "
                "requires a featureCounts `counts.txt` or HOMER "
                "`Homer/Raw.txt` (both carry a `Length` column). Upload one "
                "of those, or switch **Gene length source** to "
                "*Transcript-database table*.")
            st.stop()
        if use_embedded:
            length = pd.DataFrame(
                {'length': pd.to_numeric(embedded_length, errors='coerce')})
            length.index = length.index.astype(str)
            length.index.name = 'symbol'
            length = length.dropna(subset=['length'])
            length = length[length['length'] > 0]
            st.write(f"Using the **embedded Length** from the input file "
                     f"({length.index.nunique()} genes); the length matches the "
                     f"gene model the counts were generated with — no "
                     f"transcript-database mismatch.")
        else:
            # length_source == LS_DBTABLE (the version radio was shown)
            if species == "mouse":
                if version == 'APPRIS_vm25':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "mm10_principal_gene_length.tsv"), sep = '\t', index_col=0)
                elif version == 'APPRIS_vm23':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "mm10_principal_gene_length.vm23.tsv"), sep = '\t', index_col=0)
                elif version == 'Ensembl_GRCm38.p6':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "GRCm38.p6_transcript_lengths.csv"), sep = '\t', index_col=0)
                elif version == 'Ensembl_GRCm38.p3(2015)':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "GRCm38.p3_transcript_lengths.csv"), sep = '\t', index_col=0)
                elif version == 'Ensembl_GRCm39':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "GRCm39_transcript_lengths.csv"), sep = '\t', index_col=0)
            else:
                if version == 'Ensembl_GRCh38':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "GRCh38_transcript_lengths.csv"), sep = '\t', index_col=0)
                elif version == 'APPRIS_hg38':
                    length = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "db", "hg38_principal_gene_length.v45.tsv"), sep = '\t', index_col=0)

            if version in ['APPRIS_vm25', 'APPRIS_hg38', 'APPRIS_vm23']:
                length = length[['length']]
                length.index.name = 'symbol'
            else:
                length = length.dropna(subset=['external_gene_name','transcript_length'], how='any')
                length = length.set_index('external_gene_name')
                length = length[['transcript_length']]
                length.columns = ['length']
                length.index.name = 'symbol'

#        st.write(length.head())
        if length.index.duplicated().any():
            if isoform_method == 'mean':
                length = length.groupby(level=0).mean()
            else:
                length = length.groupby(level=0).max()
            st.write("Using mean length for genes with multiple transcripts.")


        length_gene = length.index.tolist()
        df_gene = df.index.tolist()
        samples = df.columns.tolist()
        not_in_length = [x for x in df_gene if x not in length_gene]

        altgene_df = pd.DataFrame(index = not_in_length)

        no_length = []

        for i in not_in_length:
            try:
                new_id = dic[i]
                if new_id not in length_gene:
                    new_id = None
                    no_length.append(i)
            except:
                new_id = None
                no_length.append(i)
            altgene_df.loc[i, 'Updated'] = new_id
        altgene_df_res = altgene_df.dropna(how='any')

        if  len(altgene_df_res) > 0:
            st.write(str(len(altgene_df_res)) + " gene symbols hava been updated.")

        df_updated = df.copy(deep=True)
        df_gene_updated  = [x if x not in not_in_length else altgene_df.loc[x,'Updated'] for x in df_gene]
        df_updated['Updated'] = df_gene_updated
        # Drop ONLY rows with no length mapping (Updated is NaN). Do not use
        # dropna(how='any') here: that also discarded a gene for ALL samples
        # if it was NaN in any single sample (NaN counts are already handled
        # explicitly above via the convert_nan option).
        df_updated = df_updated.dropna(subset=['Updated'])
        df_updated.index = df_updated['Updated']
        df_updated = df_updated.drop('Updated', axis =1)

#        st.write(df_updated.head())
        st.write(len(df_updated))

        duplicate_genes = df_updated.index.duplicated(keep=False)
        if duplicate_genes.any():
            st.write(f"Found {duplicate_genes.sum()} duplicate gene symbols: {', '.join(set(df_updated.loc[duplicate_genes].index))}")
            # RNA-seq counts for rows mapping to the same gene symbol must be
            # SUMMED (cf. tximport/featureCounts/HTSeq/DESeq2 gene-level
            # aggregation). max/mean would under-count and, since TPM is a
            # closed per-sample-to-1e6 measure, bias every other gene too.
            df_updated = df_updated.groupby(level=0).sum(numeric_only=True)
            st.write("Summed counts for duplicate gene symbols (standard).")

        st.write(len(df_updated))
#        st.write(df_updated.head())

        st.write("The number of genes that have length information: " + str(len(df_updated)))
        if len(no_length) > 0:
            st.write(f"{len(no_length)} genes were removed due to missing length information.")
            with st.expander("Click to see the list of removed genes"):
                st.write(f"Genes that are removed: {', '.join(set(no_length))}")
        merged_data = pd.merge(df_updated, length, left_index=True, right_index=True, how='inner', sort=False)
#        st.write(len(merged_data))
#        st.write(merged_data.head())
#        st.write(merged_data.tail())
        for i in samples:
            merged_data['rpk'] = merged_data[i] / (merged_data['length'] / 1000)

            # Calculate scaling factor
            scaling_factor = merged_data['rpk'].sum() / 1e6

            # Calculate TPM
            merged_data[i + '_tpm'] = merged_data['rpk'] / scaling_factor

        merged_data = merged_data.drop("rpk", axis=1)
        merged_data = merged_data.rename_axis('Gene')
        # select TPM columns by name (robust; do not rely on column order)
        tpm_data = merged_data[[s + '_tpm' for s in samples]]
  #      st.write(tpm_data.head())
  #      st.write(len(tpm_data))

        # Create a new DataFrame and fill it in the original gene order
        reordered_tpm_data = pd.DataFrame(index=original_gene_order, columns=tpm_data.columns)

        # fill in tpm_data values in the original order
        for gene in original_gene_order:
            if gene in tpm_data.index:
                reordered_tpm_data.loc[gene] = tpm_data.loc[gene]

        # add genes present in tpm_data but not in df
        for gene in tpm_data.index:
            if gene not in original_gene_order:
                reordered_tpm_data.loc[gene] = tpm_data.loc[gene]

        # drop rows containing NaN
        reordered_tpm_data = reordered_tpm_data.dropna()

        # update tpm_data with the reordered version
        tpm_data = reordered_tpm_data

        st.write(tpm_data.head())
        st.write(len(tpm_data))

        file_name = os.path.splitext(uploaded_file.name)[0] + ".TPM.tsv"

        tpm_data.columns = tpm_data.columns.str.replace('_tpm', '') # strip the _tpm suffix

        csv = convert_df(tpm_data)
        st.download_button(
           "**Press to download TPM**",
           csv,
           file_name,
           "text/csv",
           key='download-csv'
        )

        file_name = os.path.splitext(uploaded_file.name)[0] + "TPM.fullinfo.tsv"
        csv = convert_df(merged_data)
        st.download_button(
           "Press to file containing additional info",
           csv,
           file_name,
           "text/csv",
           key='download-complete'
        )
