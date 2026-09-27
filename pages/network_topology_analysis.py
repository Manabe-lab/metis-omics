"""Network Topology Analysis (NTA) — based on WebGestaltR.

Input: seed gene list or a DEA (differential expression analysis) results file
Processing: Random Walk with Restart via WebGestaltR(NTA) → neighbourhood
     prioritisation, or Network Expansion → seed-neighbourhood subnetwork construction
Output: network diagram, ranked gene table, GO BP enrichment results
"""

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import os
import tempfile
import re
import io

# Load R functions
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ro.r(f"source('{os.path.join(SCRIPT_DIR, 'nta_func.R')}')")


# ---------- Network list (for UI) ----------

@st.cache_data(show_spinner=False)
def list_networks(organism):
    """Fetch the list of NTA-capable network names from WebGestaltR"""
    df = ro.r(f'list_nta_networks("{organism}")')
    # rpy2 -> pandas
    with localconverter(ro.default_converter + pandas2ri.converter):
        pdf = ro.conversion.rpy2py(df)
    # R logical -> Python bool (rpy2 sometimes returns int32 0/1)
    if "nta_supported" in pdf.columns:
        pdf["nta_supported"] = pdf["nta_supported"].astype(bool)
    return pdf


@st.cache_data(show_spinner=False)
def list_all_genesets(organism):
    """Fetch all gene set databases (including non-network ones)"""
    df = ro.r(f'listGeneSet(organism="{organism}")')
    with localconverter(ro.default_converter + pandas2ri.converter):
        pdf = ro.conversion.rpy2py(df)
    return pdf


def categorize_networks(nets_df):
    """Group the network DataFrame into categories (flagging NTA-unsupported ones)"""
    cats = {
        "PPI / Protein complexes": [],
        "Co-expression (TCGA RNASeq)": [],
        "Co-expression (CPTAC Proteomics)": [],
        "FunMap (functional modules)": [],
        "Regulatory (TF / miRNA / Kinase)": [],
        "PTM signatures": [],
        "Other": [],
    }
    for _, row in nets_df.iterrows():
        name = row["name"]
        supported = bool(row.get("nta_supported", True))
        n = name.lower()
        if "ppi" in n or "corum" in n:
            cats["PPI / Protein complexes"].append((name, supported))
        elif "funmap" in n:
            cats["FunMap (functional modules)"].append((name, supported))
        elif "kinase" in n or "transcription_factor" in n or "mirna" in n:
            cats["Regulatory (TF / miRNA / Kinase)"].append((name, supported))
        elif "tcga_rnaseq" in n:
            cats["Co-expression (TCGA RNASeq)"].append((name, supported))
        elif "cptac" in n:
            cats["Co-expression (CPTAC Proteomics)"].append((name, supported))
        elif "ptmsigdb" in n:
            cats["PTM signatures"].append((name, supported))
        else:
            cats["Other"].append((name, supported))
    return {k: v for k, v in cats.items() if v}


# ---------- DEA column auto-detection ----------

DEA_PATTERNS = {
    "gene": ["gene", "symbol", "gene_symbol", "genesymbol", "feature", "name"],
    "log2fc": ["log2foldchange", "log2fc", "logfc", "log2_fc", "logfc.x"],
    "padj": ["padj", "fdr", "adj.p.val", "adj_p", "p.adj", "adj_pvalue", "qvalue", "q-value"],
}


def autodetect_dea_columns(df):
    """Guess the gene/log2fc/padj columns from a DEA results DataFrame"""
    cols_lower = {c.lower(): c for c in df.columns}
    detected = {}

    # gene column: prefer the index if it matches
    if df.index.name and df.index.name.lower() in DEA_PATTERNS["gene"]:
        detected["gene"] = "_index"
    else:
        for pat in DEA_PATTERNS["gene"]:
            if pat in cols_lower:
                detected["gene"] = cols_lower[pat]
                break

    for key in ["log2fc", "padj"]:
        for pat in DEA_PATTERNS[key]:
            if pat in cols_lower:
                detected[key] = cols_lower[pat]
                break

    return detected


# ---------- Input gene handling ----------

def parse_gene_text(text):
    """Parse a gene list separated by newlines/commas/tabs/semicolons/spaces"""
    if not text:
        return []
    items = re.split(r"[\s,;]+", text.strip())
    seen, out = set(), []
    for g in items:
        g = g.strip()
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out


# ---------- Running NTA ----------

CACHE_DIR = os.path.join(SCRIPT_DIR, "..", "db", "WebGestalt_cache")
CACHE_DIR = os.path.abspath(CACHE_DIR)
os.makedirs(CACHE_DIR, exist_ok=True)


def run_nta_r(seed_genes, organism, network_name, method,
              gene_id_type, neighbor_num, highlight_seed_num,
              per_num, fdr_thr, n_threads=4):
    """Run WebGestaltR NTA via rpy2 and retrieve the results as pandas DataFrames"""
    seeds_r = ro.StrVector(seed_genes)
    out_dir = tempfile.mkdtemp(prefix="metis_nta_")

    # WebGestaltR calls setwd() during execution to move into the output directory.
    # If cwd was left in a broken state after a previous failure, reset it to SCRIPT_DIR.
    SAFE_CWD = os.path.dirname(SCRIPT_DIR)
    os.chdir(SAFE_CWD)

    ro.globalenv[".metis_nta_seeds"] = seeds_r
    res = ro.r(f"""
    setwd("{SAFE_CWD}")  # explicitly reset cwd on the R side too
    run_nta(.metis_nta_seeds,
            organism = "{organism}",
            network_name = "{network_name}",
            method = "{method}",
            gene_id_type = "{gene_id_type}",
            neighbor_num = {int(neighbor_num)},
            highlight_seed_num = {int(highlight_seed_num)},
            per_num = {int(per_num)},
            fdr_thr = {float(fdr_thr)},
            n_threads = {int(n_threads)},
            output_dir = "{out_dir}",
            cache_dir = "{CACHE_DIR}")
    """)

    with localconverter(ro.default_converter + pandas2ri.converter):
        edges = ro.conversion.rpy2py(res.rx2("edges"))
        candidates = ro.conversion.rpy2py(res.rx2("candidates"))
        enrichment = ro.conversion.rpy2py(res.rx2("enrichment"))

    highlighted = list(res.rx2("highlighted"))
    seeds_in_subnet = list(res.rx2("seeds_in_subnetwork"))
    seeds_in_net = list(res.rx2("seeds_in_network"))
    summary_text = str(res.rx2("summary_text")[0])
    output_dir = str(res.rx2("output_dir")[0])

    return {
        "edges": edges,
        "candidates": candidates,
        "enrichment": enrichment,
        "highlighted": highlighted,
        "seeds_in_subnetwork": seeds_in_subnet,
        "seeds_in_network": seeds_in_net,
        "summary_text": summary_text,
        "output_dir": output_dir,
    }


# ---------- Network visualisation ----------

def create_network_plot(edges_df, candidates_df, highlighted, font_size=10,
                        node_scale=1.0, edge_opacity=0.4):
    """Build the NTA network diagram with plotly, colour-coded by seed/highlighted/non-seed."""
    G = nx.Graph()
    if len(edges_df) > 0:
        for _, e in edges_df.iterrows():
            G.add_edge(str(e["from"]), str(e["to"]))

    # Add all nodes present in candidates (to handle isolated nodes)
    all_nodes = set(candidates_df["gene"].astype(str)) if len(candidates_df) > 0 else set()
    for n in all_nodes:
        if n not in G:
            G.add_node(n)

    if G.number_of_nodes() == 0:
        return None

    # Compute layout
    pos = nx.spring_layout(G, k=1.5 / np.sqrt(max(len(G.nodes()), 1)),
                           iterations=80, seed=42)

    fig = go.Figure()

    # Edges
    if G.number_of_edges() > 0:
        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode="lines",
            line=dict(width=1, color=f"rgba(150,150,150,{edge_opacity})"),
            hoverinfo="skip", showlegend=False,
        ))

    # Categorise nodes
    seeds_set = set(candidates_df.loc[candidates_df["is_seed"] == 1, "gene"].astype(str))
    hl_set = set(highlighted)
    score_map = dict(zip(candidates_df["gene"].astype(str), candidates_df["score"]))

    def categorize(node):
        if node in hl_set:
            return "Highlighted seed"
        if node in seeds_set:
            return "Seed"
        return "Neighbor"

    cat_color = {
        "Highlighted seed": "#d62728",
        "Seed": "#ff7f0e",
        "Neighbor": "#1f77b4",
    }

    # Size nodes by degree
    deg = dict(G.degree())
    max_deg = max(deg.values()) if deg else 1

    for cat in ["Neighbor", "Seed", "Highlighted seed"]:
        nodes = [n for n in G.nodes() if categorize(n) == cat]
        if not nodes:
            continue
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        sizes = [(10 + 30 * (deg.get(n, 0) / max_deg)) * node_scale for n in nodes]
        hover = [
            f"<b>{n}</b><br>Type: {cat}<br>Degree: {deg.get(n, 0)}"
            f"<br>RWR score: {score_map.get(n, 0):.4g}"
            for n in nodes
        ]
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="markers+text",
            text=nodes,
            textposition="top center",
            textfont=dict(size=font_size, color="black"),
            marker=dict(
                size=sizes,
                color=cat_color[cat],
                line=dict(width=1, color="white"),
                opacity=0.85,
            ),
            hovertext=hover,
            hoverinfo="text",
            name=cat,
            showlegend=True,
        ))

    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   visible=False, scaleanchor="x"),
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=40, b=20),
        height=700,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig


# ============== Streamlit UI ==============

st.title("Network Topology Analysis (NTA)")
st.caption("WebGestaltR (Liao et al., *Nucleic Acids Res.* 2019) — Random Walk with Restart on PPI / functional / regulatory networks")

# ----- Input mode -----
st.subheader("Input genes (seed)")

input_mode = st.radio(
    "Input mode",
    ["Enter gene list directly", "DEA results file (TSV/CSV)"],
    horizontal=True,
)

seed_genes = []

if input_mode == "Enter gene list directly":
    col1, col2 = st.columns([3, 1])
    with col1:
        gene_text = st.text_area(
            "Gene symbols (separated by newline/comma/tab/semicolon)",
            height=150,
        )
        seed_genes = parse_gene_text(gene_text)
    with col2:
        gene_file = st.file_uploader("Or upload a file", type=["txt", "csv", "tsv"])
        if gene_file is not None:
            content = gene_file.getvalue().decode("utf-8")
            seed_genes = parse_gene_text(content)
    if seed_genes:
        st.info(f"Detected seeds: {len(seed_genes)}")

else:  # DEA file
    dea_file = st.file_uploader(
        "DEA results file (DESeq2 / edgeR / limma, etc.)",
        type=["tsv", "csv", "txt"],
    )
    if dea_file is not None:
        try:
            content = dea_file.getvalue().decode("utf-8")
            first = content.split("\n")[0]
            sep = "\t" if "\t" in first else ","
            df = pd.read_csv(io.StringIO(content), sep=sep, index_col=0)
        except Exception as e:
            st.error(f"File read error: {e}")
            st.stop()

        st.success(f"Loaded {len(df)} rows x {len(df.columns)} columns")
        with st.expander("File preview (first 5 rows)"):
            st.dataframe(df.head())

        detected = autodetect_dea_columns(df)
        all_cols = ["_index"] + list(df.columns)

        st.markdown("##### Column mapping (auto-detected, editable)")
        c1, c2, c3 = st.columns(3)
        with c1:
            gene_col = st.selectbox(
                "Gene column", all_cols,
                index=all_cols.index(detected.get("gene", "_index"))
                    if detected.get("gene", "_index") in all_cols else 0,
            )
        with c2:
            log2fc_col = st.selectbox(
                "log2FC column", ["(none)"] + list(df.columns),
                index=(list(df.columns).index(detected["log2fc"]) + 1)
                    if "log2fc" in detected else 0,
            )
        with c3:
            padj_col = st.selectbox(
                "padj/FDR column", ["(none)"] + list(df.columns),
                index=(list(df.columns).index(detected["padj"]) + 1)
                    if "padj" in detected else 0,
            )

        st.markdown("##### Filters")
        f1, f2, f3 = st.columns(3)
        with f1:
            padj_thr = st.number_input(
                "padj threshold", min_value=0.0, max_value=1.0,
                value=0.05, step=0.01, format="%.4f",
                disabled=(padj_col == "(none)"),
            )
        with f2:
            log2fc_thr = st.number_input(
                "|log2FC| threshold", min_value=0.0, value=1.0, step=0.1,
                disabled=(log2fc_col == "(none)"),
            )
        with f3:
            direction = st.selectbox(
                "Direction", ["All", "Up only", "Down only"],
                disabled=(log2fc_col == "(none)"),
            )

        # Apply filters
        sub = df.copy()
        if padj_col != "(none)":
            sub = sub[pd.to_numeric(sub[padj_col], errors="coerce") <= padj_thr]
        if log2fc_col != "(none)":
            lfc = pd.to_numeric(sub[log2fc_col], errors="coerce")
            if direction == "Up only":
                sub = sub[lfc >= log2fc_thr]
            elif direction == "Down only":
                sub = sub[lfc <= -log2fc_thr]
            else:  # All
                sub = sub[lfc.abs() >= log2fc_thr]

        if gene_col == "_index":
            seed_genes = sub.index.astype(str).tolist()
        else:
            seed_genes = sub[gene_col].astype(str).tolist()

        # Remove duplicates
        seen, dedup = set(), []
        for g in seed_genes:
            if g and g not in seen and g != "nan":
                seen.add(g)
                dedup.append(g)
        seed_genes = dedup

        st.info(f"Seeds after filtering: {len(seed_genes)} (from {len(df)} rows)")
        if 0 < len(seed_genes) <= 30:
            st.caption(", ".join(seed_genes[:30]))

# ----- Network selection -----
st.subheader("Network")
n_col1, n_col2 = st.columns(2)
with n_col1:
    organism = st.selectbox(
        "Organism",
        ["hsapiens", "mmusculus", "rnorvegicus"],
        format_func=lambda x: {"hsapiens": "Human (hsapiens)",
                               "mmusculus": "Mouse (mmusculus)",
                               "rnorvegicus": "Rat (rnorvegicus)"}[x],
    )

with n_col2:
    gene_id_type = st.selectbox(
        "Gene ID type",
        ["genesymbol", "ensembl_gene_id", "entrezgene"],
        format_func=lambda x: {"genesymbol": "Gene symbol",
                               "ensembl_gene_id": "Ensembl gene ID",
                               "entrezgene": "Entrez gene ID"}[x],
    )

# Fetch networks and categorise
try:
    nets_df = list_networks(organism)
    cats = categorize_networks(nets_df)
except Exception as e:
    st.error(f"Error fetching network list: {e}")
    st.stop()

# Two-step selection: category -> network name (NTA-unsupported ones are flagged)
cat_choice = st.selectbox("Network category", list(cats.keys()))
network_options = cats[cat_choice]
def _net_label(item):
    name, supported = item
    return name if supported else f"⚠ {name} (no GO mapping)"
selected = st.selectbox(
    "Network", network_options,
    format_func=_net_label,
)
network_name, network_supported = selected
if not network_supported:
    st.warning(
        "⚠ This network has no GO mapping available on the WebGestalt server side, "
        "so NTA analysis cannot be run.\n"
        "Networks supporting NTA + GO BP enrichment: PPI (BIOGRID), CPTAC Proteomics, TCGA RNASeq"
    )
# Show description
desc = nets_df.loc[nets_df["name"] == network_name, "description"].values
if len(desc) > 0 and desc[0]:
    st.caption(f"📖 {desc[0][:300]}{'...' if len(desc[0]) > 300 else ''}")

# ----- Analysis method -----
st.subheader("Analysis method")
method_label = st.radio(
    "Method",
    ["Network Retrieval & Prioritization", "Network Expansion"],
    horizontal=True,
    help=("Retrieval & Prioritization: use RWR to extract high-priority genes around the seed. "
          "Expansion: expand the seed neighbourhood into a subnetwork."),
)
method = ("Network_Retrieval_Prioritization"
          if "Retrieval" in method_label else "Network_Expansion")

# ----- Parameter form -----
with st.form("nta_params"):
    st.subheader("Parameters")
    p1, p2, p3 = st.columns(3)
    with p1:
        neighbor_num = st.number_input(
            "neighborNum (top-N neighbours)", min_value=5, max_value=200,
            value=10, step=5,
            help="Number of top-ranked neighbours to extract from the RWR ranking (WebGestalt default = 10)",
        )
        highlight_seed_num = st.number_input(
            "highlightSeedNum (number of seeds to highlight)", min_value=1, max_value=50,
            value=10, step=1,
        )
    with p2:
        per_num = st.number_input(
            "perNum (number of permutations)", min_value=100, max_value=10000,
            value=1000, step=100,
            help="Used for the significance test in the downstream enrichment step",
        )
        fdr_thr = st.number_input(
            "FDR threshold", min_value=0.0, max_value=1.0, value=0.05, step=0.01,
        )
    with p3:
        n_threads = st.number_input(
            "Number of parallel threads", min_value=1, max_value=16, value=4, step=1,
        )
        node_scale = st.slider("Node size", 0.5, 3.0, 1.0, 0.1)
        font_size = st.slider("Label font size", 6, 20, 10)

    edge_opacity = st.slider("Edge opacity", 0.0, 1.0, 0.4, 0.05)

    st.markdown("""
    <style>
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] {
        display: flex; justify-content: center;
    }
    div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button {
        width: auto !important; padding: 0.3rem 2rem;
    }
    </style>
    """, unsafe_allow_html=True)
    run_button = st.form_submit_button("Run NTA", type="primary")

# ----- Execution -----
if run_button:
    if not seed_genes:
        st.error("No seed genes given. Please check your input.")
        st.stop()
    if len(seed_genes) < 2:
        st.error(f"Only {len(seed_genes)} seed gene(s) given. At least 2 are required.")
        st.stop()

    with st.spinner(f"Running WebGestaltR NTA... (seed={len(seed_genes)}, network={network_name})"):
        try:
            result = run_nta_r(
                seed_genes=seed_genes,
                organism=organism,
                network_name=network_name,
                method=method,
                gene_id_type=gene_id_type,
                neighbor_num=neighbor_num,
                highlight_seed_num=highlight_seed_num,
                per_num=per_num,
                fdr_thr=fdr_thr,
                n_threads=n_threads,
            )
        except Exception as e:
            err_msg = str(e)
            if "[NTA-NO-GO]" in err_msg:
                st.error(
                    "⚠ This network has no GO mapping available on the WebGestalt server side, so NTA cannot be run.\n\n"
                    "**Networks supporting NTA + GO BP enrichment**:\n"
                    "- PPI: `network_PPI_BIOGRID`\n"
                    "- TCGA RNASeq (by cancer type)\n"
                    "- CPTAC Proteomics (by cancer type)"
                )
            elif "[NTA-SPARSE]" in err_msg:
                st.error(
                    "⚠ The subnetwork for this network given the specified seed set is too small to compute RWR.\n\n"
                    "**Suggestions**:\n"
                    "- Increase the number of seeds\n"
                    "- Try a different network (e.g. a general-purpose PPI such as PPI_BIOGRID)\n"
                    "- Choose a different cancer-type network"
                )
            else:
                st.error(f"NTA execution error: {e}")
                import traceback
                with st.expander("Traceback"):
                    st.code(traceback.format_exc())
            st.stop()

    # Store the results into session_state
    st.session_state["nta_result"] = result
    st.session_state["nta_meta"] = {
        "n_seed_input": len(seed_genes),
        "network": network_name,
        "method": method,
        "params": dict(neighbor_num=neighbor_num,
                       highlight_seed_num=highlight_seed_num,
                       per_num=per_num, fdr_thr=fdr_thr),
    }

# ----- Results display -----
if "nta_result" in st.session_state:
    res = st.session_state["nta_result"]
    meta = st.session_state["nta_meta"]

    st.divider()
    st.subheader("Results")

    # Summary
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Input seeds", meta["n_seed_input"])
    s2.metric("Seeds in network", len(res["seeds_in_network"]))
    s3.metric("Seeds in subnetwork", len(res["seeds_in_subnetwork"]))
    s4.metric("Neighbour (candidate) genes", len(res["candidates"]))

    with st.expander("WebGestaltR summary"):
        st.text(res["summary_text"])

    # Network visualisation
    st.markdown("##### Network diagram")
    fig = create_network_plot(
        res["edges"], res["candidates"], res["highlighted"],
        font_size=st.session_state.get("_font_size", 10),
        node_scale=1.0, edge_opacity=0.4,
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No edges available to visualise")

    # Candidate gene table
    st.markdown("##### Candidate genes (sorted by RWR score)")
    cand = res["candidates"].copy()
    if len(cand) > 0:
        cand["type"] = cand["is_seed"].map({1: "Seed", 0: "Neighbor"})
        cand["highlighted"] = cand["gene"].isin(set(res["highlighted"]))
        st.dataframe(cand[["gene", "score", "type", "highlighted"]],
                     use_container_width=True, hide_index=True)

    # GO BP enrichment results
    st.markdown("##### GO BP enrichment (within subnetwork)")
    enr = res["enrichment"]
    if len(enr) > 0:
        sig = enr[enr["FDR"] <= meta["params"]["fdr_thr"]]
        st.write(f"Terms with FDR <= {meta['params']['fdr_thr']}: {len(sig)} / {len(enr)}")
        st.dataframe(
            enr[["goId", "description", "size", "overlap",
                 "enrichmentRatio", "pValue", "FDR"]].head(50),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No enrichment results")

    # Downloads
    st.markdown("##### Download")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Candidate genes (TSV)",
            cand.to_csv(sep="\t", index=False),
            "nta_candidates.tsv", "text/tab-separated-values",
        )
    with d2:
        st.download_button(
            "Edge list (TSV)",
            res["edges"].to_csv(sep="\t", index=False),
            "nta_edges.tsv", "text/tab-separated-values",
        )
    with d3:
        st.download_button(
            "Enrichment results (TSV)",
            enr.to_csv(sep="\t", index=False),
            "nta_enrichment.tsv", "text/tab-separated-values",
        )

    st.caption(f"WebGestaltR output directory: `{res['output_dir']}` (includes HTML report)")


# ============== Local cache management ==============
with st.expander("Local cache management (for offline use)"):
    st.markdown(f"""
On first run, WebGestaltR downloads networks and GO mappings and saves
them to a local cache. Subsequent runs load from the cache, allowing
offline analysis.

**Cache location**: `{CACHE_DIR}`
""")
    if os.path.isdir(CACHE_DIR):
        cached_files = [f for f in os.listdir(CACHE_DIR) if f.endswith(".rds")]
        st.write(f"Currently cached: **{len(cached_files)}** file(s)")
        if cached_files:
            with st.expander("Cached file list"):
                for f in sorted(cached_files):
                    fp = os.path.join(CACHE_DIR, f)
                    sz = os.path.getsize(fp) / 1e6
                    st.text(f"  {f}  ({sz:.2f} MB)")

    st.markdown("##### Pre-download (for offline use)")
    st.caption(
        "Pre-download networks (for NTA) or gene set databases (for ORA/GSEA) "
        "into the cache."
    )
    pre_org = st.selectbox("Organism (prefetch)", ["hsapiens", "mmusculus"], key="pre_org")
    pre_id = st.selectbox("Gene ID type (prefetch)", ["genesymbol", "ensembl_gene_id", "entrezgene"], key="pre_id")

    # Fetch all gene set DBs and categorise
    try:
        all_dbs = list_all_genesets(pre_org)
        all_nets_df = list_networks(pre_org)
    except Exception:
        all_dbs = pd.DataFrame()
        all_nets_df = pd.DataFrame()

    # Build multiselect options by category
    network_choices = (all_nets_df.loc[all_nets_df["nta_supported"], "name"].tolist()
                       if len(all_nets_df) > 0 else [])
    geneset_choices = []
    if len(all_dbs) > 0:
        non_network = all_dbs[~all_dbs["name"].str.startswith("network_")]
        geneset_choices = non_network["name"].tolist()

    db_kind = st.radio(
        "Download target type",
        ["Network (for NTA)", "Gene set database (for ORA/GSEA)"],
        horizontal=True,
    )

    if db_kind == "Network (for NTA)":
        pre_selection = st.multiselect(
            "Select networks",
            network_choices,
            default=["network_PPI_BIOGRID"] if "network_PPI_BIOGRID" in network_choices else network_choices[:1],
        )
        prefetch_fn = "prefetch_networks"
        param_name = "networks"
    else:
        # Preset GO + pathway sets (commonly used for standard ORA/GSEA)
        recommended = [
            "geneontology_Biological_Process",
            "geneontology_Biological_Process_noRedundant",
            "geneontology_Cellular_Component",
            "geneontology_Cellular_Component_noRedundant",
            "geneontology_Molecular_Function",
            "geneontology_Molecular_Function_noRedundant",
            "pathway_KEGG",
            "pathway_Reactome",
            "pathway_WikiPathways",
            "pathway_Panther",
        ]
        recommended = [r for r in recommended if r in geneset_choices]
        pre_selection = st.multiselect(
            "Select gene set DBs",
            geneset_choices,
            default=recommended,
        )
        prefetch_fn = "prefetch_genesets"
        param_name = "databases"

    if st.button("Run pre-download"):
        if not pre_selection:
            st.warning("Please select at least one target")
        else:
            with st.spinner(f"Fetching {len(pre_selection)} item(s) into the cache..."):
                pre_r = ro.StrVector(pre_selection)
                ro.globalenv[".metis_pre_dbs"] = pre_r
                pre_res = ro.r(f'''
                {prefetch_fn}(organism = "{pre_org}",
                              {param_name} = .metis_pre_dbs,
                              cache_dir = "{CACHE_DIR}",
                                  gene_id_type = "{pre_id}")
                ''')
                done = list(pre_res.rx2("downloaded"))
                failed = list(pre_res.rx2("failed"))
                st.success(f"Succeeded: {len(done)}")
                if failed:
                    st.warning(f"Failed: {len(failed)}")
                    with st.expander("Failure list"):
                        for f in failed:
                            st.text(f"  - {f}")


# ============== Methods (always visible) ==============
with st.expander("Methods description for publications (English)"):
    st.markdown("""
### Network Topology Analysis (NTA)

Network Topology Analysis was performed with the **WebGestaltR** R
package [Liao Y, Wang J, Jaehnig EJ, Shi Z, Zhang B. *WebGestalt
2019*. **Nucleic Acids Res.** 47:W199–W205] using its native
implementation of Random Walk with Restart (RWR; Tong H, Faloutsos
C, Pan J-Y. **ICDM** 2006) on a chosen reference network.

**Reference networks.** Networks were drawn from WebGestalt's curated
collection, including protein–protein interaction networks (BioGRID,
CORUM), regulatory networks (transcription-factor / miRNA / kinase
target sets from MSigDB and PhosphoSitePlus), tissue-specific
co-expression modules (TCGA RNA-seq, CPTAC proteomics) constructed
with the NetSAM hierarchical co-expression module algorithm, and
multi-omic functional modules (FunMap dense / hierarchical modules).

**Algorithms.** Two analysis modes were available:

- **Network Retrieval & Prioritization.** Restart probabilities were
  initialised uniformly on the seed genes; the random walk converged
  to a stationary distribution that ranks every node in the network
  by topological proximity to the seed set. The top-N nodes
  (`neighborNum`) were retained as the prioritised neighbourhood.
- **Network Expansion.** The induced subgraph of seeds plus their
  k-step neighbours (with k controlled by `neighborNum`) was
  extracted directly without RWR ranking.

In both modes, statistical significance of overlap with GO
biological-process gene sets was assessed by `perNum` permutations
of the gene labels, with multiple-testing correction by the
Benjamini–Hochberg FDR procedure (threshold `fdrThr`).

**Seed gene selection from differential expression results.**
When seeds were derived from a DESeq2 / edgeR / limma analysis,
genes were filtered by adjusted p-value (FDR ≤ user-specified
threshold) and by absolute log2 fold-change, optionally restricted
to up- or down-regulated genes. The resulting list was supplied to
WebGestaltR as `interestGene`.

**Visualisation.** The retrieved sub-network was rendered with a
spring-force layout (`networkx.spring_layout`) and Plotly. Nodes
were colour-coded as input seeds, top-ranked highlighted seeds, or
non-seed neighbours; node size was scaled by network degree.

### Key references

- Liao Y, Wang J, Jaehnig EJ, Shi Z, Zhang B. *WebGestalt 2019: gene set analysis toolkit with revamped UIs and APIs.* **Nucleic Acids Res.** 47, W199–W205 (2019).
- Tong H, Faloutsos C, Pan J-Y. *Fast random walk with restart and its applications.* In Proc. **ICDM** 2006.
- Stark C et al. *BioGRID: a general repository for interaction datasets.* **Nucleic Acids Res.** 34, D535–D539 (2006).
""")
