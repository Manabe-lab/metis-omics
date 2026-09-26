import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import rpy2.robjects as ro
import os
import textwrap
import json
from dotenv import load_dotenv

load_dotenv()

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# RColorBrewer Spectral_r: negative(blue/purple) → 0(yellow) → positive(red)
SPECTRAL_R = [
    [0.0, '#5e4fa2'],
    [0.1, '#3288bd'],
    [0.2, '#66c2a5'],
    [0.3, '#abdda4'],
    [0.4, '#e6f598'],
    [0.5, '#ffffbf'],
    [0.6, '#fee08b'],
    [0.7, '#fdae61'],
    [0.8, '#f46d43'],
    [0.9, '#d53e4f'],
    [1.0, '#9e0142'],
]


def minimum_enclosing_ellipse(points, tol=0.01, n_points=100):
    """Minimum enclosing ellipse using the Khachiyan algorithm (equivalent to ggforce::geom_mark_ellipse)"""
    points = np.array(points, dtype=float)
    N, d = points.shape

    if N < 2:
        return None

    if N == 2:
        # 2 points: generate an ellipse enclosing the line segment (major axis = distance, minor axis = padding)
        center = points.mean(axis=0)
        diff = points[1] - points[0]
        half_len = np.linalg.norm(diff) / 2
        if half_len < 1e-10:
            return None
        angle = np.arctan2(diff[1], diff[0])
        padding = half_len * 0.3  # Minor axis is 30% of major axis
        theta = np.linspace(0, 2 * np.pi, n_points)
        ellipse = np.column_stack([(half_len + padding) * np.cos(theta),
                                   padding * np.sin(theta)])
        R = np.array([[np.cos(angle), -np.sin(angle)],
                      [np.sin(angle),  np.cos(angle)]])
        ellipse = ellipse @ R.T + center
        return ellipse[:, 0], ellipse[:, 1]

    Q = np.column_stack([points, np.ones(N)]).T  # (d+1) x N
    u = np.ones(N) / N

    for _ in range(1000):
        X = Q @ np.diag(u) @ Q.T
        try:
            M = np.diag(Q.T @ np.linalg.inv(X) @ Q)
        except np.linalg.LinAlgError:
            return None
        j = np.argmax(M)
        max_val = M[j]
        if max_val - d - 1 < tol:
            break
        step = (max_val - d - 1) / ((d + 1) * (max_val - 1))
        u_new = u * (1 - step)
        u_new[j] += step
        u = u_new

    center = points.T @ u
    S = points.T @ np.diag(u) @ points - np.outer(center, center)

    try:
        A = np.linalg.inv(S) / d
    except np.linalg.LinAlgError:
        return None

    eigenvalues, eigenvectors = np.linalg.eigh(A)
    if np.any(eigenvalues <= 0):
        return None
    semi_axes = 1.0 / np.sqrt(eigenvalues)
    angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])

    theta = np.linspace(0, 2 * np.pi, n_points)
    ellipse = np.column_stack([semi_axes[0] * np.cos(theta),
                               semi_axes[1] * np.sin(theta)])

    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    ellipse = ellipse @ R.T + center

    return ellipse[:, 0], ellipse[:, 1]

# Load R function file
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ro.r(f"source('{os.path.join(SCRIPT_DIR, 'aPEAR_func.R')}')")


def detect_format(df):
    """Auto-detect input TSV format and return standardization info"""
    cols = set(df.columns)

    # GSEApy Prerank / fgsea
    if "NES" in cols and "FDR q-val" in cols and "LEADING GENES" in cols:
        # Auto-detect gene separator
        sample_genes = str(df["LEADING GENES"].iloc[0]) if len(df) > 0 else ""
        gene_sep = ";" if ";" in sample_genes else ","
        return {
            "source": "GSEApy Prerank/fgsea",
            "description_col": "_index",  # NAME is in the index
            "genes_col": "LEADING GENES",
            "pvalue_col": "FDR q-val",
            "score_col": "NES",
            "size_col": "SIZE",
            "gene_sep": gene_sep,
            "score_type": "nes",
        }

    # GSEApy ORA
    if "Genes" in cols and "Adjusted P-value" in cols:
        desc_col = "Term" if "Term" in cols else (df.index.name if df.index.name else "_index")
        sample_genes = str(df["Genes"].iloc[0]) if len(df) > 0 else ""
        gene_sep = ";" if ";" in sample_genes else ","
        return {
            "source": "GSEApy ORA",
            "description_col": desc_col,
            "genes_col": "Genes",
            "pvalue_col": "Adjusted P-value",
            "score_col": "Combined Score" if "Combined Score" in cols else "Adjusted P-value",
            "size_col": None,
            "gene_sep": gene_sep,
            "score_type": "pval" if "Combined Score" not in cols else "nes",
        }

    # PADOG
    if "Ppadog" in cols and "Genes" in cols:
        name_col = "Name" if "Name" in cols else "ID" if "ID" in cols else "_index"
        return {
            "source": "PADOG",
            "description_col": name_col,
            "genes_col": "Genes",
            "pvalue_col": "Ppadog_adj" if "Ppadog_adj" in cols else "Ppadog",
            "score_col": "meanAbsT0" if "meanAbsT0" in cols else "Ppadog",
            "size_col": "Size" if "Size" in cols else None,
            "gene_sep": ";",
            "score_type": "pval",
        }

    # decoupleR ORA
    if "Features" in cols and "FDR p-value" in cols:
        score_col = "NES" if "NES" in cols else "Combined score" if "Combined score" in cols else "FDR p-value"
        score_type = "nes" if score_col in ("NES", "Combined score") else "pval"
        return {
            "source": "decoupleR",
            "description_col": "Term" if "Term" in cols else (df.index.name if df.index.name else "_index"),
            "genes_col": "Features",
            "pvalue_col": "FDR p-value",
            "score_col": score_col,
            "size_col": None,
            "gene_sep": ";",
            "score_type": score_type,
        }

    # decoupleR GSEA (NES + FDR p-value)
    if "NES" in cols and "FDR p-value" in cols:
        # Prefer Leading edge column, fall back to Features
        if "Leading edge" in cols:
            genes_col = "Leading edge"
        elif "Features" in cols:
            genes_col = "Features"
        else:
            genes_col = None
        return {
            "source": "decoupleR GSEA",
            "description_col": "Term" if "Term" in cols else (df.index.name if df.index.name else "_index"),
            "genes_col": genes_col,
            "pvalue_col": "FDR p-value",
            "score_col": "NES",
            "size_col": "Set size" if "Set size" in cols else None,
            "gene_sep": ";",
            "score_type": "nes",
        }

    return None


import re

# mSigDB/GSEApy prefixes (underscore or space separated)
_DB_PREFIXES = re.compile(
    r'^(REACTOME[_ ]|HALLMARK[_ ]|KEGG[_ ]MEDICUS[_ ]|KEGG[_ ]|WP[_ ]|BIOCARTA[_ ]|PID[_ ]|'
    r'GOBP[_ ]|GOCC[_ ]|GOMF[_ ]|GO[_ ]BP[_ ]|GO[_ ]CC[_ ]|GO[_ ]MF[_ ]|'
    r'NABA[_ ]|HP[_ ])',
    re.IGNORECASE,
)

# Enrichr suffix IDs (hyphen-separated)
_ENRICHR_SUFFIXES = re.compile(
    r'[\-\s]*\(GO:\d+\)$'           # (GO:0044208)
    r'|[\-\s]*R-HSA-\d+$'           # R-HSA-164843
    r'|[\-\s]*R-MMU-\d+$'           # R-MMU-xxxxx (mouse)
    r'|[\-\s]*WP\d+(-\d+)?$'        # WP100, WP554-22578
    r'|[\-\s]*Homo[\-\s]+sapiens.*$' # Homo-sapiens-h-xxx / Homo sapiens R-HSA-xxx
    r'|[\-\s]*Mus[\-\s]+musculus.*$' # Mus-musculus-...
)


def _clean_pathway_name(name):
    """Remove DB prefixes and suffix IDs from pathway names for readability"""
    # Remove mSigDB prefixes
    name = _DB_PREFIXES.sub('', name)
    # Remove Enrichr suffix IDs
    name = _ENRICHR_SUFFIXES.sub('', name)
    # Replace underscores with spaces
    name = name.replace('_', ' ')
    # Keep hyphen-connected Enrichr pathway names as-is (readable)
    return name.strip()


def standardize_enrichment(df, fmt):
    """Convert to aPEAR-compatible DataFrame based on detected format"""
    # Build columns individually to avoid index alignment issues
    data = {}

    # Description column
    if fmt["description_col"] == "_index":
        raw_names = df.index.astype(str).values
    else:
        raw_names = df[fmt["description_col"]].astype(str).values
    data["Description"] = np.array([_clean_pathway_name(n) for n in raw_names])

    # Gene column: aPEAR expects slash-separated genes
    if fmt["genes_col"] and fmt["genes_col"] in df.columns:
        data["pathwayGenes"] = (
            df[fmt["genes_col"]]
            .astype(str)
            .str.replace(fmt["gene_sep"], "/", regex=False)
            .str.strip()
            .values
        )
    else:
        st.warning(f"Gene list column '{fmt['genes_col']}' not found.")
        return None

    # Score column (NES or Combined Score)
    if fmt["score_col"] in df.columns:
        data["score"] = pd.to_numeric(df[fmt["score_col"]], errors="coerce").values
    else:
        data["score"] = np.zeros(len(df))

    # P-value column
    if fmt["pvalue_col"] in df.columns:
        data["pvalue"] = pd.to_numeric(df[fmt["pvalue_col"]], errors="coerce").values
    else:
        data["pvalue"] = np.ones(len(df))

    # Size column: leading edge gene count (aPEAR convention)
    data["setSize"] = pd.Series(data["pathwayGenes"]).str.count("/").values + 1

    result = pd.DataFrame(data)

    # Remove duplicate Descriptions
    result = result.drop_duplicates(subset="Description").reset_index(drop=True)

    # Remove NAs
    result = result.dropna(subset=["Description", "pathwayGenes"]).reset_index(drop=True)

    # Remove empty gene lists
    result = result[result["pathwayGenes"].str.len() > 0].reset_index(drop=True)

    return result


def run_apear_r(enrichment_df, sim_method, clust_method, clust_name_method,
                inner_cutoff, outer_cutoff, min_cluster_size, repulsion=1.0):
    """Run aPEAR R functions via rpy2 (data passed through CSV)"""
    import tempfile

    # Pass data via temp CSV (avoids pandas/rpy2 compatibility issues)
    tmp_input = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
    enrichment_df.to_csv(tmp_input.name, index=False)
    tmp_input.close()

    tmp_nodes = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp_edges = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp_clusters = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp_nodes.close()
    tmp_edges.close()
    tmp_clusters.close()

    try:
        ro.r(f"""
        enrichment_df <- read.csv("{tmp_input.name}", stringsAsFactors = FALSE)

        result <- run_apear(
            enrichment_df,
            sim_method = "{sim_method}",
            clust_method = "{clust_method}",
            clust_name_method = "{clust_name_method}",
            inner_cutoff = {inner_cutoff},
            outer_cutoff = {outer_cutoff},
            min_cluster_size = as.integer({int(min_cluster_size)}),
            color_by = "score",
            node_size = "setSize",
            repulsion = {repulsion}
        )

        write.csv(result$nodes, "{tmp_nodes.name}", row.names = FALSE)
        write.csv(result$edges, "{tmp_edges.name}", row.names = FALSE)
        write.csv(result$clusters, "{tmp_clusters.name}", row.names = FALSE)
        """)

        nodes_df = pd.read_csv(tmp_nodes.name)
        clusters_df = pd.read_csv(tmp_clusters.name)
        try:
            edges_df = pd.read_csv(tmp_edges.name)
            if len(edges_df.columns) < 3:
                edges_df = pd.DataFrame(columns=["from", "to", "similarity"])
        except Exception:
            edges_df = pd.DataFrame(columns=["from", "to", "similarity"])

    finally:
        for f in [tmp_input.name, tmp_nodes.name, tmp_edges.name, tmp_clusters.name]:
            try:
                os.unlink(f)
            except Exception:
                pass

    return nodes_df, edges_df, clusters_df


@st.cache_data(show_spinner=False)
def _call_llm_for_labels(cluster_groups_tuple, provider, api_key, model,
                         max_words, prompt_mode):
    """LLM API call (cached: skips re-call if cluster composition + settings are the same)"""
    cluster_groups = dict(cluster_groups_tuple)

    # Build prompt
    cluster_text = ""
    cluster_keys = {}
    for i, (cluster_name, pathways) in enumerate(cluster_groups.items(), 1):
        cluster_keys[f"cluster_{i}"] = cluster_name
        cluster_text += f"\nCluster {i}:\n"
        for p in pathways:
            cluster_text += f"- {p}\n"

    if prompt_mode == "biological":
        prompt = f"""For each cluster of pathway names below, generate a concise label (maximum {max_words} words) that captures the shared biological theme.

Rules:
- Identify the overarching biological process or function shared by the pathways in each cluster.
- Use standard biological terminology (e.g. "Cell Cycle Regulation", "Innate Immunity", "Lipid Metabolism").
- The label should be interpretable by biologists without seeing the individual pathway names.
- If pathways span multiple themes, prioritize the dominant one, or combine the top two with "&".
- Do NOT fabricate pathway names or gene names that do not exist.
- Return ONLY a valid JSON object, no explanation.

Example input:
Cluster 1:
- Eukaryotic Translation Initiation
- Eukaryotic Translation Elongation
- Nonsense Mediated Decay

Example output:
{{"cluster_1": "mRNA Translation & Quality Control"}}

{cluster_text}"""
    else:
        prompt = f"""For each cluster of pathway names below, generate a concise label (maximum {max_words} words).

Rules:
- Use ONLY terms and concepts that appear in the given pathway names. Do NOT infer or add biological knowledge beyond what is explicitly stated.
- The label must summarize the pathway names themselves, not their broader biological implications.
- If the pathways in a cluster share no clear common term, combine the two most frequent keywords with "&".
- Do NOT speculate about upstream/downstream processes or mechanisms not mentioned in the names.
- Return ONLY a valid JSON object, no explanation.

Example input:
Cluster 1:
- Eukaryotic Translation Initiation
- Eukaryotic Translation Elongation
- Nonsense Mediated Decay

Example output:
{{"cluster_1": "Translation"}}

{cluster_text}"""

    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        result_text = response.content[0].text
    elif provider == "openai":
        client = openai.OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            max_completion_tokens=1000,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        result_text = response.choices[0].message.content
    else:
        return {}

    # Parse JSON (handle code block wrapping)
    result_text = result_text.strip()
    if result_text.startswith("```"):
        result_text = result_text.split("\n", 1)[1]
        result_text = result_text.rsplit("```", 1)[0]
    labels = json.loads(result_text)

    # Map cluster_N back to original cluster names
    label_map = {}
    for key, original_name in cluster_keys.items():
        if key in labels:
            label_map[original_name] = labels[key]
    return label_map


def generate_cluster_labels_llm(nodes_df, clusters_df, provider, api_key, model,
                                max_words=5, prompt_mode="strict"):
    """Generate cluster labels using LLM (with caching)"""
    valid_clusters = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]
    cluster_groups = valid_clusters.groupby("Cluster")["Description"].apply(list).to_dict()

    if not cluster_groups:
        return {}

    # Convert dict to tuple for cache hash key
    cluster_groups_tuple = tuple(
        (k, tuple(v)) for k, v in sorted(cluster_groups.items())
    )

    try:
        return _call_llm_for_labels(
            cluster_groups_tuple, provider, api_key, model, max_words, prompt_mode
        )
    except Exception as e:
        st.warning(f"LLM label generation error: {e}")
        return {}


def apply_llm_labels(nodes_df, clusters_df, label_map):
    """Apply LLM-generated labels to nodes_df and clusters_df"""
    if not label_map:
        return nodes_df, clusters_df
    nodes_df = nodes_df.copy()
    clusters_df = clusters_df.copy()
    nodes_df["cluster"] = nodes_df["cluster"].map(lambda x: label_map.get(x, x))
    clusters_df["Cluster"] = clusters_df["Cluster"].map(lambda x: label_map.get(x, x))
    return nodes_df, clusters_df


def create_network_plot(nodes_df, edges_df, enrichment_df, color_type, draw_ellipses, font_size, edge_width_scale=2.0, edge_uniform=False, node_scale=1.0, edge_opacity=0.2):
    """Create interactive network plot with plotly"""
    fig = go.Figure()

    # Draw edges
    if len(edges_df) > 0:
        for _, edge in edges_df.iterrows():
            from_node = nodes_df[nodes_df["Description"] == edge["from"]]
            to_node = nodes_df[nodes_df["Description"] == edge["to"]]
            if len(from_node) == 0 or len(to_node) == 0:
                continue
            x0, y0 = from_node.iloc[0]["x"], from_node.iloc[0]["y"]
            x1, y1 = to_node.iloc[0]["x"], to_node.iloc[0]["y"]
            fig.add_trace(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=edge_width_scale if edge_uniform else max(0.3, edge["similarity"] * edge_width_scale), color=f"rgba(150,150,150,{edge_opacity})"),
                hoverinfo="skip",
                showlegend=False,
            ))

    # Color nodes by cluster
    clustered = nodes_df[nodes_df["cluster"].notna() & (nodes_df["cluster"] != "NA")]
    unclustered = nodes_df[~nodes_df.index.isin(clustered.index)]

    # Color map: NES or P-value
    if color_type == "nes" and "color_value" in nodes_df.columns:
        color_vals = nodes_df["color_value"].fillna(0)
        max_abs = max(abs(color_vals.max()), abs(color_vals.min()), 1)
        colorscale = SPECTRAL_R
        cmin, cmax = -max_abs, max_abs
        colorbar_title = "NES / Score"
    elif "color_value" in nodes_df.columns:
        color_vals = -np.log10(nodes_df["color_value"].clip(lower=1e-300))
        colorscale = "OrRd"
        cmin, cmax = 0, color_vals.max()
        colorbar_title = "-log10(P-value)"
    else:
        color_vals = pd.Series([0] * len(nodes_df))
        colorscale = "Blues"
        cmin, cmax = 0, 1
        colorbar_title = ""

    # Node size (area-proportional = sqrt scale, equivalent to ggplot2 scale_size)
    if "node_size" in nodes_df.columns:
        sizes = nodes_df["node_size"].fillna(1)
        size_min, size_max = sizes.min(), sizes.max()
        if size_max > size_min:
            normalized_sizes = (4 + np.sqrt(sizes / size_max) * 18) * node_scale
        else:
            normalized_sizes = 10 * node_scale
    else:
        normalized_sizes = 10 * node_scale

    # Build hover text
    hover_texts = []
    for idx, row in nodes_df.iterrows():
        text = f"<b>{row['Description']}</b><br>"
        text += f"Cluster: {row['cluster']}<br>"
        if "color_value" in row:
            text += f"Score: {row['color_value']:.4f}<br>"
        if "node_size" in row:
            text += f"Leading edge: {int(row['node_size'])} genes"
        # Add gene list
        match = enrichment_df[enrichment_df["Description"] == row["Description"]]
        if len(match) > 0:
            genes = match.iloc[0]["pathwayGenes"].replace("/", ", ")
            if len(genes) > 200:
                genes = genes[:200] + "..."
            text += f"<br>Genes: {genes}"
        hover_texts.append(text)

    # Draw nodes
    fig.add_trace(go.Scatter(
        x=nodes_df["x"],
        y=nodes_df["y"],
        mode="markers",
        marker=dict(
            size=normalized_sizes,
            color=color_vals,
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(title=colorbar_title, thickness=15, len=0.6),
            line=dict(width=0.5, color="white"),
        ),
        text=hover_texts,
        hoverinfo="text",
        showlegend=False,
    ))

    # Draw cluster labels
    if len(clustered) > 0:
        cluster_labels = clustered.groupby("cluster").agg(
            x_mean=("x", "mean"),
            y_mean=("y", "mean"),
        ).reset_index()

        label_texts = [textwrap.fill(str(c), width=30) for c in cluster_labels["cluster"]]

        fig.add_trace(go.Scatter(
            x=cluster_labels["x_mean"],
            y=cluster_labels["y_mean"] + 0.25,
            mode="text",
            text=label_texts,
            textfont=dict(size=font_size, color="black"),
            hoverinfo="skip",
            showlegend=False,
        ))

    # Draw ellipses
    if draw_ellipses and len(clustered) > 0:
        for cluster_name, group in clustered.groupby("cluster"):
            if len(group) < 2:
                continue
            points = group[["x", "y"]].values
            result = minimum_enclosing_ellipse(points, tol=0.01, n_points=100)
            if result is None:
                continue
            ex, ey = result

            fig.add_trace(go.Scatter(
                x=np.append(ex, ex[0]), y=np.append(ey, ey[0]),
                mode="lines",
                line=dict(width=1, color="rgba(100,100,100,0.4)"),
                fill="toself",
                fillcolor="rgba(200,200,200,0.1)",
                hoverinfo="skip",
                showlegend=False,
            ))

    # Size legend (gene count) - manually positioned to avoid plotly normalization
    if "node_size" in nodes_df.columns and size_max > size_min:
        # Show 3 representative sizes
        legend_values = [int(size_min), int((size_min + size_max) / 2), int(size_max)]
        legend_values = sorted(set(legend_values))

        # Compute coordinates for bottom-right placement
        x_range = nodes_df["x"].max() - nodes_df["x"].min()
        y_range = nodes_df["y"].max() - nodes_df["y"].min()
        legend_x = nodes_df["x"].max() + x_range * 0.05
        legend_y_start = nodes_df["y"].min() + y_range * 0.15

        # Title
        fig.add_annotation(
            x=legend_x, y=legend_y_start + y_range * 0.08,
            text="Leading edge<br>genes",
            showarrow=False,
            font=dict(size=10, color="black"),
            xanchor="left",
        )

        # Place markers and labels for each size
        for i, val in enumerate(legend_values):
            norm_size = (4 + np.sqrt(val / size_max) * 18) * node_scale
            marker_y = legend_y_start - i * y_range * 0.06
            fig.add_trace(go.Scatter(
                x=[legend_x],
                y=[marker_y],
                mode="markers",
                marker=dict(size=norm_size, color="gray",
                            line=dict(width=0.5, color="white")),
                hoverinfo="skip",
                showlegend=False,
            ))
            fig.add_annotation(
                x=legend_x + x_range * 0.06, y=marker_y,
                text=str(val),
                showarrow=False,
                font=dict(size=10, color="black"),
                xanchor="left",
                yanchor="middle",
            )

    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, visible=False, scaleanchor="x"),
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=40, b=20),
        height=750,
        hoverlabel=dict(bgcolor="white", font_size=12),
        showlegend=False,
    )

    return fig


# ===== Streamlit UI =====

st.title("aPEAR - Pathway Enrichment Network")
st.caption("Kerseviciute & Gordevicius, Bioinformatics 2023")

# Compact centered submit button within form
st.markdown("""
<style>
div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] {
    display: flex;
    justify-content: center;
}
div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] button {
    width: auto !important;
    padding: 0.3rem 2rem;
}
</style>
""", unsafe_allow_html=True)

# ----- Data Input (main window) -----
uploaded_file = st.file_uploader(
    "Upload enrichment result TSV/CSV",
    type=["tsv", "csv", "txt"],
    help="Output files from GSEApy, decoupleR, etc. (tab or comma separated)",
)

# ----- Dynamic Options (outside form: child options change based on selection) -----
st.subheader("Label & Filter Settings")

opt_col1, opt_col2 = st.columns(2)

with opt_col1:
    clust_name_method = st.selectbox(
        "Cluster Label Method",
        ["LLM", "pagerank", "hits", "none"],
        index=0,
        help="LLM: AI summary (recommended), PageRank: network centrality, HITS: authority score, None: cluster ID",
    )

with opt_col2:
    pass  # Reserved column

# LLM settings (shown only when LLM is selected)
llm_provider = None
llm_api_key = None
llm_model = None
llm_max_words = None
llm_prompt_mode = "strict"

if clust_name_method == "LLM":
    llm_col1, llm_col2, llm_col3 = st.columns(3)

    providers = []
    if OPENAI_AVAILABLE:
        providers.append("OpenAI")
    if ANTHROPIC_AVAILABLE:
        providers.append("Anthropic (Claude)")
    if not providers:
        st.error("The anthropic or openai package is required")
    else:
        with llm_col1:
            provider_choice = st.selectbox("API Provider", providers)

        with llm_col2:
            if provider_choice == "Anthropic (Claude)":
                llm_provider = "anthropic"
                llm_api_key = os.getenv("ANTHROPIC_API_KEY")
                if not llm_api_key:
                    llm_api_key = st.text_input("Anthropic API Key", type="password")
                else:
                    pass
                llm_model = st.selectbox("Model", [
                    "claude-sonnet-4-6",
                    "claude-sonnet-4-5-20250929",
                    "claude-3-5-haiku-20241022",
                ])
            elif provider_choice == "OpenAI":
                llm_provider = "openai"
                llm_api_key = os.getenv("OPENAI_API_KEY")
                if not llm_api_key:
                    llm_api_key = st.text_input("OpenAI API Key", type="password")
                else:
                    pass
                llm_model = st.selectbox("Model", [
                    "gpt-5.2",
                    "gpt-4o-mini",
                    "gpt-4o",
                ])

        with llm_col3:
            llm_prompt_mode = st.selectbox(
                "Label Generation Mode",
                ["strict", "biological"],
                format_func=lambda x: "Strict (terms from pathway names only)" if x == "strict"
                    else "Biological (allows biological interpretation)",
                help="Strict: uses only terms found in the input pathway names. Biological: allows summaries based on biological knowledge.",
            )
            llm_max_words = st.slider("Max label words", 2, 10, 5,
                help="Maximum number of words for LLM-generated cluster labels")

# Dynamic filter & edge settings (outside form since child options change)
use_nes_filter = st.checkbox("Also filter by NES/Score", value=False)
nes_threshold = 0.0
if use_nes_filter:
    nes_threshold = st.number_input(
        "|NES| / |Score| threshold",
        min_value=0.0, value=1.0, step=0.1,
        help="Only use pathways with absolute value above this threshold",
    )
edge_uniform = st.checkbox("Uniform edge width", value=False)

# ----- Parameter Form -----
with st.form("apear_params"):
    st.subheader("Parameters")

    form_col1, form_col2, form_col3 = st.columns(3)

    with form_col1:
        fdr_threshold = st.number_input(
            "FDR / adjusted P-value threshold",
            min_value=0.0, max_value=1.0, value=0.25, step=0.01,
            help="Only use pathways with P-value below this threshold",
        )
        sim_method = st.selectbox(
            "Similarity Metric",
            ["jaccard", "cosine", "cor"],
            index=0,
            help="Jaccard: gene set overlap (recommended), Cosine: cosine similarity, Cor: correlation",
        )
        clust_method = st.selectbox(
            "Clustering Method",
            ["markov", "hier", "spectral"],
            index=0,
            help="Markov: MCL algorithm (recommended), Hier: hierarchical clustering, Spectral: spectral clustering",
        )

    with form_col2:
        inner_cutoff = st.slider(
            "Inner Edge Cutoff (innerCutoff)",
            0.0, 1.0, 0.1, 0.05,
            help="Minimum similarity for edges between pathways within the same cluster",
        )
        outer_cutoff = st.slider(
            "Outer Edge Cutoff (outerCutoff)",
            0.0, 1.0, 0.5, 0.05,
            help="Minimum similarity for edges between pathways in different clusters",
        )
        min_cluster_size = st.number_input(
            "Minimum Cluster Size",
            min_value=2, max_value=20, value=2,
            help="Clusters with fewer pathways than this are excluded",
        )
        repulsion = st.slider(
            "Cluster Spacing (Repulsion)", 0.2, 5.0, 1.0, 0.1,
            help="Higher values spread clusters apart (1.0 = default, >1 = spread, <1 = compact)",
        )

    with form_col3:
        color_type = st.selectbox(
            "Node Color",
            ["nes", "pval"],
            format_func=lambda x: "NES / Score" if x == "nes" else "P-value",
        )
        draw_ellipses = st.checkbox("Show Cluster Ellipses", value=True)
        node_scale = st.slider(
            "Node Size", 0.3, 3.0, 1.0, 0.1,
            help="Node size multiplier (1.0 = default)",
        )
        if edge_uniform:
            edge_width_scale = st.slider("Edge Width (fixed)", 0.5, 5.0, 1.0, 0.5)
        else:
            edge_width_scale = st.slider("Edge Width (similarity x factor)", 0.5, 10.0, 2.0, 0.5,
                help="Edge width = similarity x this value")
        edge_opacity = st.slider("Edge Opacity", 0.0, 1.0, 0.2, 0.05,
            help="0 = fully transparent, 1 = opaque")
        font_size = st.slider("Label Font Size", 6, 20, 11)

    st.divider()
    run_button = st.form_submit_button("Run", type="primary")

# ----- Main Area -----
if uploaded_file is not None and run_button:
    # Read file
    try:
        content = uploaded_file.getvalue().decode("utf-8")
        # Auto-detect tab vs comma separated
        first_line = content.split("\n")[0]
        if "\t" in first_line:
            df = pd.read_csv(uploaded_file, sep="\t", index_col=0)
        else:
            df = pd.read_csv(uploaded_file, index_col=0)
        uploaded_file.seek(0)
    except Exception as e:
        st.error(f"File read error: {e}")
        st.stop()

    # Detect format
    fmt = detect_format(df)

    if fmt is None:
        st.error("Could not detect the input file format.")
        st.info("""
Supported formats:
- **GSEApy ORA**: TSV with Term, Genes, Adjusted P-value columns
- **GSEApy Prerank/fgsea**: TSV with NAME (index), LEADING GENES, NES, FDR q-val columns
- **PADOG**: TSV with Name, Ppadog, Genes columns
- **decoupleR ORA**: TSV with Term, Features, FDR p-value columns
- **decoupleR GSEA**: TSV with Term, NES, FDR p-value columns
        """)
        with st.expander("Check uploaded file column names"):
            st.write(list(df.columns))
            st.write(f"Index name: {df.index.name}")
        st.stop()

    st.success(f"Detected format: **{fmt['source']}** ({len(df)} pathways)")

    # Standardize
    enrichment_df = standardize_enrichment(df, fmt)
    if enrichment_df is None or len(enrichment_df) == 0:
        st.error("No valid pathway data found.")
        st.stop()

    # Filtering
    n_before = len(enrichment_df)
    enrichment_df = enrichment_df[enrichment_df["pvalue"] <= fdr_threshold].reset_index(drop=True)
    if use_nes_filter:
        enrichment_df = enrichment_df[enrichment_df["score"].abs() >= nes_threshold].reset_index(drop=True)
    n_after = len(enrichment_df)
    if n_before != n_after:
        st.info(f"Filtering: {n_before} → {n_after} pathways")

    if len(enrichment_df) == 0:
        st.error("No pathways remaining after filtering. Try relaxing the thresholds.")
        st.stop()

    if len(enrichment_df) < min_cluster_size:
        st.error(f"Number of pathways ({len(enrichment_df)}) is less than minimum cluster size ({min_cluster_size}).")
        st.stop()

    with st.expander("Standardized data (first 10 rows)"):
        st.dataframe(enrichment_df.head(10))

    # Run aPEAR (when LLM is selected, R side uses pagerank)
    r_name_method = "pagerank" if clust_name_method == "LLM" else clust_name_method
    with st.spinner("Running aPEAR..."):
        try:
            nodes_df, edges_df, clusters_df = run_apear_r(
                enrichment_df, sim_method, clust_method, r_name_method,
                inner_cutoff, outer_cutoff, min_cluster_size, repulsion,
            )
        except Exception as e:
            st.error(f"aPEAR execution error: {e}")
            st.stop()

    # LLM label generation
    if clust_name_method == "LLM" and llm_provider and llm_api_key:
        with st.spinner("Generating cluster labels with LLM..."):
            label_map = generate_cluster_labels_llm(
                nodes_df, clusters_df, llm_provider, llm_api_key, llm_model,
                llm_max_words, llm_prompt_mode,
            )
            if label_map:
                nodes_df, clusters_df = apply_llm_labels(nodes_df, clusters_df, label_map)
                st.success(f"LLM labels generated ({len(label_map)} clusters)")
    elif clust_name_method == "LLM" and not llm_api_key:
        st.warning("API key not set. Using PageRank labels instead.")

    # Generate network plot
    fig = create_network_plot(nodes_df, edges_df, enrichment_df, color_type, draw_ellipses, font_size, edge_width_scale, edge_uniform, node_scale, edge_opacity)

    # Pre-generate image bytes (prevent re-rendering on download)
    png_bytes = None
    pdf_bytes = None
    try:
        png_bytes = fig.to_image(format="png", width=1200, height=900, scale=2)
    except Exception:
        pass
    try:
        pdf_bytes = fig.to_image(format="pdf", width=1200, height=900)
    except Exception:
        pass

    # Save results to session_state (prevent re-execution on download)
    st.session_state["apear_results"] = {
        "fig": fig,
        "png_bytes": png_bytes,
        "pdf_bytes": pdf_bytes,
        "nodes_df": nodes_df,
        "edges_df": edges_df,
        "clusters_df": clusters_df,
        "enrichment_df": enrichment_df,
    }

# ----- Display Results (from session_state) -----
if "apear_results" in st.session_state:
    res = st.session_state["apear_results"]
    fig = res["fig"]
    nodes_df = res["nodes_df"]
    clusters_df = res["clusters_df"]
    enrichment_df = res["enrichment_df"]

    # Results summary
    n_clustered = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")].shape[0]
    n_clusters = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]["Cluster"].nunique()
    st.info(f"{n_clustered} of {len(enrichment_df)} pathways assigned to {n_clusters} clusters")

    st.plotly_chart(fig, use_container_width=True)

    # Image download
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        if res["png_bytes"]:
            st.download_button(
                "Download Network Plot (PNG)",
                res["png_bytes"],
                "aPEAR_network.png",
                "image/png",
            )
        else:
            st.caption("kaleido is required for PNG export: pip install kaleido")
    with dl_col2:
        if res["pdf_bytes"]:
            st.download_button(
                "Download Network Plot (PDF)",
                res["pdf_bytes"],
                "aPEAR_network.pdf",
                "application/pdf",
            )
        else:
            st.caption("kaleido is required for PDF export: pip install kaleido")

    # Cluster list
    st.subheader("Cluster List")
    display_clusters = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")].copy()
    display_clusters = display_clusters.sort_values("Cluster")
    st.dataframe(display_clusters, use_container_width=True, hide_index=True)

    # Download
    col1, col2 = st.columns(2)
    with col1:
        csv_data = display_clusters.to_csv(index=False, sep="\t")
        st.download_button(
            "Download Cluster List (TSV)",
            csv_data,
            "aPEAR_clusters.tsv",
            "text/tab-separated-values",
        )
    with col2:
        full_data = nodes_df.merge(enrichment_df[["Description", "pathwayGenes", "pvalue"]], on="Description", how="left")
        csv_full = full_data.to_csv(index=False, sep="\t")
        st.download_button(
            "Download All Node Info (TSV)",
            csv_full,
            "aPEAR_nodes.tsv",
            "text/tab-separated-values",
        )

elif uploaded_file is None:
    st.info("Upload an enrichment result file, configure parameters, and click 'Run'.")

    with st.expander("Supported Formats"):
        st.markdown("""
| Source | Required Columns |
|--------|---------|
| **GSEApy ORA** | `Term`, `Genes`, `Adjusted P-value` |
| **GSEApy Prerank/fgsea** | `NAME` (index), `LEADING GENES`, `NES`, `FDR q-val` |
| **PADOG** | `Name`, `Ppadog`, `Genes` |
| **decoupleR ORA** | `Term`, `Features`, `FDR p-value` |
| **decoupleR GSEA** | `Term`, `NES`, `FDR p-value` |
        """)
