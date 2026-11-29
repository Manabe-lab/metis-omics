import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import rpy2.robjects as ro
import io
import os
import textwrap
import json
from dotenv import load_dotenv

# streamlit is launched from the directory containing metis.py, so
# CWD-based load_dotenv() can find .env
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


import re as _re

def _supports_temperature(provider, model):
    """Determine whether the temperature argument is supported.
    Claude 4.x+ and OpenAI's o1/o3/gpt-5 families have deprecated temperature."""
    m = (model or "").lower()
    if provider == "anthropic":
        # Claude 4.x and later (opus-4-x, sonnet-4-x, haiku-4-x, *-5-*) do not support temperature
        # e.g. claude-opus-5, claude-sonnet-5, claude-haiku-4-5-20251001
        if _re.search(r"-(opus|sonnet|haiku)-([4-9]|\d{2,})(-|$)", m):
            return False
        return True
    if provider == "openai":
        # o1/o3/o4 reasoning models and the gpt-5 family do not support temperature
        if m.startswith(("o1", "o3", "o4")) or m.startswith("gpt-5"):
            return False
        return True
    return True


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
        # Prefer the Leading edge column, fall back to Features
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
    """Remove DB prefixes and suffix IDs from a pathway name for readability"""
    # Remove mSigDB prefixes
    name = _DB_PREFIXES.sub('', name)
    # Remove Enrichr suffix IDs
    name = _ENRICHR_SUFFIXES.sub('', name)
    # Replace underscores with spaces
    name = name.replace('_', ' ')
    # Keep hyphen-joined Enrichr pathway names as-is (readable)
    return name.strip()


def _db_tag(raw_name):
    """Return the source-DB tag of the original pathway name (e.g. 'GOBP', 'REACTOME', 'R-HSA-164843')"""
    m = _DB_PREFIXES.match(raw_name)
    if m:
        return re.sub(r'[_ ]', '', m.group(1)).upper()
    s = _ENRICHR_SUFFIXES.search(raw_name)
    if s:
        return s.group(0).strip(" -")
    return None


def _disambiguate_names(raw_names, clean_names):
    """Disambiguate different terms whose names become identical after cleaning by appending the source DB.
    e.g. 'GOBP DNA REPLICATION' and 'REACTOME DNA REPLICATION' -> 'DNA REPLICATION (GOBP)' / '(REACTOME)'.
    If the tag still does not separate them, ' #2', ' #3' are appended. Returns: (new names, number renamed)"""
    counts = pd.Series(clean_names).value_counts()
    out = []
    for raw, clean in zip(raw_names, clean_names):
        if counts[clean] > 1:
            tag = _db_tag(raw)
            out.append(f"{clean} ({tag})" if tag else raw.strip())
        else:
            out.append(clean)
    seen = {}
    final = []
    for name in out:
        if name in seen:
            seen[name] += 1
            final.append(f"{name} #{seen[name]}")
        else:
            seen[name] = 1
            final.append(name)
    n_renamed = int(sum(counts[c] > 1 for c in clean_names))
    return final, n_renamed


def standardize_enrichment(df, fmt):
    """Convert to an aPEAR-compatible DataFrame based on the detected format"""
    # Build each column separately, then assemble the DataFrame (avoids index alignment issues)
    data = {}

    # Description column
    if fmt["description_col"] == "_index":
        raw_names = df.index.astype(str).values
    else:
        raw_names = df[fmt["description_col"]].astype(str).values
    data["_raw_name"] = raw_names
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

    # Remove only rows whose original name is identical (true duplicate input rows).
    # Different terms that share a name after prefix removal (e.g. GOBP and REACTOME
    # DNA REPLICATION) are kept and disambiguated by their source DB.
    result = result.drop_duplicates(subset="_raw_name").reset_index(drop=True)
    names, n_renamed = _disambiguate_names(result["_raw_name"].tolist(),
                                           result["Description"].tolist())
    result["Description"] = names
    if n_renamed:
        st.info(f"{n_renamed} terms shared a name after prefix removal and were disambiguated "
                "by their source DB (e.g. DNA REPLICATION (GOBP) / (REACTOME)).")
    result = result.drop(columns=["_raw_name"])

    # Remove NAs
    result = result.dropna(subset=["Description", "pathwayGenes"]).reset_index(drop=True)

    # Remove empty gene lists
    result = result[result["pathwayGenes"].str.len() > 0].reset_index(drop=True)

    return result


def run_apear_r(enrichment_df, sim_method, clust_method, clust_name_method,
                inner_cutoff, outer_cutoff, min_cluster_size, repulsion=1.0,
                ap_damping=0.9, ap_preference="median",
                ap_max_iter=200, ap_conv_iter=15, seed=1234):
    """Run aPEAR's R functions via rpy2 (data passed through a temp CSV)"""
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

    # AP preference: pass numeric values through as-is, quote string values
    if isinstance(ap_preference, (int, float)):
        ap_pref_r = f"{float(ap_preference)}"
    else:
        ap_pref_r = f'"{ap_preference}"'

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
            ap_damping = {float(ap_damping)},
            ap_preference = {ap_pref_r},
            ap_max_iter = as.integer({int(ap_max_iter)}),
            ap_conv_iter = as.integer({int(ap_conv_iter)}),
            color_by = "score",
            node_size = "setSize",
            repulsion = {repulsion},
            seed = as.integer({int(seed)})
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
    """LLM API call (cached: skips the API call if the cluster composition and settings are unchanged)"""
    cluster_groups = dict(cluster_groups_tuple)

    # Build the prompt
    cluster_text = ""
    cluster_keys = {}
    for i, (cluster_name, pathways) in enumerate(cluster_groups.items(), 1):
        cluster_keys[f"cluster_{i}"] = cluster_name
        cluster_text += f"\nCluster {i}:\n"
        for p in pathways:
            # Strip control characters and NUL bytes (avoids JSON parse errors in the OpenAI API)
            p_clean = "".join(c for c in str(p) if c.isprintable() or c in ("\n", "\t"))
            cluster_text += f"- {p_clean}\n"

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
        kwargs = dict(model=model, max_tokens=8000,
                      messages=[{"role": "user", "content": prompt}])
        if _supports_temperature(provider, model):
            kwargs["temperature"] = 0
        response = client.messages.create(**kwargs)
        if response.stop_reason == "max_tokens":
            raise RuntimeError(
                f"LLM response was truncated at max_tokens (8000). Reduce the number "
                f"of clusters ({len(cluster_groups)}) or tighten the filters."
            )
        result_text = response.content[0].text
    elif provider == "openai":
        client = openai.OpenAI(api_key=api_key)
        kwargs = dict(model=model, max_completion_tokens=8000,
                      messages=[{"role": "user", "content": prompt}],
                      response_format={"type": "json_object"})
        if _supports_temperature(provider, model):
            kwargs["temperature"] = 0
        response = client.chat.completions.create(**kwargs)
        if response.choices[0].finish_reason == "length":
            raise RuntimeError(
                f"LLM response was truncated at max_completion_tokens (8000). "
                f"Reduce the number of clusters ({len(cluster_groups)})."
            )
        result_text = response.choices[0].message.content
    else:
        return {}

    # Parse JSON (also handle responses wrapped in a code block)
    result_text = result_text.strip()
    if result_text.startswith("```"):
        result_text = result_text.split("\n", 1)[1]
        result_text = result_text.rsplit("```", 1)[0]
    labels = json.loads(result_text)

    # Map cluster_N back to the original cluster names
    label_map = {}
    for key, original_name in cluster_keys.items():
        if key in labels:
            label_map[original_name] = labels[key]
    return label_map


def generate_cluster_labels_llm(nodes_df, clusters_df, provider, api_key, model,
                                max_words=5, prompt_mode="biological"):
    """Generate cluster labels using an LLM (cached)"""
    valid_clusters = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]
    cluster_groups = valid_clusters.groupby("Cluster")["Description"].apply(list).to_dict()

    if not cluster_groups:
        return {}

    # Convert the dict to a tuple to use as the cache hash key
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


@st.cache_data(show_spinner=False)
def _call_llm_for_exemplar_refinement(exemplar_names_tuple, provider, api_key, model, max_words):
    """Simplify each exemplar pathway name using an LLM (cached)"""
    exemplar_names = list(exemplar_names_tuple)

    prompt = f"""Below is a list of pathway names. Each is an "exemplar" — a representative pathway selected to label a cluster of related pathways. For each name, generate a concise label (maximum {max_words} words).

Rules:
- Keep terminology faithful to the original name (do not infer beyond it).
- Remove database prefixes (REACTOME, KEGG, GOBP, etc.) if still present.
- Remove redundant modifiers, gene IDs, and verbose phrasing.
- Preserve the core biological concept.
- Return ONLY a valid JSON object mapping each input name (verbatim) to its refined label.

Input pathway names:
{json.dumps(exemplar_names, indent=2)}

Output format:
{{"original_name_1": "refined_label_1", "original_name_2": "refined_label_2", ...}}
"""

    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_key)
        kwargs = dict(model=model, max_tokens=8000,
                      messages=[{"role": "user", "content": prompt}])
        if _supports_temperature(provider, model):
            kwargs["temperature"] = 0
        response = client.messages.create(**kwargs)
        if response.stop_reason == "max_tokens":
            raise RuntimeError(
                f"LLM response was truncated at max_tokens (8000). "
                f"Reduce the number of exemplars ({len(exemplar_names)})."
            )
        result_text = response.content[0].text
    elif provider == "openai":
        client = openai.OpenAI(api_key=api_key)
        kwargs = dict(model=model, max_completion_tokens=8000,
                      messages=[{"role": "user", "content": prompt}],
                      response_format={"type": "json_object"})
        if _supports_temperature(provider, model):
            kwargs["temperature"] = 0
        response = client.chat.completions.create(**kwargs)
        if response.choices[0].finish_reason == "length":
            raise RuntimeError(
                f"LLM response was truncated at max_completion_tokens (8000). "
                f"Reduce the number of exemplars ({len(exemplar_names)})."
            )
        result_text = response.choices[0].message.content
    else:
        return {}

    result_text = result_text.strip()
    if result_text.startswith("```"):
        result_text = result_text.split("\n", 1)[1]
        result_text = result_text.rsplit("```", 1)[0]
    return json.loads(result_text)


def refine_exemplars_with_llm(clusters_df, provider, api_key, model, max_words=5):
    """Simplify AP exemplar names using an LLM"""
    valid = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]
    exemplar_names = sorted(set(valid["Cluster"].astype(str)))
    if not exemplar_names:
        return {}
    try:
        return _call_llm_for_exemplar_refinement(
            tuple(exemplar_names), provider, api_key, model, max_words
        )
    except Exception as e:
        st.warning(f"LLM exemplar refinement error: {e}")
        return {}


def relabel_clusters_by_pagerank(nodes_df, edges_df, clusters_df):
    """Relabel each cluster with its highest-pagerank member (for AP)"""
    valid = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]
    if len(valid) == 0 or len(edges_df) == 0:
        return {}

    try:
        import networkx as nx
    except ImportError:
        st.warning("networkx is not installed. Skipping pagerank labeling.")
        return {}

    G = nx.Graph()
    for _, e in edges_df.iterrows():
        w = float(e.get("similarity", 1.0)) if "similarity" in edges_df.columns else 1.0
        G.add_edge(str(e["from"]), str(e["to"]), weight=w)
    # Also add isolated nodes
    for d in valid["Description"].astype(str):
        if d not in G:
            G.add_node(d)

    pr = nx.pagerank(G, weight="weight") if G.number_of_edges() > 0 else {n: 1.0 for n in G.nodes()}

    label_map = {}
    for cluster_name, group in valid.groupby("Cluster"):
        members = group["Description"].astype(str).tolist()
        scores = {m: pr.get(m, 0.0) for m in members}
        top = max(scores, key=scores.get)
        label_map[str(cluster_name)] = top
    return label_map


# Widget keys of the figure-editing section (reset when a new analysis is run)
_EDIT_WIDGET_KEYS = ["apear_label_case", "apear_avoid_overlap", "apear_label_bg",
                     "apear_label_font", "apear_label_wrap", "apear_label_amp", "apear_label_ls",
                     "apear_label_editor"]


def _render_fig_bytes(fig):
    """Render PNG/PDF/SVG bytes (None if kaleido is not installed)"""
    out = []
    for fmt_, kw in (("png", dict(width=1200, height=900, scale=2)),
                     ("pdf", dict(width=1200, height=900)),
                     ("svg", dict(width=1200, height=900))):
        try:
            out.append(fig.to_image(format=fmt_, **kw))
        except Exception:
            out.append(None)
    return tuple(out)


def _valid_cluster_mask(df, col):
    return df[col].notna() & (df[col].astype(str) != "NA") & (df[col].astype(str) != "nan")


def build_supplementary_table(clusters_auto, base_label_by_term, overrides, run_params,
                              label_case="original", label_amp=False):
    """Build a per-cluster Supplementary Table (all member terms and labels at each stage)"""
    valid = clusters_auto[_valid_cluster_mask(clusters_auto, "Cluster")].copy()
    rows = []
    for auto_label, g in valid.groupby("Cluster", sort=True):
        members = sorted(g["Description"].astype(str).tolist())
        base = sorted({str(base_label_by_term.get(m)) for m in members
                       if base_label_by_term.get(m) is not None})
        display = overrides.get(str(auto_label),
                                default_display_label(auto_label, label_case, label_amp))
        rows.append({
            "Display_label": display,
            "Manually_edited": str(auto_label) in overrides,
            "Auto_label": str(auto_label),
            "Auto_label_method": run_params.get("label_method"),
            "Base_label": "; ".join(base),
            "Base_label_method": run_params.get("r_label_method")
                if run_params.get("clustering") != "affinity_propagation" else "exemplar",
            "Words_not_in_members": ", ".join(label_words_not_in_members(display, members)),
            "N_terms": len(members),
            "Member_terms": "; ".join(members),
        })
    df = pd.DataFrame(rows).sort_values("N_terms", ascending=False).reset_index(drop=True)
    df.insert(0, "Cluster_ID", [f"C{i + 1}" for i in range(len(df))])
    if len(df):
        df.insert(df.columns.get_loc("Words_not_in_members") + 1, "All_words_in_members",
                  df["Words_not_in_members"] == "")
    return df


# ---- Label word check (deterministic, string matching only) ----
_LABEL_STOPWORDS = {"and", "of", "the", "in", "to", "by", "via", "for", "with", "or",
                    "a", "an", "on", "from", "at", "as", "into"}


def _tokenize_words(text):
    """Lowercase and split on non-alphanumeric characters (spaces, hyphens, brackets, &, etc.)"""
    return [t for t in _re.split(r"[^a-z0-9]+", str(text).lower()) if t]


def _word_forms(t):
    """Simple plural handling: t, t without trailing s, t without trailing es"""
    forms = {t}
    if len(t) > 3 and t.endswith("s"):
        forms.add(t[:-1])
    if len(t) > 4 and t.endswith("es"):
        forms.add(t[:-2])
    return forms


def label_words_not_in_members(label, members):
    """Return label words (excluding function words) that appear in none of the member term names"""
    member_forms = set()
    for m in members:
        for t in _tokenize_words(m):
            member_forms |= _word_forms(t)
    missing = []
    for t in _tokenize_words(label):
        if t in _LABEL_STOPWORDS:
            continue
        if not (_word_forms(t) & member_forms) and t not in missing:
            missing.append(t)
    return missing


def cluster_members_by_auto_label(clusters_auto):
    valid = clusters_auto[_valid_cluster_mask(clusters_auto, "Cluster")]
    return {str(c): sorted(g["Description"].astype(str).tolist())
            for c, g in valid.groupby("Cluster")}


# ---- Label table import ----
def match_imported_labels(clusters_auto, imported_df):
    """Assign labels from an imported table to the current clusters.
    Matching order: 1) exact match of the Member_terms set, 2) Auto_label match.
    Returns: (overrides dict, match result DataFrame)"""
    members_by_auto = cluster_members_by_auto_label(clusters_auto)
    imp = imported_df.copy()
    imp.columns = [str(c).strip() for c in imp.columns]
    by_members, by_auto = {}, {}
    for _, r in imp.iterrows():
        lab = r.get("Display_label")
        if pd.isna(lab) or not str(lab).strip():
            continue
        lab = str(lab).strip()
        if "Member_terms" in imp.columns and pd.notna(r.get("Member_terms")):
            key = frozenset(x.strip() for x in str(r["Member_terms"]).split(";") if x.strip())
            by_members[key] = lab
        if "Auto_label" in imp.columns and pd.notna(r.get("Auto_label")):
            by_auto[str(r["Auto_label"]).strip()] = lab
    overrides, rows = {}, []
    for auto, members in members_by_auto.items():
        key = frozenset(members)
        if key in by_members:
            lab, how = by_members[key], "member_terms"
        elif auto in by_auto:
            lab, how = by_auto[auto], "auto_label"
        else:
            lab, how = None, "unmatched"
        if lab is not None and lab != auto:
            overrides[auto] = lab
        rows.append({"Auto_label": auto, "N_terms": len(members),
                     "Matched_by": how, "Imported_label": lab if lab is not None else ""})
    return overrides, pd.DataFrame(rows).sort_values("N_terms", ascending=False)


def apply_label_overrides(res, new_over, label_source):
    """Apply auto label -> display label replacements (manual edits/import + case formatting),
    re-render figure/images and update res"""
    n_auto = res["nodes_auto"].copy()
    c_auto = res["clusters_auto"].copy()
    autos = cluster_members_by_auto_label(c_auto).keys()
    lmap = effective_label_map(autos, new_over, res.get("label_case", "original"),
                               bool(res.get("label_amp", False)))
    n_auto["cluster"] = n_auto["cluster"].map(
        lambda x: lmap.get(str(x), x) if pd.notna(x) else x)
    c_auto["Cluster"] = c_auto["Cluster"].map(
        lambda x: lmap.get(str(x), x) if pd.notna(x) else x)
    new_fig = create_network_plot(n_auto, res["edges_df"], res["enrichment_df"],
                                  **res["plot_kwargs"])
    # Images (PNG/PDF/SVG) are generated on download, not here
    res.update(fig=new_fig, png_bytes=None, pdf_bytes=None, svg_bytes=None,
               nodes_df=n_auto, clusters_df=c_auto, label_overrides=new_over,
               label_source=label_source)
    return res


def build_methods_text(run_params, n_clusters, n_edited, label_source=None, n_word_flagged=None,
                       label_case=None, avoid_overlap=None, label_amp=None):
    lines = ["aPEAR enrichment network - run parameters", ""]
    for k, v in run_params.items():
        if v is not None:
            lines.append(f"{k}\t{v}")
    lines += ["", f"n_clusters\t{n_clusters}", f"n_labels_manually_edited\t{n_edited}"]
    if label_source:
        lines.append(f"display_label_source\t{label_source}")
    if label_case:
        lines.append(f"label_case\t{label_case}"
                     + (" (all-uppercase labels converted to sentence case; abbreviations, gene "
                        "symbols and tokens with digits kept by a fixed dictionary/rule)"
                        if label_case == "sentence" else ""))
    if label_amp:
        lines.append("label_and_to_ampersand\tTrue (the word 'and' in labels shown as '&')")
    if avoid_overlap is not None:
        lines.append(f"label_overlap_avoidance\t{bool(avoid_overlap)}"
                     + (" (deterministic rectangle repulsion at 1200x900 px export size; leader "
                        "lines for displaced labels)" if avoid_overlap else ""))
    if n_word_flagged is not None:
        lines.append(f"n_labels_with_words_not_in_member_terms\t{n_word_flagged}")
        lines.append("word_check_rule\tlowercase; split on non-alphanumeric; ignore "
                     + ",".join(sorted(_LABEL_STOPWORDS))
                     + "; plural forms matched by stripping trailing s/es")
    return "\n".join(lines) + "\n"


# ---- Label case: sentence case (technical terms kept) ----
# Words whose spelling is fixed when converting all-uppercase term names to sentence case (matched case-insensitively)
_KEEP_TERMS = {t.upper(): t for t in [
    "DNA", "RNA", "mRNA", "tRNA", "rRNA", "snRNA", "snoRNA", "miRNA", "ncRNA", "lncRNA", "siRNA", "piRNA",
    "cDNA", "mtDNA", "ATP", "ADP", "AMP", "GTP", "GDP", "cAMP", "cGMP", "NAD", "NADH", "NADP", "NADPH",
    "FAD", "CoA", "ER", "ERAD", "UPR", "ROS", "NMD", "MHC", "TCR", "BCR", "TNF", "TGF", "NF", "IFN",
    "IL", "TLR", "NLR", "RIG", "MDA5", "STING", "cGAS", "JAK", "STAT", "MAPK", "ERK", "JNK", "AKT",
    "mTOR", "mTORC1", "mTORC2", "AMPK", "PKA", "PKC", "GPCR", "Wnt", "Notch", "Hedgehog", "Hippo",
    "Rho", "Ras", "Rab", "Arf", "Ran", "Rac", "SUMO", "NEDD8", "ESCRT", "COPI", "COPII", "SNARE",
    "AURKA", "AURKB", "TPX2", "CDC", "CDK", "APC", "APC/C", "PLK1", "ATR", "ATM", "BRCA1", "BRCA2",
    "PERK", "IRE1", "ATF4", "ATF6", "EGFR", "VEGF", "PDGF", "FGF", "IGF", "HIV", "HCV", "SARS",
    "NK", "NKT", "ILC", "Th1", "Th2", "Th17", "p53", "p38", "Golgi", "Toll", "Hallmark", "Reactome",
    "GOBP", "GOCC", "GOMF", "KEGG", "WP", "MYC", "E2F", "G1", "G2", "S", "M", "T", "B",
]}
# Phrase-level fixes (applied to the lowercased sentence-case text)
_PHRASE_FIXES = [
    (r"\bg1 s\b", "G1/S"), (r"\bg2 m\b", "G2/M"),
    (r"\balpha beta t cell", "alpha-beta T cell"), (r"\bgamma delta t cell", "gamma-delta T cell"),
    (r"\btoll like receptor", "Toll-like receptor"), (r"\bnod like receptor", "NOD-like receptor"),
    (r"\brig i like", "RIG-I-like"), (r"\bnf kappa ?b\b", "NF-κB"), (r"\bnfkb\b", "NF-κB"),
    (r"\bt cell", "T cell"), (r"\bb cell", "B cell"), (r"\bnk cell", "NK cell"),
    (r"\bmhc class i\b", "MHC class I"), (r"\bmhc class ii\b", "MHC class II"),
    (r"\breceptor (\d+) (TLR|IL|FGF|TNF)(\d+)\b", r"receptor \1 (\2\3)"),
    (r"\bpeptidyl (serine|threonine|tyrosine|lysine|arginine|proline|cysteine)\b", r"peptidyl-\1"),
]


def sentence_case_label(label):
    """Convert an all-uppercase label to sentence case, keeping technical terms (abbreviations,
    gene symbols, tokens with digits). Labels containing lowercase letters (manual edits, LLM, etc.)
    are returned unchanged. Deterministic."""
    s = str(label)
    if any(c.islower() for c in s):
        return s
    out = []
    for tok in s.split(" "):
        m = _re.match(r"^([^A-Za-z0-9κ]*)(.*?)([^A-Za-z0-9κ]*)$", tok)
        pre, core, post = m.groups() if m else ("", tok, "")
        if not core:
            out.append(tok)
            continue
        if core.upper() in _KEEP_TERMS:
            word = _KEEP_TERMS[core.upper()]
        elif _re.search(r"\d", core) and _re.search(r"[A-Za-z]", core):
            word = core  # tokens with digits (TLR4, CD4, IL6, ...) stay uppercase
        else:
            word = core.lower()
        out.append(pre + word + post)
    s2 = " ".join(out)
    for pat, rep in _PHRASE_FIXES:
        s2 = _re.sub(pat, rep, s2, flags=_re.IGNORECASE)
    # capitalize only the first character (unless the first word is a kept term)
    first = s2.split(" ")[0]
    if first and first[0].islower() and first.upper() not in _KEEP_TERMS:
        s2 = s2[0].upper() + s2[1:]
    return s2


def default_display_label(auto_label, label_case, amp=False):
    """Display form of an automatic label: sentence case if label_case="sentence"; the word 'and' -> '&' if amp=True"""
    lab = sentence_case_label(auto_label) if label_case == "sentence" else str(auto_label)
    if amp:
        lab = _re.sub(r"\band\b", "&", lab, flags=_re.IGNORECASE)
    return lab


def effective_label_map(auto_labels, overrides, label_case, amp=False):
    """Auto label -> display label. Manual edits/imports (overrides) take precedence; case formatting applies to the rest"""
    return {a: overrides.get(a, default_display_label(a, label_case, amp)) for a in auto_labels}


# ---- Label overlap avoidance (deterministic) ----
FIG_FONT = "Arial"  # font for all figure text (labels, colour bar, legend)


def _arial_font(size):
    """Open the Arial TrueType font with PIL (None if unavailable -> fall back to an estimate)"""
    try:
        from matplotlib import font_manager as _fm
        from PIL import ImageFont
        return ImageFont.truetype(_fm.findfont(FIG_FONT, fallback_to_default=False), int(round(size)))
    except Exception:
        return None


# Line spacing of wrapped labels (multiple of the font size). Plotly's <br> spacing is fixed at 1.3,
# so multi-line labels are drawn one line per annotation with a yshift (px)
LABEL_LINE_SPACING = 1.0


def _text_px_size(lines, font_size, line_spacing=LABEL_LINE_SPACING):
    """Return text (width, height) in px, measured with Arial or estimated from character classes"""
    f = _arial_font(font_size)
    if f is not None:
        width = max((f.getlength(ln) for ln in lines), default=0)
    else:
        def w(ch):
            if ch == " ":
                return 0.28
            if ch.isupper():
                return 0.68
            if ch.isdigit():
                return 0.56
            if ch in "il.,;:'|!":
                return 0.25
            return 0.52
        width = max((sum(w(c) for c in ln) for ln in lines), default=0) * font_size
    height = font_size * 1.3 + max(len(lines) - 1, 0) * font_size * line_spacing
    return width, height


def place_labels_greedy(anchors, sizes, order, obstacles=(), bounds=None):
    """Place labels one at a time (in `order`, largest cluster first). Each label takes the nearest
    candidate position around its anchor (vertical moves preferred, then horizontal) that does not
    overlap already placed labels or obstacles. No randomness and only local moves, so changing the
    font size does not reshuffle the layout.
    anchors, sizes: (n,2) data coordinates (centre, width/height). obstacles: [(x0,y0,x1,y1)].
    bounds: (xmin,ymin,xmax,ymax) label boxes are kept inside. Returns (n,2) centres."""
    anchors = np.asarray(anchors, float)
    sizes = np.asarray(sizes, float)
    n = len(anchors)
    pos = anchors.copy()
    placed = [tuple(o) for o in obstacles]
    # candidate offsets (in units of label height h / width w); vertical moves preferred
    cands = []
    for dy in np.arange(-6, 6.01, 0.5):
        for dx in np.arange(-1.0, 1.01, 0.25):
            cands.append((dx, dy, (dy ** 2) + 4 * (dx ** 2) * 2.5))
    cands.sort(key=lambda t: (t[2], abs(t[1]), t[1], abs(t[0]), t[0]))

    def box(cx, cy, w, h):
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def hit(b):
        for o in placed:
            if b[0] < o[2] and b[2] > o[0] and b[1] < o[3] and b[3] > o[1]:
                return True
        return False

    def inside(b):
        if bounds is None:
            return True
        return b[0] >= bounds[0] and b[2] <= bounds[2] and b[1] >= bounds[1] and b[3] <= bounds[3]

    for i in order:
        w, h = sizes[i]
        ax, ay = anchors[i]
        chosen = None
        for dx, dy, _ in cands:
            b = box(ax + dx * w, ay + dy * h, w, h)
            if not hit(b) and inside(b):
                chosen = (ax + dx * w, ay + dy * h)
                break
        if chosen is None:  # no free spot: retry without bounds, else keep the anchor
            for dx, dy, _ in cands:
                b = box(ax + dx * w, ay + dy * h, w, h)
                if not hit(b):
                    chosen = (ax + dx * w, ay + dy * h)
                    break
        if chosen is None:
            chosen = (ax, ay)
        pos[i] = chosen
        placed.append(box(chosen[0], chosen[1], w, h))
    return pos


def _wrap_br(s, width):
    """Wrap a label with <br> line breaks.
    textwrap's \\n does not produce a line break in plotly/kaleido's vector
    output (SVG/PDF) and collapses to a single line, so use plotly's native
    <br> instead. With <br>, the SVG renders as a <tspan> inside a single
    <text> element, keeping the whole label "one editable object"
    (convenient for Illustrator editing). Lines are not broken at hyphens."""
    return "<br>".join(textwrap.wrap(str(s), width=width, break_on_hyphens=False)) or str(s)


def create_network_plot(nodes_df, edges_df, enrichment_df, color_type, draw_ellipses, font_size, edge_width_scale=2.0, edge_uniform=False, node_scale=1.0, edge_opacity=0.2, hide_unclustered=False, label_unclustered=False, avoid_overlap=False, export_size=(1200, 900),
                        label_bg=False, label_wrap=False, label_line_spacing=LABEL_LINE_SPACING):
    """Create an interactive network plot with plotly"""
    fig = go.Figure()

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

    # Filter out unclustered nodes
    if hide_unclustered:
        display_mask = nodes_df.index.isin(clustered.index)
        # Restrict edges to pairs between displayed (clustered) nodes
        clustered_descriptions = set(nodes_df.loc[display_mask, "Description"])
        edges_df = edges_df[
            edges_df["from"].isin(clustered_descriptions) & edges_df["to"].isin(clustered_descriptions)
        ]
        # To match upstream aPEAR behavior, nodes with no edge at all are not drawn.
        # aPEAR builds its layout graph from edges (graph_from_data_frame(edges)), so
        # isolated nodes have no coordinates and are dropped by the inner join.
        # When hide_unclustered=True we reproduce this upstream behavior and remove
        # floating single points.
        if len(edges_df) > 0:
            connected = set(edges_df["from"]) | set(edges_df["to"])
            display_mask = display_mask & nodes_df["Description"].isin(connected)
        plot_df = nodes_df[display_mask].copy()
        plot_color_vals = color_vals[display_mask]
    else:
        plot_df = nodes_df
        plot_color_vals = color_vals

    # Clustered nodes currently displayed (used for label centroid / ellipse calculation).
    # When hide_unclustered=True has dropped isolated nodes, base label centroids and
    # ellipses only on the displayed nodes so they aren't pulled toward hidden ones.
    clustered_disp = plot_df[plot_df["cluster"].notna() & (plot_df["cluster"] != "NA")]

    # Draw edges (limited to the nodes that remain after the hide_unclustered filter).
    # Drawn before the nodes so edges sit behind them.
    # Referencing plot_df avoids "edges dangling into empty space" toward hidden nodes.
    if len(edges_df) > 0:
        # look up coordinates in a dict (no full scan of plot_df per edge); first row wins for duplicate names (as before)
        pos = {}
        for d_, x_, y_ in zip(plot_df["Description"], plot_df["x"], plot_df["y"]):
            pos.setdefault(d_, (x_, y_))
        edge_color = f"rgba(150,150,150,{edge_opacity})"
        edge_traces = []
        for f_, t_, s_ in zip(edges_df["from"], edges_df["to"], edges_df["similarity"]):
            if f_ not in pos or t_ not in pos:
                continue
            (x0, y0), (x1, y1) = pos[f_], pos[t_]
            edge_traces.append(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=edge_width_scale if edge_uniform else max(0.3, s_ * edge_width_scale), color=edge_color),
                hoverinfo="skip",
                showlegend=False,
            ))
        if edge_traces:
            fig.add_traces(edge_traces)  # much faster than add_trace one by one (identical output)

    # Node size (area-proportional = sqrt scale, equivalent to ggplot2's scale_size)
    if "node_size" in plot_df.columns:
        sizes = plot_df["node_size"].fillna(1)
        size_min, size_max = sizes.min(), sizes.max()
        if size_max > size_min:
            normalized_sizes = (4 + np.sqrt(sizes / size_max) * 18) * node_scale
        else:
            normalized_sizes = 10 * node_scale
    else:
        normalized_sizes = 10 * node_scale

    # Build hover text
    hover_texts = []
    for idx, row in plot_df.iterrows():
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
        x=plot_df["x"],
        y=plot_df["y"],
        mode="markers",
        marker=dict(
            size=normalized_sizes,
            color=plot_color_vals,
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(title=dict(text=colorbar_title, font=dict(family=FIG_FONT, color="black")),
                          tickfont=dict(family=FIG_FONT, color="black"), thickness=15, len=0.6),
            line=dict(width=0.5, color="white"),
        ),
        text=hover_texts,
        hoverinfo="text",
        showlegend=False,
    ))

    # Draw cluster labels
    if len(clustered_disp) > 0:
        cluster_labels = clustered_disp.groupby("cluster").agg(
            x_mean=("x", "mean"),
            y_mean=("y", "mean"),
        ).reset_index()

        # one line by default (no wrapping) so each label is one text object in Illustrator
        label_texts = [(_wrap_br(c, width=30) if label_wrap else str(c))
                       for c in cluster_labels["cluster"]]
        lab_x = cluster_labels["x_mean"].values.astype(float)
        lab_y = cluster_labels["y_mean"].values.astype(float) + 0.25

        if avoid_overlap and len(cluster_labels) > 1:
            # approximate px per data unit at the export size (default 1200x900 px)
            # (margins l/r=20, t=40, b=20, minus ~110 px for the colour bar; scaleanchor keeps x/y scales equal)
            W = export_size[0] - 40 - 110
            H = export_size[1] - 60
            xr_all = max(nodes_df["x"].max() - nodes_df["x"].min(), 1e-6)
            yr_all = max(nodes_df["y"].max() - nodes_df["y"].min(), 1e-6)
            legend_x = nodes_df["x"].max() + xr_all * 0.05  # size-legend position (same formula as the legend drawing below)
            legend_y0 = nodes_df["y"].min() + yr_all * 0.15
            xs = np.concatenate([plot_df["x"].values, [legend_x]])
            ys = plot_df["y"].values
            rx = max(xs.max() - xs.min(), 1e-6) * 1.08
            ry = max(ys.max() - ys.min(), 1e-6) * 1.08
            ppu = min(W / rx, H / ry)
            pad = 4  # px
            sizes_data = np.array([
                [(wpx + pad) / ppu, (hpx + pad) / ppu]
                for wpx, hpx in (_text_px_size(t.split("<br>"), font_size, label_line_spacing)
                                 for t in label_texts)
            ])
            anchors = np.column_stack([lab_x, lab_y])
            # place labels of larger clusters first (ties broken by label name, deterministic)
            n_members = clustered_disp.groupby("cluster").size()
            order = sorted(range(len(cluster_labels)),
                           key=lambda k: (-int(n_members.get(cluster_labels["cluster"].iloc[k], 0)),
                                          str(cluster_labels["cluster"].iloc[k])))
            # size legend is an obstacle; labels stay within the plot extent (with a small margin)
            obstacles = [(legend_x - xr_all * 0.02, legend_y0 - yr_all * 0.16,
                          legend_x + xr_all * 0.12, legend_y0 + yr_all * 0.12)]
            bx0, bx1 = plot_df["x"].min(), plot_df["x"].max()
            by0, by1 = plot_df["y"].min(), plot_df["y"].max()
            sx, sy = (bx1 - bx0) * 0.04, (by1 - by0) * 0.04
            bounds = (bx0 - sx, by0 - sy, max(bx1, legend_x) + sx, by1 + sy)
            new_pos = place_labels_greedy(anchors, sizes_data, order, obstacles, bounds)
            # leader line (centroid -> nearest point of the label box) only when the label is away from its cluster
            for (nx_, ny_), (sw, sh), cx, cy in zip(new_pos, sizes_data,
                                                     cluster_labels["x_mean"].values,
                                                     cluster_labels["y_mean"].values):
                px = min(max(cx, nx_ - sw / 2), nx_ + sw / 2)
                py = min(max(cy, ny_ - sh / 2), ny_ + sh / 2)
                if np.hypot(px - cx, py - cy) > sh * 1.2:
                    fig.add_trace(go.Scatter(
                        x=[cx, px], y=[cy, py], mode="lines",
                        line=dict(width=0.6, color="rgba(80,80,80,0.6)"),
                        hoverinfo="skip", showlegend=False,
                    ))
            lab_x, lab_y = new_pos[:, 0], new_pos[:, 1]

        # Multi-line labels: one annotation per line with a yshift (px) to tighten the spacing
        # (plotly's <br> spacing is fixed at 1.3). Given in px, so it is independent of the figure size
        pitch = font_size * float(label_line_spacing)
        single = [i for i, t in enumerate(label_texts) if "<br>" not in t]
        for i, t in enumerate(label_texts):
            if label_bg or "<br>" in t:
                lines = t.split("<br>")
                for k, ln in enumerate(lines):
                    fig.add_annotation(
                        x=lab_x[i], y=lab_y[i], text=ln, showarrow=False,
                        yshift=((len(lines) - 1) / 2 - k) * pitch,
                        font=dict(size=font_size, color="black", family=FIG_FONT),
                        bgcolor="rgba(255,255,255,0.8)" if label_bg else None, borderpad=1,
                        xanchor="center", yanchor="middle", align="center",
                    )
        if not label_bg and single:
            fig.add_trace(go.Scatter(
                x=lab_x[single],
                y=lab_y[single],
                mode="text",
                text=[label_texts[i] for i in single],
                textfont=dict(size=font_size, color="black", family=FIG_FONT),
                cliponaxis=False,  # do not clip labels at the plot edge
                hoverinfo="skip",
                showlegend=False,
            ))

    # Draw labels for unclustered nodes
    if label_unclustered and not hide_unclustered and len(unclustered) > 0:
        unc_labels = [_wrap_br(d, width=25) for d in unclustered["Description"]]
        fig.add_trace(go.Scatter(
            x=unclustered["x"],
            y=unclustered["y"].values + 0.15,
            mode="text",
            text=unc_labels,
            textfont=dict(size=max(font_size - 2, 6), color="gray"),
            hoverinfo="skip",
            showlegend=False,
        ))

    # Draw ellipses
    if draw_ellipses and len(clustered_disp) > 0:
        for cluster_name, group in clustered_disp.groupby("cluster"):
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
        # Draw the two lines separately with the same spacing as labels (<br> is fixed at 1.3)
        for k, ln in enumerate(["Leading edge", "genes"]):
            fig.add_annotation(
                x=legend_x, y=legend_y_start + y_range * 0.08,
                text=ln,
                showarrow=False,
                yshift=(0.5 - k) * 10 * float(label_line_spacing),
                # Center the second line under the first, as the <br> version did
                xshift=(_text_px_size(["Leading edge"], 10)[0] - _text_px_size([ln], 10)[0]) / 2,
                font=dict(size=10, color="black", family=FIG_FONT),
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
                font=dict(size=10, color="black", family=FIG_FONT),
                xanchor="left",
                yanchor="middle",
            )

    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, visible=False, scaleanchor="x"),
        plot_bgcolor="white",
        font=dict(family=FIG_FONT),  # all figure text (incl. legend and colour bar) in Arial
        margin=dict(l=20, r=20, t=40, b=20),
        height=750,
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FIG_FONT),
        showlegend=False,
    )

    return fig


# ===== Streamlit UI =====

st.title("aPEAR - Pathway Enrichment Network")
st.caption("Kerseviciute & Gordevicius, Bioinformatics 2023")

# Compact centered submit button inside the form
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

# ----- Clustering Method (outside the form: selection changes other parameters) -----
st.subheader("Clustering Method")

CLUST_METHOD_OPTIONS = ["markov", "affinity_propagation", "hier", "spectral"]
CLUST_METHOD_LABELS = {
    "markov": "Markov (MCL) — aPEAR default",
    "affinity_propagation": "Affinity Propagation (Frey & Dueck 2007) — exemplar-based",
    "hier": "Hierarchical clustering",
    "spectral": "Spectral clustering",
}

clust_method = st.selectbox(
    "Method",
    CLUST_METHOD_OPTIONS,
    index=0,
    format_func=lambda x: CLUST_METHOD_LABELS[x],
    help="Markov: aPEAR default; AP: automatically selects actual data points as exemplars; Hier/Spectral: classic methods",
)

is_ap = (clust_method == "affinity_propagation")

# ----- Dynamic Options (outside the form: child options change based on selection) -----
st.subheader("Label & Filter Settings")

opt_col1, opt_col2 = st.columns(2)

with opt_col1:
    if is_ap:
        # AP: the exemplar is already a natural label, so put it first
        AP_LABEL_OPTIONS = ["exemplar", "pagerank", "exemplar + LLM refinement", "LLM"]
        AP_LABEL_HELP = ("exemplar: use the representative pathway name chosen by AP as-is (deterministic; recommended for publication); "
                         "exemplar + LLM refinement: simplify the exemplar name with an LLM; "
                         "LLM: summarize the full cluster membership with an LLM; "
                         "pagerank: the member with the highest pagerank within the cluster")
        clust_name_method = st.selectbox(
            "Cluster Label Method",
            AP_LABEL_OPTIONS,
            index=0,
            help=AP_LABEL_HELP,
        )
    else:
        clust_name_method = st.selectbox(
            "Cluster Label Method",
            ["pagerank", "LLM", "hits", "none"],
            index=0,
            help="PageRank: the most central term in each cluster (aPEAR default; deterministic; recommended for publication), "
                 "LLM: AI summary, HITS: authority score, None: cluster ID",
        )

with opt_col2:
    pass  # Reserved column

# Whether an LLM is required
needs_llm = clust_name_method in ("LLM", "exemplar + LLM refinement")

if needs_llm:
    st.warning(
        "⚠️ LLM labels may not be reproducible because models change and outputs are non-deterministic. "
        "For publication figures, use deterministic labels (pagerank / exemplar) and, if needed, "
        "refine them manually in \"Edit cluster labels\" on the results screen."
    )

# LLM settings
llm_provider = None
llm_api_key = None
llm_model = None
llm_max_words = None
llm_prompt_mode = "biological"  # default matches the "biological" option in the UI selectbox

if needs_llm:
    llm_col1, llm_col2, llm_col3 = st.columns(3)

    providers = []
    # List Anthropic (Claude) first by default
    if ANTHROPIC_AVAILABLE:
        providers.append("Anthropic (Claude)")
    if OPENAI_AVAILABLE:
        providers.append("OpenAI")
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
                    "claude-sonnet-5",
                    "claude-opus-5",
                    "claude-3-5-haiku-20241022",
                ])  # sonnet-5 is the default (balance of accuracy, speed, cost)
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
            if clust_name_method == "LLM":
                llm_prompt_mode = st.selectbox(
                    "Label Generation Mode",
                    ["biological", "strict"],
                    format_func=lambda x: "Biological (allows biological interpretation)" if x == "biological"
                        else "Strict (terms from pathway names only)",
                    help="Biological (default): allows summaries based on biological knowledge, for more natural naming."
                         " Strict: uses only terms found in the input pathway names, prioritizing safety.",
                )
            llm_max_words = st.slider("Max label words", 2, 10, 5,
                help="Maximum number of words for LLM-generated cluster labels")

# Dynamic filter & edge settings (outside the form since child options change)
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
        # AP-specific parameters
        ap_damping = 0.9
        ap_preference = "median"
        ap_max_iter = 200
        if is_ap:
            st.markdown("**Affinity Propagation Settings**")
            ap_damping = st.slider(
                "damping (λ)", 0.5, 0.99, 0.9, 0.01,
                help="Smoothing of message updates (higher = more stable, lower = faster convergence)",
            )
            ap_preference = st.selectbox(
                "preference (self-similarity)",
                ["median", "min", "max"],
                index=0,
                help="median: medium-sized clusters, min: a few large clusters, max: many small clusters",
            )
            ap_max_iter = st.number_input(
                "max iterations", min_value=100, max_value=1000, value=200, step=50,
                help="Maximum number of iterations if convergence is not reached",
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
        seed = st.number_input(
            "Random seed", min_value=0, max_value=2**31 - 1, value=1234, step=1,
            help="Fixes the random state of the layout (layout_nicely) and spectral clustering. "
                 "The same input, parameters and seed reproduce the same figure.",
        )

    with form_col3:
        color_type = st.selectbox(
            "Node Color",
            ["nes", "pval"],
            format_func=lambda x: "NES / Score" if x == "nes" else "P-value",
        )
        draw_ellipses = st.checkbox("Show Cluster Ellipses", value=True)
        hide_unclustered = st.checkbox("Hide unclustered nodes", value=True)
        label_unclustered = st.checkbox("Label unclustered nodes", value=False)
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
        font_size = 11  # label font size is set in "🎨 Figure editing" on the results screen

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
        st.error(f"Number of pathways ({len(enrichment_df)}) is less than the minimum cluster size ({min_cluster_size}).")
        st.stop()

    with st.expander("Standardized data (first 10 rows)"):
        st.dataframe(enrichment_df.head(10))

    # Decide the cluster-label method to pass to R.
    # AP: the R side always returns "exemplar" (post-processed in Python).
    # Non-AP: when LLM is selected, R side uses pagerank first, then Python re-labels.
    if is_ap:
        r_name_method = "exemplar"  # unused by AP itself, passed only for interface compatibility
    else:
        r_name_method = "pagerank" if clust_name_method == "LLM" else clust_name_method

    with st.spinner("Running aPEAR..."):
        try:
            nodes_df, edges_df, clusters_df = run_apear_r(
                enrichment_df, sim_method, clust_method, r_name_method,
                inner_cutoff, outer_cutoff, min_cluster_size, repulsion,
                ap_damping=ap_damping, ap_preference=ap_preference,
                ap_max_iter=ap_max_iter, seed=seed,
            )
        except Exception as e:
            st.error(f"aPEAR execution error: {e}")
            st.stop()

    # Keep the labels as output by R (pagerank/hits/exemplar, etc.) per term
    base_label_by_term = dict(zip(clusters_df["Description"].astype(str),
                                  clusters_df["Cluster"]))

    # ----- Label post-processing -----
    if clust_name_method == "exemplar":
        # Use AP's exemplar name as-is (no post-processing)
        pass

    elif clust_name_method == "exemplar + LLM refinement":
        if llm_provider and llm_api_key:
            with st.spinner("Refining exemplar names with LLM..."):
                label_map = refine_exemplars_with_llm(
                    clusters_df, llm_provider, llm_api_key, llm_model, llm_max_words,
                )
                if label_map:
                    nodes_df, clusters_df = apply_llm_labels(nodes_df, clusters_df, label_map)
                    st.success(f"Exemplar refinement complete ({len(label_map)} labels)")
        else:
            st.warning("API key not set. Using exemplar names as-is.")

    elif clust_name_method == "LLM":
        if llm_provider and llm_api_key:
            with st.spinner("Generating cluster labels with LLM..."):
                label_map = generate_cluster_labels_llm(
                    nodes_df, clusters_df, llm_provider, llm_api_key, llm_model,
                    llm_max_words, llm_prompt_mode,
                )
                if label_map:
                    nodes_df, clusters_df = apply_llm_labels(nodes_df, clusters_df, label_map)
                    st.success(f"LLM labels generated ({len(label_map)} clusters)")
        else:
            st.warning("API key not set. Using the original labels.")

    elif clust_name_method == "pagerank" and is_ap:
        # Python-side pagerank relabeling only applies to AP
        # (for non-AP methods, pagerank labels are already assigned on the R side)
        with st.spinner("Recomputing cluster labels with pagerank..."):
            label_map = relabel_clusters_by_pagerank(nodes_df, edges_df, clusters_df)
            if label_map:
                nodes_df, clusters_df = apply_llm_labels(nodes_df, clusters_df, label_map)

    plot_kwargs = dict(
        color_type=color_type, draw_ellipses=draw_ellipses, font_size=font_size,
        edge_width_scale=edge_width_scale, edge_uniform=edge_uniform,
        node_scale=node_scale, edge_opacity=edge_opacity,
        hide_unclustered=hide_unclustered, label_unclustered=label_unclustered,
    )
    fig = create_network_plot(nodes_df, edges_df, enrichment_df, **plot_kwargs)
    png_bytes = pdf_bytes = svg_bytes = None  # images are generated on download

    try:
        apear_version = str(ro.r('as.character(packageVersion("aPEAR"))')[0])
    except Exception:
        apear_version = "unknown"

    run_params = {
        "input_file": getattr(uploaded_file, "name", ""),
        "input_format": fmt["source"],
        "n_terms_after_filter": len(enrichment_df),
        "fdr_threshold": fdr_threshold,
        "nes_filter": nes_threshold if use_nes_filter else None,
        "similarity": sim_method,
        "clustering": clust_method,
        "inner_cutoff": inner_cutoff,
        "outer_cutoff": outer_cutoff,
        "min_cluster_size": int(min_cluster_size),
        "ap_damping": ap_damping if is_ap else None,
        "ap_preference": ap_preference if is_ap else None,
        "ap_max_iter": int(ap_max_iter) if is_ap else None,
        "repulsion": repulsion,
        "seed": int(seed),
        "label_method": clust_name_method,
        "r_label_method": r_name_method,
        "llm_provider": llm_provider if needs_llm else None,
        "llm_model": llm_model if needs_llm else None,
        "llm_prompt_mode": llm_prompt_mode if clust_name_method == "LLM" else None,
        "llm_max_words": llm_max_words if needs_llm else None,
        "aPEAR_version": apear_version,
        "run_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # reset the figure-editing widgets for a new analysis (do not carry over previous choices)
    for _k in _EDIT_WIDGET_KEYS:
        st.session_state.pop(_k, None)

    # Save results to session_state (avoids re-running on download)
    st.session_state["apear_results"] = {
        "fig": fig,
        "png_bytes": png_bytes,
        "pdf_bytes": pdf_bytes,
        "svg_bytes": svg_bytes,
        "nodes_df": nodes_df,
        "edges_df": edges_df,
        "clusters_df": clusters_df,
        "enrichment_df": enrichment_df,
        # For manual label editing and Supplementary export
        "nodes_auto": nodes_df.copy(),
        "clusters_auto": clusters_df.copy(),
        "base_label_by_term": base_label_by_term,
        "plot_kwargs": plot_kwargs,
        "run_params": run_params,
        "label_overrides": {},
    }

# ----- Results display (from session_state) -----
# The whole results area is one st.fragment so figure edits rerun only this part
# (no full-page rerun / scroll to top). Images are generated on download.
def _kaleido_available():
    try:
        import kaleido  # noqa: F401
        return True
    except Exception:
        return False



def _rerun_fragment():
    """Rerun only the figure-editing fragment; fall back to a full rerun outside a fragment run"""
    from streamlit.errors import StreamlitAPIException
    try:
        st.rerun(scope="fragment")
    except StreamlitAPIException:
        st.rerun()


def _update_figure(res, label_source=None):
    """Re-render the figure with the settings in res (labels, case, placement, font, background) and store it"""
    st.session_state["apear_results"] = apply_label_overrides(
        res, res.get("label_overrides", {}),
        label_source or res.get("label_source") or "automatic")


@st.fragment
def _apear_results_fragment():
    res = st.session_state["apear_results"]
    fig = res["fig"]
    nodes_df = res["nodes_df"]
    clusters_df = res["clusters_df"]
    enrichment_df = res["enrichment_df"]

    # Result summary
    valid_c = clusters_df[clusters_df["Cluster"].notna() & (clusters_df["Cluster"] != "NA")]
    st.info(f"{valid_c.shape[0]} of {len(enrichment_df)} pathways assigned to "
            f"{valid_c['Cluster'].nunique()} clusters")

    st.plotly_chart(fig, use_container_width=True)

    # Image downloads (generated on click; a few seconds per format)
    if _kaleido_available():
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "Download Network Plot (PNG)",
            lambda: fig.to_image(format="png", width=1200, height=900, scale=2),
            "aPEAR_network.png", "image/png", on_click="ignore")
        dl2.download_button(
            "Download Network Plot (PDF)",
            lambda: fig.to_image(format="pdf", width=1200, height=900),
            "aPEAR_network.pdf", "application/pdf", on_click="ignore")
        dl3.download_button(
            "Download Network Plot (SVG)",
            lambda: fig.to_image(format="svg", width=1200, height=900),
            "aPEAR_network.svg", "image/svg+xml", on_click="ignore")
    else:
        st.caption("kaleido is required for PNG/PDF/SVG export: pip install kaleido")
    st.caption(
        "💡 **SVG is recommended when editing in Illustrator etc.** "
        "Each term label is exported as a single text element (grouped per term), "
        "so each label is one selectable, movable, and editable object with its font. "
        "PDFs with Arial one-line labels also export each label as one text block "
        "(occasionally split in two by kerning). "
        "Images are created when you press a button (takes a few seconds)."
    )

    if "clusters_auto" in res:
        # ===== 🎨 Figure editing =====
        st.divider()
        st.subheader("🎨 Figure editing (labels)")
        st.caption("Changes here update only this section and the figure (the analysis is not re-run).")
        auto_c = res["clusters_auto"]
        valid_auto = auto_c[_valid_cluster_mask(auto_c, "Cluster")]
        sizes = valid_auto.groupby("Cluster").size().sort_values(ascending=False)
        overrides = res.get("label_overrides", {})
        members_by_auto = cluster_members_by_auto_label(auto_c)
        pk = res["plot_kwargs"]

        cur_case = res.get("label_case", "original")
        cur_avoid = bool(pk.get("avoid_overlap", False))
        cur_bg = bool(pk.get("label_bg", False))
        cur_font = int(pk.get("font_size", 11))
        cur_wrap = bool(pk.get("label_wrap", False))
        cur_ls = float(pk.get("label_line_spacing", LABEL_LINE_SPACING))
        cur_amp = bool(res.get("label_amp", False))
        # Group in a form: the figure is re-rendered only when "Update figure" is pressed
        fig_form = st.form("apear_fig_edit_form", border=True)
        e1, e2 = fig_form.columns(2)
        new_case = e1.radio(
            "Label case", ["original", "sentence"],
            index=0 if cur_case == "original" else 1, horizontal=True,
            format_func=lambda x: "As is (uppercase)" if x == "original"
                else "Sentence case (technical terms kept)",
            help="Only all-uppercase labels are converted. Abbreviations, gene symbols and tokens with digits "
                 "(DNA, TNF, MHC, TLR4, G1/S, T cell, NF-κB, ...) are kept by a dictionary and rules. "
                 "Manually edited labels are not converted.",
            key="apear_label_case",
        )
        new_font = e2.slider("Label Font Size", 6, 20, cur_font, key="apear_label_font")
        e3, e4 = fig_form.columns(2)
        new_avoid = e3.checkbox(
            "Automatically avoid label overlaps", value=cur_avoid, key="apear_avoid_overlap",
            help="Estimates text widths at the export size (1200×900 px) and pushes overlapping labels apart "
                 "(no randomness). Labels moved far get a leader line to their cluster.",
        )
        new_bg = e4.checkbox(
            "White background behind labels", value=cur_bg, key="apear_label_bg",
            help="Places a semi-transparent white box behind each label so it stays readable over nodes and edges.",
        )
        e5, e6 = fig_form.columns(2)
        new_amp = e6.checkbox(
            "Show 'and' as '&' in labels", value=cur_amp, key="apear_label_amp",
            help="Replaces the word 'and' with '&' in displayed labels to shorten them (manually edited labels "
                 "are not changed). Auto_label and Member_terms in the Supplementary Table keep the original names.",
        )
        new_wrap = e5.checkbox(
            "Wrap long labels", value=cur_wrap, key="apear_label_wrap",
            help="Off by default (one line). One-line labels open in Illustrator as one text object "
                 "per label in PDF/SVG, which makes editing easier.",
        )
        new_ls = fig_form.slider(
            "Line spacing of wrapped labels (× font size)", 0.9, 1.5, cur_ls, step=0.05,
            key="apear_label_ls",
            help="Spacing between lines of labels with two or more lines. Default 1.0 "
                 "(tighter than plotly's standard 1.3); also used for the legend title. "
                 "Does not affect one-line labels.",
        )
        fig_submitted = fig_form.form_submit_button("Update figure", type="primary")
        # Always redraw on submit, even if nothing changed (so no stale figure remains after an app update)
        if fig_submitted:
            res["label_case"] = new_case
            res["label_amp"] = new_amp
            pk.update(avoid_overlap=new_avoid, label_bg=new_bg, font_size=int(new_font),
                      label_wrap=new_wrap, label_line_spacing=float(new_ls))
            with st.spinner("Updating figure..."):
                _update_figure(res)
            st.session_state.pop("apear_label_editor", None)
            _rerun_fragment()

        # ----- Manual label editing (author curation) -----
        st.markdown("**✏️ Edit cluster labels**")
        st.caption(
            "If automatic labels (pagerank / exemplar, etc.) are long, you can edit the displayed names. "
            "Edits are recorded next to the automatic labels in the Supplementary Table (for reproducibility)."
        )

        def _disp(auto):
            return overrides.get(auto, default_display_label(auto, cur_case, cur_amp))

        def _check_txt(auto):
            miss = label_words_not_in_members(_disp(auto), members_by_auto.get(auto, []))
            return "✅" if not miss else "⚠ " + ", ".join(miss)

        edit_df = pd.DataFrame({
            "Auto label": [str(c) for c in sizes.index],
            "Display label": [_disp(str(c)) for c in sizes.index],
            "N terms": sizes.values,
            "Word check": [_check_txt(str(c)) for c in sizes.index],
        })
        st.caption(
            "Word check: tests by string matching whether each word of the display label (excluding "
            "function words such as and/of) occurs in the member term names (case-insensitive; simple "
            "s/es plurals treated as equal). Words marked ⚠ are absent from the member names (including "
            "abbreviations or author rewording). The check uses the applied labels."
        )
        # No reruns while editing the table (form); changes apply only when a button is pressed
        with st.form("apear_label_edit_form", border=False):
            edited = st.data_editor(
                edit_df, hide_index=True, use_container_width=True,
                disabled=["Auto label", "N terms", "Word check"], key="apear_label_editor",
            )
            b1, b2 = st.columns(2)
            apply_clicked = b1.form_submit_button("Apply edited labels to figure", type="primary")
            reset_clicked = b2.form_submit_button("Reset to automatic labels")
        if apply_clicked or reset_clicked:
            new_over = {}
            if apply_clicked:
                for a, d in zip(edited["Auto label"], edited["Display label"]):
                    d = "" if pd.isna(d) else str(d).strip()
                    if d and d != default_display_label(a, cur_case, cur_amp):
                        new_over[a] = d
            res["label_overrides"] = new_over
            with st.spinner("Updating figure..."):
                _update_figure(res, "manual edit" if new_over else "automatic")
            st.session_state.pop("apear_label_editor", None)
            _rerun_fragment()

        # ----- Label table import -----
        with st.expander("📥 Import label table (reproduce the figure with saved labels)"):
            st.caption(
                "Load a previously downloaded Supplementary Table (aPEAR_supplementary_clusters.tsv) "
                "and assign its Display_label to the current clusters. Matching order: 1) exact match of "
                "the Member_terms set, 2) Auto_label match. No LLM is called."
            )
            up = st.file_uploader("Label table (TSV/CSV)", type=["tsv", "txt", "csv"],
                                  key="apear_label_table")
            if up is not None:
                try:
                    raw = up.getvalue().decode("utf-8-sig")
                    sep = "\t" if "\t" in raw.split("\n")[0] else ","
                    imp_df = pd.read_csv(io.StringIO(raw), sep=sep)
                except Exception as e:
                    imp_df = None
                    st.error(f"Read error: {e}")
                if imp_df is not None:
                    if "Display_label" not in imp_df.columns or not (
                            {"Member_terms", "Auto_label"} & set(imp_df.columns)):
                        st.error("A Display_label column and a Member_terms or Auto_label column are required.")
                    else:
                        imp_over, match_df = match_imported_labels(auto_c, imp_df)
                        n_all = len(match_df)
                        n_mem = int((match_df["Matched_by"] == "member_terms").sum())
                        n_aut = int((match_df["Matched_by"] == "auto_label").sum())
                        n_un = n_all - n_mem - n_aut
                        st.dataframe(match_df, use_container_width=True, hide_index=True)
                        msg = (f"Of {n_all} clusters: member match {n_mem}, Auto_label match {n_aut}, "
                               f"unmatched {n_un}")
                        if n_un or n_aut:
                            st.warning(msg + ". Clusters without a member match may come from a different input or "
                                       "parameters than the original analysis (unmatched clusters keep their automatic labels).")
                        else:
                            st.success(msg + " (all clusters match by membership)")
                        if st.button("Apply imported labels to figure", type="primary",
                                     key="apear_apply_import"):
                            src = (f"imported table '{up.name}' (member-set match {n_mem}/{n_all}, "
                                   f"auto-label match {n_aut}, unmatched {n_un})")
                            res["label_overrides"] = imp_over
                            with st.spinner("Updating figure..."):
                                _update_figure(res, src)
                            st.session_state.pop("apear_label_editor", None)
                            _rerun_fragment()

    # ===== Cluster list =====
    st.divider()
    st.subheader("Cluster List")
    display_clusters = valid_c.copy().sort_values("Cluster")
    st.dataframe(display_clusters, use_container_width=True, hide_index=True)
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download Cluster List (TSV)",
        display_clusters.to_csv(index=False, sep="\t"),
        "aPEAR_clusters.tsv", "text/tab-separated-values", on_click="ignore")
    full_data = nodes_df.merge(enrichment_df[["Description", "pathwayGenes", "pvalue"]],
                               on="Description", how="left")
    col2.download_button(
        "Download All Node Info (TSV)",
        full_data.to_csv(index=False, sep="\t"),
        "aPEAR_nodes.tsv", "text/tab-separated-values", on_click="ignore")

    if "clusters_auto" in res:
        # ===== Supplementary export =====
        st.subheader("📄 Supplementary export for publication")
        supp = build_supplementary_table(res["clusters_auto"], res["base_label_by_term"],
                                         res.get("label_overrides", {}), res["run_params"],
                                         label_case=res.get("label_case", "original"),
                                         label_amp=bool(res.get("label_amp", False)))
        st.dataframe(supp, use_container_width=True, hide_index=True)
        s1, s2 = st.columns(2)
        s1.download_button(
            "Supplementary Table (clusters × member terms × labels, TSV)",
            supp.to_csv(index=False, sep="\t"),
            "aPEAR_supplementary_clusters.tsv", "text/tab-separated-values", on_click="ignore",
        )
        s2.download_button(
            "Run parameters (for Methods, TXT)",
            build_methods_text(res["run_params"], len(supp),
                               int(supp["Manually_edited"].sum()) if len(supp) else 0,
                               label_source=res.get("label_source"),
                               n_word_flagged=int((~supp["All_words_in_members"]).sum())
                               if len(supp) else 0,
                               label_case=res.get("label_case", "original"),
                               avoid_overlap=res["plot_kwargs"].get("avoid_overlap", False),
                               label_amp=bool(res.get("label_amp", False))),
            "aPEAR_run_parameters.txt", "text/plain", on_click="ignore",
        )


if "apear_results" in st.session_state:
    _apear_results_fragment()

elif uploaded_file is None:
    st.info("Upload an enrichment result file, configure parameters, and click 'Run'.")

    with st.expander("Supported Formats"):
        st.markdown("""
| Source | Required Columns |
|--------|---------|
| **GSEApy ORA** | `Term`, `Genes`, `Adjusted P-value` |
| **GSEApy Prerank/fgsea** | `NAME`(index), `LEADING GENES`, `NES`, `FDR q-val` |
| **PADOG** | `Name`, `Ppadog`, `Genes` |
| **decoupleR ORA** | `Term`, `Features`, `FDR p-value` |
| **decoupleR GSEA** | `Term`, `NES`, `FDR p-value` |
        """)


# ===== Methods (always visible) =====
with st.expander("Methods description for publications (English)"):
    st.markdown("""
### Default settings (Markov / Hierarchical / Spectral clustering)

Enriched pathway terms were clustered and visualised with the
**aPEAR** R package [Kerseviciute & Gordevicius, *Bioinformatics* 2023]
using its default options unless stated otherwise: pairwise Jaccard
similarity of leading-edge genes, Markov clustering on the similarity
matrix, edge thresholds of `innerCutoff = 0.1` / `outerCutoff = 0.5`,
PageRank-based cluster labelling, `igraph::layout_nicely()` for node
placement, and minimum-area enclosing ellipses for cluster boundaries.

---

### Custom extensions (this work)

The following components are not part of the original aPEAR package
and are described here for full reproducibility.

**1. Affinity Propagation clustering option.**
As an alternative to Markov / hierarchical / spectral clustering,
**Affinity Propagation (AP)** [Frey & Dueck, *Science* 2007] was
implemented via the `apcluster` R package
[Bodenhofer et al., *Bioinformatics* 2011] and applied to the same
pairwise similarity matrix used by aPEAR. The algorithm was run with
damping λ = 0.9, an input preference set to the median of the
off-diagonal similarity values (alternative options: min, max, or a
user-supplied scalar), and convergence declared after 15 stable
iterations or a maximum of 200 iterations. AP simultaneously selects
cluster *exemplars* — actual data points that best represent each
cluster — and assigns every other pathway to the exemplar maximising
its responsibility / availability message sum. Clusters with fewer
than `minClusterSize` (default 2) members were discarded.

**2. Layout correction for AP clusters.**
Because AP may group pathways whose pairwise similarity falls below
`innerCutoff` (the criterion for drawing within-cluster edges in the
default aPEAR pipeline), such members would otherwise be spatially
dispersed in the force-directed layout despite belonging to the same
cluster. To enforce spatial coherence with the AP assignment,
*auxiliary member-to-exemplar edges* — weighted by the actual
computed pairwise similarity (no fabricated values) — were appended
to the layout graph prior to coordinate computation. **The clustering
assignment itself is not modified**; only the layout-driving edge
set is augmented. This step is applied only when AP is selected.

**3. LLM-based cluster labelling.**
Two label-generation modes are provided in addition to the
PageRank / HITS / "none" modes inherited from aPEAR. In all LLM
modes, the call is made to either the Anthropic API
(Claude Opus / Sonnet, version 4.x) or the OpenAI API (GPT-4o family) with
temperature = 0 and a strict JSON output schema. The maximum label
length (default 5 words) is user-configurable.

- **Cluster summarisation mode** (available for any clustering
  method). The pathway names belonging to each cluster are sent to
  the LLM together with one of two prompts: a *strict* prompt
  requiring the label to be composed only of terms appearing in the
  input pathway names, or a *biological* prompt that additionally
  permits standard biological terminology summarising the shared
  theme. The strict mode minimises hallucination; the biological mode
  trades verifiability for interpretability and is appropriate when
  the input pathway names are heterogeneous.

- **Exemplar refinement mode** (AP only, default). Each AP exemplar
  pathway name is sent individually to the LLM with a prompt that
  requests removal of database prefixes, identifiers, and verbose
  modifiers while preserving the core biological term. This mode
  uses the AP exemplar as ground truth and only re-formats it,
  preventing semantic drift across cluster members.

In all LLM modes, identical inputs produce deterministic outputs
(temperature = 0) and are cached locally to avoid redundant API calls.

---

### Key references

- Kerseviciute I & Gordevicius J. *aPEAR: an R package for autonomous visualisation of pathway enrichment networks.* **Bioinformatics** 39 (2023). doi:10.1093/bioinformatics/btad672
- Frey BJ & Dueck D. *Clustering by passing messages between data points.* **Science** 315: 972–976 (2007).
- Bodenhofer U, Kothmeier A & Hochreiter S. *APCluster: an R package for affinity propagation clustering.* **Bioinformatics** 27: 2463–2464 (2011).
""")
