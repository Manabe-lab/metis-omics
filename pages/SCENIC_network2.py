import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
import tempfile
import os
from collections import defaultdict
import numpy as np
from typing import Dict, Set, Tuple, List, Optional
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from scipy import stats
from statsmodels.stats.multitest import multipletests
import base64
import requests
import time
from io import StringIO, BytesIO
import hashlib
import re as _re
import pyvis as _pyvis
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT


def _render_pyvis_inline(html_content: str, height: int = 600):
    """Render pyvis HTML inline in Streamlit.

    `st.components.v1.html` is scheduled for deprecation on 2026-06-01, so we
    fall back in this order: `st.iframe` (file path) -> `st.html` (inline) ->
    `components.html`.
    """
    # 1) st.iframe with temp file (Streamlit's recommended replacement)
    try:
        if hasattr(st, 'iframe'):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html', mode='w', encoding='utf-8') as f:
                f.write(html_content)
                tmp_path = f.name
            st.iframe(tmp_path, height=height)
            return
    except Exception:
        pass
    # 2) st.html (inline, requires JS)
    try:
        if hasattr(st, 'html'):
            st.html(html_content, unsafe_allow_javascript=True)
            return
    except Exception:
        pass
    # 3) Legacy fallback
    components.html(html_content, height=height, scrolling=True)


def _fig_download_buttons(fig, filename_base: str, key_prefix: str, dpi: int = 300):
    """Show a two-column PDF/PNG download button pair for a matplotlib Figure.

    Args:
        fig: matplotlib Figure
        filename_base: filename without extension
        key_prefix: prefix to avoid streamlit key collisions between buttons
        dpi: PNG resolution
    """
    try:
        pdf_buf = BytesIO()
        fig.savefig(pdf_buf, format='pdf', bbox_inches='tight')
        pdf_buf.seek(0)
        png_buf = BytesIO()
        fig.savefig(png_buf, format='png', bbox_inches='tight', dpi=dpi)
        png_buf.seek(0)
    except Exception as _e:
        st.caption(f"⚠ Figure save error: {_e}")
        return
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📥 PDF", data=pdf_buf.getvalue(),
            file_name=f"{filename_base}.pdf", mime="application/pdf",
            key=f"{key_prefix}_pdf",
        )
    with c2:
        st.download_button(
            "📥 PNG", data=png_buf.getvalue(),
            file_name=f"{filename_base}.png", mime="image/png",
            key=f"{key_prefix}_png",
        )


def _inline_pyvis_utils_js(html_content: str) -> str:
    """
    Inline the <script src="lib/bindings/utils.js"> tag found in pyvis 0.3+
    HTML output. Needed because Streamlit cannot resolve local relative paths.
    """
    try:
        utils_path = os.path.join(
            os.path.dirname(_pyvis.__file__),
            'lib', 'bindings', 'utils.js'
        )
        if not os.path.exists(utils_path):
            alt_path = os.path.join(
                os.path.dirname(_pyvis.__file__),
                'templates', 'lib', 'bindings', 'utils.js'
            )
            if os.path.exists(alt_path):
                utils_path = alt_path
            else:
                return html_content

        with open(utils_path, 'r', encoding='utf-8') as f:
            utils_js = f.read()

        pattern = r'<script\s+src=["\']lib/bindings/utils\.js["\']\s*></script>'
        replacement = f'<script type="text/javascript">\n{utils_js}\n</script>'
        return _re.sub(pattern, replacement, html_content)
    except Exception:
        return html_content
import itertools
from collections import deque as _deque


# ============================================================
# Color refactor helpers (accurate node classification for network_mode)
# ============================================================

def _bfs_distance(target: str, regulon_data: Dict[str, Set[str]],
                  all_tfs: Set[str], max_depth: int, direction: str) -> Dict[str, int]:
    """Single-direction BFS from target, returning the shortest distance to each TF node.

    direction='upstream'  : regulator -> ... -> target direction (search for regulators)
    direction='downstream': target -> ... -> regulated direction (search for targets)
    Returns: dict {node: distance} (target itself is 0)
    """
    distance = {target: 0}
    queue = _deque([(target, 0)])
    while queue:
        node, d = queue.popleft()
        if d >= max_depth:
            continue
        if direction == 'upstream':
            for tf, genes in regulon_data.items():
                if node in genes and tf in all_tfs and tf not in distance:
                    distance[tf] = d + 1
                    queue.append((tf, d + 1))
        else:
            if node in regulon_data:
                for tgt in regulon_data[node]:
                    if tgt in all_tfs and tgt not in distance:
                        distance[tgt] = d + 1
                        queue.append((tgt, d + 1))
    return distance


def _classify_node(node: str, target: str,
                   up_dist: Dict[str, int],
                   down_dist: Dict[str, int]) -> Tuple[str, int, Optional[int], Optional[int]]:
    """Classify a node into one of 6 categories.

    Returns: (category, primary_level, up_level, down_level)
        - 'target'           : node == target (level=0)
        - 'feedback'         : reachable both ways, up_level == down_level (true symmetric mutual regulation)
        - 'upstream'         : reachable both ways, up_level < down_level (upstream path is closer)
        - 'downstream'       : reachable both ways, down_level < up_level
        - 'upstream_only'    : reachable only from upstream
        - 'downstream_only'  : reachable only from downstream
        - 'cross_chain'      : not included in either BFS (rare; cross-chain only)
    """
    if node == target:
        return ('target', 0, 0, 0)
    u = up_dist.get(node)
    d = down_dist.get(node)
    if u is not None and d is None:
        return ('upstream_only', u, u, None)
    if u is None and d is not None:
        return ('downstream_only', d, None, d)
    if u is None and d is None:
        return ('cross_chain', 99, None, None)
    if u == d:
        return ('feedback', u, u, d)
    elif u < d:
        return ('upstream', u, u, d)
    else:
        return ('downstream', d, u, d)


# Color palette: pastel tones (target=mint, upstream=sky blue, downstream=coral, feedback=lavender)
# L1 (close) is medium intensity, L2 medium, L3+ pale — hierarchy preserved within each category
COLOR_MAP_V2 = {
    ('target', 0):           '#6EE7B7',  # mint green
    # upstream chain (closer via regulator path) - sky blue tones
    ('upstream', 1):         '#60A5FA',  # pastel blue (medium)
    ('upstream', 2):         '#93C5FD',
    ('upstream', 3):         '#DBEAFE',  # very light blue
    ('upstream_only', 1):    '#60A5FA',
    ('upstream_only', 2):    '#93C5FD',
    ('upstream_only', 3):    '#DBEAFE',
    # downstream chain (closer via target path) - coral / pink tones
    ('downstream', 1):       '#F87171',  # pastel coral
    ('downstream', 2):       '#FCA5A5',
    ('downstream', 3):       '#FECACA',  # very light pink
    ('downstream_only', 1):  '#F87171',
    ('downstream_only', 2):  '#FCA5A5',
    ('downstream_only', 3):  '#FECACA',
    # feedback (mutual via both chains, equidistant) - lavender tones
    ('feedback', 1):         '#C084FC',  # pastel lavender
    ('feedback', 2):         '#D8B4FE',
    ('feedback', 3):         '#EDE9FE',  # very light lavender
    # cross-chain only
    ('cross_chain', 99):     '#D1D5DB',  # soft gray
}

CATEGORY_LABEL = {
    'target': 'Target',
    'feedback': 'Feedback (mutual via both chains)',
    'upstream': 'Upstream (closer via regulator path)',
    'upstream_only': 'Upstream only',
    'downstream': 'Downstream (closer via target path)',
    'downstream_only': 'Downstream only',
    'cross_chain': 'Cross-chain only',
}


def _get_node_color_v2(category: str, level: int) -> str:
    """Get the color for a level, clamped to 1-3. Level 4+ uses the same pale color as 3."""
    if category == 'target':
        return COLOR_MAP_V2[('target', 0)]
    if category == 'cross_chain':
        return COLOR_MAP_V2[('cross_chain', 99)]
    eff_level = min(max(level, 1), 3)
    return COLOR_MAP_V2.get((category, eff_level), '#9CA3AF')


def _format_node_tooltip(node: str, classification: Tuple, target: str) -> str:
    """HTML string for the pyvis tooltip."""
    cat, lvl, u, d = classification
    label = CATEGORY_LABEL.get(cat, cat)
    u_str = u if u is not None else '∞'
    d_str = d if d is not None else '∞'
    return (
        f"<b>{node}</b><br>"
        f"Category: {label}<br>"
        f"Distance up: {u_str}, down: {d_str}<br>"
        f"Target: {target}"
    )


def visualize_single_distribution(data: Dict[str, Dict[str, float]], 
                                threshold: float = 0.1,
                                title: str = "Score Distribution"):
    """
    Visualize distribution of a single score type (CSI or Adjacencies)
    
    Args:
        data: Score dictionary (nested dict format)
        threshold: Threshold value to mark on the plot
        title: Title for the plot
    """
    st.subheader(title)
    
    # Collect all scores
    scores = []
    
    # Collect all TFs
    all_tfs = set(data.keys())
    
    for tf1 in all_tfs:
        for tf2 in all_tfs:
            if tf1 == tf2:
                continue
                
            score = data.get(tf1, {}).get(tf2, 0.0)
            
            if score > 0.0:  # Only consider relationships with non-zero score
                scores.append(score)
    
    if not scores:
        st.warning("No score data available for visualization.")
        return
    
    # Basic statistics
    stats_dict = {
        "Count": len(scores),
        "Mean": np.mean(scores),
        "Median": np.median(scores),
        "Min": np.min(scores),
        "Max": np.max(scores),
        "Std Dev": np.std(scores)
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        for key, value in stats_dict.items():
            if key == "Count":
                st.metric(key, f"{value}")
            else:
                st.metric(key, f"{value:.4f}")
    
    with col2:
        fig, ax = plt.subplots()
        ax.hist(scores, bins=20, edgecolor='black', alpha=0.7)
        ax.axvline(x=threshold, color='red', linestyle='--', label=f'Threshold: {threshold}')
        ax.set_xlabel(f"{title}")
        ax.set_ylabel("Frequency")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

# 1. Rank-based conversion function (applicable to any data source)
@st.cache_data
def convert_to_rank_based(edge_weights: Dict[str, Dict[str, float]], 
                         use_ties: bool = True) -> Dict[str, Dict[str, float]]:
    """
    Convert edge weight data to rank-based values

    Args:
        edge_weights: Original edge weight data (CSI or Adjacencies)
        use_ties: True to assign the same rank to identical scores, False for continuous ranks

    Returns:
        Dict[str, Dict[str, float]]: Rank-based converted edge weights
    """
    # Collect all edges and scores
    all_edges = []
    for source, targets in edge_weights.items():
        for target, score in targets.items():
            if score > 0:  # Only consider positive scores
                all_edges.append((source, target, score))
    
    if not all_edges:
        return edge_weights
    
    # Sort by score (descending)
    all_edges.sort(key=lambda x: x[2], reverse=True)
    
    # Dictionary for storing results
    ranked_weights = defaultdict(dict)
    
    if use_ties:
        # Assign the same rank to identical scores
        unique_scores = sorted(set(edge[2] for edge in all_edges), reverse=True)
        max_rank = len(unique_scores) - 1
        
        # Calculate rank per score
        score_to_rank = {score: i/max_rank if max_rank > 0 else 0.5 
                       for i, score in enumerate(unique_scores)}
        
        # Assign rank to each edge
        for source, target, score in all_edges:
            normalized_score = score_to_rank[score]
            ranked_weights[source][target] = normalized_score
    else:
        # Continuous rank
        total_edges = len(all_edges)
        
        for i, (source, target, _) in enumerate(all_edges):
            # Normalize rank to 0-1 range (highest rank=1, lowest rank=0)
            normalized_score = 1.0 - (i / (total_edges - 1) if total_edges > 1 else 0)
            ranked_weights[source][target] = normalized_score
    
    return ranked_weights

# 1. Adjacencies data loading function
@st.cache_data
def load_adjacencies_data(file) -> Dict[str, Dict[str, float]]:
    """
    Load regulatory relationships and importance scores from SCENIC adjacencies.tsv
    
    Returns:
        Dict[str, Dict[str, float]]: Dictionary with TF as key and another dictionary 
                                     with target genes and importance scores as values
    """


    # Read file contents only once
    file_content = file.getvalue()
    
    # Calculate stable hash (log output for debugging)
    content_hash = hashlib.md5(file_content).hexdigest()

    adjacencies_data = defaultdict(dict)
    content = file_content.decode('utf-8').splitlines()
    
    # Get header line to identify column indices
    header = content[0].split('\t')
    try:
        tf_idx = header.index('TF')
        target_idx = header.index('target')
        importance_idx = header.index('importance')
    except ValueError:
        # Fall back to default column positions if headers don't match
        tf_idx, target_idx, importance_idx = 0, 1, 7  # Common positions in SCENIC adjacencies files
        st.warning("Could not find expected column headers in adjacencies file. Using default positions.")
    
    for line in content[1:]:  # Skip header
        row = line.split('\t')
        if len(row) > max(tf_idx, target_idx, importance_idx):
            tf = row[tf_idx].strip()
            target = row[target_idx].strip()
            try:
                importance = float(row[importance_idx])
                adjacencies_data[tf][target] = importance
            except (ValueError, IndexError):
                continue
    
    return adjacencies_data

# 2. Importance score normalization function
@st.cache_data
def normalize_adjacency_importance(adjacencies_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Normalize adjacencies importance scores:
    1. Apply log10 transformation to handle extreme ranges
    2. Scale to 0-1 range for compatibility with thresholding
    """
    # Collect all importance scores
    all_scores = []
    for tf, targets in adjacencies_data.items():
        all_scores.extend(targets.values())
    
    if not all_scores:
        return adjacencies_data
    
    # Find minimum non-zero value
    positive_scores = [s for s in all_scores if s > 0]
    if not positive_scores:
        return adjacencies_data
    
    min_positive = min(positive_scores)
    offset = min_positive / 10  # Small offset to handle zeros
    
    # Step 1: Apply log10 transformation
    log_transformed = defaultdict(dict)
    for tf, targets in adjacencies_data.items():
        for target, score in targets.items():
            log_transformed[tf][target] = np.log10(score + offset) if score > 0 else np.log10(offset)
    
    # Collect log-transformed values
    log_values = []
    for tf, targets in log_transformed.items():
        log_values.extend(targets.values())
    
    # Step 2: Min-max normalization to 0-1 range
    min_log = min(log_values)
    max_log = max(log_values)
    range_log = max_log - min_log
    
    # Handle case where all values are identical
    if range_log == 0:
        return adjacencies_data
    
    # Normalize to 0-1 range
    normalized_data = defaultdict(dict)
    for tf, targets in log_transformed.items():
        for target, log_score in targets.items():
            normalized_score = (log_score - min_log) / range_log
            normalized_data[tf][target] = normalized_score
    
    return normalized_data


# Function supporting bidirectional filtering
def filter_sequentially(
    csi_data: Dict[str, Dict[str, float]],
    importance_data: Dict[str, Dict[str, float]],
    primary_threshold: float = 0.3,
    secondary_threshold: float = 0.1,
    primary_is_csi: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Two-step sequential filtering with configurable order
    
    Args:
        csi_data: CSI scores dictionary
        importance_data: Normalized importance scores dictionary
        primary_threshold: Threshold for primary filter
        secondary_threshold: Threshold for secondary filter
        primary_is_csi: If True, filter by CSI first, then by importance
                        If False, filter by importance first, then by CSI
    
    Returns:
        Dict[str, Dict[str, float]]: Filtered scores (uses values from the secondary filter)
    """
    filtered_data = defaultdict(dict)
    
    # Apply filters in the specified order
    if primary_is_csi:
        primary_data = csi_data
        secondary_data = importance_data
    else:
        primary_data = importance_data
        secondary_data = csi_data
    
    # Iterate through all TFs in both datasets
    all_tfs = set(list(csi_data.keys()) + list(importance_data.keys()))
    
    for tf1 in all_tfs:
        for tf2 in all_tfs:
            if tf1 == tf2:
                continue
                
            # First apply primary filter
            primary_score = primary_data.get(tf1, {}).get(tf2, 0.0)
            if primary_score >= primary_threshold:
                # Then apply secondary filter
                secondary_score = secondary_data.get(tf1, {}).get(tf2, 0.0)
                if secondary_score >= secondary_threshold:
                    # Use secondary score as the final value
                    filtered_data[tf1][tf2] = secondary_score
    
    return filtered_data

# 4. Network filtering function
def filter_network_by_weights(tf_network: nx.DiGraph, weight_threshold: float = 0.0) -> nx.DiGraph:
    """Filter network based on edge weight threshold"""
    filtered_network = nx.DiGraph()
    
    for u, v, data in tf_network.edges(data=True):
        if data['weight'] >= weight_threshold:
            filtered_network.add_edge(u, v, **data)
    
    # Remove isolated nodes
    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)

    return filtered_network

# 5. Score distribution visualization function
def visualize_score_distributions(csi_data: Dict[str, Dict[str, float]], 
                                importance_data: Dict[str, Dict[str, float]],
                                csi_threshold: float = 0.3,
                                importance_threshold: float = 0.1):
    """
    Visualize the distributions of CSI and normalized importance scores
    
    Args:
        csi_data: CSI scores dictionary
        importance_data: Normalized importance scores dictionary
        csi_threshold: Current CSI threshold for reference
        importance_threshold: Current importance threshold for reference
    """
    st.subheader("CSI and Importance Score Distributions")
    
    # Collect all scores
    csi_scores = []
    importance_scores = []
    
    # Pairs of scores for scatter plot
    paired_scores = []
    
    # Collect all TFs
    all_tfs = set(list(csi_data.keys()) + list(importance_data.keys()))
    
    for tf1 in all_tfs:
        for tf2 in all_tfs:
            if tf1 == tf2:
                continue
                
            csi_score = csi_data.get(tf1, {}).get(tf2, 0.0)
            imp_score = importance_data.get(tf1, {}).get(tf2, 0.0)
            
            if csi_score > 0.0:  # Only consider relationships with non-zero CSI
                csi_scores.append(csi_score)
                
            if imp_score > 0.0:  # Only consider relationships with non-zero importance
                importance_scores.append(imp_score)
                
            # If both scores exist, add to paired data
            if csi_score > 0.0 and imp_score > 0.0:
                paired_scores.append((csi_score, imp_score))
    
    # Skip if no scores found
    if not csi_scores and not importance_scores:
        st.warning("No score data available for visualization.")
        return
    
    # Basic statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### CSI Score Statistics")
        if csi_scores:
            stats_dict = {
                "Count": len(csi_scores),
                "Mean": np.mean(csi_scores),
                "Median": np.median(csi_scores),
                "Min": np.min(csi_scores),
                "Max": np.max(csi_scores),
                "Std Dev": np.std(csi_scores)
            }
            
            for key, value in stats_dict.items():
                if key == "Count":
                    st.metric(key, f"{value}")
                else:
                    st.metric(key, f"{value:.4f}")
        else:
            st.write("No CSI scores available.")
    
    with col2:
        st.write("### Normalized Importance Score Statistics")
        if importance_scores:
            stats_dict = {
                "Count": len(importance_scores),
                "Mean": np.mean(importance_scores),
                "Median": np.median(importance_scores),
                "Min": np.min(importance_scores),
                "Max": np.max(importance_scores),
                "Std Dev": np.std(importance_scores)
            }
            
            for key, value in stats_dict.items():
                if key == "Count":
                    st.metric(key, f"{value}")
                else:
                    st.metric(key, f"{value:.4f}")
        else:
            st.write("No importance scores available.")
    
    # Distribution plots
    st.write("### Score Distributions")
    col1, col2 = st.columns(2)
    
    with col1:
        if csi_scores:
            fig, ax = plt.subplots()
            ax.hist(csi_scores, bins=20, edgecolor='black', alpha=0.7)
            ax.axvline(x=csi_threshold, color='red', linestyle='--', label=f'Threshold: {csi_threshold}')
            ax.set_xlabel("CSI Score")
            ax.set_ylabel("Frequency")
            ax.set_title("Distribution of CSI Scores")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
    
    with col2:
        if importance_scores:
            fig, ax = plt.subplots()
            ax.hist(importance_scores, bins=20, edgecolor='black', alpha=0.7)
            ax.axvline(x=importance_threshold, color='red', linestyle='--', label=f'Threshold: {importance_threshold}')
            ax.set_xlabel("Normalized Importance Score")
            ax.set_ylabel("Frequency")
            ax.set_title("Distribution of Normalized Importance Scores")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
    
    # Scatter plot of paired scores
    if paired_scores:
        st.write("### Relationship between CSI and Importance Scores")
        
        # Convert to numpy array for easier handling
        paired_array = np.array(paired_scores)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(paired_array[:, 0], paired_array[:, 1], alpha=0.3, s=5)
        
        # Draw quadrant lines for thresholds
        ax.axvline(x=csi_threshold, color='red', linestyle='--', alpha=0.7, label=f'CSI Threshold: {csi_threshold}')
        ax.axhline(y=importance_threshold, color='blue', linestyle='--', alpha=0.7, label=f'Importance Threshold: {importance_threshold}')
        
        # Label the quadrants
        ax.text(0.99, 0.99, "High CSI, High Importance", ha='right', va='top', transform=ax.transAxes, fontsize=10)
        ax.text(0.01, 0.99, "Low CSI, High Importance", ha='left', va='top', transform=ax.transAxes, fontsize=10)
        ax.text(0.99, 0.01, "High CSI, Low Importance", ha='right', va='bottom', transform=ax.transAxes, fontsize=10)
        ax.text(0.01, 0.01, "Low CSI, Low Importance", ha='left', va='bottom', transform=ax.transAxes, fontsize=10)
        
        # Calculate counts in each quadrant
        q1 = sum(1 for x, y in paired_scores if x >= csi_threshold and y >= importance_threshold)
        q2 = sum(1 for x, y in paired_scores if x < csi_threshold and y >= importance_threshold)
        q3 = sum(1 for x, y in paired_scores if x >= csi_threshold and y < importance_threshold)
        q4 = sum(1 for x, y in paired_scores if x < csi_threshold and y < importance_threshold)
        
        # Calculate percentages
        total = len(paired_scores)
        q1_pct = q1 / total * 100
        q2_pct = q2 / total * 100
        q3_pct = q3 / total * 100
        q4_pct = q4 / total * 100
        
        # Add count annotations to quadrants
        ax.text(0.99, 0.93, f"{q1} pairs ({q1_pct:.1f}%)", ha='right', transform=ax.transAxes, fontsize=9)
        ax.text(0.01, 0.93, f"{q2} pairs ({q2_pct:.1f}%)", ha='left', transform=ax.transAxes, fontsize=9)
        ax.text(0.99, 0.07, f"{q3} pairs ({q3_pct:.1f}%)", ha='right', transform=ax.transAxes, fontsize=9)
        ax.text(0.01, 0.07, f"{q4} pairs ({q4_pct:.1f}%)", ha='left', transform=ax.transAxes, fontsize=9)
        
        ax.set_xlabel("CSI Score")
        ax.set_ylabel("Normalized Importance Score")
        ax.set_title("CSI vs Normalized Importance Scores")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)
        plt.close(fig)
        
        # Calculate correlation
        if len(paired_scores) > 1:
            correlation = np.corrcoef(paired_array[:, 0], paired_array[:, 1])[0, 1]
            st.info(f"Correlation between CSI and Importance scores: {correlation:.4f}")
    
    st.markdown("---")

def extend_network_with_ppi(
    tf_network: nx.DiGraph, 
    target_gene: str, 
    regulon_data: Dict[str, Set[str]], 
    string_data: Dict[str, Dict[str, float]],
    ppi_score_threshold: float = 0.4
) -> Tuple[nx.DiGraph, List[Tuple[str, str]], List[str]]:
    extended_network = tf_network.copy()
    added_edges = []
    ppi_tfs = []

    # Step 1: Get existing nodes in the network
    existing_nodes = set(extended_network.nodes())
  #  st.write(f"\n### Step 1: Current network nodes")
  #  st.write(f"Number of nodes in network: {len(existing_nodes)}")
    
    # Step 2: Identify only transcription factors among direct targets of the target gene
    target_direct_tfs = set()
    if target_gene in regulon_data:
        target_regulon = regulon_data[target_gene]
        target_direct_tfs = {gene for gene in target_regulon 
                           if gene in regulon_data and gene != target_gene}
    
  #  st.write(f"\n### Step 2: Direct target TFs of {target_gene}")
  #  st.write(f"Number of direct target TFs: {len(target_direct_tfs)}")
  #  st.write("Direct target TFs:", sorted(list(target_direct_tfs)))
    
    # Step 3: Select PPI partners based on selection criteria
    ppi_candidates = []
    for tf in regulon_data.keys():  # Check all transcription factors
        # Criterion 1: Not already in the existing network
        if tf in existing_nodes:
            continue
        
        # Criterion 2: Has PPI interaction with the target gene
        if (tf not in string_data or 
            target_gene not in string_data[tf] or 
            string_data[tf][target_gene] < ppi_score_threshold):
            continue
        
        # Criterion 3: Regulates direct target TFs of the target gene
        tf_targets = regulon_data[tf]
        shared_tf_targets = target_direct_tfs & tf_targets
        
        if shared_tf_targets:
            ppi_candidates.append({
                'tf': tf,
                'ppi_score': string_data[tf][target_gene],
                'controlled_tfs': shared_tf_targets
            })

    
    # Step 4: Extend the network
    for candidate in ppi_candidates:
        ppi_tf = candidate['tf']
        ppi_score = candidate['ppi_score']
        controlled_tfs = candidate['controlled_tfs']
        
        # Add PPI node
        extended_network.add_node(ppi_tf)
        ppi_tfs.append(ppi_tf)
        
        # 1. PPI interaction with target_gene (undirected edge)
        extended_network.add_edge(target_gene, ppi_tf, weight=ppi_score, type='ppi')
        added_edges.append((target_gene, ppi_tf))

        for target_tf in controlled_tfs:
            if target_tf in extended_network:
                extended_network.add_edge(ppi_tf, target_tf, weight=ppi_score, type='regulation')
                added_edges.append((ppi_tf, target_tf))
    st.markdown("---")
    st.write("### Network Extension Summary")
    # Display results
    if ppi_tfs:
        st.write(f"Added {len(ppi_tfs)} PPI transcription factors")
        st.write(f"Added {len(added_edges)} new edges")
        
        edges_df = pd.DataFrame(added_edges, columns=['Source', 'Target'])
        edges_df['Type'] = ['PPI' if extended_network[s][t]['type'] == 'ppi' else 'Regulation'
                           for s, t in added_edges]
        edges_df['Weight'] = [extended_network[s][t]['weight'] for s, t in added_edges]
        
        st.write("\n**Added Edges Details:**")
        st.dataframe(edges_df)
    else:
        st.markdown("### No PPI TF are found.")
    
    return extended_network, added_edges, ppi_tfs


def cleanup_network(network: nx.DiGraph, target_gene: str) -> Tuple[nx.DiGraph, List[Tuple[str, str]]]:
    """
    Clean up the network considering relevance to the target gene

    Path conditions:
    1. Nodes on the path reaching the target gene (upstream)
    2. Nodes reachable from the target gene (downstream)
        - Direct downstream
        - Also includes downstream of upstream regulators

    Example: target gene -> A -> B -> C
                                 B -> D
    A, B, C, D are all retained (D is under target gene's control via B)
    """
    cleaned_network = network.copy()
    nodes_to_keep = {target_gene}
    
    # 1. Add nodes on the path to the target gene (upstream)
    for node in network.nodes():
        if node != target_gene:
            try:
                path = nx.shortest_path(network, node, target_gene)
                nodes_to_keep.update(path)
            except nx.NetworkXNoPath:
                continue
    
    # 2. Add nodes under the control of the target gene
    upstream_nodes = nodes_to_keep.copy()  # Nodes with paths to the target gene

    # Add all downstream nodes of each upstream node
    for node in upstream_nodes:
        try:
            descendants = nx.descendants(network, node)
            nodes_to_keep.update(descendants)
        except nx.NetworkXError:
            continue
    
    # Identify nodes to remove
    nodes_to_remove = set(network.nodes()) - nodes_to_keep
    
    # Record edges to be excluded
    removed_edges = []
    for u, v in network.edges():
        if u in nodes_to_remove or v in nodes_to_remove:
            removed_edges.append((u, v))
    
    # Remove nodes
    cleaned_network.remove_nodes_from(nodes_to_remove)
    
    if removed_edges:
        st.markdown("### Removing disconnected subnetworks:")
        st.write(f"Nodes removed: {len(nodes_to_remove)}")
        st.write(f"Edges removed: {len(removed_edges)}")
        
        removed_df = pd.DataFrame(removed_edges, columns=['Source', 'Target'])
        with st.expander("View removed disconnected edges", expanded=False):
            st.write("Edges in disconnected subnetworks:")
            st.dataframe(removed_df)
            
            csv = removed_df.to_csv(index=False)
            st.download_button(
                "Download removed edges as CSV",
                csv,
                "disconnected_edges.csv",
                "text/csv",
                key='download-disconnected-edges'
            )
    
    return cleaned_network, removed_edges

def get_string_interactions(
    proteins: List[str], 
    species: Optional[str] = None,
    score_threshold: float = 0.4
) -> Dict[str, Dict[str, float]]:
    """Fetch PPI data from STRING-db (case-insensitive exact matching)"""
    # Determine species (infer from upper/lowercase pattern if not provided)
    if not species:
        is_mostly_uppercase = all(p.isupper() for p in proteins)
        species = "9606" if is_mostly_uppercase else "10090"  # Human/Mouse
    
    # Species name conversion
    species_map = {
        "human": "9606", 
        "mouse": "10090",
        "9606": "9606", 
        "10090": "10090"
    }
    species_id = species_map.get(species, "9606")  # Default is human
    
    # Display species information
    st.markdown("#### Searching TFs that interacts with the target gene and controls the targets of the target gene.")
    species_name = "Human" if species_id == "9606" else "Mouse"
    st.write(f"Fetching {species_name} protein interaction data from STRING-db")
    
    # Normalize symbols ignoring case
    normalized_proteins = [p.strip().upper() for p in proteins]
 #   st.write(f"Protein names: {normalized_proteins}")
    
    base_url = "https://string-db.org/api"
    output_format = "tsv-no-header"
    method = "network"
    
    params = {
        "identifiers": "%0d".join(normalized_proteins),
        "species": species_id,
        "required_score": int(score_threshold * 1000),
        "network_type": "physical",
        "caller_identity": "your_app_name"
    }
    
    try:
        api_url = f"{base_url}/{output_format}/{method}"
        
        response = requests.post(api_url, data=params)
        response.raise_for_status()
        
        # Parse response
        interactions = defaultdict(dict)
        processed_lines = 0
        found_interactions = 0
        
        # Record all interactions
        all_interactions = []
        
        for line in response.text.strip().split("\n"):
            if line:
                parts = line.split()
                if len(parts) >= 13:
                    try:
                        protein1, protein2 = parts[2], parts[3]
                        combined_score = float(parts[12])
                        all_interactions.append((protein1, protein2, combined_score))
                        processed_lines += 1
                    except (ValueError, IndexError):
                        continue
        
        # Debug information
    #    st.write(f"Processed {processed_lines} interactions from STRING-db")
    #    st.write("Raw interactions:")
    #    for interaction in all_interactions[:10]:  # Display first 10
    #        st.write(f"{interaction[0]} - {interaction[1]}: {interaction[2]}")
        
        # Add interactions
        for protein1, protein2, score in all_interactions:
            # Case-insensitive exact match check against input protein list
            if (protein1.upper() in normalized_proteins and 
                protein2.upper() in normalized_proteins):
                
                # Preserve original case
                orig_p1 = next(p for p in proteins if p.upper() == protein1.upper())
                orig_p2 = next(p for p in proteins if p.upper() == protein2.upper())
                
                interactions[orig_p1][orig_p2] = score
                interactions[orig_p2][orig_p1] = score  # Add bidirectional interaction
                found_interactions += 1
        
        st.write(f"Found {found_interactions} relevant interactions between input proteins")
        
        if not interactions:
            st.warning(f"No {species_name} protein interactions found in STRING-db for the input proteins.")
        else:
            # Display examples of found interactions
            st.write("Example interactions:")
            example_interactions = list(interactions.items())[:3]
            for protein1, partners in example_interactions:
                for protein2, score in list(partners.items())[:2]:
                    st.write(f"{protein1} - {protein2}: {score:.3f}")
        
        return dict(interactions)
        
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching {species_name} STRING-db data: {str(e)}")
        return {}
    except Exception as e:
        st.error(f"Unexpected error processing {species_name} STRING-db data: {str(e)}")
        return {}

def convert_to_string_symbols(proteins: List[str], species: str = "9606") -> Dict[str, str]:
    """
    Convert gene symbols to STRING-db format
    """
    # Symbol normalization
    symbol_map = {}
    for protein in proteins:
        # Basic cleaning (uppercase conversion as needed)
        cleaned = protein.strip()
        symbol_map[protein] = cleaned
    
    return symbol_map

def add_string_db_options(st, species: str) -> Dict:
    """Add STRING-db related options to the UI"""
    st.subheader("STRING-db Integration")
    
    with st.expander("STRING-db Settings", expanded=False):
        # Enable STRING-db filtering
        enable_string = st.checkbox(
            "Enable STRING-db Filtering",
            help="Filter network edges based on STRING protein-protein interactions"
        )
        
        if enable_string:
            # Score threshold setting
            score_threshold = st.slider(
                "Minimum STRING interaction score",
                min_value=0.0,
                max_value=1.0,
                value=0.4,
                step=0.1,
                help="Filter interactions based on STRING combined score"
            )
            
            # Display species
            species_id = "9606" if species == "human" else "10090"
            st.info(f"Using STRING-db data for {species.capitalize()} (Taxonomy ID: {species_id})")
            
            return {
                "enable": enable_string,
                "score_threshold": score_threshold,
                "species_id": species_id
            }
    
    return {
        "enable": False,
        "score_threshold": 0.4,
        "species_id": "9606"
    }


def filter_network_by_string(
    tf_network: nx.DiGraph,
    string_data: Dict[str, Dict[str, float]],
    score_threshold: float = 0.0
) -> Tuple[nx.DiGraph, List[Tuple[str, str]]]:
    """Filter network based on STRING-db data (excluding PPI edges)"""
    filtered_network = nx.DiGraph()
    filtered_network.add_nodes_from(tf_network.nodes())
    
    # Network information
    st.write(f"Original network:")
    st.write(f"Nodes: {tf_network.number_of_nodes()}")
    st.write(f"Edges: {tf_network.number_of_edges()}")
    
    # Display original edges and interaction information
    original_edges = list(tf_network.edges(data=True))
    kept_edges = []
    removed_edges = []
    
    for source, target, data in original_edges:
        # Skip PPI edges and keep them as-is
        if data.get('type') == 'ppi':
            filtered_network.add_edge(source, target, **data)
            kept_edges.append((source, target))
            continue
            
        # Check interaction in STRING-db
        score = None
        if source in string_data and target in string_data[source]:
            score = string_data[source][target]
        elif target in string_data and source in string_data[target]:
            score = string_data[target][source]
        
        if score is not None and score >= score_threshold:
            filtered_network.add_edge(source, target, **data)
            kept_edges.append((source, target))
        else:
            removed_edges.append((source, target))
    
    # Remove isolated nodes
    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)
    
    # Summary of results
    st.write("\nFiltering Results:")
    st.write(f"Edges in filtered network: {filtered_network.number_of_edges()}")
    st.write(f"Edges removed: {len(removed_edges)}")
    st.write(f"Nodes in filtered network: {filtered_network.number_of_nodes()}")
    st.write(f"Nodes removed: {len(isolated_nodes)}")
        
    return filtered_network, removed_edges

def show_string_db_stats(st, original_network, filtered_network, removed_edges, string_data):
    """
    Display STRING-db filtering statistics

    Args:
        st: Streamlit instance
        original_network: Original network
        filtered_network: Network after filtering
        removed_edges: List of removed edges
        string_data: STRING-db interaction data
    """
    st.subheader("STRING-db Filtering Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Original Edges", original_network.number_of_edges())
    
    with col2:
        st.metric("Filtered Edges", filtered_network.number_of_edges())
    
    with col3:
        st.metric("Removed Edges", len(removed_edges))
    
    if removed_edges:
        with st.expander("View Removed Edges", expanded=False):
            removed_df = pd.DataFrame(removed_edges, columns=['Source', 'Target'])
            st.dataframe(removed_df)
            
            # Add CSV download button
            csv = removed_df.to_csv(index=False)
            st.download_button(
                "Download removed edges as CSV",
                csv,
                "string_db_removed_edges.csv",
                "text/csv",
                key='download-string-removed-edges'
            )

    # STRING-db interaction statistics
    if string_data:
        st.subheader("STRING-db Interaction Statistics")
        
        # Collect interaction scores
        scores = []
        for protein1, interactions in string_data.items():
            scores.extend(interactions.values())
        
        if scores:
            stats_dict = {
                "Mean Score": np.mean(scores),
                "Median Score": np.median(scores),
                "Min Score": np.min(scores),
                "Max Score": np.max(scores),
                "Std Dev": np.std(scores)
            }
            
            col1, col2 = st.columns(2)
            
            # Display statistics
            with col1:
                for key, value in stats_dict.items():
                    st.metric(key, f"{value:.3f}")
            
            # Score distribution histogram
            with col2:
                fig, ax = plt.subplots()
                ax.hist(scores, bins=20, edgecolor='black')
                ax.set_xlabel("STRING Interaction Score")
                ax.set_ylabel("Frequency")
                ax.set_title("Distribution of STRING Interaction Scores")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()


@st.cache_data
def load_trrust_data(species: str) -> Dict[str, List[Tuple[str, str, str]]]:
    """Load TRRUST data

    Args:
        species: 'mouse' or 'human'

    Returns:
        Dict[str, List[Tuple[str, str, str]]]: Dictionary with transcription factor as key,
        and list of (target gene, interaction type, PMID) as values
    """
    trrust_data = defaultdict(list)
    
    # Determine file path
    if species == 'mouse':
        filepath = 'db/TRRUST/trrust_rawdata.mouse.tsv'
    elif species == 'human':
        filepath = 'db/TRRUST/trrust_rawdata.human.tsv'
    else:
        st.warning("Invalid species. Choose 'mouse' or 'human'.")
        return trrust_data
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                # Remove newline characters and extra whitespace
                line = line.strip()
                if not line:  # Skip empty lines
                    continue
                
                parts = line.split('\t')
                if len(parts) < 4:  # Skip incomplete lines
                    continue
                
                tf, target, interaction_type, pmid = parts
                trrust_data[tf].append((target, interaction_type, pmid))
        
        # Debug output
        st.write(f"TRRUST data loaded. Total TFs: {len(trrust_data)}")
    except FileNotFoundError:
        st.error(f"TRRUST data file not found: {filepath}")
    except Exception as e:
        st.error(f"Error reading TRRUST data: {e}")
    
    return trrust_data

def add_trrust_options(st, species="human"):
    """Add TRRUST related options to the UI"""
    st.subheader("TRRUST Database Integration")
    
    with st.expander("TRRUST Settings", expanded=False):
        # Enable TRRUST filtering
        enable_trrust = st.checkbox(
            "Enable TRRUST Filtering", 
            help="Filter network edges based on TRRUST interaction data"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Select interaction types
            interaction_types = st.multiselect(
                "Select Interaction Types",
                options=["Activation", "Repression", "Unknown"],
                default=["Activation", "Repression", "Unknown"],
                help="Choose interaction types to include"
            )
        
        with col2:
            # Set minimum PMID count
            min_pmid_count = st.slider(
                "Minimum PMID Count",
                min_value=1,
                max_value=10,
                value=1,
                help="Minimum number of unique publications supporting the interaction"
            )
        
            # Display species
            st.info(f"Using {species.capitalize()} TRRUST data")
            
            return {
                "enable": enable_trrust,
                "interaction_types": interaction_types,
                "min_pmid_count": min_pmid_count
            }
        
    return {
        "enable": False,
        "interaction_types": [],
        "min_pmid_count": 1
    }



def filter_network_by_trrust(
    tf_network: nx.DiGraph, 
    trrust_data: Dict[str, List[Tuple[str, str, str]]],
    interaction_types: List[str],
    min_pmid_count: int
) -> Tuple[nx.DiGraph, List[Tuple[str, str]], List[Dict]]:
    """Filter network based on TRRUST data (excluding PPI edges)"""
    filtered_network = tf_network.copy()
    removed_edges = []
    trrust_edge_details = []  # List to store TRRUST data edge details
    
    for source, target in list(tf_network.edges()):
        # Skip PPI edges
        if tf_network[source][target].get('type') == 'ppi':
            continue
            
        # Check both upper and lowercase to handle case differences
        source_variations = [source, source.lower(), source.upper(), 
                             source.capitalize(), source.title()]
        target_variations = [target, target.lower(), target.upper(), 
                             target.capitalize(), target.title()]
        
        # Search for interactions in any case variation
        trrust_interactions = []
        for src_var in source_variations:
            if src_var in trrust_data:
                trrust_interactions.extend([
                    (t, it, pmid) for (t, it, pmid) in trrust_data[src_var] 
                    if t in target_variations
                ])
        
        if trrust_interactions:
            # Check if selected interaction types and minimum PMID count are met
            valid_interactions = [
                (t, it, pmid) for (t, it, pmid) in trrust_interactions
                if it in interaction_types
            ]
            
            if valid_interactions:
                # Calculate the number of unique PMIDs
                unique_pmids = set()
                for _, _, pmid_str in valid_interactions:
                    pmids = pmid_str.split(';')
                    unique_pmids.update(pmids)
                
                # If the number of PMIDs meets the minimum requirement
                if len(unique_pmids) >= min_pmid_count:
                    # Save edge detail information
                    edge_detail = {
                        'source': source,
                        'target': target,
                        'interactions': valid_interactions,
                        'unique_pmids': list(unique_pmids),
                        'pmid_count': len(unique_pmids)
                    }
                    trrust_edge_details.append(edge_detail)
                else:
                    filtered_network.remove_edge(source, target)
                    removed_edges.append((source, target))
            else:
                filtered_network.remove_edge(source, target)
                removed_edges.append((source, target))
        else:
            filtered_network.remove_edge(source, target)
            removed_edges.append((source, target))
    
    # Remove isolated nodes
    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)
    
    return filtered_network, removed_edges

def show_trrust_stats(st, original_network, filtered_network, removed_edges, trrust_data):
    """Display TRRUST filtering statistics"""
    st.subheader("TRRUST Filtering Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Original Edges", original_network.number_of_edges())
        
    with col2:
        st.metric("Filtered Edges", filtered_network.number_of_edges())
        
    with col3:
        st.metric("Removed Edges", len(removed_edges))
    
    if removed_edges:
        with st.expander("View Removed Edges", expanded=False):
            removed_df = pd.DataFrame(removed_edges, columns=['Source', 'Target'])
            st.dataframe(removed_df)
            
            # Add CSV download button
            csv = removed_df.to_csv(index=False)
            st.download_button(
                "Download removed edges as CSV",
                csv,
                "trrust_removed_edges.csv",
                "text/csv",
                key='download-trrust-removed-edges'
            )
def format_tf_name_for_chip_atlas(tf_name: str, species: str) -> str:
    """Format TF name for ChIP-Atlas

    Args:
        tf_name: Original TF name
        species: Species ("human" or "mouse")

    Returns:
        str: Formatted TF name
    """
    # For mouse, capitalize the first letter and lowercase the rest
    if species == "mouse":
        if tf_name.startswith("Zfp") or tf_name.startswith("ZFP"):
            # Special handling for Zfp
            return f"{tf_name[0].upper()}{tf_name[1:].lower()}"
        return f"{tf_name[0].upper()}{tf_name[1:].lower()}"
    
    # For human, convert to all uppercase
    return tf_name.upper()

def get_chip_atlas_data(tf: str, species: str = "mouse", distance: int = 1000) -> pd.DataFrame:
    """Fetch ChIP-Atlas data. Prioritize local file; download from API if not available"""
    
    genome = "hg38" if species == "human" else "mm10"
    distance_kb = distance // 1000
    
    # Build local file path
    local_dir = f"db/ChIP-Atlas/{genome}/{distance_kb}kb"
    local_file = f"{local_dir}/{tf}.{distance_kb}.tsv"
    
    try:
        # First check local file
        if os.path.exists(local_file):
            try:
                df = pd.read_csv(local_file, sep='\t')
               # st.write(f"Using local ChIP-Atlas data for {tf}")
                
                # Standardize column names
                column_mapping = {
                    'Gene ID': 'gene_id',
                    'Gene Symbol': 'target_gene',
                    'Distance': 'distance',
                    'Average': 'binding_score'
                }
                df = df.rename(columns=column_mapping)
                
                return df
            
            except pd.errors.EmptyDataError:
                st.warning(f"Local file for {tf} is empty, trying ChIP-Atlas API")
            except Exception as e:
                st.warning(f"Error reading local file for {tf}: {str(e)}, trying ChIP-Atlas API")
        
        # Fetch from API if local file is not available
        url = f"https://chip-atlas.dbcls.jp/data/{genome}/target/{tf}.{distance_kb}.tsv"
        response = requests.get(url)
        response.raise_for_status()
        
        if response.text:
            # Create directory if it does not exist
            os.makedirs(local_dir, exist_ok=True)
            
            # Save data
            with open(local_file, 'w', encoding='utf-8') as f:
                f.write(response.text)
                
            # Convert data to DataFrame
            df = pd.read_csv(StringIO(response.text), sep='\t')
            
            # Standardize column names
            column_mapping = {
                'Gene ID': 'gene_id',
                'Gene Symbol': 'target_gene',
                'Distance': 'distance',
                'Average': 'binding_score'
            }
            df = df.rename(columns=column_mapping)
            
           # st.write(f"Downloaded and saved ChIP-Atlas data for {tf}")
            return df
        else:
            st.warning(f"No data found for {tf}")
            return pd.DataFrame()
            
    except requests.exceptions.RequestException as e:
        st.warning(f"Error retrieving data for {tf}: {str(e)}")
        return pd.DataFrame(['No data'])
    except pd.errors.EmptyDataError:
        st.warning(f"No data in response for {tf}")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Unexpected error for {tf}: {str(e)}")
        return pd.DataFrame()


def filter_network_by_chip_atlas(
    tf_network: nx.DiGraph, 
    chip_data: Dict[str, pd.DataFrame], 
    min_score: float = 0
) -> Tuple[nx.DiGraph, List[Tuple[str, str]]]:
    """Filter network based on ChIP-Atlas data (excluding PPI edges)"""
    filtered_network = tf_network.copy()
    removed_edges = []
    
    for source, target in list(tf_network.edges()):
        # Skip PPI edges
        if tf_network[source][target].get('type') == 'ppi':
            continue
            
        if source in chip_data:
            df = chip_data[source]
            if not df.empty:
                # Check if column name exists
                if 'Target_genes' not in df.columns:
                    st.warning(f"Missing 'Target_genes' column in data for {source}")
                    st.write("Available columns:", df.columns.tolist())
                    continue
                    
                if target in df['Target_genes'].values:
                    score = df[df['Target_genes'] == target].iloc[0,1]
                    if score < min_score:
                        filtered_network.remove_edge(source, target)
                        removed_edges.append((source, target))
                else:
                    filtered_network.remove_edge(source, target)
                    removed_edges.append((source, target))
    
    # Remove isolated nodes
    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)
    
    return filtered_network, removed_edges

def get_network_chip_data(network_tfs: List[str], species: str = "mouse", 
                         distance: int = 1000) -> Dict[str, pd.DataFrame]:
    """Fetch ChIP-Atlas data for all TFs in the network"""
    chip_data = {}
    
    progress_text = st.empty()
    progress_bar = st.progress(0)

    No_TF = []
    
    for i, tf in enumerate(network_tfs):
        progress_text.write(f"Fetching data for {tf} ({i+1}/{len(network_tfs)})")
        
        df = get_chip_atlas_data(tf, species, distance)
        if not df.empty:
            if df.iloc[0,0] == "No data":
                No_TF.append(tf)
            else:
                chip_data[tf] = df
            
        progress_bar.progress((i + 1) / len(network_tfs))
        time.sleep(1)  # Consider API rate limiting
    
    progress_text.empty()
    progress_bar.empty()
    
    if len(No_TF) > 0:
        st.markdown(f"##### No data available in ChIp-Atlas for { ', '.join(No_TF)}")
    return chip_data


def get_edge_chip_scores(tf_network: nx.DiGraph, 
                        chip_data: Dict[str, pd.DataFrame]) -> Dict[Tuple[str, str], float]:
    """Get ChIP-Atlas scores for each edge in the network"""
    edge_scores = {}
    
    for source, target in tf_network.edges():
        if source in chip_data:
            df = chip_data[source]
            if not df.empty and target in df['target_gene'].values:
                score = df[df['target_gene'] == target]['binding_score'].iloc[0]
                edge_scores[(source, target)] = score
            else:
                edge_scores[(source, target)] = 0.0
    
    return edge_scores

def determine_species(regulon_file) -> str:
    """Determine species from regulon file contents"""
    content = regulon_file.getvalue().decode('utf-8').splitlines()
    
    is_mostly_uppercase = all(
        len(line.split('\t')[0].split('(')[0].strip()) > 0 and 
        line.split('\t')[0].split('(')[0].strip().isupper() 
        for line in content[1:] if len(line.split('\t')) >= 2
    )
    
    return "human" if is_mostly_uppercase else "mouse"


def add_chip_atlas_options(st, species="human"):
    """Add ChIP-Atlas related options to the UI"""
    st.subheader("ChIP-Atlas Integration")
    
    with st.expander("ChIP-Atlas Settings", expanded=False):
        # Enable ChIP-Atlas filtering
        enable_chip_atlas = st.checkbox(
            "Enable ChIP-Atlas Filtering", 
            help="Filter network edges based on ChIP-Atlas binding data"
        )
        

        col1, col2 = st.columns(2)
        
        with col1:
            # Select distance from TSS
            tss_distance = st.selectbox(
                "Distance from TSS",
                options=[1000, 5000, 10000],
                format_func=lambda x: f"± {x//1000} kb",
                help="Select the distance from Transcription Start Site",
                index=1
            )
            
        with col2:
            # Set minimum binding score
            min_binding_score = st.slider(
                "Minimum Average Binding Score",
                min_value=0,
                max_value=1000,
                value=20,
                step=1,
                help="Filter edges based on ChIP-Atlas binding score. -10*Log10[MACS2 Q-value]. -10*log10(0.05) ≈ 13, q=0.01 -> 20)."
            )
            
            # Display species
            st.info(f"Using {species.capitalize()} genome ({('hg38' if species == 'human' else 'mm10')})")
            
            return {
                "enable": enable_chip_atlas,
                "distance": tss_distance,
                "min_score": min_binding_score
            }
        
    return {
        "enable": False,
        "distance": 5000,
        "min_score": 50
    }

def show_chip_atlas_stats(st, original_network, filtered_network, removed_edges, chip_data):
    """Display ChIP-Atlas filtering statistics"""
    st.subheader("ChIP-Atlas Filtering Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Original Edges", original_network.number_of_edges())
        
    with col2:
        st.metric("Filtered Edges", filtered_network.number_of_edges())
        
    with col3:
        st.metric("Removed Edges", len(removed_edges))
    
    if removed_edges:
        with st.expander("View Removed Edges", expanded=False):
            removed_df = pd.DataFrame(removed_edges, columns=['Source', 'Target'])
            st.dataframe(removed_df)
            
            # Add CSV download button
            csv = removed_df.to_csv(index=False)
            st.download_button(
                "Download removed edges as CSV",
                csv,
                "removed_edges.csv",
                "text/csv",
                key='download-removed-edges'
            )




# ===========================================================================
# UniBind integration (parallel to ChIP-Atlas; high-confidence direct TF-DNA)
# ---------------------------------------------------------------------------
# UniBind TF->target tables were precomputed (scripts/build_unibind_target_db.py)
# by mapping robust/permissive TFBS BEDs to genes via promoter overlap (TSS +/-
# N kb), the same proximal scheme as ChIP-Atlas. Layout:
#   db/UniBind{,_permissive}/{mm10,hg38}/{1,5,10}kb/{TF}.{kb}.tsv  (Target_genes, score)
# score = number of supporting UniBind experiments (a support count, so it uses
# its OWN threshold, NOT the ChIP-Atlas MACS2 scale).
#
# mouse and human are independent sub-sources; cross-species use is enabled by
# ortholog conversion (data/{mouse2human,human2mouse}.dic). Enabled sub-sources
# are combined with AND (intersection) / OR (union); the whole UniBind block is
# applied sequentially after ChIP-Atlas (= independent of it).
# ===========================================================================

_UNIBIND_GENOME = {"mouse": "mm10", "human": "hg38"}
_UNIBIND_COLLECTION_DIR = {"robust": "db/UniBind", "permissive": "db/UniBind_permissive"}


@st.cache_data
def load_ortholog_map(direction: str) -> dict:
    """Load a pickled ortholog map. direction: 'mouse2human' or 'human2mouse'.

    Returns {symbol: [orthologs...]} (values normalised to lists)."""
    import pickle
    path = f"data/{direction}.dic"
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        raw = pickle.load(f)
    return {k: list(v) for k, v in raw.items()}


def _convert_symbols(names, src_species: str, dst_species: str):
    """Convert a list of gene symbols between mouse/human via ortholog maps.

    Returns a list (possibly empty / many-to-many expanded). Identity if same."""
    if src_species == dst_species:
        return list(names)
    direction = "mouse2human" if src_species == "mouse" else "human2mouse"
    omap = load_ortholog_map(direction)
    out = []
    for n in names:
        out.extend(omap.get(n, []))
    return out


@st.cache_data
def get_unibind_tf_table(tf: str, collection: str, genome: str, window_kb: int) -> set:
    """Return the set of target genes (score >= 1) for one TF from a UniBind
    source as a dict mapping target -> score. Empty dict if absent."""
    base = _UNIBIND_COLLECTION_DIR.get(collection)
    if not base:
        return {}
    path = f"{base}/{genome}/{window_kb}kb/{tf.upper()}.{window_kb}.tsv"
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, sep="\t")
        if df.empty or "Target_genes" not in df.columns:
            return {}
        return dict(zip(df["Target_genes"].astype(str), df["score"].astype(float)))
    except Exception:
        return {}


def _unibind_edge_supported(source_tf, target, sub_source, species, min_support) -> bool:
    """Is edge (source_tf -> target) supported by one UniBind sub-source?

    sub_source = (collection, genome). Handles cross-species ortholog mapping."""
    collection, genome = sub_source
    src_species = "mouse" if genome == "mm10" else "human"

    # Convert TF + target names from network species to the sub-source species
    tf_candidates = _convert_symbols([source_tf], species, src_species)
    target_candidates = set(_convert_symbols([target], species, src_species))
    if not tf_candidates or not target_candidates:
        return False

    for tf_name in tf_candidates:
        table = get_unibind_tf_table(tf_name, collection, genome, _unibind_edge_supported.window_kb)
        if not table:
            continue
        for tgt in target_candidates:
            if table.get(tgt, 0) >= min_support:
                return True
    return False


def filter_network_by_unibind(tf_network, regulon_data, species, sub_sources,
                              combine, window_kb, min_support):
    """Filter network edges by UniBind support across enabled sub-sources.

    sub_sources: list of (collection, genome) tuples.
    combine: 'AND' (all sub-sources must support) or 'OR' (any supports).
    Returns (filtered_network, removed_edges)."""
    _unibind_edge_supported.window_kb = window_kb
    filtered_network = tf_network.copy()
    removed_edges = []

    for source, target in list(tf_network.edges()):
        # Skip PPI edges (same convention as ChIP-Atlas filter)
        if tf_network[source][target].get('type') == 'ppi':
            continue
        # Only filter edges whose source is a regulon TF
        if source not in regulon_data:
            continue

        votes = [_unibind_edge_supported(source, target, ss, species, min_support)
                 for ss in sub_sources]
        keep = all(votes) if combine == "AND" else any(votes)
        if not keep:
            filtered_network.remove_edge(source, target)
            removed_edges.append((source, target))

    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)
    return filtered_network, removed_edges


def add_unibind_options(st, species="human"):
    """UI for UniBind filtering. Returns an options dict."""
    st.subheader("UniBind Integration")
    with st.expander("UniBind Settings", expanded=False):
        st.caption("High-confidence **direct** TF-DNA interactions (ChIP-seq + "
                   "motif). Independent of ChIP-Atlas; applied sequentially.")
        enable = st.checkbox(
            "Enable UniBind Filtering",
            help="Filter edges by UniBind TF binding near target promoters."
        )

        col1, col2 = st.columns(2)
        with col1:
            collections = st.multiselect(
                "Collection(s)", ["robust", "permissive"], default=["robust"],
                help="robust = strictest/high-confidence; permissive = broader "
                     "coverage (more experiments, lower stringency)."
            )
            genomes_label = st.multiselect(
                "Species source(s)", ["mouse (mm10)", "human (hg38)"],
                default=[f"{species} ({_UNIBIND_GENOME[species]})"],
                help="Each species is an independent source. Cross-species uses "
                     "ortholog conversion. Network species = "
                     f"**{species}**."
            )
        with col2:
            window_kb = st.selectbox(
                "Distance from TSS", [1, 5, 10], index=1,
                format_func=lambda x: f"± {x} kb"
            )
            min_support = st.number_input(
                "Min supporting experiments", min_value=1, max_value=200, value=3,
                help="Keep an edge only if >= this many UniBind experiments place "
                     "the TF near the target promoter. (UniBind score = experiment "
                     "count; NOT comparable to the ChIP-Atlas MACS2 score.)"
            )

        combine = st.radio(
            "Combine enabled sources", ["AND", "OR"], horizontal=True,
            help="AND = edge kept only if supported by ALL enabled sources "
                 "(strict). OR = kept if supported by ANY source (high recall). "
                 "With a single source the two are equivalent."
        )

        # Resolve sub-sources = collection x genome
        genome_map = {"mouse (mm10)": "mm10", "human (hg38)": "hg38"}
        genomes = [genome_map[g] for g in genomes_label]
        sub_sources = [(c, g) for c in collections for g in genomes]

        return {
            "enable": enable,
            "sub_sources": sub_sources,
            "combine": combine,
            "window_kb": int(window_kb),
            "min_support": int(min_support),
        }

    return {"enable": False, "sub_sources": [], "combine": "AND",
            "window_kb": 5, "min_support": 3}


def show_unibind_stats(st, original_network, filtered_network, removed_edges, options):
    """Display UniBind filtering statistics."""
    st.subheader("UniBind Filtering Results")
    src_desc = ", ".join(f"{c}/{g}" for c, g in options["sub_sources"]) or "(none)"
    st.caption(f"Sources: {src_desc} | combine: {options['combine']} | "
               f"TSS ± {options['window_kb']} kb | min support: {options['min_support']}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Original Edges", original_network.number_of_edges())
    with col2:
        st.metric("Filtered Edges", filtered_network.number_of_edges())
    with col3:
        st.metric("Removed Edges", len(removed_edges))

    if removed_edges:
        with st.expander("View Removed Edges (UniBind)", expanded=False):
            removed_df = pd.DataFrame(removed_edges, columns=['Source', 'Target'])
            st.dataframe(removed_df)
            st.download_button(
                "Download removed edges as CSV",
                removed_df.to_csv(index=False),
                "unibind_removed_edges.csv", "text/csv",
                key='download-unibind-removed-edges'
            )


@st.cache_data
def load_tfs_list(file) -> Set[str]:
    """
    Load appropriate TF list based on the uppercase/lowercase pattern of regulon data

    Args:
        file: Uploaded regulon file

    Returns:
        Set[str]: Set of TFs
    """
    # Read file contents
    content = file.getvalue().decode('utf-8').splitlines()
    
    # Skip the first line and process data
    # Check the uppercase/lowercase pattern of gene names
    is_mostly_uppercase = all(
        len(line.split('\t')[0].split('(')[0].strip()) > 0 and 
        line.split('\t')[0].split('(')[0].strip().isupper() 
        for line in content[1:] if len(line.split('\t')) >= 2
    )
    
    # Load TF list
    try:
        if is_mostly_uppercase:
            # Load human (hg38) TF list
            filepath = 'db/SCENIC/allTFs_hg38.txt'
        else:
            # Load mouse (mm) TF list
            filepath = 'db/SCENIC/allTFs_mm.txt'
        
        with open(filepath, 'r') as f:
            return {line.strip() for line in f if line.strip()}
    
    except FileNotFoundError:
        st.warning(f"TF list file {filepath} not found.")
        return set()

@st.cache_data


def load_regulon_data(file) -> Tuple[Dict[str, Set[str]], Set[str], bool]:
    """
    Load regulon data (supports TSV or JSON format)

    pySCENIC --all_modules generates (+)/(-) regulons; this merges (union) their
    targets under the same TF name, so hub identification reflects the TF's
    overall regulator activity across both activator and repressor function.

    Returns:
        Tuple[Dict[str, Set[str]], Set[str], bool]:
            (regulon_data, all_genes, has_repressor)
    """
    regulon_data = defaultdict(set)
    all_genes = set()
    has_repressor = False

    content = file.getvalue().decode('utf-8')

    if content.strip().startswith('[') or content.strip().startswith('{'):
        try:
            import json
            data = json.loads(content)

            if isinstance(data, list):
                for regulon in data:
                    if isinstance(regulon, dict):
                        tf_raw = regulon.get('TF') or regulon.get('tf') or regulon.get('transcription_factor') or ''
                        if 'Regulon' in regulon:
                            tf_raw = regulon['Regulon']
                        if '(-)' in str(tf_raw):
                            has_repressor = True

                        targets = regulon.get('TargetGenes') or regulon.get('targetGenes') or \
                                 regulon.get('targets') or regulon.get('genes') or []

                        if tf_raw:
                            tf = str(tf_raw).split('(')[0].strip()
                            regulon_data[tf].update(targets)         # MERGE
                            all_genes.add(tf)
                            all_genes.update(targets)

            elif isinstance(data, dict):
                for tf_raw, targets in data.items():
                    if '(-)' in str(tf_raw):
                        has_repressor = True
                    tf = str(tf_raw).split('(')[0].strip()
                    if isinstance(targets, list):
                        regulon_data[tf].update(targets)             # MERGE
                        all_genes.add(tf)
                        all_genes.update(targets)

            if regulon_data:
                return regulon_data, all_genes, has_repressor

        except (json.JSONDecodeError, Exception) as e:
            pass

    # TSV format processing
    lines = content.splitlines()
    for line in lines[1:]:
        row = line.split('\t')
        if len(row) >= 2:
            tf_raw = row[0]
            if '(-)' in tf_raw:
                has_repressor = True
            tf = tf_raw.split('(')[0].strip()
            genes = {gene.strip() for gene in row[1].split(',')}
            regulon_data[tf].update(genes)                           # MERGE
            all_genes.add(tf)
            all_genes.update(genes)

    return regulon_data, all_genes, has_repressor

@st.cache_data
def load_csi_data(file) -> Tuple[Dict[str, Dict[str, float]], bool]:
    """
    Load CSI data

    For pySCENIC --all_modules (+)/(-) regulons, the CSI of the same TF pair is
    merged by taking the max (the strongest relationship is used).

    Returns:
        Tuple[Dict[str, Dict[str, float]], bool]: (csi_data, has_repressor)
    """
    csi_data = defaultdict(dict)
    has_repressor = False
    content = file.getvalue().decode('utf-8').splitlines()
    for line in content[1:]:
        row = line.split(',')
        if len(row) >= 3:
            raw1 = row[0]
            raw2 = row[1]
            if '(-)' in raw1 or '(-)' in raw2:
                has_repressor = True
            tf1 = raw1.split('(')[0].split()[0].strip()
            tf2 = raw2.split('(')[0].split()[0].strip()
            try:
                csi = float(row[2])
                existing = csi_data[tf1].get(tf2, 0.0)
                csi_data[tf1][tf2] = max(existing, csi)              # MAX MERGE
            except ValueError:
                continue
    return csi_data, has_repressor


def get_connected_tfs(regulon_data: Dict[str, Set[str]], 
                     csi_data: Dict[str, Dict[str, float]], 
                     source_tf: str,
                     network_mode: bool,
                     csi_threshold: float = None,
                     max_tfs: int = None) -> List[Tuple[str, float, str]]:
    """Get all TFs connected to the specified TF and their CSI values"""
    connected_tfs = []
    
    # Additional debug output
    print(f"\nget_connected_tfs for {source_tf}")
    print(f"network_mode: {network_mode}")
    print(f"csi_threshold: {csi_threshold}")
    print(f"source_tf in regulon_data: {source_tf in regulon_data}")
    print(f"Source TF downstream genes: {regulon_data.get(source_tf, 'No data')}")
    
    # Get upstream TFs
    for tf, genes in regulon_data.items():
        if source_tf in genes:
            weight = csi_data[tf].get(source_tf, 0.0)
            if csi_threshold is None or weight >= csi_threshold:
                connected_tfs.append((tf, weight, 'upstream'))
    
    # In network_mode, also get downstream
    if network_mode and source_tf in regulon_data:
        for target in regulon_data[source_tf]:
            if target in regulon_data:  # Only if the target is a TF
                weight = csi_data[source_tf].get(target, 0.0)
                print(f"Potential downstream TF: {target}, CSI: {weight}")
                if csi_threshold is None or weight >= csi_threshold:
                    connected_tfs.append((target, weight, 'downstream'))
    
    # Sort by CSI value and select top entries
    connected_tfs.sort(key=lambda x: x[1], reverse=True)
    if max_tfs is not None:
        connected_tfs = connected_tfs[:max_tfs]
    
    print(f"Connected TFs: {connected_tfs}")
    return connected_tfs

    


def build_expanded_tf_network(
    regulon_data: Dict[str, Set[str]],
    csi_data: Dict[str, Dict[str, float]],
    all_tfs: Set[str],  # List of all TFs
    target_gene: str,
    max_upstream: int,
    max_downstream: int,
    network_mode: bool,
    use_equal_weights: bool = False,  # New parameter
    csi_threshold: float = None,
    max_tfs_per_level: int = None,
    show_direct_targets: bool = False,  # Show non-TF targets
    show_all_relationships: bool = False,  # True: induced subgraph (all relationships)
) -> Tuple[nx.DiGraph, Dict[str, Set[str]], Dict[str, Tuple]]:
    """Build an expanded bidirectional TF network"""
    tf_network = nx.DiGraph()

    regulators_by_level = {
        **{f'upstream_{i}': set() for i in range(1, 4)},
        **{f'downstream_{i}': set() for i in range(1, 4)},
        'additional_tfs': set(),
        'direct_targets': set()  # For direct non-TF targets
    }

    def get_connected_tfs_for_level(current_tf: str, direction: str) -> List[Tuple[str, float, str]]:
        """Get connected TFs in a specific direction"""
        connected_tfs = []

        for tf, genes in regulon_data.items():
            # Search upstream and downstream
            if direction in ['upstream', 'both']:
                if current_tf in genes and tf in all_tfs:
                    # Use 1.0 if CSI data is not available or equal weights are used
                    weight = 1.0 if use_equal_weights else csi_data[tf].get(current_tf, 0.0)
                    if csi_threshold is None or weight >= csi_threshold:
                        connected_tfs.append((tf, weight, 'upstream'))

            # Search downstream
            if direction in ['downstream', 'both']:
                if current_tf in regulon_data and tf in regulon_data[current_tf] and tf in all_tfs:
                    # Use 1.0 if CSI data is not available or equal weights are used
                    weight = 1.0 if use_equal_weights else csi_data[current_tf].get(tf, 0.0)
                    if csi_threshold is None or weight >= csi_threshold:
                        connected_tfs.append((tf, weight, 'downstream'))

        # Sort by CSI value (random order when using equal weights)
        connected_tfs.sort(key=lambda x: x[1], reverse=True)
        if max_tfs_per_level is not None:
            connected_tfs = connected_tfs[:max_tfs_per_level]

        return connected_tfs

    # Upstream exploration
    current_level_tfs = {target_gene}
    for level in range(1, max_upstream + 1):
        next_level_tfs = set()
        level_key = f'upstream_{level}'

        for current_tf in current_level_tfs:
            direction = 'upstream' if not network_mode else 'both'
            connected_tfs = get_connected_tfs_for_level(current_tf, direction)

            for tf, weight, conn_direction in connected_tfs:
                # TF classification and connection addition
                if tf not in all_tfs:
                    regulators_by_level['additional_tfs'].add(tf)
                else:
                    regulators_by_level[level_key].add(tf)

                # Add edge direction based on connection direction
                if conn_direction == 'upstream':
                    tf_network.add_edge(tf, current_tf, weight=weight)
                else:
                    tf_network.add_edge(current_tf, tf, weight=weight)

                next_level_tfs.add(tf)

        current_level_tfs = next_level_tfs

    # Downstream exploration
    if target_gene in regulon_data and max_downstream > 0:
        current_level_tfs = {target_gene}
        for level in range(1, max_downstream + 1):
            next_level_tfs = set()
            level_key = f'downstream_{level}'

            for current_tf in current_level_tfs:
                direction = 'downstream' if not network_mode else 'both'
                connected_tfs = get_connected_tfs_for_level(current_tf, direction)

                for tf, weight, conn_direction in connected_tfs:
                    # TF classification and connection addition
                    if tf not in all_tfs:
                        regulators_by_level['additional_tfs'].add(tf)
                    else:
                        regulators_by_level[level_key].add(tf)

                    # Add edge direction based on connection direction
                    if conn_direction == 'downstream':
                        tf_network.add_edge(current_tf, tf, weight=weight)
                    else:
                        tf_network.add_edge(tf, current_tf, weight=weight)

                    next_level_tfs.add(tf)

                # If Level 1 and show_direct_targets is enabled, also add non-TF targets
                if level == 1 and show_direct_targets and current_tf in regulon_data:
                    # Get all target genes
                    all_targets = regulon_data[current_tf]

                    # Extract non-TF targets (exclude already added TFs)
                    non_tf_targets = [target for target in all_targets if target not in all_tfs]

                    # Filtering (based on weight_threshold or max_tfs)
                    target_weights = []
                    for target in non_tf_targets:
                        # Calculate weight (use CSI data if available, otherwise 1.0)
                        weight = 1.0 if use_equal_weights else csi_data.get(current_tf, {}).get(target, 1.0)
                        if csi_threshold is None or weight >= csi_threshold:
                            target_weights.append((target, weight))

                    # Sort and filter
                    target_weights.sort(key=lambda x: x[1], reverse=True)
                    if max_tfs_per_level is not None:
                        target_weights = target_weights[:max_tfs_per_level]

                    # Add to network
                    for target, weight in target_weights:
                        regulators_by_level['direct_targets'].add(target)
                        tf_network.add_edge(current_tf, target, weight=weight)

            current_level_tfs = next_level_tfs

    # ============================================================
    # New: classification + optional show_all_relationships
    # ============================================================
    # Step A: separate BFS (matches expansion depth -> visual consistency)
    # If deeper, feedback detection would use a deeper path, and edges within the
    # displayed network would only appear one-directional, so this is matched to
    # the user-specified max_up / max_down.
    up_dist = _bfs_distance(target_gene, regulon_data, all_tfs, max_upstream, 'upstream')
    down_dist = _bfs_distance(target_gene, regulon_data, all_tfs, max_downstream, 'downstream')

    # Step B (optional): add intermediate edges via induced subgraph
    if show_all_relationships:
        nodes_in_network = set(tf_network.nodes())
        for u in nodes_in_network:
            if u in regulon_data:
                for v in regulon_data[u]:
                    if v in nodes_in_network and not tf_network.has_edge(u, v):
                        weight = 1.0 if use_equal_weights else csi_data.get(u, {}).get(v, 1.0)
                        tf_network.add_edge(u, v, weight=weight)

    # Step C: classification
    classification = {}
    for node in tf_network.nodes():
        classification[node] = _classify_node(node, target_gene, up_dist, down_dist)

    return tf_network, regulators_by_level, classification


def calculate_weighted_centrality(tf_network: nx.DiGraph,
                                  use_equal_weights: bool = False) -> Tuple[Dict, Dict, Dict, Dict]:
    """Calculate various centrality measures for weighted network"""
    try:
        # Set weight to 1.0 if edge weights are missing in the network
        if use_equal_weights:
            for u, v, data in tf_network.edges(data=True):
                if 'weight' not in data:
                    data['weight'] = 1.0

        # Pre-compute weight -> distance (1/weight) for betweenness
        # CSI/adjacencies weights represent "strength", so they need to be inverted for distance
        for u, v, data in tf_network.edges(data=True):
            w = data.get('weight', 1.0)
            data['distance'] = 1.0 / w if w > 0 else float('inf')

        weighted_degree = {}
        for node in tf_network.nodes():
            in_weight = sum(d['weight'] for u, v, d in tf_network.in_edges(node, data=True))
            out_weight = sum(d['weight'] for u, v, d in tf_network.out_edges(node, data=True))
            weighted_degree[node] = (in_weight + out_weight) / (2 * tf_network.number_of_nodes() - 2)

        # Betweenness: Uses distance (1/weight). Strong connection = short distance = more likely on shortest path
        betweenness_centrality = nx.betweenness_centrality(tf_network, weight='distance')
        # PageRank, Eigenvector: weight is correctly interpreted as connection strength
        pagerank = nx.pagerank(tf_network, weight='weight')
        eigenvector_centrality = nx.eigenvector_centrality(tf_network, weight='weight')

    except Exception as e:
        # Fallback
        weighted_degree = nx.degree_centrality(tf_network)
        betweenness_centrality = nx.betweenness_centrality(tf_network)
        pagerank = nx.pagerank(tf_network)
        eigenvector_centrality = pagerank

    return weighted_degree, betweenness_centrality, pagerank, eigenvector_centrality


def calculate_hits_scores(tf_network: nx.DiGraph) -> Tuple[Dict, Dict]:
    """Calculate HITS (Hubs & Authorities) scores

    Kleinberg's HITS algorithm:
    - Authority score: Nodes pointed to by many hubs -> master regulator candidates
    - Hub score: Nodes pointing to many authorities -> connector TF candidates

    Returns:
        (hub_scores, authority_scores)
    """
    try:
        hubs, authorities = nx.hits(tf_network, max_iter=100, normalized=True)
    except nx.PowerIterationFailedConvergence:
        # Fallback: Relax tolerance if convergence fails
        hubs, authorities = nx.hits(tf_network, max_iter=500, tol=1e-4, normalized=True)
    except Exception:
        # Complete fallback
        nodes = list(tf_network.nodes())
        uniform = 1.0 / len(nodes) if nodes else 0
        hubs = {n: uniform for n in nodes}
        authorities = {n: uniform for n in nodes}
    return hubs, authorities


def calculate_in_out_degree(tf_network: nx.DiGraph,
                            use_equal_weights: bool = False) -> Tuple[Dict, Dict]:
    """Calculate In-Degree (regulated degree) and Out-Degree (regulatory degree) separately

    - In-Degree (Weighted): Nodes regulated by many TFs
    - Out-Degree (Weighted): TFs that regulate many targets -> regulator activity

    Normalization: Divide by (N-1) (maximum in/out degree for directed graph)

    Returns:
        (in_degree_dict, out_degree_dict)
    """
    N = tf_network.number_of_nodes()
    normalizer = max(N - 1, 1)

    in_degree = {}
    out_degree = {}
    for node in tf_network.nodes():
        in_weight = sum(d.get('weight', 1.0) for u, v, d in tf_network.in_edges(node, data=True))
        out_weight = sum(d.get('weight', 1.0) for u, v, d in tf_network.out_edges(node, data=True))
        in_degree[node] = in_weight / normalizer
        out_degree[node] = out_weight / normalizer

    return in_degree, out_degree


def identify_hubs_weighted(tf_network: nx.DiGraph, weight_threshold: float = 0.9) -> Set[str]:
    """Identify hubs in weighted network"""
    # Calculate weighted degree
    weighted_degrees = {}
    for node in tf_network.nodes():
        in_weight = sum(d['weight'] for u, v, d in tf_network.in_edges(node, data=True))
        out_weight = sum(d['weight'] for u, v, d in tf_network.out_edges(node, data=True))
        weighted_degrees[node] = in_weight + out_weight
    
    threshold = np.percentile(list(weighted_degrees.values()), weight_threshold*100)
    hubs = {node for node, degree in weighted_degrees.items() if degree >= threshold}
    return hubs


def identify_bottlenecks_weighted(tf_network: nx.DiGraph, betweenness_threshold: float = 0.9) -> Set[str]:
    """Identify bottlenecks in weighted network"""
    # Calculate distance attribute if not present
    for u, v, data in tf_network.edges(data=True):
        if 'distance' not in data:
            w = data.get('weight', 1.0)
            data['distance'] = 1.0 / w if w > 0 else float('inf')
    betweenness = nx.betweenness_centrality(tf_network, weight='distance')
    threshold = np.percentile(list(betweenness.values()), betweenness_threshold*100)
    bottlenecks = {node for node, bc in betweenness.items() if bc >= threshold}
    return bottlenecks


def filter_network_by_csi(tf_network: nx.DiGraph, csi_threshold: float = 0.0) -> nx.DiGraph:
    """Filter network based on CSI threshold"""
    filtered_network = nx.DiGraph()
    
    for u, v, data in tf_network.edges(data=True):
        if data['weight'] >= csi_threshold:
            filtered_network.add_edge(u, v, **data)
    
    # Remove isolated nodes
    isolated_nodes = list(nx.isolates(filtered_network))
    filtered_network.remove_nodes_from(isolated_nodes)
    
    return filtered_network


def analyze_csi_distribution(tf_network: nx.DiGraph):
    """Analyze CSI distribution"""
    edge_weights = [d['weight'] for (u, v, d) in tf_network.edges(data=True)]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # CSI distribution
    ax1.hist(edge_weights, bins=30, alpha=0.7)
    ax1.set_title('CSI Distribution')
    ax1.set_xlabel('CSI')
    ax1.set_ylabel('Frequency')
    
    # Box plot
    ax2.boxplot(edge_weights)
    ax2.set_title('CSI Box Plot')
    ax2.set_ylabel('CSI')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Return basic statistics
    stats_dict = {
        "Mean": np.mean(edge_weights),
        "Median": np.median(edge_weights),
        "Std": np.std(edge_weights),
        "Min": np.min(edge_weights),
        "Max": np.max(edge_weights)
    }
    if len(edge_weights) > 0:
        stats_dict["Skewness"] = stats.skew(edge_weights)
    
    return stats_dict

def get_edge_color(source_node, node_categories, color_scheme, target, ppi_tfs=None, hubs=None):
   """Get edge color

   Args:
       source_node (str): Source node of the edge
       node_categories (dict): Set of nodes per category
       color_scheme (dict): Color dictionary per category
       target (str): Target gene name
       ppi_tfs (list, optional): List of PPI transcription factors. Defaults to None.
       hubs (set, optional): Set of hub nodes. Defaults to None.

   Returns:
       str: Hexadecimal color code
   """
   # Set ppi_tfs to empty list if None
   ppi_tfs = ppi_tfs or []

   # Special handling for PPI transcription factors
   if source_node in ppi_tfs:
       return color_scheme['target']
   
   # Edges from target gene always prioritize target color
   if source_node == target:
       return color_scheme['target']
   
   # Check for hub nodes (excluding target gene)
   if hubs and source_node in hubs and source_node != target:
       return color_scheme['hub_node']
       
   if source_node in node_categories['upstream_1']:
       return color_scheme['upstream_1']
   elif source_node in node_categories['upstream_2']:
       return color_scheme['upstream_2']
   elif source_node in node_categories['downstream_1']:
       return color_scheme['downstream_1']
   elif source_node in node_categories['downstream_2']:
       return color_scheme['downstream_2']
   
   return color_scheme['target_genes']  # Default color


def create_hierarchical_layout(tf_network: nx.DiGraph, target_gene: str, scale: float = 3.0) -> Dict[str, np.ndarray]:
    """
    Custom hierarchical layout for transcription factor networks
    Creates hierarchical structure using topological sorting
    """
    pos = {}
    
    try:
        # Cycle detection and topological layer generation
        if nx.is_directed_acyclic_graph(tf_network):
            # For DAG: use topological layers
            layers = list(nx.topological_generations(tf_network))
        else:
            # If cycles exist: use strongly connected components
            scc = nx.strongly_connected_components(tf_network)
            condensed = nx.condensation(tf_network, scc)
            layers = list(nx.topological_generations(condensed))
            
            # Map back to original nodes
            node_layers = []
            for layer in layers:
                current_layer = []
                for comp_id in layer:
                    # Each node in condensed graph is a strongly connected component ID
                    for orig_node in tf_network.nodes():
                        if orig_node in condensed.nodes[comp_id]['members']:
                            current_layer.append(orig_node)
                node_layers.append(current_layer)
            layers = node_layers
    except:
        # Fallback: distance-based from target gene
        layers = []
        if target_gene in tf_network:
            # Level assignment using BFS
            distances = nx.single_source_shortest_path_length(tf_network.reverse(), target_gene)
            max_dist = max(distances.values()) if distances else 0
            
            for level in range(max_dist + 1):
                layer = [node for node, dist in distances.items() if dist == level]
                if layer:
                    layers.append(layer)
        else:
            # Place all nodes in a single layer
            layers = [list(tf_network.nodes())]
    
    # Calculate hierarchical coordinates
    layer_height = scale * 2.0 / max(len(layers) - 1, 1)
    
    for i, layer in enumerate(layers):
        y_pos = scale - (i * layer_height)  # Top to bottom
        
        if len(layer) == 1:
            # Single node centered
            pos[layer[0]] = np.array([0.0, y_pos])
        else:
            # Multiple nodes arranged horizontally
            layer_width = scale * 1.8
            x_spacing = layer_width / (len(layer) - 1) if len(layer) > 1 else 0
            
            for j, node in enumerate(layer):
                x_pos = -layer_width/2 + (j * x_spacing)
                pos[node] = np.array([x_pos, y_pos])
    
    # Position target gene at emphasized location
    if target_gene in pos:
        # Adjust x-coordinate of target gene closer to center in its layer
        target_y = pos[target_gene][1]
        pos[target_gene] = np.array([0.0, target_y])
    
    return pos

def adjust_node_positions(pos: Dict[str, np.ndarray], min_dist: float = 0.2) -> Dict[str, np.ndarray]:
    """
    Adjust node positions to prevent overlap

    Args:
        pos: Dictionary of original node positions
        min_dist: Minimum distance between nodes

    Returns:
        Dict[str, np.ndarray]: Adjusted node positions
    """
    adjusted_pos = pos.copy()
    nodes = list(pos.keys())
    
    # For all node pairs
    for i, node1 in enumerate(nodes):
        for node2 in nodes[i+1:]:
            pos1 = adjusted_pos[node1]
            pos2 = adjusted_pos[node2]
            
            # Calculate distance between nodes
            dist = np.linalg.norm(pos1 - pos2)
            
            if dist < min_dist:
                # If distance is less than minimum, repel nodes
                direction = (pos1 - pos2) / dist
                adjustment = direction * (min_dist - dist) / 2
                
                adjusted_pos[node1] = pos1 + adjustment
                adjusted_pos[node2] = pos2 - adjustment
    
    return adjusted_pos




# =============================================================================
# Advanced layout helpers (sfdp / forceatlas2 / netgraph_community)
# Same implementation as multinetwork.py
# =============================================================================

def _layout_sfdp(G: nx.Graph, scale: float = 3.0) -> Optional[Dict]:
    """graphviz sfdp layout — explicitly separates disconnected components."""
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog='sfdp')
    except Exception:
        try:
            from networkx.drawing.nx_pydot import graphviz_layout as _pydot_gv
            pos = _pydot_gv(G, prog='sfdp')
        except Exception:
            return None
    if not pos:
        return None
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_range = max(xs) - min(xs) or 1.0
    y_range = max(ys) - min(ys) or 1.0
    cx = (max(xs) + min(xs)) / 2
    cy = (max(ys) + min(ys)) / 2
    norm = max(x_range, y_range) / 2
    return {n: np.array([(p[0] - cx) / norm * scale, (p[1] - cy) / norm * scale])
            for n, p in pos.items()}


def _layout_forceatlas2(G: nx.Graph, iterations: int = 2000, scale: float = 3.0,
                         gravity: float = 1.0, scaling_ratio: float = 2.0) -> Optional[Dict]:
    """ForceAtlas2 layout (equivalent to Gephi). Prefers fa2_modified."""
    ForceAtlas2 = None
    try:
        from fa2_modified import ForceAtlas2 as _FA2
        ForceAtlas2 = _FA2
    except ImportError:
        try:
            from fa2 import ForceAtlas2 as _FA2
            ForceAtlas2 = _FA2
        except ImportError:
            return None
    try:
        fa = ForceAtlas2(
            outboundAttractionDistribution=False, linLogMode=False, adjustSizes=False,
            edgeWeightInfluence=1.0, jitterTolerance=1.0, barnesHutOptimize=True,
            barnesHutTheta=1.2, scalingRatio=scaling_ratio,
            strongGravityMode=False, gravity=gravity, verbose=False,
        )
        G_und = G.to_undirected() if G.is_directed() else G
        pos = fa.forceatlas2_networkx_layout(G_und, pos=None, iterations=iterations)
        if not pos:
            return None
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        x_range = max(xs) - min(xs) or 1.0
        y_range = max(ys) - min(ys) or 1.0
        cx = (max(xs) + min(xs)) / 2
        cy = (max(ys) + min(ys)) / 2
        norm = max(x_range, y_range) / 2
        return {n: np.array([(p[0] - cx) / norm * scale, (p[1] - cy) / norm * scale])
                for n, p in pos.items()}
    except Exception:
        return None


def _layout_netgraph_community(G: nx.Graph, scale: float = 3.0, seed: int = 42) -> Optional[Dict]:
    """netgraph community layout — avoids the disconnected-graph bug via a dummy edge + keyword arg."""
    try:
        from netgraph._node_layout import get_community_layout
    except ImportError:
        try:
            from netgraph import get_community_layout
        except ImportError:
            return None
    G_und = G.to_undirected() if G.is_directed() else G
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G_und, random_state=seed)
    except ImportError:
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = list(greedy_modularity_communities(G_und))
            partition = {n: i for i, comm in enumerate(communities) for n in comm}
        except Exception:
            return None
    if not partition:
        return None
    try:
        components = list(nx.connected_components(G_und))
        edges = list(G_und.edges())
        if len(components) > 1:
            comp_list = [list(c) for c in components]
            anchors = [c[0] for c in comp_list]
            for a, b in zip(anchors, anchors[1:]):
                edges.append((a, b))
        # netgraph 4.13.2: pass as keyword arg (positional would be mis-absorbed by the decorator as `nodes`)
        pos = get_community_layout(edges, node_to_community=partition,
                                    origin=(0, 0), scale=(1, 1))
        if not pos:
            return None
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        x_range = max(xs) - min(xs) or 1.0
        y_range = max(ys) - min(ys) or 1.0
        cx = (max(xs) + min(xs)) / 2
        cy = (max(ys) + min(ys)) / 2
        norm = max(x_range, y_range) / 2
        return {n: np.array([(p[0] - cx) / norm * scale, (p[1] - cy) / norm * scale])
                for n, p in pos.items()}
    except Exception:
        return None


def _compute_advanced_layout(G: nx.Graph, layout_type: str, scale: float = 3.0,
                              fallback: str = 'spring', seed: int = 42,
                              **layout_kwargs) -> Tuple[Dict, str]:
    """Compute sfdp / forceatlas2 / netgraph_community; falls back on failure."""
    pos = None
    if layout_type == 'sfdp':
        pos = _layout_sfdp(G, scale=scale)
    elif layout_type == 'forceatlas2':
        pos = _layout_forceatlas2(
            G, scale=scale,
            iterations=layout_kwargs.get('iterations', 2000),
            gravity=layout_kwargs.get('gravity', 1.0),
            scaling_ratio=layout_kwargs.get('scaling_ratio', 2.0),
        )
    elif layout_type == 'netgraph_community':
        pos = _layout_netgraph_community(
            G, scale=scale,
            seed=layout_kwargs.get('seed', seed),
        )
    if pos is None:
        if fallback == 'kamada_kawai':
            try:
                pos = nx.kamada_kawai_layout(G, scale=scale)
                return pos, 'kamada_kawai (fallback)'
            except Exception:
                pass
        pos = nx.spring_layout(G, k=2.0, scale=scale, seed=seed)
        return pos, 'spring (fallback)'
    return pos, layout_type


def get_network_layout(tf_network: nx.DiGraph,
                      layout_type: str,
                      hub_centric: bool = False,
                      hubs: Optional[Set[str]] = None,
                      target_gene: str = None,
                      scale: float = 3.0,      # Scale factor
                      k: float = 2.0,          # Inter-node distance factor
                      min_dist: float = 0.2,    # Minimum inter-node distance
                      iterations: int = 100     # Number of iterations
                      ) -> Dict[str, np.ndarray]:
    """
    Generate improved network layout

    Args:
        tf_network: Network graph
        layout_type: Layout type
        hub_centric: Whether to use hub-centric layout
        hubs: Set of hub nodes
        target_gene: Target gene
        scale: Layout scale factor
        k: Inter-node distance factor
        min_dist: Minimum inter-node distance
        iterations: Number of layout algorithm iterations
    """

    # Generate base layout
    if layout_type == "spring":
        pos = nx.spring_layout(tf_network, k=k, scale=scale, iterations=iterations)
    elif layout_type == "kamada_kawai":
        try:
            # Add scale and weight parameters
            pos = nx.kamada_kawai_layout(tf_network, scale=scale, weight='weight')
            # Further adjust positions to prevent node overlap
            pos = adjust_node_positions(pos, min_dist=min_dist)
        except:
            pos = nx.spring_layout(tf_network, k=k, scale=scale)
    elif layout_type == "fruchterman_reingold":
        pos = nx.fruchterman_reingold_layout(tf_network, k=k, scale=scale, iterations=iterations)
    elif layout_type == "spectral":
        try:
            pos = nx.spectral_layout(tf_network, scale=scale)
            # Fine-tune with Fruchterman-Reingold after spectral layout
            pos = nx.fruchterman_reingold_layout(tf_network, pos=pos, k=k/2, iterations=50)
            pos = adjust_node_positions(pos, min_dist=min_dist)
        except:
            pos = nx.spring_layout(tf_network, k=k, scale=scale)
    elif layout_type == "shell":
        pos = nx.shell_layout(tf_network, scale=scale)
    elif layout_type == "hierarchical_topological":
        # Custom hierarchical layout (topological hierarchy)
        pos = create_hierarchical_layout(tf_network, target_gene, scale=scale)
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        _layout_kwargs = st.session_state.get('layout_kwargs', {}) if hasattr(st, 'session_state') else {}
        pos, used = _compute_advanced_layout(
            tf_network, layout_type, scale=scale, fallback='kamada_kawai',
            **_layout_kwargs,
        )
        if used != layout_type:
            try:
                st.caption(f"⚠ {layout_type} unavailable, using {used} (requires install: pygraphviz / fa2_modified / netgraph)")
            except Exception:
                pass
        pos = adjust_node_positions(pos, min_dist=min_dist)
    else:
        pos = nx.spring_layout(tf_network, k=k, scale=scale)

    # Apply hub-centric layout
    if hub_centric and hubs:
        # Calculate center point
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub nodes and target gene at center
        hub_nodes = set(hubs) | {target_gene}
        n_hubs = len(hub_nodes)

        # Arrange in circular pattern near center
        for i, hub in enumerate(hub_nodes):
            angle = 2 * np.pi * i / n_hubs
            r = 0.3 * scale  # Radius proportional to scale
            pos[hub] = np.array([
                center_x + r * np.cos(angle),
                center_y + r * np.sin(angle)
            ])

        # Place other nodes on the outer side
        for node in tf_network.nodes():
            if node not in hub_nodes:
                current_pos = pos[node]
                direction = current_pos - np.array([center_x, center_y])
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    pos[node] = np.array([center_x, center_y]) + direction * scale

        # Final position adjustment
        pos = adjust_node_positions(pos, min_dist=min_dist)

    return pos



def add_visualization_settings(st):
    """
    Adds visualization settings UI elements to the Streamlit app

    Returns:
        tuple: (static_layout, interactive_layout, layout_scale, min_node_dist,
                hub_centric, color_hubs, enable_cleanup, layout_kwargs)
            layout_kwargs: dict of layout-specific extras (iterations, gravity, etc.)
    """
    st.subheader("Visualization Settings")

    USES_MIN_DIST = {"spring", "kamada_kawai", "spectral",
                      "sfdp", "forceatlas2", "netgraph_community"}
    PYTHON_SIDE_LAYOUTS = {"sfdp", "forceatlas2", "netgraph_community"}

    static_options = ["spring", "kamada_kawai", "fruchterman_reingold", "spectral",
                      "shell", "hierarchical_topological",
                      "sfdp", "forceatlas2", "netgraph_community"]
    interactive_options = ["static_spring", "barnes_hut", "hierarchical",
                            "hierarchical_sugiyama", "force_atlas2", "repulsion",
                            "sfdp", "forceatlas2", "netgraph_community"]

    col1, col2 = st.columns(2)
    with col1:
        static_layout = st.selectbox(
            "Static network layout type",
            static_options,
            index=static_options.index("spring"),  # default = spring
            help=("sfdp/forceatlas2/netgraph_community are useful when you need to "
                  "separate disconnected components (layout for multi-target use).")
        )
    with col2:
        interactive_layout = st.selectbox(
            "Interactive network layout type",
            interactive_options,
            index=interactive_options.index("static_spring"),  # default = static_spring
            help=("sfdp/forceatlas2/netgraph_community compute coordinates on the Python side (physics off).")
        )

    layout_kwargs = {}
    with st.expander("Static Layout Options", expanded=False):
        layout_scale = st.slider(
            "Layout scale", 1.0, 5.0, 3.0,
            help="Overall scale of the network layout (applies to all layouts)"
        )
        if static_layout in USES_MIN_DIST:
            min_node_dist = st.slider(
                "Minimum node distance", 0.1, 1.0, 0.2,
                help=f"Post-process: nudge nodes apart when closer than this. Applied for {static_layout}."
            )
        else:
            min_node_dist = 0.2
            st.caption(f"ℹ {static_layout} does not use post-process node spacing")

        if static_layout == "forceatlas2":
            st.markdown("**ForceAtlas2 specific**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['iterations'] = st.slider(
                    "Iterations", 100, 5000, 2000, 100,
                    help="More = refined layout but slower"
                )
            with cols[1]:
                layout_kwargs['gravity'] = st.slider(
                    "Gravity", 0.1, 5.0, 1.0, 0.1,
                    help="Pull toward center; lower = more spread"
                )
            with cols[2]:
                layout_kwargs['scaling_ratio'] = st.slider(
                    "Scaling ratio", 0.5, 10.0, 2.0, 0.5,
                    help="Edge length; higher = longer edges"
                )
        elif static_layout == "netgraph_community":
            st.markdown("**Community detection**")
            layout_kwargs['seed'] = st.number_input(
                "Random seed (Louvain)", min_value=0, max_value=10000, value=42,
                help="Seed for reproducible community detection"
            )
        elif static_layout == "sfdp":
            st.caption("ℹ For sfdp, the graphviz binary controls all parameters internally (nothing to tune)")
        elif static_layout in ("spring", "fruchterman_reingold", "kamada_kawai", "spectral", "shell", "hierarchical_topological"):
            st.caption("ℹ No additional parameters (fixed values)")

    # Interactive-specific options
    with st.expander("Interactive Layout Options", expanded=False):
        if interactive_layout == "static_spring":
            st.caption("ℹ Pre-computed spring layout (physics off). No additional tuning.")
        elif interactive_layout in PYTHON_SIDE_LAYOUTS:
            if interactive_layout == static_layout:
                st.caption(f"ℹ {interactive_layout} uses the same Python-side computation as the static layout. Static Layout Options apply here too.")
            else:
                st.caption(f"ℹ {interactive_layout} is computed on the Python side (physics off). Shared with Static if the same layout is set there.")
        elif interactive_layout == "barnes_hut":
            st.markdown("**Barnes-Hut (pyvis built-in physics)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['bh_gravitational_constant'] = st.slider(
                    "Gravitational constant", -2000, -50, -500, 50)
            with cols[1]:
                layout_kwargs['bh_spring_length'] = st.slider(
                    "Spring length", 20, 300, 80, 10)
            with cols[2]:
                layout_kwargs['bh_damping'] = st.slider(
                    "Damping", 0.0, 1.0, 0.5, 0.05)
        elif interactive_layout == "hierarchical":
            st.markdown("**Hierarchical (pyvis built-in)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['h_direction'] = st.selectbox(
                    "Direction", ["UD", "DU", "LR", "RL"], index=0)
            with cols[1]:
                layout_kwargs['h_level_separation'] = st.slider(
                    "Level separation", 30, 300, 120, 5)
            with cols[2]:
                layout_kwargs['h_node_spacing'] = st.slider(
                    "Node spacing", 30, 300, 150, 5)
        elif interactive_layout == "force_atlas2":
            st.markdown("**ForceAtlas2 (pyvis built-in JS)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['fa_gravitational_constant'] = st.slider(
                    "Gravitational constant", -200, -10, -50, 5)
            with cols[1]:
                layout_kwargs['fa_central_gravity'] = st.slider(
                    "Central gravity", 0.0, 1.0, 0.01, 0.01)
            with cols[2]:
                layout_kwargs['fa_spring_length'] = st.slider(
                    "Spring length", 30, 300, 100, 5)
        elif interactive_layout == "repulsion":
            st.markdown("**Repulsion (pyvis built-in)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['rp_node_distance'] = st.slider(
                    "Node distance", 50, 500, 200, 10)
            with cols[1]:
                layout_kwargs['rp_central_gravity'] = st.slider(
                    "Central gravity", 0.0, 1.0, 0.2, 0.05)
            with cols[2]:
                layout_kwargs['rp_spring_length'] = st.slider(
                    "Spring length", 50, 500, 200, 10)

    # Hub visualization options
    col1, col2 = st.columns(2)
    with col1:
        hub_centric = st.checkbox(
            "Center hub nodes in visualization?",
            value=False,
            help="If enabled, hub nodes will be placed at the center of the network"
        )
    with col2:
        color_hubs = st.checkbox(
            "Highlight hub nodes with color?",
            value=True,
            help="If enabled, hub nodes will be colored differently regardless of layout"
        )

    # Network cleanup options
    with st.expander("Network Cleanup Options", expanded=False):
        enable_cleanup = st.checkbox(
            "Enable network cleanup",
            value=True,
            help="Remove nodes and edges that are not connected to the target gene"
        )

    return (static_layout, interactive_layout, layout_scale, min_node_dist,
            hub_centric, color_hubs, enable_cleanup, layout_kwargs)



def visualize_static_network(tf_network: nx.DiGraph,
                           regulators_by_level: Dict[str, Set[str]],
                           target_gene: str,
                           ppi_tfs: Optional[List[str]] = None,
                           font_size: int = 12,
                           node_size_factor: float = 1.0,
                           edge_width_factor: float = 1.0,
                           hub_centric: bool = False,
                           color_hubs: bool = True,
                           hubs: Optional[Set[str]] = None,
                           node_alpha=0.7,
                           edge_alpha=0.6,
                           layout_type: str = "spring",
                           layout_scale: float = 3.0,
                           min_node_dist: float = 0.2,
                           node_classification: Optional[Dict[str, Tuple]] = None) -> None:
    plt.clf()  # Clear only here
    # Add this before both visualization functions
    color_map = {
        'target': '#ff0000',      # Red
        'upstream_1': '#add8e6',  # Light blue
        'upstream_2': '#90ee90',  # Light green
        'downstream_1': '#ffff00', # Yellow
        'downstream_2': '#ffc0cb', # Pink
        'target_genes': '#d3d3d3', # Light gray
        'direct_targets': '#c0c0c0', # Silver (for non-TF direct targets)
        'hub_node': '#FBBF24',    # Amber gold (distinct from coral downstream)
        'ppi_node': '#800080',    # Purple
        'ppi_edge': '#8B4513',    # Saddle Brown
        'regular_edge': '#add8e6'  # Light blue
    }

    fig = plt.figure(figsize=(15, 12))

    # Get layout
    pos = get_network_layout(
        tf_network=tf_network,
        layout_type=layout_type,
        hub_centric=hub_centric,
        hubs=hubs,
        target_gene=target_gene,
        scale=layout_scale,
        min_dist=min_node_dist
    )

    # Handle case when ppi_tfs is None
    ppi_tfs = ppi_tfs or []

    # Set node colors and sizes
    node_colors = []
    node_sizes = []

    for node in tf_network.nodes():
        size = 1000 * node_size_factor
        color = color_map['target_genes']

        # Priority: target > PPI > hub > classification (new logic) > legacy fallback
        if node == target_gene:
            color = color_map['target']
            size *= 2
        elif node in ppi_tfs:
            color = color_map['ppi_node']
            size *= 1.5
        elif hubs and node in hubs and (hub_centric or color_hubs):
            color = color_map['hub_node']
            size *= 2
        elif node_classification and node in node_classification:
            # New classification logic (feedback / upstream / downstream / *_only)
            cls = node_classification[node]
            cat, lvl = cls[0], cls[1]
            color = _get_node_color_v2(cat, lvl)
            # Level 1 is drawn larger
            if lvl == 1:
                size *= 1.5
        elif node in regulators_by_level['upstream_1']:
            # legacy fallback (when no classification is available)
            color = color_map['upstream_1']
            size *= 1.5
        elif node in regulators_by_level['upstream_2']:
            color = color_map['upstream_2']
        elif node in regulators_by_level['downstream_1']:
            color = color_map['downstream_1']
            size *= 1.5
        elif node in regulators_by_level['downstream_2']:
            color = color_map['downstream_2']
        elif node in regulators_by_level.get('direct_targets', set()):
            color = color_map['direct_targets']
            size *= 1.0  # Normal size

        node_colors.append(color)
        node_sizes.append(size)

    # Draw nodes
    nx.draw_networkx_nodes(tf_network, pos,
                          node_color=node_colors,
                          node_size=node_sizes,
                          alpha=node_alpha)

    # Classify edges
    regular_edges = []
    ppi_edges = []
    regulation_edges = []

    for u, v, data in tf_network.edges(data=True):
        edge_type = data.get('type', 'normal')
        if edge_type == 'ppi':
            ppi_edges.append((u, v))
        elif edge_type == 'regulation':
            regulation_edges.append((u, v))
        else:
            regular_edges.append((u, v))

    # Set edge colors
    edge_colors = [
        get_edge_color(source, regulators_by_level, color_map, target_gene, ppi_tfs, hubs)
        for source, _ in tf_network.edges()
    ]

    # Draw regular edges
    if regular_edges:
        nx.draw_networkx_edges(tf_network, pos,
                             edgelist=regular_edges,
                             width=2.0 * edge_width_factor,
                             edge_color=edge_colors,
                             arrows=True,
                             arrowsize=20,
                             alpha=edge_alpha,
                             min_source_margin=15,
                             min_target_margin=20)

    # Draw PPI edges (undirected)
    if ppi_edges:
        nx.draw_networkx_edges(tf_network, pos,
                             edgelist=ppi_edges,
                             width=2.5 * edge_width_factor,
                             edge_color=edge_colors,
                             arrows=False,
                             alpha=edge_alpha,
                             style='dashed',
                             min_source_margin=15,
                             min_target_margin=15)

    # Draw regulation edges (directed)
    if regulation_edges:
        nx.draw_networkx_edges(tf_network, pos,
                             edgelist=regulation_edges,
                             width=2.5 * edge_width_factor,
                             edge_color=edge_colors,
                             arrows=True,
                             arrowsize=20,
                             alpha=edge_alpha,
                             style='solid',
                             min_source_margin=15,
                             min_target_margin=20)

    # Draw labels
    nx.draw_networkx_labels(tf_network, pos, font_size=font_size,
                          font_weight='bold')

    # Create legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w',
                  label=f'Target ({target_gene})',
                  markerfacecolor=color_map['target'], markersize=15),
    ]

    # Hub: shown in legend when colored (hub_centric or color_hubs) and hubs is specified
    if hubs and (hub_centric or color_hubs):
        legend_elements.append(
            plt.Line2D([0], [0], marker='o', color='w',
                      label=f'Hub Nodes ({len(hubs)})',
                      markerfacecolor=color_map['hub_node'], markersize=15)
        )

    if ppi_tfs:
        legend_elements.extend([
            plt.Line2D([0], [0], marker='o', color='w',
                      label='PPI Transcription Factors',
                      markerfacecolor=color_map['ppi_node'], markersize=15),
            plt.Line2D([0], [0], color=color_map['ppi_edge'],
                      label='PPI Interactions',
                      linewidth=3),
            plt.Line2D([0], [0], color=color_map['ppi_edge'],
                      label='PPI TF Regulations',
                      linewidth=3, marker='>', markersize=10)
        ])

    if node_classification:
        # Only show (category, level) combinations that actually occur in the legend
        present = set()
        for cls in node_classification.values():
            if cls is None:
                continue
            cat = cls[0]
            lvl = cls[1] if cls[1] is not None else 99
            if cat == 'target':
                continue
            # _only variants share the same color as normal, so merge them for display
            base_cat = cat.replace('_only', '')
            present.add((base_cat, min(lvl, 3)))

        legend_specs = [
            # (category, level, label, marker_size)
            ('upstream',   1, 'Upstream L1 (closer via regulator path)', 15),
            ('upstream',   2, 'Upstream L2', 12),
            ('upstream',   3, 'Upstream L3+', 10),
            ('downstream', 1, 'Downstream L1 (closer via target path)', 15),
            ('downstream', 2, 'Downstream L2', 12),
            ('downstream', 3, 'Downstream L3+', 10),
            ('feedback',   1, 'Feedback L1 (true mutual)', 15),
            ('feedback',   2, 'Feedback L2', 12),
            ('feedback',   3, 'Feedback L3+', 10),
            ('cross_chain', 99, 'Cross-chain only', 12),
        ]
        for cat, lvl, label, size in legend_specs:
            if (cat, lvl) in present:
                color = _get_node_color_v2(cat, lvl)
                legend_elements.append(
                    plt.Line2D([0], [0], marker='o', color='w', label=label,
                              markerfacecolor=color, markersize=size)
                )

        # Direct targets (non-TF) are outside classification, so shown separately
        if regulators_by_level.get('direct_targets'):
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w', label='Direct Targets (non-TF)',
                          markerfacecolor=color_map['direct_targets'], markersize=15)
            )
    else:
        # legacy legend
        legend_elements.extend([
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Upstream (1st)',
                      markerfacecolor=color_map['upstream_1'], markersize=15),
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Upstream (2nd)',
                      markerfacecolor=color_map['upstream_2'], markersize=15),
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Downstream (1st)',
                      markerfacecolor=color_map['downstream_1'], markersize=15),
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Downstream (2nd)',
                      markerfacecolor=color_map['downstream_2'], markersize=15),
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Direct Targets (non-TF)',
                      markerfacecolor=color_map['direct_targets'], markersize=15),
            plt.Line2D([0], [0], marker='o', color='w',
                      label='Target Genes',
                      markerfacecolor=color_map['target_genes'], markersize=15)
        ])

    plt.legend(handles=legend_elements, loc='center left',
              bbox_to_anchor=(1, 0.5))
    plt.title(f"Gene Regulatory Network Centered on {target_gene}")
    plt.axis('off')
    st.pyplot(fig)



def create_interactive_network(tf_network: nx.DiGraph,
                             regulators_by_level: Dict[str, Set[str]],
                             target_gene: str,
                             ppi_tfs: Optional[List[str]] = None,
                             font_size: int = 12,
                             node_size_factor: float = 1.0,
                             edge_width_factor: float = 1.0,
                             height: int = 600,
                             layout_type: str = "static_spring",
                             layout_seed: int = 42,
                             hub_centric: bool = False,
                             color_hubs: bool = True,
                             hubs: Optional[Set[str]] = None,
                             node_classification: Optional[Dict[str, Tuple]] = None) -> None:

    height_px = f"{height}px"
    net = Network(height=height_px, width="100%", bgcolor="#ffffff",
                 font_color="black", directed=True)

    # Handle case when ppi_tfs is None
    ppi_tfs = ppi_tfs or []

    # Define color map
    color_map = {
        'target': '#ff0000',      # Red
        'upstream_1': '#add8e6',  # Light blue
        'upstream_2': '#90ee90',  # Light green
        'downstream_1': '#ffff00', # Yellow
        'downstream_2': '#ffc0cb', # Pink
        'target_genes': '#d3d3d3', # Light gray
        'direct_targets': '#c0c0c0', # Silver (for non-TF direct targets)
        'hub_node': '#FBBF24',    # Amber gold (distinct from coral downstream)
        'ppi_node': '#800080',    # Purple
        'ppi_edge': '#8B4513',    # Saddle Brown
        'regular_edge': '#add8e6'  # Light blue
    }

    # Define layout options
    _ui_kwargs = st.session_state.get('layout_kwargs', {}) if hasattr(st, 'session_state') else {}
    layout_options = {
    "static_spring": {"physics": {"enabled": False}},
    "barnes_hut": {
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": _ui_kwargs.get('bh_gravitational_constant', -500),
                "centralGravity": 0.8,
                "springLength": _ui_kwargs.get('bh_spring_length', 80),
                "springConstant": 0.01,
                "damping": _ui_kwargs.get('bh_damping', 0.5),
                "avoidOverlap": 1
            },
            "maxVelocity": 15,
            "minVelocity": 1,
            "timestep": 0.2,
            "stabilization": {
                "enabled": True,
                "iterations": 200,
                "updateInterval": 10,
                "onlyDynamicEdges": False,
                "fit": True
            }
        }
    },
"hierarchical": {
    "layout": {
        "hierarchical": {
            "enabled": True,
            "direction": _ui_kwargs.get('h_direction', "UD"),
            "sortMethod": "directed",
            "levelSeparation": _ui_kwargs.get('h_level_separation', 120),
            "nodeSpacing": _ui_kwargs.get('h_node_spacing', 150),
            "treeSpacing": 200,
            "blockShifting": True,
            "edgeMinimization": True,
            "parentCentralization": True,
            "improvedLayout": True,
            "levelBias": 0.0,
        }
    },
    "edges": {
        "smooth": {
            "enabled": True,
            "type": "cubicBezier",
            "roundness": 0.5
        }
    },
    "physics": {
        "enabled": True,
        "hierarchicalRepulsion": {
            "centralGravity": 0.0,
            "springLength": 100,
            "springConstant": 0.01,
            "nodeDistance": 80,
            "damping": 0.3
        },
        "solver": "hierarchicalRepulsion",
        "stabilization": {
            "enabled": True,
            "iterations": 1000,
            "updateInterval": 10,
            "fit": True
        }
    }
},
    "force_atlas2": {
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": _ui_kwargs.get('fa_gravitational_constant', -50),
                "centralGravity": _ui_kwargs.get('fa_central_gravity', 0.01),
                "springLength": _ui_kwargs.get('fa_spring_length', 100),
                "springConstant": 0.08
            }
        }
    },
    "repulsion": {
        "physics": {
            "repulsion": {
                "nodeDistance": _ui_kwargs.get('rp_node_distance', 200),
                "centralGravity": _ui_kwargs.get('rp_central_gravity', 0.2),
                "springLength": _ui_kwargs.get('rp_spring_length', 200),
                "springConstant": 0.05
            }
        }
    },
    "hierarchical_sugiyama": {
        "layout": {
            "hierarchical": {
                "enabled": True,
                "direction": "UD",
                "sortMethod": "directed",
                "levelSeparation": 150,     # Larger level separation
                "nodeSpacing": 200,         # Increased node spacing
                "treeSpacing": 300,         # Increased tree spacing
                "blockShifting": True,
                "edgeMinimization": True,
                "parentCentralization": False,  # Disable centralization
                "improvedLayout": True,
                "shakeTowards": "roots"     # Bias towards root nodes
            }
        },
        "edges": {
            "smooth": {
                "enabled": True,
                "type": "straightCross",    # Straight edges for clearer direction
                "forceDirection": "horizontal"
            },
            "arrows": {
                "to": {"enabled": True, "scaleFactor": 1.2}  # Emphasize arrows
            }
        },
        "physics": {
            "enabled": False  # Disable physics to fix hierarchy
        }
    }
    }

    # Advanced layouts (sfdp/fa2/netgraph) are placed at static coordinates, physics off
    _STATIC_POS_LAYOUTS = {"static_spring", "sfdp", "forceatlas2", "netgraph_community"}

    # Calculate hub-centric layout
    if hub_centric and hubs:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub genes and target gene at center
        hub_nodes = set(hubs) | {target_gene}
        n_hubs = len(hub_nodes)

        # Arrange in circular pattern near center
        for i, hub in enumerate(hub_nodes):
            angle = 2 * np.pi * i / n_hubs
            r = 0.3  # Distance from center
            pos[hub] = np.array([
                center_x + r * np.cos(angle),
                center_y + r * np.sin(angle)
            ])

        # Place other nodes on the outer side
        for node in tf_network.nodes():
            if node not in hub_nodes:
                current_pos = pos[node]
                direction = current_pos - np.array([center_x, center_y])
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    pos[node] = np.array([center_x, center_y]) + direction * 1.0
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        pos, used = _compute_advanced_layout(
            tf_network, layout_type, scale=1.0, fallback='kamada_kawai',
            **_ui_kwargs,
        )
        if used != layout_type:
            try:
                st.caption(f"⚠ {layout_type} unavailable, using {used}")
            except Exception:
                pass
    else:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)

    # Select and apply layout (pyvis physics settings; advanced layouts are treated as static, so skip)
    if layout_type in layout_options:
        net.options = layout_options[layout_type]


    # Add nodes
    for node in tf_network.nodes():
        size = 20 * node_size_factor
        color = color_map['target_genes']
        node_title = node  # default tooltip

        if node == target_gene:
            color = color_map['target']
            size *= 2
            node_title = f"<b>{node}</b><br>Target gene"
        elif node in ppi_tfs:
            color = color_map['ppi_node']
            size *= 1.5
        elif hubs and node in hubs and (hub_centric or color_hubs):
            color = color_map['hub_node']
            size *= 2
        elif node_classification and node in node_classification:
            cls = node_classification[node]
            cat, lvl = cls[0], cls[1]
            color = _get_node_color_v2(cat, lvl)
            if lvl == 1:
                size *= 1.5
            node_title = _format_node_tooltip(node, cls, target_gene)
        elif node in regulators_by_level['upstream_1']:
            color = color_map['upstream_1']
            size *= 1.5
        elif node in regulators_by_level['upstream_2']:
            color = color_map['upstream_2']
        elif node in regulators_by_level['downstream_1']:
            color = color_map['downstream_1']
            size *= 1.5
        elif node in regulators_by_level['downstream_2']:
            color = color_map['downstream_2']
        elif node in regulators_by_level.get('direct_targets', set()):
            color = color_map['direct_targets']
            size *= 1.0  # Normal size

        if layout_type in _STATIC_POS_LAYOUTS:
            x, y = pos[node]
            x = x * 500
            y = y * 500
            net.add_node(node, label=node, color=color, size=size, title=node_title,
                        font={'size': font_size}, x=x, y=y, physics=False)
        else:
            net.add_node(node, label=node, color=color, size=size, title=node_title,
                        font={'size': font_size})

    # Classify edges
    regular_edges = []
    ppi_edges = []
    regulation_edges = []

    for u, v, data in tf_network.edges(data=True):
        edge_type = data.get('type', 'normal')
        if edge_type == 'ppi':
            ppi_edges.append((u, v))
        elif edge_type == 'regulation':
            regulation_edges.append((u, v))
        else:
            regular_edges.append((u, v))

    # 1. Regular edges
    for u, v in regular_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.0 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_gene, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}},
                    physics=True)

    # 2. PPI edges (undirected)
    for u, v in ppi_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        net.add_edge(u, v, width=width, color=color_map['ppi_edge'],
                    arrows={'to': {'enabled': False}},
                    physics=True)

    # 3. Regulation edges (directed)
    for u, v in regulation_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_gene, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}},
                    physics=True)

    # Fix JavaScript-based control
    javascript_code = '''
<script>
window.addEventListener('load', function() {
    let stabilizationTimeout;
    let isStabilized = false;
    let forceStopTimeout;

    function disablePhysics() {
        if (!isStabilized && typeof network !== 'undefined') {
            network.setOptions({physics: {enabled: false}});
            network.stabilize(0);  // Force stabilization
            isStabilized = true;
        }
    }

    // Short timeout (5 seconds)
    stabilizationTimeout = setTimeout(disablePhysics, 5000);

    // Absolute timeout (8 seconds)
    forceStopTimeout = setTimeout(function() {
        if (!isStabilized) {
            console.log("Force stopping physics after absolute timeout");
            disablePhysics();
        }
    }, 8000);

    if (typeof network !== 'undefined') {
        network.on("stabilizationIterationsDone", function() {
            clearTimeout(stabilizationTimeout);
            clearTimeout(forceStopTimeout);
            disablePhysics();
        });

        network.on("stabilizationProgress", function(params) {
            let progress = Math.round((params.iterations / params.total) * 100);
            if (progress >= 80) {  // Stop at 80%
                clearTimeout(stabilizationTimeout);
                clearTimeout(forceStopTimeout);
                disablePhysics();
            }
        });

        // Stop on any user interaction
        ['click', 'dragStart', 'zoom'].forEach(function(event) {
            network.on(event, function() {
                if (!isStabilized) {
                    clearTimeout(stabilizationTimeout);
                    clearTimeout(forceStopTimeout);
                    disablePhysics();
                }
            });
        });
    }
});
</script>
    '''

    # Physics simulation control (for barnes_hut)
    if layout_type == "barnes_hut":
        net.html = net.html.replace('</head>',
            '''
            <script>
            window.addEventListener('load', function() {
                // Force stop physics simulation after 30 seconds
                setTimeout(function() {
                    if (network) {
                        network.setOptions({physics: {enabled: false}});
                        console.log("Physics simulation stopped by timeout");
                    }
                }, 30000);

                // Post-stabilization processing
                network.on("stabilizationIterationsDone", function() {
                    console.log("Stabilization finished");
                    network.setOptions({physics: {enabled: false}});
                });

                // Progress bar processing
                network.on("stabilizationProgress", function(params) {
                    console.log(params.iterations + " / " + params.total);
                });
            });
            </script>
            </head>
            ''')

    # Save and display network
    # pyvis API version compatibility: newer versions have generate_html(), older only write_html()
    try:
        html_content = net.generate_html()
    except AttributeError:
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as tmp:
            tmp_path = tmp.name
        try:
            net.write_html(tmp_path, notebook=False)
            with open(tmp_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
        finally:
            import os as _os
            try:
                _os.unlink(tmp_path)
            except OSError:
                pass

    # Inline the pyvis 0.3+ <script src="lib/bindings/utils.js">
    html_content = _inline_pyvis_utils_js(html_content)

    _render_pyvis_inline(html_content, height=height)



def save_static_network(tf_network: nx.DiGraph,
                       regulators_by_level: Dict[str, Set[str]],
                       target_gene: str,
                       output_path: str,
                       ppi_tfs: Optional[List[str]] = None,
                       font_size: int = 12,
                       node_size_factor: float = 1.0,
                       edge_width_factor: float = 1.0,
                       hub_centric: bool = False,
                       color_hubs: bool = True,
                       hubs: Optional[Set[str]] = None,
                       format: str = 'png',
                       node_alpha: float = 0.7,
                       edge_alpha: float = 0.6,
                       layout_type: str = "spring",
                       layout_scale: float = 3.0,
                       min_node_dist: float = 0.2,
                       node_classification: Optional[Dict[str, Tuple]] = None) -> None:

    if format.lower() not in ['png', 'pdf']:
        raise ValueError("Format must be either 'png' or 'pdf'")

    if not output_path.lower().endswith(f'.{format}'):
        output_path = f"{output_path}.{format}"

    plt.clf()
    fig = plt.figure(figsize=(15, 12))

    # Pass through all parameters except format
    visualize_static_network(
        tf_network=tf_network,
        regulators_by_level=regulators_by_level,
        target_gene=target_gene,
        ppi_tfs=ppi_tfs,
        font_size=font_size,
        node_size_factor=node_size_factor,
        edge_width_factor=edge_width_factor,
        hub_centric=hub_centric,
        color_hubs=color_hubs,
        hubs=hubs,
        node_alpha=node_alpha,
        edge_alpha=edge_alpha,
        layout_type=layout_type,
        layout_scale=layout_scale,
        min_node_dist=min_node_dist,
        node_classification=node_classification,
    )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight',
                dpi=300 if format == 'png' else 600)
    plt.close(fig)




def save_interactive_network(tf_network: nx.DiGraph,
                            regulators_by_level: Dict[str, Set[str]],
                            target_gene: str,
                            output_path: str,
                            ppi_tfs: Optional[List[str]] = None,
                            font_size: int = 12,
                            node_size_factor: float = 1.0,
                            edge_width_factor: float = 1.0,
                            height: int = 600,
                            layout_type: str = "static_spring",
                            layout_seed: int = 42,
                            hub_centric: bool = False,
                            hubs: Optional[Set[str]] = None,
                            color_hubs: bool = True,
                            node_classification: Optional[Dict[str, Tuple]] = None) -> None:
    height_px = f"{height}px"

    net = Network(height=height_px, width="100%", bgcolor="#ffffff",
                 font_color="black", directed=True)

    # Handle case when ppi_tfs is None
    ppi_tfs = ppi_tfs or []

    # Add this before both visualization functions
    color_map = {
        'target': '#ff0000',      # Red
        'upstream_1': '#add8e6',  # Light blue
        'upstream_2': '#90ee90',  # Light green
        'downstream_1': '#ffff00', # Yellow
        'downstream_2': '#ffc0cb', # Pink
        'target_genes': '#d3d3d3', # Light gray
        'direct_targets': '#c0c0c0', # Silver (for non-TF direct targets)
        'hub_node': '#FBBF24',    # Amber gold (distinct from coral downstream)
        'ppi_node': '#800080',    # Purple
        'ppi_edge': '#8B4513',    # Saddle Brown
        'regular_edge': '#add8e6'  # Light blue
    }

    # Define layout options
    layout_options = {
    "static_spring": {"physics": {"enabled": False}},
    "barnes_hut": {
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": -500,
                "centralGravity": 0.8,
                "springLength": 80,
                "springConstant": 0.01,
                "damping": 0.5,
                "avoidOverlap": 1
            },
            "maxVelocity": 15,
            "minVelocity": 1,
            "timestep": 0.2,
            "stabilization": {
                "enabled": True,
                "iterations": 200,
                "updateInterval": 10,
                "onlyDynamicEdges": False,
                "fit": True
            }
        }
    },
"hierarchical": {
    "layout": {
        "hierarchical": {
            "enabled": True,
            "direction": "UD",
            "sortMethod": "directed",   # Directed graph optimization
            "levelSeparation": 120,     # Increased level separation
            "nodeSpacing": 150,         # Increased horizontal spacing
            "treeSpacing": 200,         # Increased tree spacing
            "blockShifting": True,
            "edgeMinimization": True,
            "parentCentralization": True,
            "improvedLayout": True,
            "levelBias": 0.0,           # Remove bias
        }
    },
    "edges": {
        "smooth": {
            "enabled": True,
            "type": "cubicBezier",      # Change edge rendering method
            "roundness": 0.5
        }
    },
    "physics": {
        "enabled": True,
        "hierarchicalRepulsion": {
            "centralGravity": 0.0,      # Disable central gravity
            "springLength": 100,
            "springConstant": 0.01,
            "nodeDistance": 80,
            "damping": 0.3
        },
        "solver": "hierarchicalRepulsion",
        "stabilization": {
            "enabled": True,
            "iterations": 1000,         # Increase iteration count
            "updateInterval": 10,
            "fit": True
        }
    }
},
    "force_atlas2": {
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": -50,
                "centralGravity": 0.01,
                "springLength": 100,
                "springConstant": 0.08
            }
        }
    },
    "repulsion": {
        "physics": {
            "repulsion": {
                "nodeDistance": 200,
                "centralGravity": 0.2,
                "springLength": 200,
                "springConstant": 0.05
            }
        }
    }
    }
    # Advanced layouts (sfdp/fa2/netgraph) are placed at static coordinates, physics off
    _STATIC_POS_LAYOUTS = {"static_spring", "sfdp", "forceatlas2", "netgraph_community"}

    # Calculate hub-centric layout
    if hub_centric and hubs:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub genes and target gene at center
        hub_nodes = set(hubs) | {target_gene}
        n_hubs = len(hub_nodes)

        # Arrange in circular pattern near center
        for i, hub in enumerate(hub_nodes):
            angle = 2 * np.pi * i / n_hubs
            r = 0.3  # Distance from center
            pos[hub] = np.array([
                center_x + r * np.cos(angle),
                center_y + r * np.sin(angle)
            ])

        # Place other nodes on the outer side
        for node in tf_network.nodes():
            if node not in hub_nodes:
                current_pos = pos[node]
                direction = current_pos - np.array([center_x, center_y])
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    pos[node] = np.array([center_x, center_y]) + direction * 1.0
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        pos, used = _compute_advanced_layout(
            tf_network, layout_type, scale=1.0, fallback='kamada_kawai',
            **_ui_kwargs,
        )
        if used != layout_type:
            try:
                st.caption(f"⚠ {layout_type} unavailable, using {used}")
            except Exception:
                pass
    else:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)

    # Select and apply layout (pyvis physics settings; advanced layouts are treated as static, so skip)
    if layout_type in layout_options:
        net.options = layout_options[layout_type]

    # Add nodes
    for node in tf_network.nodes():
        size = 20 * node_size_factor
        color = color_map['target_genes']
        node_title = node

        if node == target_gene:
            color = color_map['target']
            size *= 2
            node_title = f"<b>{node}</b><br>Target gene"
        elif node in ppi_tfs:
            color = color_map['ppi_node']
            size *= 1.5
        elif hubs and node in hubs and (hub_centric or color_hubs):
            color = color_map['hub_node']
            size *= 2
        elif node_classification and node in node_classification:
            cls = node_classification[node]
            cat, lvl = cls[0], cls[1]
            color = _get_node_color_v2(cat, lvl)
            if lvl == 1:
                size *= 1.5
            node_title = _format_node_tooltip(node, cls, target_gene)
        elif node in regulators_by_level['upstream_1']:
            color = color_map['upstream_1']
            size *= 1.5
        elif node in regulators_by_level['upstream_2']:
            color = color_map['upstream_2']
        elif node in regulators_by_level['downstream_1']:
            color = color_map['downstream_1']
            size *= 1.5
        elif node in regulators_by_level['downstream_2']:
            color = color_map['downstream_2']

        if layout_type in _STATIC_POS_LAYOUTS:
            x, y = pos[node]
            x = x * 500
            y = y * 500
            net.add_node(node, label=node, color=color, size=size, title=node_title,
                        font={'size': font_size}, x=x, y=y, physics=False)
        else:
            net.add_node(node, label=node, color=color, size=size, title=node_title,
                        font={'size': font_size})

    # Classify edges
    regular_edges = []
    ppi_edges = []
    regulation_edges = []

    for u, v, data in tf_network.edges(data=True):
        edge_type = data.get('type', 'normal')
        if edge_type == 'ppi':
            ppi_edges.append((u, v))
        elif edge_type == 'regulation':
            regulation_edges.append((u, v))
        else:
            regular_edges.append((u, v))

    # 1. Regular edges
    for u, v in regular_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.0 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_gene, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
            arrows={'to': {'enabled': True, 'scaleFactor': 1}},
            physics=True)

    # 2. PPI edges (undirected)
    for u, v in ppi_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        net.add_edge(u, v, width=width, color=color_map['ppi_edge'],
                    arrows={'to': {'enabled': False}},
                    physics=True)

    # 3. Regulation edges (directed)
    for u, v in regulation_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_gene, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}},
                    physics=True)

    # Fix JavaScript-based control
    javascript_code = '''
<script>
window.addEventListener('load', function() {
    let stabilizationTimeout;
    let isStabilized = false;
    let forceStopTimeout;

    function disablePhysics() {
        if (!isStabilized && typeof network !== 'undefined') {
            network.setOptions({physics: {enabled: false}});
            network.stabilize(0);  // Force stabilization
            isStabilized = true;
        }
    }

    // Short timeout (5 seconds)
    stabilizationTimeout = setTimeout(disablePhysics, 5000);

    // Absolute timeout (8 seconds)
    forceStopTimeout = setTimeout(function() {
        if (!isStabilized) {
            console.log("Force stopping physics after absolute timeout");
            disablePhysics();
        }
    }, 8000);

    if (typeof network !== 'undefined') {
        network.on("stabilizationIterationsDone", function() {
            clearTimeout(stabilizationTimeout);
            clearTimeout(forceStopTimeout);
            disablePhysics();
        });

        network.on("stabilizationProgress", function(params) {
            let progress = Math.round((params.iterations / params.total) * 100);
            if (progress >= 80) {  // Stop at 80%
                clearTimeout(stabilizationTimeout);
                clearTimeout(forceStopTimeout);
                disablePhysics();
            }
        });

        // Stop on any user interaction
        ['click', 'dragStart', 'zoom'].forEach(function(event) {
            network.on(event, function() {
                if (!isStabilized) {
                    clearTimeout(stabilizationTimeout);
                    clearTimeout(forceStopTimeout);
                    disablePhysics();
                }
            });
        });
    }
});
</script>
    '''

    # Physics simulation control (for barnes_hut)
    if layout_type == "barnes_hut":
        net.html = net.html.replace('</head>',
            '''
            <script>
            window.addEventListener('load', function() {
                // Force stop physics simulation after 30 seconds
                setTimeout(function() {
                    if (network) {
                        network.setOptions({physics: {enabled: false}});
                        console.log("Physics simulation stopped by timeout");
                    }
                }, 30000);

                // Post-stabilization processing
                network.on("stabilizationIterationsDone", function() {
                    console.log("Stabilization finished");
                    network.setOptions({physics: {enabled: false}});
                });

                // Progress bar processing
                network.on("stabilizationProgress", function(params) {
                    console.log(params.iterations + " / " + params.total);
                });
            });
            </script>
            </head>
            ''')

    # Save network to file
    # pyvis API version compatibility
    try:
        html_content = net.generate_html()
        # Also inline utils.js on file save (reduces environment dependency)
        html_content = _inline_pyvis_utils_js(html_content)
        with open(output_path, 'w', encoding='utf-8') as out:
            out.write(html_content)
    except AttributeError:
        net.write_html(output_path, notebook=False)


def add_save_buttons_to_main(st, filtered_network, regulators_by_level, target_gene,
                             font_size, node_size, edge_width, viz_height,
                             interactive_layout, static_layout, static_format,
                             ppi_tfs=None, hub_centric=False, color_hubs=True, hubs=None,
                             node_alpha=0.7, edge_alpha=0.6,
                             node_classification=None):

    """Save buttons for network visualizations"""
    import os
    import base64

    st.subheader("Save Visualizations")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Static Network**")

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{static_format}') as tmp_file:
                save_static_network(
                    tf_network=filtered_network,
                    regulators_by_level=regulators_by_level,
                    target_gene=target_gene,
                    output_path=tmp_file.name,
                    ppi_tfs=ppi_tfs,
                    font_size=font_size,
                    node_size_factor=node_size,
                    edge_width_factor=edge_width,
                    hub_centric=hub_centric,
                    hubs=hubs,
                    format=static_format,
                    node_alpha=node_alpha,
                    edge_alpha=edge_alpha,
                    layout_type=static_layout,
                    node_classification=node_classification,
                )
                tmp_file_path = tmp_file.name

            with open(tmp_file_path, "rb") as file:
                base64_file = base64.b64encode(file.read()).decode('utf-8')

            href = f'<a href="data:application/octet-stream;base64,{base64_file}" download="{target_gene}_network.{static_format}">Download Static Network ({static_format.upper()})</a>'
            st.markdown(href, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error creating static network file: {e}")
        finally:
            if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)

    with col2:
        st.write("**Interactive Network**")
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html') as tmp_file:
                save_interactive_network(
                    tf_network=filtered_network,
                    regulators_by_level=regulators_by_level,
                    target_gene=target_gene,
                    output_path=tmp_file.name,
                    ppi_tfs=ppi_tfs,
                    font_size=font_size,
                    node_size_factor=node_size,
                    edge_width_factor=edge_width,
                    height=viz_height,
                    layout_type=interactive_layout,
                    hub_centric=hub_centric,
                    color_hubs=color_hubs,
                    hubs=hubs,
                    node_classification=node_classification,
                )
                tmp_file_path = tmp_file.name

            with open(tmp_file_path, "rb") as file:
                base64_file = base64.b64encode(file.read()).decode('utf-8')

            href = f'<a href="data:text/html;base64,{base64_file}" download="{target_gene}_network.html">Download Interactive Network (HTML)</a>'
            st.markdown(href, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error creating interactive network file: {e}")
        finally:
            if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)


def get_hub_nodes(method: str, network: nx.DiGraph,
                  centrality_data: Dict[str, Dict],
                  n: int = 5, percentile: float = 0.9,
                  extended_data: Dict = None) -> Set[str]:
    """
    Identify hub nodes using the specified method

    Args:
        method: Hub identification method
        network: Network graph
        centrality_data: Centrality metrics data
            (weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector)
        n: Top N (for centrality-based methods)
        percentile: Percentile threshold (for traditional hub methods)
        extended_data: Additional centrality data (HITS, In/Out Degree, etc.)
    """
    weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector = centrality_data
    if extended_data is None:
        extended_data = {}

    if method == "top_degree":
        return {node for node, _ in sorted(weighted_degree.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_pagerank":
        return {node for node, _ in sorted(weighted_pagerank.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_betweenness":
        return {node for node, _ in sorted(weighted_between.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_eigenvector":
        return {node for node, _ in sorted(weighted_eigenvector.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_hits_authority":
        authorities = extended_data.get('hits_authorities', {})
        if not authorities:
            _, authorities = calculate_hits_scores(network)
        return {node for node, _ in sorted(authorities.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_hits_hub":
        hubs_scores = extended_data.get('hits_hubs', {})
        if not hubs_scores:
            hubs_scores, _ = calculate_hits_scores(network)
        return {node for node, _ in sorted(hubs_scores.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_out_degree":
        out_deg = extended_data.get('out_degree', {})
        if not out_deg:
            _, out_deg = calculate_in_out_degree(network)
        return {node for node, _ in sorted(out_deg.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_in_degree":
        in_deg = extended_data.get('in_degree', {})
        if not in_deg:
            in_deg, _ = calculate_in_out_degree(network)
        return {node for node, _ in sorted(in_deg.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "degree_hub":
        return identify_hubs_weighted(network, weight_threshold=percentile/100)
    elif method == "bottleneck_hub":
        return identify_bottlenecks_weighted(network, betweenness_threshold=percentile/100)
    elif method == "common_hub":
        hubs = identify_hubs_weighted(network, weight_threshold=percentile/100)
        bottlenecks = identify_bottlenecks_weighted(network, betweenness_threshold=percentile/100)
        return hubs & bottlenecks

    return set()


# ============================================================
# Feature 1: Community Detection (Louvain/Leiden)
# ============================================================

def detect_communities(network: nx.DiGraph, method: str = "louvain",
                       resolution: float = 1.0) -> Dict[str, int]:
    """
    Detect communities in the network using Louvain or Leiden algorithm.

    Args:
        network: NetworkX DiGraph
        method: "louvain" or "leiden"
        resolution: Resolution parameter (higher = more communities)

    Returns:
        Dictionary mapping node -> community_id
    """
    undirected = network.to_undirected()

    if method == "louvain":
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(
                undirected, weight='weight', resolution=resolution, random_state=42
            )
            return partition
        except ImportError:
            # Fallback to networkx built-in
            communities = nx.community.louvain_communities(
                undirected, weight='weight', resolution=resolution, seed=42
            )
            partition = {}
            for i, comm in enumerate(communities):
                for node in comm:
                    partition[node] = i
            return partition

    elif method == "leiden":
        try:
            import leidenalg
            import igraph as ig

            # Convert NetworkX to igraph
            mapping = {node: i for i, node in enumerate(undirected.nodes())}
            reverse_mapping = {i: node for node, i in mapping.items()}

            edges = [(mapping[u], mapping[v]) for u, v in undirected.edges()]
            weights = [undirected[u][v].get('weight', 1.0) for u, v in undirected.edges()]

            g = ig.Graph(n=len(mapping), edges=edges, directed=False)
            g.es['weight'] = weights

            part = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                weights='weight', resolution_parameter=resolution, seed=42
            )

            partition = {}
            for i, comm in enumerate(part):
                for node_idx in comm:
                    partition[reverse_mapping[node_idx]] = i
            return partition

        except ImportError:
            st.warning("leidenalg not installed. Falling back to Louvain.")
            return detect_communities(network, method="louvain", resolution=resolution)

    return {}


def compute_community_stats(network: nx.DiGraph, partition: Dict[str, int]) -> pd.DataFrame:
    """Compute statistics for each community."""
    communities = defaultdict(list)
    for node, comm_id in partition.items():
        communities[comm_id].append(node)

    results = []
    for comm_id, members in sorted(communities.items()):
        subgraph = network.subgraph(members)
        internal_edges = subgraph.number_of_edges()
        results.append({
            'Community': comm_id,
            'Size': len(members),
            'Internal Edges': internal_edges,
            'Density': nx.density(subgraph) if len(members) > 1 else 0,
            'Members': ', '.join(sorted(members))
        })

    return pd.DataFrame(results)


# ============================================================
# Feature 2: Feed-Forward Loop (FFL) Detection
# ============================================================

def detect_feed_forward_loops(network: nx.DiGraph, regulon_data: dict,
                              adjacencies_data: dict = None) -> List[dict]:
    """
    Detect Feed-Forward Loops: TF_A -> TF_B -> Target AND TF_A -> Target.
    Only considers TF->TF edges from the network and TF->target from regulon data.

    Args:
        network: The filtered TF network (DiGraph)
        regulon_data: Dict mapping TF -> set of target genes
        adjacencies_data: Dict[TF, Dict[target, importance]] for sorting targets

    Returns:
        List of FFL dictionaries
    """
    tfs_in_network = set(network.nodes())
    ffls = []

    for tf_a in tfs_in_network:
        if tf_a not in regulon_data:
            continue
        targets_a = regulon_data[tf_a]

        # Find TF_B that TF_A regulates (TF_A -> TF_B edge in network)
        successors_a = set(network.successors(tf_a))
        tf_b_candidates = successors_a & tfs_in_network

        for tf_b in tf_b_candidates:
            if tf_b == tf_a:
                continue
            if tf_b not in regulon_data:
                continue
            targets_b = regulon_data[tf_b]

            # Find common targets: TF_A -> Target AND TF_B -> Target
            common_targets = targets_a & targets_b

            if common_targets:
                # Get edge weights if available
                edge_ab = network[tf_a][tf_b].get('weight', 0)

                # Sort common targets by TF_A adjacencies importance
                if adjacencies_data and tf_a in adjacencies_data:
                    adj_a = adjacencies_data[tf_a]
                    sorted_targets = sorted(
                        common_targets,
                        key=lambda t: adj_a.get(t, 0.0),
                        reverse=True
                    )
                else:
                    sorted_targets = sorted(common_targets)

                ffls.append({
                    'TF_A': tf_a,
                    'TF_B': tf_b,
                    'n_common_targets': len(common_targets),
                    'common_targets_sorted': sorted_targets,
                    'edge_weight_A_B': edge_ab,
                    'type': 'coherent'  # default; could classify further
                })

    return ffls


def summarize_ffls(ffls: List[dict], top_n: int = 20,
                   adjacencies_data: dict = None) -> pd.DataFrame:
    """Create summary DataFrame of FFLs."""
    if not ffls:
        return pd.DataFrame()

    rows = []
    for ffl in ffls:
        tf_a = ffl['TF_A']
        targets = ffl['common_targets_sorted']
        adj_a = adjacencies_data.get(tf_a, {}) if adjacencies_data else {}

        # Format top targets with importance scores
        top_targets_strs = []
        for t in targets[:5]:
            imp = adj_a.get(t, None)
            if imp is not None:
                top_targets_strs.append(f"{t} ({imp:.2f})")
            else:
                top_targets_strs.append(t)

        rows.append({
            'TF_A (upstream)': tf_a,
            'TF_B (intermediate)': ffl['TF_B'],
            'Common Targets': ffl['n_common_targets'],
            'Edge Weight (A→B)': f"{ffl['edge_weight_A_B']:.4f}",
            'Top Targets (by importance)': ', '.join(top_targets_strs)
        })

    df = pd.DataFrame(rows)
    df = df.sort_values('Common Targets', ascending=False).head(top_n).reset_index(drop=True)
    return df


# ============================================================
# Feature 3: AUCell Score Integration
# ============================================================


def derive_metadata_from_barcodes(cell_ids: List[str], strategy: str = 'auto',
                                   separator: str = '_', n_parts: int = 1,
                                   custom_regex: str = '') -> pd.DataFrame:
    """Build a metadata DataFrame by extracting a group label from cell barcodes.

    strategy:
      - 'auto': strip the barcode pattern (_[ACGT]+(-[0-9]+)?$) -> sample prefix
      - 'first_n': split on separator and join the first n_parts pieces
      - 'last_n_strip': drop the barcode (last segment) and join the rest
      - 'regex': extract with custom_regex (group(1))
    """
    import re as _re_local
    sample = []
    if strategy == 'auto':
        pattern = _re_local.compile(r'[_-][ACGTNacgtn]+(?:-\d+)?$')
        for c in cell_ids:
            stripped = pattern.sub('', str(c))
            sample.append(stripped if stripped != str(c) else str(c))
    elif strategy == 'first_n':
        for c in cell_ids:
            parts = str(c).split(separator)
            sample.append(separator.join(parts[:max(1, n_parts)]))
    elif strategy == 'last_n_strip':
        for c in cell_ids:
            parts = str(c).split(separator)
            sample.append(separator.join(parts[:-max(1, n_parts)]) if len(parts) > n_parts else str(c))
    elif strategy == 'regex':
        try:
            r = _re_local.compile(custom_regex)
            for c in cell_ids:
                m = r.search(str(c))
                sample.append(m.group(1) if m and m.groups() else (m.group(0) if m else str(c)))
        except Exception:
            sample = list(cell_ids)
    else:
        sample = list(cell_ids)
    df = pd.DataFrame({'sample': sample}, index=cell_ids)
    return df


def load_aucell_from_loom(loom_file) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Extract the AUCell matrix and cell metadata simultaneously from a pySCENIC .loom file.

    Returns:
        (auc_mtx [cells x regulons], cell_meta [cells x annotations] or None)
    """
    try:
        import loompy
    except ImportError:
        raise ImportError("loompy is required to read loom files: pip install loompy")
    import tempfile, os as _os
    loom_file.seek(0)
    loom_bytes = loom_file.read()
    with tempfile.NamedTemporaryFile(suffix='.loom', delete=False) as tmp:
        tmp.write(loom_bytes)
        tmp_path = tmp.name
    try:
        # validate=False: pySCENIC's compound dtypes (Regulons, RegulonsAUC) violate
        # loom spec 3.0.0 but work fine in practice -> disable strict validation
        with loompy.connect(tmp_path, mode='r', validate=False) as lf:
            ca_keys = list(lf.ca.keys())
            if 'CellID' not in ca_keys:
                raise ValueError("loom must have a CellID column attribute")
            cell_ids = list(lf.ca['CellID'])
            if 'RegulonsAUC' in ca_keys:
                auc_struct = lf.ca['RegulonsAUC']
                regulon_names = list(auc_struct.dtype.names)
                auc_mtx = pd.DataFrame(
                    {r: auc_struct[r] for r in regulon_names},
                    index=cell_ids,
                )
            else:
                raise ValueError(f"RegulonsAUC ca not found in loom. Available ca: {ca_keys}")
            EXCLUDE = {'CellID', 'RegulonsAUC', 'Regulons', 'RegulonsCellAUC',
                       'embedding', 'Embeddings_X', 'Embeddings_Y'}
            meta_cols = {}
            for k in ca_keys:
                if k in EXCLUDE:
                    continue
                v = lf.ca[k]
                try:
                    if hasattr(v, 'dtype') and v.dtype.names is not None:
                        continue
                    if hasattr(v, 'ndim') and v.ndim > 1:
                        continue
                    if len(v) == len(cell_ids):
                        meta_cols[k] = v
                except Exception:
                    continue
            cell_meta = pd.DataFrame(meta_cols, index=cell_ids) if meta_cols else None
    finally:
        _os.unlink(tmp_path)
    return auc_mtx, cell_meta


def load_aucell_data(auc_file) -> pd.DataFrame:
    """
    Load AUCell matrix (regulons × cells or cells × regulons).
    Auto-detect orientation. Supports TSV/CSV and pySCENIC .loom files.
    """
    auc_file.seek(0)
    fname = getattr(auc_file, 'name', '')
    head = auc_file.read(8); auc_file.seek(0)
    is_loom = fname.lower().endswith('.loom') or head == b'\x89HDF\r\n\x1a\n'
    if is_loom:
        df, _ = load_aucell_from_loom(auc_file)
        return df
    df = pd.read_csv(auc_file, sep='\t', index_col=0)

    # Heuristic: if rows >> cols, it's likely cells × regulons
    # If cols >> rows, it's likely regulons × cells
    # Also check if index contains common TF suffixes like "(+)"
    has_regulon_index = any('(+)' in str(idx) or '(-)' in str(idx) for idx in df.index[:20])
    has_regulon_cols = any('(+)' in str(col) or '(-)' in str(col) for col in df.columns[:20])

    if has_regulon_index and not has_regulon_cols:
        # regulons as rows -> transpose to cells × regulons
        df = df.T
    elif not has_regulon_index and has_regulon_cols:
        # already cells × regulons
        pass
    elif df.shape[0] < df.shape[1]:
        # fewer rows = probably regulons × cells
        df = df.T

    return df


def load_cell_metadata(meta_file) -> pd.DataFrame:
    """Load cell metadata (cell barcode + group column)."""
    meta_file.seek(0)
    # Try tab-separated first, then comma
    try:
        df = pd.read_csv(meta_file, sep='\t', index_col=0)
        if df.shape[1] == 0:
            meta_file.seek(0)
            df = pd.read_csv(meta_file, sep=',', index_col=0)
    except Exception:
        meta_file.seek(0)
        df = pd.read_csv(meta_file, sep=',', index_col=0)
    return df


def run_aucell_differential(auc_mtx: pd.DataFrame, cell_meta: pd.DataFrame,
                            group_col: str, group1: str, group2: str) -> pd.DataFrame:
    """
    Run Wilcoxon rank-sum test for each regulon between two groups.

    Args:
        auc_mtx: cells × regulons DataFrame
        cell_meta: cell metadata with group column
        group_col: column name for grouping
        group1, group2: group labels

    Returns:
        DataFrame with regulon, mean_g1, mean_g2, log2FC, pvalue, padj, direction
    """
    cells_g1 = cell_meta[cell_meta[group_col] == group1].index
    cells_g2 = cell_meta[cell_meta[group_col] == group2].index

    # Intersect with AUCell matrix
    cells_g1 = [c for c in cells_g1 if c in auc_mtx.index]
    cells_g2 = [c for c in cells_g2 if c in auc_mtx.index]

    if len(cells_g1) < 2 or len(cells_g2) < 2:
        st.error(f"Not enough cells in groups: {group1}={len(cells_g1)}, {group2}={len(cells_g2)}")
        return pd.DataFrame()

    results = []
    for regulon in auc_mtx.columns:
        vals_g1 = auc_mtx.loc[cells_g1, regulon].values.astype(float)
        vals_g2 = auc_mtx.loc[cells_g2, regulon].values.astype(float)

        mean_g1 = np.mean(vals_g1)
        mean_g2 = np.mean(vals_g2)

        # Wilcoxon rank-sum test
        try:
            stat, pval = stats.mannwhitneyu(vals_g2, vals_g1, alternative='two-sided')
        except ValueError:
            pval = 1.0

        # Log2 fold change (add small constant to avoid log(0))
        epsilon = 1e-10
        log2fc = np.log2((mean_g2 + epsilon) / (mean_g1 + epsilon))

        results.append({
            'regulon': regulon,
            'mean_g1': mean_g1,
            'mean_g2': mean_g2,
            'log2FC': log2fc,
            'pvalue': pval,
        })

    df = pd.DataFrame(results)
    if len(df) > 0:
        df['padj'] = multipletests(df['pvalue'], method='fdr_bh')[1]
        df['direction'] = np.where(df['log2FC'] > 0, 'UP', 'DOWN')
        df = df.sort_values('padj')

    return df


def extract_tf_from_regulon(regulon_name: str) -> str:
    """Extract TF name from regulon name.

    Handles formats:
    - pySCENIC: 'Stat1(+)', 'Klf6(+) 361', 'Stat1(+)_extended'
    - SCENIC R: 'Foxo1 (100g)', 'Foxo1_extended (100g)'
    - Other variants with trailing numbers/parens
    """
    import re
    name = str(regulon_name).strip()
    # 1) Remove trailing number with optional letter FIRST (e.g., ' 100', ' 100g')
    #    This handles 'Foxo1(+) 100' → 'Foxo1(+)' BEFORE removing parens
    name = re.sub(r'\s+\d+[a-zA-Z]*\s*$', '', name)
    # 2) Remove parenthesized suffix anywhere (handles '(+)', '(-)', '(100g)', '(123)')
    name = re.sub(r'\s*\([^)]*\)\s*', '', name)
    # 3) Remove text suffixes
    for suffix in ['_extended', '_direct', '_score', '_positive', '_negative']:
        name = name.replace(suffix, '')
    return name.strip()


# ============================================================
# Feature 4: Autoregulatory & Feedback Loop Detection
# ============================================================

def detect_autoregulatory_loops(network: nx.DiGraph, regulon_data: dict) -> List[dict]:
    """
    Detect self-regulatory TFs: TF that is a target of its own regulon.
    """
    loops = []
    for tf in network.nodes():
        if tf in regulon_data:
            targets = regulon_data[tf]
            if tf in targets:
                loops.append({
                    'TF': tf,
                    'type': 'autoregulatory',
                    'n_targets': len(targets)
                })
    return loops


def detect_feedback_loops(network: nx.DiGraph) -> List[dict]:
    """
    Detect mutual regulation (TF_A <-> TF_B) and longer feedback cycles
    using strongly connected components.
    """
    results = []

    # Mutual regulation (2-node cycles)
    for u, v in network.edges():
        if network.has_edge(v, u) and u < v:  # u < v to avoid duplicates
            w_uv = network[u][v].get('weight', 0)
            w_vu = network[v][u].get('weight', 0)
            results.append({
                'type': 'mutual_regulation',
                'nodes': [u, v],
                'cycle_length': 2,
                'weights': [w_uv, w_vu],
                'display': f"{u} ⇄ {v}"
            })

    # Longer cycles via strongly connected components
    sccs = list(nx.strongly_connected_components(network))
    for scc in sccs:
        if len(scc) >= 3:
            subg = network.subgraph(scc)
            # Find simple cycles of length 3+
            try:
                for cycle in nx.simple_cycles(subg):
                    if len(cycle) >= 3 and len(cycle) <= 6:
                        results.append({
                            'type': f'feedback_loop_{len(cycle)}',
                            'nodes': list(cycle),
                            'cycle_length': len(cycle),
                            'weights': [],
                            'display': ' → '.join(cycle) + f' → {cycle[0]}'
                        })
            except Exception:
                pass

    return results


# ============================================================
# Feature 5: TF Category Annotation
# ============================================================

# TF family classification based on common TF families
TF_FAMILY_DB = {
    # bHLH family
    'bHLH': ['MYC', 'MYCN', 'MYCL', 'MAX', 'MAD', 'MXI1', 'ARNT', 'ARNT2', 'HIF1A',
             'EPAS1', 'AHR', 'SIM1', 'SIM2', 'CLOCK', 'BMAL1', 'NPAS2', 'TWIST1', 'TWIST2',
             'HAND1', 'HAND2', 'TCF3', 'TCF4', 'TCF12', 'ID1', 'ID2', 'ID3', 'ID4',
             'HEY1', 'HEY2', 'HEYL', 'HES1', 'HES5', 'OLIG1', 'OLIG2', 'NEUROD1',
             'NEUROD2', 'ATOH1', 'ASCL1', 'ASCL2', 'MYOD1', 'MYOG', 'MYF5', 'MYF6',
             'TAL1', 'TAL2', 'LYL1', 'TFAP4', 'USF1', 'USF2', 'MITF', 'TFE3', 'TFEB', 'TFEC',
             'Myc', 'Mycn', 'Mycl', 'Max', 'Arnt', 'Hif1a', 'Ahr', 'Twist1', 'Twist2',
             'Hand1', 'Hand2', 'Tcf3', 'Tcf4', 'Tcf12', 'Id1', 'Id2', 'Id3', 'Id4',
             'Hey1', 'Hey2', 'Heyl', 'Hes1', 'Hes5', 'Olig1', 'Olig2', 'Neurod1',
             'Ascl1', 'Ascl2', 'Myod1', 'Tal1', 'Usf1', 'Usf2', 'Mitf', 'Tfe3', 'Tfeb'],

    # Zinc finger (C2H2)
    'Zinc Finger (C2H2)': ['SP1', 'SP2', 'SP3', 'SP4', 'KLF1', 'KLF2', 'KLF3', 'KLF4', 'KLF5',
                            'KLF6', 'KLF7', 'KLF9', 'KLF10', 'KLF11', 'KLF12', 'KLF13', 'KLF15',
                            'EGR1', 'EGR2', 'EGR3', 'EGR4', 'WT1', 'ZNF143',
                            'CTCF', 'YY1', 'ZIC1', 'ZIC2', 'ZIC3', 'GLI1', 'GLI2', 'GLI3',
                            'GATA1', 'GATA2', 'GATA3', 'GATA4', 'GATA5', 'GATA6',
                            'IKZF1', 'IKZF2', 'IKZF3', 'IKZF4',
                            'Sp1', 'Sp3', 'Klf1', 'Klf2', 'Klf3', 'Klf4', 'Klf5', 'Klf6',
                            'Klf7', 'Klf9', 'Klf10', 'Klf13',
                            'Egr1', 'Egr2', 'Egr3', 'Wt1', 'Ctcf', 'Yy1',
                            'Zic1', 'Zic2', 'Gli1', 'Gli2', 'Gli3',
                            'Gata1', 'Gata2', 'Gata3', 'Gata4', 'Gata5', 'Gata6',
                            'Ikzf1', 'Ikzf2', 'Ikzf3'],

    # Homeobox
    'Homeobox': ['HOXA1', 'HOXA2', 'HOXA3', 'HOXA4', 'HOXA5', 'HOXA7', 'HOXA9', 'HOXA10', 'HOXA11', 'HOXA13',
                  'HOXB1', 'HOXB2', 'HOXB3', 'HOXB4', 'HOXB5', 'HOXB6', 'HOXB7', 'HOXB8', 'HOXB9', 'HOXB13',
                  'HOXC4', 'HOXC5', 'HOXC6', 'HOXC8', 'HOXC9', 'HOXC10', 'HOXC11', 'HOXC12', 'HOXC13',
                  'HOXD1', 'HOXD3', 'HOXD4', 'HOXD8', 'HOXD9', 'HOXD10', 'HOXD11', 'HOXD12', 'HOXD13',
                  'PBX1', 'PBX2', 'PBX3', 'MEIS1', 'MEIS2', 'MEIS3',
                  'CDX1', 'CDX2', 'CDX4', 'NKX2-1', 'NKX2-5', 'NKX3-1',
                  'PAX3', 'PAX6', 'PAX7', 'PAX9', 'DLX1', 'DLX2', 'DLX3', 'DLX5',
                  'EMX1', 'EMX2', 'OTX1', 'OTX2', 'LHX1', 'LHX2', 'LHX3',
                  'Hoxa1', 'Hoxa2', 'Hoxa3', 'Hoxa4', 'Hoxa5', 'Hoxa7', 'Hoxa9', 'Hoxa10',
                  'Hoxb1', 'Hoxb2', 'Hoxb3', 'Hoxb4', 'Hoxb5', 'Hoxb6', 'Hoxb7', 'Hoxb8', 'Hoxb9',
                  'Pbx1', 'Pbx2', 'Meis1', 'Meis2', 'Cdx1', 'Cdx2',
                  'Nkx2-1', 'Nkx2-5', 'Pax3', 'Pax6', 'Pax7',
                  'Dlx1', 'Dlx2', 'Dlx3', 'Dlx5', 'Emx1', 'Emx2', 'Otx1', 'Otx2'],

    # ETS family
    'ETS': ['ETS1', 'ETS2', 'ERG', 'FLI1', 'FEV', 'ETV1', 'ETV2', 'ETV3', 'ETV4', 'ETV5', 'ETV6',
            'ELK1', 'ELK3', 'ELK4', 'SPI1', 'SPIB', 'SPIC', 'SPDEF',
            'ELF1', 'ELF2', 'ELF3', 'ELF4', 'ELF5', 'GABPA', 'ERF',
            'Ets1', 'Ets2', 'Erg', 'Fli1', 'Fev', 'Etv1', 'Etv4', 'Etv5', 'Etv6',
            'Elk1', 'Elk3', 'Elk4', 'Spi1', 'Spib', 'Spic', 'Spdef',
            'Elf1', 'Elf2', 'Elf3', 'Elf4', 'Elf5', 'Gabpa', 'Erf'],

    # Nuclear Receptor
    'Nuclear Receptor': ['NR1H2', 'NR1H3', 'NR1H4', 'NR1I2', 'NR1I3',
                          'NR2F1', 'NR2F2', 'NR2F6', 'NR3C1', 'NR3C2', 'NR4A1', 'NR4A2', 'NR4A3',
                          'NR5A1', 'NR5A2', 'ESR1', 'ESR2', 'AR', 'PGR',
                          'PPARA', 'PPARD', 'PPARG', 'RXRA', 'RXRB', 'RXRG',
                          'RARA', 'RARB', 'RARG', 'VDR', 'THRA', 'THRB',
                          'RORA', 'RORB', 'RORC', 'REV-ERBA', 'REV-ERBB',
                          'Nr1h2', 'Nr1h3', 'Nr2f1', 'Nr2f2', 'Nr3c1', 'Nr4a1', 'Nr4a2', 'Nr4a3',
                          'Nr5a1', 'Nr5a2', 'Esr1', 'Ar',
                          'Ppara', 'Ppard', 'Pparg', 'Rxra', 'Rxrb',
                          'Rara', 'Rarb', 'Rarg', 'Vdr', 'Thra', 'Thrb',
                          'Rora', 'Rorb', 'Rorc'],

    # STAT family
    'STAT': ['STAT1', 'STAT2', 'STAT3', 'STAT4', 'STAT5A', 'STAT5B', 'STAT6',
             'Stat1', 'Stat2', 'Stat3', 'Stat4', 'Stat5a', 'Stat5b', 'Stat6'],

    # NFkB family
    'NF-kB': ['NFKB1', 'NFKB2', 'RELA', 'RELB', 'REL',
              'Nfkb1', 'Nfkb2', 'Rela', 'Relb', 'Rel'],

    # SMAD family
    'SMAD': ['SMAD1', 'SMAD2', 'SMAD3', 'SMAD4', 'SMAD5', 'SMAD6', 'SMAD7', 'SMAD9',
             'Smad1', 'Smad2', 'Smad3', 'Smad4', 'Smad5', 'Smad6', 'Smad7', 'Smad9'],

    # AP-1 / bZIP family
    'bZIP (AP-1)': ['JUN', 'JUNB', 'JUND', 'FOS', 'FOSB', 'FOSL1', 'FOSL2',
                     'ATF1', 'ATF2', 'ATF3', 'ATF4', 'ATF5', 'ATF6', 'ATF7',
                     'BATF', 'BATF2', 'BATF3', 'CREB1', 'CREB3', 'CREB5',
                     'CEBPA', 'CEBPB', 'CEBPD', 'CEBPE', 'CEBPG',
                     'MAF', 'MAFA', 'MAFB', 'MAFG', 'MAFK', 'MAFF',
                     'NFE2', 'NFE2L1', 'NFE2L2', 'NFE2L3', 'BACH1', 'BACH2',
                     'XBP1', 'DBP', 'HLF', 'TEF',
                     'Jun', 'Junb', 'Jund', 'Fos', 'Fosb', 'Fosl1', 'Fosl2',
                     'Atf1', 'Atf2', 'Atf3', 'Atf4', 'Atf5', 'Atf6',
                     'Batf', 'Batf2', 'Batf3', 'Creb1',
                     'Cebpa', 'Cebpb', 'Cebpd', 'Cebpe',
                     'Maf', 'Mafb', 'Mafg', 'Mafk', 'Maff',
                     'Nfe2', 'Nfe2l1', 'Nfe2l2', 'Bach1', 'Bach2', 'Xbp1'],

    # Forkhead
    'Forkhead': ['FOXA1', 'FOXA2', 'FOXA3', 'FOXB1', 'FOXC1', 'FOXC2',
                  'FOXD1', 'FOXD3', 'FOXF1', 'FOXF2', 'FOXG1',
                  'FOXH1', 'FOXJ1', 'FOXJ2', 'FOXJ3', 'FOXK1', 'FOXK2',
                  'FOXL1', 'FOXL2', 'FOXM1', 'FOXN1', 'FOXN3',
                  'FOXO1', 'FOXO3', 'FOXO4', 'FOXO6',
                  'FOXP1', 'FOXP2', 'FOXP3', 'FOXP4',
                  'Foxa1', 'Foxa2', 'Foxa3', 'Foxc1', 'Foxc2',
                  'Foxd1', 'Foxd3', 'Foxf1', 'Foxg1',
                  'Foxj1', 'Foxk1', 'Foxk2', 'Foxl2', 'Foxm1', 'Foxn1',
                  'Foxo1', 'Foxo3', 'Foxo4',
                  'Foxp1', 'Foxp2', 'Foxp3', 'Foxp4'],

    # SOX family
    'SOX/HMG': ['SOX1', 'SOX2', 'SOX3', 'SOX4', 'SOX5', 'SOX6', 'SOX7', 'SOX8', 'SOX9',
                 'SOX10', 'SOX11', 'SOX12', 'SOX13', 'SOX14', 'SOX15', 'SOX17', 'SOX18', 'SOX21',
                 'TCF7', 'LEF1', 'TCF7L1', 'TCF7L2',
                 'Sox1', 'Sox2', 'Sox3', 'Sox4', 'Sox5', 'Sox6', 'Sox7', 'Sox8', 'Sox9',
                 'Sox10', 'Sox11', 'Sox12', 'Sox13', 'Sox17', 'Sox18', 'Sox21',
                 'Tcf7', 'Lef1', 'Tcf7l1', 'Tcf7l2'],

    # IRF family
    'IRF': ['IRF1', 'IRF2', 'IRF3', 'IRF4', 'IRF5', 'IRF6', 'IRF7', 'IRF8', 'IRF9',
            'Irf1', 'Irf2', 'Irf3', 'Irf4', 'Irf5', 'Irf6', 'Irf7', 'Irf8', 'Irf9'],

    # RUNX family
    'RUNX': ['RUNX1', 'RUNX2', 'RUNX3', 'CBFB',
             'Runx1', 'Runx2', 'Runx3', 'Cbfb'],

    # T-box
    'T-box': ['TBX1', 'TBX2', 'TBX3', 'TBX4', 'TBX5', 'TBX6', 'TBX15', 'TBX18', 'TBX19', 'TBX20', 'TBX21',
              'BRACHYURY', 'EOMES', 'TBR1',
              'Tbx1', 'Tbx2', 'Tbx3', 'Tbx4', 'Tbx5', 'Tbx6', 'Tbx21', 'Eomes'],

    # p53 family
    'p53': ['TP53', 'TP63', 'TP73', 'Trp53', 'Trp63', 'Trp73'],

    # RB/E2F
    'E2F': ['E2F1', 'E2F2', 'E2F3', 'E2F4', 'E2F5', 'E2F6', 'E2F7', 'E2F8',
            'E2f1', 'E2f2', 'E2f3', 'E2f4', 'E2f5', 'E2f6', 'E2f7', 'E2f8'],
}


def annotate_tf_family(tf_name: str) -> str:
    """Annotate a TF with its family based on built-in database."""
    for family, members in TF_FAMILY_DB.items():
        if tf_name in members:
            return family
    return 'Other/Unknown'


def annotate_network_tfs(network: nx.DiGraph) -> Dict[str, str]:
    """Annotate all TFs in network with their family."""
    annotations = {}
    for node in network.nodes():
        annotations[node] = annotate_tf_family(node)
    return annotations


def get_tf_family_colors() -> Dict[str, str]:
    """Get color mapping for TF families."""
    family_colors = {
        'bHLH': '#E41A1C',
        'Zinc Finger (C2H2)': '#377EB8',
        'Homeobox': '#4DAF4A',
        'ETS': '#984EA3',
        'Nuclear Receptor': '#FF7F00',
        'STAT': '#FFFF33',
        'NF-kB': '#A65628',
        'SMAD': '#F781BF',
        'bZIP (AP-1)': '#66C2A5',
        'Forkhead': '#FC8D62',
        'SOX/HMG': '#8DA0CB',
        'IRF': '#E78AC3',
        'RUNX': '#A6D854',
        'T-box': '#FFD92F',
        'p53': '#E5C494',
        'E2F': '#B3B3B3',
        'Other/Unknown': '#999999',
    }
    return family_colors


# ============================================================
# Feature 6: Causal Network Inference (Partial Correlation + PC)
# ============================================================


def compute_partial_correlation_network(auc_mtx: pd.DataFrame,
                                        network_tfs: list,
                                        alpha: float = 0.01,
                                        max_tfs: int = 50) -> pd.DataFrame:
    """
    Compute partial correlation network from AUCell scores.
    Uses Graphical Lasso to estimate sparse precision matrix,
    then derives partial correlations.

    Args:
        auc_mtx: cells × regulons DataFrame
        network_tfs: list of TF names in the current network
        alpha: significance threshold for edge inclusion
        max_tfs: maximum number of TFs to include (top by variance)

    Returns:
        DataFrame with columns: TF_A, TF_B, partial_corr, abs_partial_corr
    """
    from sklearn.covariance import GraphicalLassoCV
    from sklearn.preprocessing import StandardScaler

    # Match regulon names to network TFs
    regulon_to_tf = {}
    for col in auc_mtx.columns:
        tf = extract_tf_from_regulon(col)
        if tf in network_tfs:
            regulon_to_tf[col] = tf

    if len(regulon_to_tf) < 3:
        return pd.DataFrame()

    # Use only matched regulons, deduplicate TFs (keep first match)
    seen_tfs = set()
    selected_regulons = []
    for reg, tf in regulon_to_tf.items():
        if tf not in seen_tfs:
            selected_regulons.append(reg)
            seen_tfs.add(tf)

    data = auc_mtx[selected_regulons].copy()
    tf_names = [regulon_to_tf[r] for r in selected_regulons]
    data.columns = tf_names

    # Limit TF count: select top by variance if exceeding max_tfs
    if len(tf_names) > max_tfs:
        variances = data.var()
        top_tfs = variances.nlargest(max_tfs).index.tolist()
        data = data[top_tfs]
        tf_names = top_tfs
        st.info(f"Too many TFs; narrowed down to top {max_tfs} TFs by variance.")

    st.caption(f"Partial Correlation: {len(tf_names)} TFs, {data.shape[0]} cells")

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(data.values)

    # Graphical Lasso: estimate sparse precision matrix
    # Use fixed alpha (no CV) for faster computation when many TFs
    try:
        if len(tf_names) > 30:
            # Fixed alpha for speed; CV is too slow with many variables
            from sklearn.covariance import GraphicalLasso
            model = GraphicalLasso(alpha=0.1, max_iter=200)
            model.fit(X)
        else:
            model = GraphicalLassoCV(cv=3, max_iter=200)
            model.fit(X)
        precision = model.precision_
    except Exception as e:
        st.warning(f"GraphicalLasso failed: {e}. Using Ledoit-Wolf estimator.")
        from sklearn.covariance import LedoitWolf
        model = LedoitWolf()
        model.fit(X)
        precision = np.linalg.inv(model.covariance_)

    # Convert precision matrix to partial correlations
    # parcorr(i,j) = -precision(i,j) / sqrt(precision(i,i) * precision(j,j))
    diag = np.sqrt(np.diag(precision))
    outer = np.outer(diag, diag)
    with np.errstate(divide='ignore', invalid='ignore'):
        parcorr = np.where(outer > 0, -precision / outer, 0)
    np.fill_diagonal(parcorr, 0)

    # Build edge list
    n = len(tf_names)
    results = []
    for i in range(n):
        for j in range(i + 1, n):
            pc_val = parcorr[i, j]
            if abs(pc_val) > 1e-6:  # non-zero partial correlation
                results.append({
                    'TF_A': tf_names[i],
                    'TF_B': tf_names[j],
                    'partial_corr': pc_val,
                    'abs_partial_corr': abs(pc_val),
                })

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values('abs_partial_corr', ascending=False).reset_index(drop=True)
    return df


def run_pc_algorithm(auc_mtx: pd.DataFrame, network_tfs: list,
                     alpha: float = 0.05,
                     max_tfs: int = 50) -> Optional[pd.DataFrame]:
    """
    Run PC algorithm on AUCell scores to infer causal directions.

    causal-learn graph encoding:
        -1 = TAIL (no arrowhead), 1 = ARROW
        graph[i,j] = endpoint type at node j for edge i-j
        graph[j,i] = endpoint type at node i for edge i-j

        (-1, 1): TAIL at i, ARROW at j → i → j
        (1, -1): ARROW at i, TAIL at j → i ← j
        (-1, -1): TAIL at both → i — j (undirected)
        (1, 1): ARROW at both → i ↔ j (bidirectional)

    Args:
        max_tfs: maximum number of TFs (top by variance). PC algorithm
                 complexity grows exponentially with variable count.

    Returns:
        DataFrame with TF_A, TF_B, direction ('→', '←', '—', '↔')
        or None if causal-learn is not installed.
    """
    try:
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.utils.cit import fisherz
    except ImportError:
        return None

    # Match regulon names to network TFs
    regulon_to_tf = {}
    for col in auc_mtx.columns:
        tf = extract_tf_from_regulon(col)
        if tf in network_tfs:
            regulon_to_tf[col] = tf

    if len(regulon_to_tf) < 3:
        st.warning(f"Too few matched TFs: {len(regulon_to_tf)}")
        return pd.DataFrame()

    seen_tfs = set()
    selected_regulons = []
    for reg, tf in regulon_to_tf.items():
        if tf not in seen_tfs:
            selected_regulons.append(reg)
            seen_tfs.add(tf)

    data_df = auc_mtx[selected_regulons].copy()
    tf_names = [regulon_to_tf[r] for r in selected_regulons]
    data_df.columns = tf_names

    # Limit TF count: select top by variance if exceeding max_tfs
    if len(tf_names) > max_tfs:
        variances = data_df.var()
        top_tfs = variances.nlargest(max_tfs).index.tolist()
        data_df = data_df[top_tfs]
        tf_names = top_tfs
        st.info(f"Too many TFs; narrowed down to top {max_tfs} TFs by variance.")

    data = data_df.values

    st.caption(f"PC algorithm: {len(tf_names)} TFs, {data.shape[0]} cells, alpha={alpha}")

    # Run PC algorithm
    cg = pc(data, alpha=alpha, indep_test=fisherz)
    graph = cg.G.graph

    # Count non-zero entries for diagnostics
    n_nonzero = np.count_nonzero(graph)
    st.caption(f"PC graph: {graph.shape}, non-zero entries: {n_nonzero}")

    results = []
    n = len(tf_names)
    for i in range(n):
        for j in range(i + 1, n):
            g_ij = graph[i, j]  # endpoint at j
            g_ji = graph[j, i]  # endpoint at i

            if g_ij == 0 and g_ji == 0:
                continue  # no edge

            # causal-learn: -1=TAIL, 1=ARROW
            if g_ij == 1 and g_ji == -1:
                # ARROW at j, TAIL at i → i → j
                direction = '→'
            elif g_ij == -1 and g_ji == 1:
                # TAIL at j, ARROW at i → i ← j
                direction = '←'
            elif g_ij == -1 and g_ji == -1:
                # TAIL at both → undirected
                direction = '—'
            elif g_ij == 1 and g_ji == 1:
                # ARROW at both → bidirectional
                direction = '↔'
            else:
                direction = '?'

            results.append({
                'TF_A': tf_names[i],
                'TF_B': tf_names[j],
                'direction': direction,
                'display': f"{tf_names[i]} {direction} {tf_names[j]}"
            })

    return pd.DataFrame(results) if results else pd.DataFrame()


def validate_network_edges(network: nx.DiGraph,
                           parcorr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare existing network edges with partial correlation results.
    Identify which edges are supported (direct) vs potentially indirect.
    """
    if parcorr_df.empty:
        return pd.DataFrame()

    # Create partial correlation lookup
    pc_lookup = {}
    for _, row in parcorr_df.iterrows():
        pc_lookup[(row['TF_A'], row['TF_B'])] = row['partial_corr']
        pc_lookup[(row['TF_B'], row['TF_A'])] = row['partial_corr']

    results = []
    for u, v, data in network.edges(data=True):
        pc_val = pc_lookup.get((u, v), 0.0)
        results.append({
            'Source': u,
            'Target': v,
            'edge_weight': data.get('weight', 0),
            'partial_corr': pc_val,
            'supported': 'Direct' if abs(pc_val) > 1e-6 else 'Indirect/Spurious'
        })

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values('partial_corr', key=abs, ascending=False).reset_index(drop=True)
    return df


def main():
    st.title("SCENIC TF Network Analysis 2")

    # Initialize session state if needed
    if 'network_analyzed' not in st.session_state:
        st.session_state.network_analyzed = False
    if 'filtered_network' not in st.session_state:
        st.session_state.filtered_network = None
    if 'regulators_by_level' not in st.session_state:
        st.session_state.regulators_by_level = None
    if 'ppi_tfs' not in st.session_state:
        st.session_state.ppi_tfs = []
    if 'hub_nodes_for_viz' not in st.session_state:
        st.session_state.hub_nodes_for_viz = None

    with st.expander("Cache Control when previous data remain"):
        if st.button("Clear Cache and Reset"):
            st.cache_data.clear()
            for key in list(st.session_state.keys()):
                if key.startswith("adjacencies_") or key in ["normalized_adjacencies_data", "raw_adjacencies_data"]:
                    del st.session_state[key]
            st.rerun()

    st.markdown("##### Select edge weight data source:") # Do not remove this space, or the next selection won't work correctly!!!!!!!!!!!!!!!!!!!!!!!!

    with st.expander("📖 CSI vs Adjacency Detailed Guide", expanded=False):
        st.markdown("""
### 1. What each metric measures

|  | **CSI** (Connection Specificity Index) | **Adjacency** (Importance score) |
|---|---|---|
| What it measures | Co-activation specificity between regulons | Expression dependency of TF→target |
| Directionality | Undirected (symmetric) | Directed (TF→target) |
| Sign | Positive co-activation only | Both activation and repression |
| Cellular context | Co-activity observed within cells | Expression correlation across all cells |
| Biological meaning | **Functional coordination** | **Direct regulation** |

### 2. Choosing an edge filter (threshold)

| Purpose | Recommended | Reason |
|------|------|------|
| Finding master regulators / lineage modules | **CSI** | Captures functional modules |
| Comprehensive regulatory inference | **Adjacency** | Also includes repressive regulation |
| Analyses that include repressors | **Adjacency** | CSI excludes repression |
| Sparse network visualization | CSI > 0.7 (Suo 2018) | Literature standard |

⚠ **Note**: because the CSI threshold represents co-activation specificity, edges involving repression tend to be excluded. For comprehensive regulatory inference, use the Adjacency threshold instead.

### 3. Choosing a hub-identification approach

| Hub type | Recommended metric | Biological concept | Example (hematopoiesis) |
|-----------|---------|-----------|----------|
| **Master regulator (orchestrator)** | **CSI** | Center of a lineage program | Spi1, Gata1, Ikzf1 |
| **Transcriptional driver** | **Adjacency** | Mechanistic driver | Hlf, Mecom, Klf6 |
| **Bottleneck (commitment switch)** | Either + betweenness | TF that determines a lineage transition | (Yu 2007 PLoS CB) |

🟢 **Best practice**: compute **both** CSI hubs and Adjacency hubs and **compare**
- Common to both: strong master regulator
- CSI only: functional orchestrator
- Adjacency only: general driver

### 4. How to choose a CSI threshold

| Approach | Value | Source |
|----------|-----|------|
| **Literature standard** | CSI > 0.7 | Suo 2018 (Cell Reports) |
| **Data-driven** | 90-95th percentile | Recommended |
| **Exploratory** | CSI > 0.5 | Looser |

🟡 In the **high-threshold range (CSI > 0.5)**, the literature value (0.7) is practically reasonable. At lower thresholds, values differ somewhat by implementation.

### 5. Notes on this CSI implementation

- This implementation is a Python port of [FloWuenne/scFunctions](https://github.com/FloWuenne/scFunctions) (R)
- De facto standard in the SCENIC community
- There is a slight difference from the formula in the Suo 2018 paper text in how mixed cases are handled (essentially identical in the high-CSI range)

### 6. Standard usage of CSI

🟢 **The originally intended use is "module discovery via clustering"** (Bass 2013, Suo 2018, FloWuenne):
```
CSI matrix → hierarchical clustering (Euclidean) → regulon modules (M1-Mn)
```
Threshold-based edge filtering is **a secondary, visualization-oriented** use.

### 7. Recommended workflow (example: HSC-MPP-myeloid analysis)

```
1. SCENICcsi.py for the CSI matrix + module clustering
2. In SCENIC_network.py:
   - TF network centered on the target gene
   - Edge filter: CSI primary (master regulator focus)
   - Hub: identified by CSI weight
   - Bottleneck: search for lineage switches via betweenness
3. Also validate important hubs using Adjacency
4. Check consistency against literature markers (Spi1, Gata1, Ikzf1, etc.)
```

### Summary table

| Question | Answer |
|------|------|
| Which represents direct regulation, CSI or Adjacency? | **Adjacency** |
| Which should I look at for master regulators (lineage orchestrators)? | **CSI** |
| Which should I use if I want to include repressive regulation? | **Adjacency** |
| What is the literature-standard threshold value? | **CSI > 0.7** (Suo 2018) |
| What is the original intended use of CSI? | **Module discovery via clustering** |
| Should I use both for hub identification? | 🟢 **YES** (they capture different kinds of hubs) |
""")

    # Select the data used for edges
    edge_weight_source = st.radio(
        "Data type:",
        ["Adjacencies Data", "CSI Data", "Equal Weights (No edge weight data)"],
        index=0,
        key="edge_data_source_radio",
        help="""CSI: how specific the similarity in activity pattern is between two regulons. Regulons sharing a high CSI are likely to jointly control downstream genes.
        　　Adjacencies: strength of the regulatory relationship between a TF and its target. Higher values suggest a stronger regulatory relationship, where a change in TF expression is more likely to have a large effect on target gene expression — representing a more reliable gene-regulatory relationship.

⚠ Note: because the CSI threshold represents co-activation specificity, edges involving repression tend to be excluded. For comprehensive regulatory inference, use the Adjacencies threshold instead.
CSI is well suited to finding master regulators / lineage-specific modules.
        """
    )


    st.markdown("##### Upload Regulon Data")
    regulon_file = st.file_uploader(
        "regulons.json (pySCENIC) or regulons.seurat_object.filtered_by_pySCENIC.txt or regulons.seurat_object.filtered_by_AUCell_exploreThresholds.txt or regulons.seurat_object.txt",
        type=['txt', 'tsv', 'json'],
        help ='regulons.seurat_object.filtered_by_pySCENIC.txt is filtered by pySCENIC; regulons.seurat_object.filtered_by_AUCell_exploreThresholds.txt additionally excludes regulons active in 10 or fewer cells'
    )

    # File upload according to selection (Edge weights — placed before Additional Data)
    st.markdown("##### Upload Edge Weights Data")
    edge_weights_data = None
    csi_data = None
    adjacencies_data = None
    csi_file = None
    adjacencies_file = None
    use_equal_weights = False

    if edge_weight_source == "CSI Data":
        csi_file = st.file_uploader(
            "**Upload CSI Data (e.g., csi_results.csv)**",
            type=['csv']
        )
        if csi_file:
            csi_data, csi_has_repressor = load_csi_data(csi_file)
            edge_weights_data = csi_data
            st.write("CSI: connection specificity index. Please calculate using SCENIC CSI app.")
            if csi_has_repressor:
                st.warning(
                    "⚠ **Detected repressor regulon (-)**: TF_(+) and TF_(-) were merged as the same TF by taking the **max** CSI "
                    "(the strongest activator/repressor relationship is used). Hub analysis reflects the TF's overall regulator activity. "
                    "To view activator/repressor separately, use SCENICcsi.py / SCENICviewer.py."
                )

    elif edge_weight_source == "Adjacencies Data":
        adjacencies_file = st.file_uploader(
            "**Upload Adjacencies Data (e.g., adjacencies.tsv)**",
            type=['tsv']
        )

        if adjacencies_file:
            file_content = adjacencies_file.getvalue()
            content_hash = hashlib.md5(file_content).hexdigest()

            if 'adjacencies_hash' not in st.session_state or st.session_state.adjacencies_hash != content_hash:
                with st.spinner('Processing adjacencies file (this may take a while)...'):
                    raw_adjacencies_data = load_adjacencies_data(adjacencies_file)
                    with st.spinner('Normalizing adjacencies importance scores...'):
                        st.session_state.normalized_adjacencies_data = normalize_adjacency_importance(raw_adjacencies_data)
                    st.session_state.raw_adjacencies_data = raw_adjacencies_data
                    st.session_state.adjacencies_hash = content_hash
                    st.info(f"Processed and normalized adjacencies data with hash: {content_hash[:8]}")

            adjacencies_data = st.session_state.normalized_adjacencies_data
            edge_weights_data = adjacencies_data
            st.info("Adjacencies importance scores have been log10-normalized and scaled to 0-1 range.")

    else:  # Equal Weights
        use_equal_weights = True
        edge_weights_data = defaultdict(dict)
        st.info("Using equal weights for all edges (no weight data needed).")

    # Additional data upload for Advanced Analysis
    st.markdown("##### Upload Additional Data (Optional - for Advanced Analysis)")
    adv_col1, adv_col2, adv_col3 = st.columns(3)
    with adv_col1:
        aucell_file = st.file_uploader(
            "AUC_per_cell.txt or scenic.loom",
            type=['tsv', 'csv', 'txt', 'loom'],
            help=("Supported formats: TSV/CSV (rows=regulon e.g., Klf6(+), columns=cellbarcode, orientation auto-detected) "
                  "or .loom (pySCENIC output; extracts the AUCell matrix and cell metadata together)"),
            key="aucell_file_upload"
        )
        if aucell_file is None:
            _server_loom = server_file_tree_browser(
                label="Or select a loom from the server (SCALA Personal Folders)",
                root_dir=SCALA_PF_ROOT, file_extensions=(".loom",),
                key_prefix="sn2_loom", multiple=False)
            if _server_loom:
                aucell_file = ServerUploadedFile(_server_loom)
    with adv_col2:
        cell_meta_file = st.file_uploader(
            "cell_metadata.tsv (optional when using .loom)",
            type=['tsv', 'csv', 'txt'],
            help='Cell metadata. Column 1 = cellbarcode, plus a group column. Optional when using .loom, since built-in metadata is auto-extracted in that case.',
            key="cell_meta_file_upload"
        )
    with adv_col3:
        # If Adjacencies has already been **actually loaded** as the edge weight, show an info message instead of an uploader
        adj_already_loaded = (
            edge_weight_source == "Adjacencies Data"
            and st.session_state.get('raw_adjacencies_data') is not None
        )
        if adj_already_loaded:
            st.info("adjacencies.tsv: already loaded from edge weight data (reused for FFL as well)")
        else:
            ffl_adj_file = st.file_uploader(
                "adjacencies.tsv (TF→target importance)",
                type=['tsv'],
                help='SCENIC output adjacencies.tsv. Used to sort Top Targets by importance score in FFL detection.'
                     ' If Adjacencies Data was chosen as the edge weight, that takes priority and this upload is not needed.',
                key="ffl_adj_file_upload"
            )
            if ffl_adj_file and 'raw_adjacencies_data' not in st.session_state:
                with st.spinner("Loading adjacencies data..."):
                    st.session_state.raw_adjacencies_data = load_adjacencies_data(ffl_adj_file)


    # Show filtering choices only if data has been loaded
    if (edge_weight_source in ["CSI Data", "Adjacencies Data"] and edge_weights_data is not None) or use_equal_weights:

        use_rank_based = st.checkbox(
            "Use rank-based weighting",
            value=False,
            help="Convert all edge weights to ranks (1=highest, 0=lowest)"
        )

        if use_rank_based:
            # Sub-options for rank-based conversion
            rank_ties = st.radio(
                "Rank calculation method:",
                ["Same score = Same rank", "All ranks unique (continuous)"],
                help="Choose how to handle identical scores"
            )

            use_ties = rank_ties == "Same score = Same rank"

            # Compute a hash key (based on input data and settings)
            edge_data_hash = hashlib.md5(str(edge_weights_data).encode()).hexdigest()
            rank_config_hash = f"{edge_data_hash}_{use_ties}"

            # Check whether a cache key already exists in session state
            if ('rank_based_data' not in st.session_state or
                st.session_state.get('rank_config_hash', '') != rank_config_hash):

                # Run the conversion if not cached
                with st.spinner('Converting edge weights to rank-based...'):
                    # Convert using the cached function
                    ranked_data = convert_to_rank_based(edge_weights_data, use_ties=use_ties)

                    # Save to session state
                    st.session_state.rank_based_data = ranked_data
                    st.session_state.rank_config_hash = rank_config_hash

                if use_ties:
                    st.info("Edge weights converted to rank-based with identical scores getting the same rank.")
                else:
                    st.info("Edge weights converted to continuous rank-based (all weights are unique).")
            else:
                # Load from cache
                if use_ties:
                    st.info("Using cached rank-based weights (same scores = same rank).")
                else:
                    st.info("Using cached continuous rank-based weights.")

            # Use the converted data from session state
            edge_weights_data = st.session_state.rank_based_data

            if edge_weight_source == "CSI Data":
                csi_data = edge_weights_data
            elif edge_weight_source == "Adjacencies Data":
                adjacencies_data = edge_weights_data

        st.subheader("Edge Filtering Options")

        # Whether to apply filtering
        apply_filtering = st.checkbox(
            "Apply filtering to edges",
            value=False,
            help="Filter network edges based on weight or count"
        )

        if apply_filtering:
            # Filtering settings
            with st.expander("Filtering Settings", expanded=True):
                filtering_method = st.radio(
                    "Filtering Method",
                    options=["Weight Threshold", "Max TFs"],
                    key="filtering_method_radio",
                    help="Choose how to filter TFs"
                )

                if filtering_method == "Weight Threshold":
                    weight_threshold = st.slider(
                        f"{edge_weight_source.split()[0]} Threshold",
                        min_value= 0.0,
                        max_value= 1.0,
                        value = 0.1,
                        help="Higher values keep only stronger connections (0-1 range)"
                    )

                    fig, ax = plt.subplots()
                    ax.hist(edge_weights_data, bins=20, edgecolor='black', alpha=0.7)
                    if edge_weight_source == "CSI Data":
                        visualize_single_distribution(
                            data=edge_weights_data,
                            threshold=weight_threshold,
                            title="Distribution of CSI Scores"
                        )
                    else:
                        visualize_single_distribution(
                            data=edge_weights_data,
                            threshold=weight_threshold,
                            title="Distribution of Adjacencies Scores"
                        )
                else:
                    max_tfs = st.slider("Max TFs per level", 1, 50, 20)
                    weight_threshold = None

            # Additional filtering option (sequential filtering)
            apply_secondary_filter = st.checkbox(
                "Apply secondary filtering",
                value=False,
                help="Apply additional filtering using another data source"
            )

            if apply_secondary_filter:
                with st.expander("Secondary Filtering", expanded=True):
                    # Choose the other data source based on the current one
                    if edge_weight_source == "CSI Data":
                        secondary_file = st.file_uploader(
                            "**Upload Adjacencies Data for Secondary Filtering**",
                            type=['tsv']
                        )

                        if secondary_file:
                            # Check whether the file has changed
                            secondary_content = secondary_file.getvalue()
                            secondary_hash = hashlib.md5(secondary_content).hexdigest()

                            if 'secondary_hash' not in st.session_state or st.session_state.secondary_hash != secondary_hash:
                                with st.spinner('Processing secondary adjacencies file...'):
                                    # Store both the loaded and normalized data in session state
                                    raw_secondary_data = load_adjacencies_data(secondary_file)

                                    with st.spinner('Normalizing secondary importance scores...'):
                                        st.session_state.normalized_secondary_data = normalize_adjacency_importance(raw_secondary_data)

                                    # Also store the original data
                                    st.session_state.raw_secondary_data = raw_secondary_data
                                    st.session_state.secondary_hash = secondary_hash
                                    st.info("Adjacencies importance scores have been log10-normalized and scaled to 0-1 range.")

                            # Use the cached data
                            secondary_data = st.session_state.normalized_secondary_data

                            secondary_threshold = st.slider(
                                "Adjacencies Threshold",
                                0.0, 1.0, 0.1,
                                help="Keep only relationships with Adjacencies score above this threshold"
                            )

                            # Filtering order
                            filter_order = st.radio(
                                "Filtering Order",
                                ["Filter by CSI, then by Adjacencies", "Filter by Adjacencies, then by CSI"],
                                key="filter_order_radio"
                            )

                            if secondary_file:
                                # Visualize score distributions
                                if filter_order == "Filter by CSI, then by Adjacencies":
                                    primary_is_csi = True
                                    primary_threshold = weight_threshold if filtering_method == "Weight Threshold" else 0.0
                                    visualize_score_distributions(
                                        csi_data,
                                        secondary_data,
                                        primary_threshold,
                                        secondary_threshold
                                    )

                                    # Apply sequential filtering
                                    edge_weights_data = filter_sequentially(
                                        csi_data,
                                        secondary_data,
                                        primary_threshold,
                                        secondary_threshold,
                                        primary_is_csi=True
                                    )
                                else:
                                    primary_is_csi = False
                                    primary_threshold = secondary_threshold
                                    visualize_score_distributions(
                                        csi_data,
                                        secondary_data,
                                        weight_threshold if filtering_method == "Weight Threshold" else 0.0,
                                        secondary_threshold
                                    )

                                    # Apply sequential filtering
                                    edge_weights_data = filter_sequentially(
                                        csi_data,
                                        secondary_data,
                                        secondary_threshold,
                                        weight_threshold if filtering_method == "Weight Threshold" else 0.0,
                                        primary_is_csi=False
                                    )

                                st.info(f"Applied sequential filtering according to the selected order.")

                    # When using Adjacencies data as the primary source
                    elif edge_weight_source == "Adjacencies Data":
                        secondary_file = st.file_uploader(
                            "**Upload CSI Data for Secondary Filtering**",
                            type=['csv']
                        )
                        if secondary_file:
                            secondary_data, sec_csi_has_repressor = load_csi_data(secondary_file)
                            st.write("CSI: connection specificity index.")
                            if sec_csi_has_repressor:
                                st.warning("⚠ Detected repressor regulon (-) in secondary CSI. CSI for the TF pair was merged by taking the max.")

                            secondary_threshold = st.slider(
                                "CSI Threshold",
                                0.0, 1.0, 0.3,
                                help="Keep only relationships with CSI score above this threshold"
                            )

                            # Filtering order
                            filter_order = st.radio(
                                "Filtering Order",
                                ["Filter by Adjacencies, then by CSI", "Filter by CSI, then by Adjacencies"],
                                key="filter_order_radio"
                            )

                            if secondary_file:
                                # Visualize score distributions
                                if filter_order == "Filter by Adjacencies, then by CSI":
                                    primary_is_csi = False
                                    primary_threshold = weight_threshold if filtering_method == "Weight Threshold" else 0.0
                                    visualize_score_distributions(
                                        secondary_data,
                                        adjacencies_data,
                                        secondary_threshold,
                                        primary_threshold
                                    )

                                    # Apply sequential filtering
                                    edge_weights_data = filter_sequentially(
                                        secondary_data,
                                        adjacencies_data,
                                        secondary_threshold,
                                        primary_threshold,
                                        primary_is_csi=True
                                    )
                                else:
                                    primary_is_csi = True
                                    primary_threshold = secondary_threshold
                                    visualize_score_distributions(
                                        secondary_data,
                                        adjacencies_data,
                                        secondary_threshold,
                                        weight_threshold if filtering_method == "Weight Threshold" else 0.0
                                    )

                                    # Apply sequential filtering
                                    edge_weights_data = filter_sequentially(
                                        secondary_data,
                                        adjacencies_data,
                                        secondary_threshold,
                                        weight_threshold if filtering_method == "Weight Threshold" else 0.0,
                                        primary_is_csi=False
                                    )

                                st.info(f"Applied sequential filtering according to the selected order.")
        else:
            # Default values when no filtering is applied
            weight_threshold = 0.0
            max_tfs = None


    # 2. Corrected data-loading condition
    # Fixed the condition that checks whether required files have been uploaded
    required_files_uploaded = regulon_file and (
        (edge_weight_source == "CSI Data" and csi_file) or
        (edge_weight_source == "Adjacencies Data" and adjacencies_file) or
        (edge_weight_source == "Sequential (CSI + Adjacencies)" and csi_file and adjacencies_file) or
        use_equal_weights
    )


    if required_files_uploaded:
        # Load data
        regulon_data, all_genes, reg_has_repressor = load_regulon_data(regulon_file)
        if reg_has_repressor:
            st.warning(
                "⚠ **Detected repressor regulon (-) in regulon data**: TF_(+) and TF_(-) were merged as the same TF, "
                "with targets **combined by union**. Hub identification reflects the TF's overall regulator activity "
                "including both activator/repressor function. To analyze activator/repressor separately, use "
                "SCENICcsi.py / SCENICviewer.py."
            )

        # Automatically load the TF list
        all_tfs = load_tfs_list(regulon_file)
        # Determine species
        species = determine_species(regulon_file)

        # Get visualization settings
        (static_layout, interactive_layout, layout_scale, min_node_dist,
         hub_centric, color_hubs, enable_cleanup, layout_kwargs) = add_visualization_settings(st)
        # Store layout_kwargs in session_state (propagated to the visualize functions)
        st.session_state['layout_kwargs'] = layout_kwargs

        # Other visualization parameters
        with st.expander("Additional Visualization Parameters", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                font_size = st.slider("Font Size", 10, 30, 12)
            with col2:
                node_size = st.slider("Node Size", 0.5, 2.0, 1.0)
            with col3:
                node_alpha = st.slider("Node Alpha", 0.1, 1.0, 0.7)

            col4, col5, col6 = st.columns(3)
            with col4:
                edge_width = st.slider("Edge Width", 0.2, 2.0, 1.0)
            with col5:
                edge_alpha = st.slider("Edge Alpha", 0.1, 1.0, 0.6)
            with col6:
                viz_height = st.slider("Graph Height", 400, 1000, 800)

            static_format = st.selectbox("Static network format to download", ["pdf", 'png'])

        with st.form("input_groups and batch"):
            st.subheader("Basic Settings")
            col1, col2, col3 = st.columns(3)
            with col1:
                target_gene = st.selectbox("Select TF of Interest/Target Gene",
                                         sorted(list(all_genes)))
            with col2:
                max_upstream = st.number_input("Max Upstream Level",
                                             min_value=0, max_value=4, value=2)
            with col3:
                max_downstream = st.number_input("Max Downstream Level",
                                               min_value=0, max_value=4, value=2)

            # Network mode setting
            network_mode = st.checkbox(
                "Enable Network Mode",
                value=False,
                help="If enabled, search both upstream and downstream connections for each TF"
            )

            # Option to show direct targets
            show_direct_targets = st.checkbox(
                "Show non-TF targets (downstream level 1 only)",
                value=False,
                help="If enabled, show all target genes (not just TFs) directly regulated by TF of interest"
            )

            # Show all intermediate relationships among discovered nodes (induced subgraph)
            show_all_relationships = st.checkbox(
                "Show all relationships among discovered nodes (induced subgraph)",
                value=False,
                help="OFF (default): edges traversed during BFS expansion only — matches legacy behavior. "
                     "ON: also include all regulatory relationships among the discovered TFs (e.g., "
                     "between two upstream regulators). Useful for comprehensive view but the network "
                     "becomes denser. Filtering by edge weight threshold is recommended."
            )

            # Filtering settings - Only show if not using sequential filtering
            if edge_weight_source != "Sequential (CSI + Adjacencies)":
                st.subheader("Filtering Settings")
                _weight_label = "CSI" if edge_weight_source == "CSI Data" else (
                    "Adjacency" if edge_weight_source == "Adjacencies Data" else "Weight"
                )
                with st.expander(f"{_weight_label} Filtering", expanded=True):
                    filtering_method = st.radio(
                        "Filtering Method",
                        options=[f"{_weight_label} Threshold", "Max TFs"],
                        help="Choose how to filter TFs"
                    )

                    if filtering_method == f"{_weight_label} Threshold":
                        weight_threshold = st.slider(
                            f"{_weight_label} Threshold",
                            0.0, 1.0, 0.0,
                            help="Higher values keep only stronger connections (0-1 range)"
                        )
                        max_tfs = None

                        # Distribution histogram (only when CSI/Adjacency data is available)
                        if edge_weight_source in ["CSI Data", "Adjacencies Data"] and edge_weights_data:
                            scores = []
                            for tf1, targets in edge_weights_data.items():
                                for tf2, sc in targets.items():
                                    if tf1 != tf2 and sc > 0.0:
                                        scores.append(sc)
                            if scores:
                                col_stat, col_plot = st.columns(2)
                                with col_stat:
                                    st.metric("Count", f"{len(scores)}")
                                    st.metric("Mean", f"{np.mean(scores):.4f}")
                                    st.metric("Median", f"{np.median(scores):.4f}")
                                    st.metric("Min", f"{np.min(scores):.4f}")
                                    st.metric("Max", f"{np.max(scores):.4f}")
                                    st.metric("Std Dev", f"{np.std(scores):.4f}")
                                with col_plot:
                                    fig_dist, ax_dist = plt.subplots()
                                    ax_dist.hist(scores, bins=20, edgecolor='black', alpha=0.7)
                                    ax_dist.axvline(x=weight_threshold, color='red', linestyle='--',
                                                    label=f'Threshold: {weight_threshold}')
                                    ax_dist.set_xlabel(_weight_label)
                                    ax_dist.set_ylabel("Frequency")
                                    ax_dist.set_title(f"Distribution of {_weight_label} Scores")
                                    ax_dist.legend()
                                    st.pyplot(fig_dist)
                                    plt.close(fig_dist)
                    else:
                        max_tfs = st.slider("Max TFs per level", 1, 50, 20)
                        weight_threshold = None
            else:
                # For sequential filtering, set these values
                weight_threshold = 0.0  # No additional filtering needed since we already filtered
                max_tfs = None

            # TRRUST settings
            trrust_options = add_trrust_options(st, species)

            # ChIP-Atlas settings
            chip_atlas_options = add_chip_atlas_options(st, species)

            # UniBind settings
            unibind_options = add_unibind_options(st, species)

            # STRING-db settings
            string_db_options = add_string_db_options(st, species)

            # PPI Extension settings
            st.subheader("PPI Extension")
            st.write("Add TF interacts with the target gene.")
            with st.expander("PPI Extension Settings", expanded=False):
                ppi_options = {
                    "enable": st.checkbox(
                        "Extend network with STRING-db PPI data",
                        help='Adds transcription factors that interact with the target gene and whose regulon (target genes) includes the target gene\'s targets'
                    ),
                    "score_threshold": st.slider(
                        "PPI Score Threshold",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.4,
                        step=0.1
                    )
                }

            # Hub Selection settings
            st.subheader("Hub Selection for Visualization")
            with st.expander("Hub Settings", expanded=False):
                hub_methods = {
                    "Top Weighted Degree Centrality": "top_degree",
                    "Top Weighted PageRank": "top_pagerank",
                    "Top Weighted Betweenness Centrality": "top_betweenness",
                    "Top Weighted Eigenvector Centrality": "top_eigenvector",
                    "Top HITS Authority (Master Regulators)": "top_hits_authority",
                    "Top HITS Hub (Connector TFs)": "top_hits_hub",
                    "Top Out-Degree (Regulatory Activity)": "top_out_degree",
                    "Top In-Degree (Regulated Targets)": "top_in_degree",
                    "Weighted Degree-based Hubs": "degree_hub",
                    "Weighted Bottleneck Nodes": "bottleneck_hub",
                    "Common Weighted Hubs": "common_hub"
                }

                col1, col2 = st.columns(2)
                with col1:
                    selected_hub_method = st.selectbox(
                        "Select hub method for visualization",
                        options=list(hub_methods.keys()),
                        index=list(hub_methods.keys()).index("Common Weighted Hubs"),
                        help="Choose method to identify hub nodes for visualization"
                    )

                    top_n = st.number_input(
                        "Number of top nodes (for centrality-based methods)",
                        min_value=1,
                        max_value=20,
                        value=5
                    )

                with col2:
                    percentile_threshold = st.slider(
                        "Percentile threshold (for hub-based methods)",
                        min_value=80,
                        max_value=99,
                        value=90,
                        help="Nodes above this percentile will be considered as hubs"
                    )


            # Yellow style for the Submit button
            st.markdown("""
                <style>
                div.stFormSubmitButton > button {
                    background-color: #FFD700;
                    color: black;
                    border: none;
                }
                div.stFormSubmitButton > button:hover {
                    background-color: #FFC700;
                    color: black;
                    border: none;
                }
                </style>
                """, unsafe_allow_html=True)

            submitted = st.form_submit_button("Submit")

            if submitted:
                st.session_state.network_analyzed = False  # Reset analysis state when form is submitted

        st.markdown("#### To change options, you need to press submit everytime.")

        # Fallback for initial viz parameters (default only for variables not set within the form)
        # NOTE: static_layout / interactive_layout / layout_scale / min_node_dist /
        # hub_centric / color_hubs are already retrieved above via add_visualization_settings(),
        # so they are not overwritten here (avoids a bug that would clobber the user's choices).
        if 'font_size' not in locals():
            font_size = 12
        if 'node_size' not in locals():
            node_size = 1.0
        if 'node_alpha' not in locals():
            node_alpha = 0.7
        if 'edge_width' not in locals():
            edge_width = 1.0
        if 'edge_alpha' not in locals():
            edge_alpha = 0.6
        if 'viz_height' not in locals():
            viz_height = 800
        if 'static_format' not in locals():
            static_format = "pdf"

        # Analysis and Visualization
        if st.button("Start Analysis", type="primary") or (st.session_state.network_analyzed and 'static_layout' in locals()):
            if not st.session_state.network_analyzed:
                # Only perform network analysis if not already done
                with st.spinner('Analyzing network...'):
                    # Build network
                    tf_network, regulators_by_level, node_classification = build_expanded_tf_network(
                        regulon_data, edge_weights_data, all_tfs,
                        target_gene, max_upstream, max_downstream,
                        network_mode, use_equal_weights, weight_threshold, max_tfs,
                        show_direct_targets,
                        show_all_relationships=show_all_relationships,
                    )
                    st.session_state.node_classification = node_classification

                    # Apply filters - use the renamed function
                    filtered_network = filter_network_by_weights(tf_network, weight_threshold)

                    # For sequential filtering, display some statistics
                    if edge_weight_source == "Sequential (CSI + Adjacencies)" and csi_data and adjacencies_data:
                        st.subheader("Sequential Filtering Statistics")

                        # Calculate statistics
                        total_possible_relationships = 0
                        total_csi_relationships = 0
                        total_final_relationships = 0

                        all_tfs = set(list(csi_data.keys()) + list(adjacencies_data.keys()))
                        for tf1 in all_tfs:
                            for tf2 in all_tfs:
                                if tf1 != tf2:
                                    total_possible_relationships += 1

                                    # Count relationships passing CSI threshold
                                    csi_score = csi_data.get(tf1, {}).get(tf2, 0.0)
                                    if csi_score >= csi_threshold:
                                        total_csi_relationships += 1

                                        # Count relationships passing both filters
                                        importance = adjacencies_data.get(tf1, {}).get(tf2, 0.0)
                                        if importance >= importance_threshold:
                                            total_final_relationships += 1

                        # Display statistics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Possible Relationships", total_possible_relationships)
                        with col2:
                            st.metric("Passed CSI Filter", total_csi_relationships)
                            st.metric("% Passed CSI", f"{total_csi_relationships / total_possible_relationships * 100:.1f}%")
                        with col3:
                            st.metric("Passed Both Filters", total_final_relationships)
                            st.metric("% Passed Both", f"{total_final_relationships / total_possible_relationships * 100:.1f}%")

                        st.info(f"Sequential filtering reduced relationships by {100 - (total_final_relationships / total_possible_relationships * 100):.1f}%")

                    # Initialize ppi_tfs as empty list
                    ppi_tfs = []
                    if ppi_options["enable"]:
                        tf_list = list(regulon_data.keys())
                        string_data = get_string_interactions(
                            tf_list,
                            species,
                            string_db_options["score_threshold"]
                        )

                        if string_data:
                            filtered_network, ppi_edges, ppi_tfs = extend_network_with_ppi(
                                filtered_network,
                                target_gene,
                                regulon_data,
                                string_data,
                                ppi_options["score_threshold"]
                            )

                    # Apply additional filters if enabled
                    if trrust_options["enable"]:
                        trrust_data = load_trrust_data(species)
                        filtered_network, removed_edges = filter_network_by_trrust(
                            filtered_network, trrust_data,
                            trrust_options["interaction_types"],
                            trrust_options["min_pmid_count"]
                        )
                        show_trrust_stats(st, tf_network, filtered_network, removed_edges, trrust_data)

                    if chip_atlas_options["enable"]:
                        network_tfs = [node for node in filtered_network.nodes() if node in regulon_data]
                        chip_data = get_network_chip_data(network_tfs, species, chip_atlas_options["distance"])
                        filtered_network, removed_edges = filter_network_by_chip_atlas(
                            filtered_network, chip_data,
                            chip_atlas_options["min_score"]
                        )
                        show_chip_atlas_stats(st, tf_network, filtered_network, removed_edges, chip_data)

                    if unibind_options["enable"]:
                        if not unibind_options["sub_sources"]:
                            st.warning("UniBind filtering enabled but no collection/"
                                       "species source selected — skipping.")
                        else:
                            filtered_network, removed_edges = filter_network_by_unibind(
                                filtered_network, regulon_data, species,
                                unibind_options["sub_sources"],
                                unibind_options["combine"],
                                unibind_options["window_kb"],
                                unibind_options["min_support"],
                            )
                            show_unibind_stats(st, tf_network, filtered_network,
                                               removed_edges, unibind_options)

                    if string_db_options["enable"]:
                        string_data = get_string_interactions(
                            list(filtered_network.nodes()),
                            string_db_options["species_id"],
                            string_db_options["score_threshold"]
                        )
                        if string_data:
                            filtered_network, removed_edges = filter_network_by_string(
                                filtered_network, string_data,
                                string_db_options["score_threshold"]
                            )
                            show_string_db_stats(st, tf_network, filtered_network, removed_edges, string_data)

                    # Run network cleanup conditionally
                    if enable_cleanup:
                        filtered_network, disconnected_edges = cleanup_network(filtered_network, target_gene)

                    # Network analysis if enough nodes
                    if filtered_network.number_of_nodes() >= 2:
                        st.markdown("---")
                        st.subheader("Network Analysis Results")

                        # Calculate centrality measures
                        weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector = \
                            calculate_weighted_centrality(filtered_network, use_equal_weights)

                        # Calculate HITS scores
                        hits_hubs, hits_authorities = calculate_hits_scores(filtered_network)

                        # Calculate In/Out Degree
                        in_degree, out_degree = calculate_in_out_degree(filtered_network, use_equal_weights)

                        # Display centrality analysis
                        st.write("### Centrality Analysis")
                        col1, col2 = st.columns(2)

                        with col1:


                            st.write("**Top Weighted Degree Centrality Nodes:**")
                            for node, value in sorted(weighted_degree.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                            st.write("\n**Top Weighted PageRank Nodes:**")
                            for node, value in sorted(weighted_pagerank.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                        with col2:
                            st.write("**Top Weighted Betweenness Centrality Nodes:**")
                            for node, value in sorted(weighted_between.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                            st.write("\n**Top Weighted Eigenvector Centrality Nodes:**")
                            for node, value in sorted(weighted_eigenvector.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                        # HITS & In/Out Degree Analysis
                        st.write("### HITS Analysis (Hubs & Authorities)")
                        st.caption(
                            "HITS Authority: nodes pointed to by many hubs (candidate master regulators). "
                            "HITS Hub: nodes pointing to many authorities (candidate connector TFs)."
                        )
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Top HITS Authority (Master Regulators):**")
                            for node, value in sorted(hits_authorities.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")
                        with col2:
                            st.write("**Top HITS Hub (Connector TFs):**")
                            for node, value in sorted(hits_hubs.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                        st.write("### In/Out Degree Analysis")
                        st.caption(
                            "Out-Degree: TFs that regulate many targets (regulatory activity). "
                            "In-Degree: nodes regulated by many TFs (regulated target)."
                        )
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Top Out-Degree (Regulatory Activity):**")
                            for node, value in sorted(out_degree.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")
                        with col2:
                            st.write("**Top In-Degree (Regulated Targets):**")
                            for node, value in sorted(in_degree.items(),
                                                    key=lambda x: x[1],
                                                    reverse=True)[:5]:
                                st.write(f"{node}: {value:.4f}")

                        # Hub analysis
                        st.write("\n### Hub Analysis")
                        # Use the same percentile threshold as visualization
                        threshold = percentile_threshold / 100
                        weighted_hubs = identify_hubs_weighted(filtered_network, weight_threshold=threshold)
                        weighted_bottlenecks = identify_bottlenecks_weighted(filtered_network,
                                                                           betweenness_threshold=threshold)
                        weighted_common_hubs = weighted_hubs & weighted_bottlenecks

                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Weighted Degree-based Hubs (>{percentile_threshold}th percentile):**")
                            st.write(', '.join(sorted(weighted_hubs)))

                            st.write(f"\n**Weighted Bottleneck Nodes (>{percentile_threshold}th percentile):**")
                            st.write(', '.join(sorted(weighted_bottlenecks)))

                        with col2:
                            st.write(f"**Common Weighted Hubs (>{percentile_threshold}th percentile):**")
                            st.write(', '.join(sorted(weighted_common_hubs)))


                        # Identify hub nodes for visualization
                        hub_method = hub_methods[selected_hub_method]
                        centrality_data = (weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector)
                        extended_data = {
                            'hits_hubs': hits_hubs,
                            'hits_authorities': hits_authorities,
                            'in_degree': in_degree,
                            'out_degree': out_degree
                        }
                        hub_nodes_for_viz = get_hub_nodes(
                            hub_method, filtered_network, centrality_data,
                            n=top_n, percentile=percentile_threshold,
                            extended_data=extended_data
                        )

                        # Display selected hubs for visualization
                        st.write("\n### Selected Hubs for Visualization")
                        st.write(f"**Method: {selected_hub_method}**")
                        st.write(', '.join(sorted(hub_nodes_for_viz)))

                        # Store results in session state
                        st.session_state.filtered_network = filtered_network
                        st.session_state.regulators_by_level = regulators_by_level
                        st.session_state.ppi_tfs = ppi_tfs
                        st.session_state.hub_nodes_for_viz = hub_nodes_for_viz
                        st.session_state.network_analyzed = True
                    else:
                        st.warning("Not enough nodes for analysis after filtering.")
                        return

            # Visualization code (runs on both initial analysis and layout changes)
            if st.session_state.filtered_network.number_of_edges() > 0:
                st.subheader("Network Visualization")

                # Visualization calls
                _node_cls = st.session_state.get('node_classification')
                visualize_static_network(
                    tf_network=st.session_state.filtered_network,
                    regulators_by_level=st.session_state.regulators_by_level,
                    target_gene=target_gene,
                    ppi_tfs=st.session_state.ppi_tfs,
                    font_size=font_size,
                    node_size_factor=node_size,
                    edge_width_factor=edge_width,
                    hub_centric=hub_centric,
                    color_hubs=color_hubs,
                    hubs=st.session_state.hub_nodes_for_viz,
                    node_alpha=node_alpha,
                    edge_alpha=edge_alpha,
                    layout_type=static_layout,
                    layout_scale=layout_scale,
                    min_node_dist=min_node_dist,
                    node_classification=_node_cls,
                )

                create_interactive_network(
                    st.session_state.filtered_network,
                    st.session_state.regulators_by_level,
                    target_gene,
                    st.session_state.ppi_tfs,
                    font_size,
                    node_size,
                    edge_width,
                    viz_height,
                    layout_type=interactive_layout,
                    hub_centric=hub_centric,
                    color_hubs=color_hubs,
                    hubs=st.session_state.hub_nodes_for_viz,
                    node_classification=_node_cls
                )

                # Save buttons
                add_save_buttons_to_main(
                    st=st,
                    filtered_network=st.session_state.filtered_network,
                    regulators_by_level=st.session_state.regulators_by_level,
                    target_gene=target_gene,
                    font_size=font_size,
                    node_size=node_size,
                    edge_width=edge_width,
                    viz_height=viz_height,
                    interactive_layout=interactive_layout,
                    static_layout=static_layout,
                    static_format=static_format,
                    ppi_tfs=st.session_state.ppi_tfs,
                    hub_centric=hub_centric,
                    hubs=st.session_state.hub_nodes_for_viz,
                    node_alpha=node_alpha,
                    edge_alpha=edge_alpha,
                    node_classification=_node_cls,
                )
                # ============================================================
                # Advanced Analysis Tabs (computed on demand via st.fragment)
                # ============================================================
                st.markdown("---")
                st.subheader("Advanced Analysis")

                tab_community, tab_ffl, tab_aucell, tab_loops, tab_tf_annot, tab_causal = st.tabs([
                    "Community Detection",
                    "Network Motifs (FFL)",
                    "AUCell Integration",
                    "Loop Detection",
                    "TF Annotation",
                    "Causal Inference"
                ])

                # --- Tab 1: Community Detection ---
                with tab_community:
                    @st.fragment
                    def community_fragment():
                        st.write("#### Community Detection")
                        st.write("Detect modules of co-regulated TFs using graph community detection algorithms.")

                        comm_col1, comm_col2 = st.columns(2)
                        with comm_col1:
                            comm_method = st.selectbox(
                                "Algorithm",
                                ["louvain", "leiden"],
                                help="Louvain: fast, widely used. Leiden: improved version with guaranteed connected communities.",
                                key="comm_method_select"
                            )
                        with comm_col2:
                            comm_resolution = st.slider(
                                "Resolution", 0.1, 3.0, 1.0, 0.1,
                                help="Higher values = more, smaller communities",
                                key="comm_resolution_slider"
                            )

                        if st.button("Detect Communities", key="btn_community"):
                            fn = st.session_state.filtered_network
                            if fn is None or fn.number_of_nodes() < 3:
                                st.warning("Network too small for community detection.")
                                return

                            with st.spinner("Detecting communities..."):
                                partition = detect_communities(fn, method=comm_method, resolution=comm_resolution)

                            if not partition:
                                st.warning("Community detection failed.")
                                return

                            n_communities = len(set(partition.values()))
                            modularity = nx.community.modularity(
                                fn.to_undirected(),
                                [{n for n, c in partition.items() if c == cid} for cid in set(partition.values())],
                                weight='weight'
                            )

                            st.success(f"Detected **{n_communities}** communities (Modularity: {modularity:.4f})")

                            # Stats table
                            stats_df = compute_community_stats(fn, partition)
                            st.dataframe(stats_df, use_container_width=True)

                            # Visualization: color nodes by community
                            st.write("##### Community Network Visualization")
                            fig, ax = plt.subplots(1, 1, figsize=(10, 8))

                            undirected = fn.to_undirected()
                            pos = get_network_layout(
                                fn, layout_type=static_layout,
                                target_gene=target_gene,
                                scale=layout_scale, min_dist=min_node_dist,
                            )

                            # Discrete color palette (up to 20 colors, low collision risk)
                            base_colors = (
                                list(plt.cm.tab20.colors[:min(n_communities, 20)])
                                if n_communities <= 20
                                else [plt.cm.gist_ncar(i / n_communities) for i in range(n_communities)]
                            )
                            color_map = {cid: base_colors[i % len(base_colors)]
                                         for i, cid in enumerate(sorted(set(partition.values())))}
                            colors = [color_map[partition.get(node, 0)] for node in undirected.nodes()]

                            nx.draw_networkx_nodes(undirected, pos, node_color=colors,
                                                   node_size=300, alpha=0.8, ax=ax)
                            nx.draw_networkx_edges(undirected, pos, alpha=0.3, ax=ax)
                            nx.draw_networkx_labels(undirected, pos, font_size=8, ax=ax)

                            # Legend
                            for cid in sorted(set(partition.values())):
                                members = [n for n, c in partition.items() if c == cid]
                                ax.scatter([], [], c=[color_map[cid]], s=100, label=f"C{cid} ({len(members)})")
                            ax.legend(title="Communities", loc='upper left', fontsize=7)
                            ax.set_title(f"Community Detection ({comm_method}, resolution={comm_resolution})")
                            ax.axis('off')
                            st.pyplot(fig)
                            _fig_download_buttons(fig, f"community_{comm_method}_res{comm_resolution}", "dl_community")
                            plt.close(fig)

                            # Store in session state
                            st.session_state.community_partition = partition

                    community_fragment()

                # --- Tab 2: Network Motifs (FFL) ---
                with tab_ffl:
                    @st.fragment
                    def ffl_fragment():
                        st.write("#### Feed-Forward Loop (FFL) Detection")
                        st.write("Detect motifs where TF_A → TF_B → Target AND TF_A → Target. "
                                 "A hallmark of robust transcriptional regulation.")

                        ffl_top_n = st.number_input("Max FFLs to display", 5, 100, 20, key="ffl_top_n")

                        if st.button("Detect FFLs", key="btn_ffl"):
                            fn = st.session_state.filtered_network
                            if fn is None:
                                st.warning("No network available.")
                                return

                            # Use raw adjacencies for importance sorting (if available)
                            raw_adj = st.session_state.get('raw_adjacencies_data', None)

                            with st.spinner("Searching for feed-forward loops..."):
                                ffls = detect_feed_forward_loops(fn, regulon_data, adjacencies_data=raw_adj)

                            if not ffls:
                                st.info("No Feed-Forward Loops found in the current network.")
                                return

                            st.success(f"Found **{len(ffls)}** Feed-Forward Loops")
                            if raw_adj:
                                st.caption("Top Targets are sorted by adjacencies importance score (TF_A → target).")
                            else:
                                st.caption("Top Targets are sorted alphabetically (upload adjacencies data for importance-based sorting).")

                            # Summary table
                            ffl_df = summarize_ffls(ffls, top_n=ffl_top_n, adjacencies_data=raw_adj)
                            st.dataframe(ffl_df, use_container_width=True)

                            # TF participation frequency
                            st.write("##### TF Participation in FFLs")
                            tf_counts = defaultdict(int)
                            for ffl in ffls:
                                tf_counts[ffl['TF_A']] += 1
                                tf_counts[ffl['TF_B']] += 1

                            tf_freq = pd.DataFrame([
                                {'TF': tf, 'FFL Count': count}
                                for tf, count in sorted(tf_counts.items(), key=lambda x: x[1], reverse=True)
                            ])

                            if len(tf_freq) > 0:
                                fig, ax = plt.subplots(figsize=(10, max(3, len(tf_freq.head(20)) * 0.3)))
                                tf_freq_top = tf_freq.head(20)
                                ax.barh(range(len(tf_freq_top)), tf_freq_top['FFL Count'].values)
                                ax.set_yticks(range(len(tf_freq_top)))
                                ax.set_yticklabels(tf_freq_top['TF'].values)
                                ax.set_xlabel("Number of FFLs")
                                ax.set_title("TF Participation in Feed-Forward Loops")
                                ax.invert_yaxis()
                                plt.tight_layout()
                                st.pyplot(fig)
                                _fig_download_buttons(fig, "ffl_tf_participation", "dl_ffl_tf")
                                plt.close(fig)

                    ffl_fragment()

                # --- Tab 3: AUCell Integration ---
                with tab_aucell:
                    @st.fragment
                    def aucell_fragment():
                        st.write("#### AUCell Score Integration")
                        st.write("Overlay differential regulon activity scores on the network nodes.")

                        if aucell_file is None:
                            st.info("AUCell matrix file (TSV/CSV/loom) is required. Upload it above.")
                            return

                        # Load data — for the loom case, metadata is extracted at the same time
                        fname = getattr(aucell_file, 'name', '')
                        aucell_file.seek(0)
                        head = aucell_file.read(8); aucell_file.seek(0)
                        is_loom = fname.lower().endswith('.loom') or head == b'\x89HDF\r\n\x1a\n'
                        cell_meta = None
                        if is_loom:
                            auc_mtx, cell_meta_from_loom = load_aucell_from_loom(aucell_file)
                            if cell_meta_file is not None:
                                cell_meta = load_cell_metadata(cell_meta_file)
                                st.success("✅ .loom + external metadata (external takes priority)")
                            elif cell_meta_from_loom is not None and not cell_meta_from_loom.empty:
                                cell_meta = cell_meta_from_loom
                                st.success(
                                    f"✅ Using cell metadata embedded in the .loom "
                                    f"({cell_meta.shape[1]} columns: {', '.join(cell_meta.columns[:8])}{'...' if len(cell_meta.columns) > 8 else ''})"
                                )
                        else:
                            auc_mtx = load_aucell_data(aucell_file)
                            if cell_meta_file is not None:
                                cell_meta = load_cell_metadata(cell_meta_file)

                        # No cell_meta -> parse group from cellbarcode
                        if cell_meta is None:
                            st.warning(
                                "Cell metadata not found. Either extract the group from the cellbarcode, "
                                "or upload an external metadata file."
                            )
                            with st.expander("🔧 Extract group from cellbarcode", expanded=True):
                                st.caption(f"First cellbarcode example: `{auc_mtx.index[0]}`")
                                bc_strategy = st.radio(
                                    "Strategy",
                                    ['auto', 'first_n', 'last_n_strip', 'regex'],
                                    index=0,
                                    help=("auto: strip the barcode portion (_AAAGCT...-1) to get the sample prefix. "
                                          "first_n: split on separator and take the first N parts. "
                                          "last_n_strip: drop the last N parts. regex: custom regex (group(1))"),
                                    key="single_bc_strategy",
                                )
                                bc_sep = '_'; bc_n = 1; bc_regex = ''
                                if bc_strategy in ('first_n', 'last_n_strip'):
                                    bcc1, bcc2 = st.columns(2)
                                    with bcc1:
                                        bc_sep = st.text_input("Separator", value='_', key="single_bc_sep")
                                    with bcc2:
                                        bc_n = st.number_input("N parts", min_value=1, max_value=10, value=1, key="single_bc_n")
                                elif bc_strategy == 'regex':
                                    bc_regex = st.text_input(
                                        "Regex (uses group(1))",
                                        value=r'^([^_]+_[^_]+)_',
                                        key="single_bc_regex",
                                    )
                                cell_meta = derive_metadata_from_barcodes(
                                    list(auc_mtx.index),
                                    strategy=bc_strategy,
                                    separator=bc_sep,
                                    n_parts=int(bc_n),
                                    custom_regex=bc_regex,
                                )
                                counts = cell_meta['sample'].value_counts()
                                st.write(f"**Detected {len(counts)} groups**:")
                                st.dataframe(counts.rename('cell count').to_frame(),
                                             use_container_width=True, height=min(300, 50 + len(counts) * 35))

                        st.write(f"AUCell matrix: {auc_mtx.shape[0]} cells × {auc_mtx.shape[1]} regulons")
                        st.write(f"Cell metadata: {cell_meta.shape[0]} cells × {cell_meta.shape[1]} columns")

                        # Select group column
                        group_col = st.selectbox("Group column", cell_meta.columns.tolist(),
                                                 key="aucell_group_col")
                        groups = cell_meta[group_col].unique().tolist()

                        aucell_gcol1, aucell_gcol2 = st.columns(2)
                        with aucell_gcol1:
                            group1 = st.selectbox("Group 1 (reference)", groups, key="aucell_g1")
                        with aucell_gcol2:
                            group2 = st.selectbox("Group 2 (comparison)",
                                                  [g for g in groups if g != group1] if len(groups) > 1 else groups,
                                                  key="aucell_g2")

                        padj_threshold = st.slider("Significance threshold (padj)",
                                                   0.001, 0.2, 0.05, 0.001,
                                                   key="aucell_padj_thresh")

                        if st.button("Run Differential Analysis", key="btn_aucell"):
                            fn = st.session_state.filtered_network
                            if fn is None:
                                st.warning("No network available.")
                                return

                            with st.spinner("Running Wilcoxon test for each regulon..."):
                                diff_df = run_aucell_differential(auc_mtx, cell_meta, group_col, group1, group2)

                            if diff_df.empty:
                                return

                            st.write(f"##### Results: {group2} vs {group1}")
                            n_sig = (diff_df['padj'] < padj_threshold).sum()
                            st.write(f"Significant regulons (padj < {padj_threshold}): **{n_sig}** / {len(diff_df)}")

                            display_df = diff_df.copy()
                            display_df['mean_g1'] = display_df['mean_g1'].map('{:.4f}'.format)
                            display_df['mean_g2'] = display_df['mean_g2'].map('{:.4f}'.format)
                            display_df['log2FC'] = display_df['log2FC'].map('{:+.4f}'.format)
                            display_df['pvalue'] = display_df['pvalue'].map('{:.2e}'.format)
                            display_df['padj'] = display_df['padj'].map('{:.2e}'.format)
                            st.dataframe(display_df, use_container_width=True)

                            # Map regulon names to TF names in network (exact + case-insensitive fallback)
                            network_nodes = set(fn.nodes())
                            network_nodes_lower = {n.lower(): n for n in network_nodes}
                            diff_map = {}
                            unmatched_samples = []
                            for _, row in diff_df.iterrows():
                                tf_name = extract_tf_from_regulon(row['regulon'])
                                if tf_name in network_nodes:
                                    matched = tf_name
                                elif tf_name.lower() in network_nodes_lower:
                                    matched = network_nodes_lower[tf_name.lower()]
                                else:
                                    if len(unmatched_samples) < 10:
                                        unmatched_samples.append((row['regulon'], tf_name))
                                    continue
                                diff_map[matched] = {
                                    'log2FC': row['log2FC'],
                                    'padj': row['padj'],
                                    'direction': row['direction']
                                }

                            if not diff_map:
                                st.warning("No regulons matched network TF nodes.")
                                # Diagnostic
                                with st.expander("🔍 Diagnostic: what didn't match", expanded=True):
                                    st.write(f"**Network nodes** ({len(network_nodes)}, sample 20): "
                                             f"{sorted(list(network_nodes))[:20]}")
                                    sample_regulons = diff_df['regulon'].head(20).tolist()
                                    st.write(f"**AUCell regulons** ({len(diff_df)}, sample 20): {sample_regulons}")
                                    st.write(f"**Extracted TF names from regulons (sample 20)**: "
                                             f"{[extract_tf_from_regulon(r) for r in sample_regulons]}")
                                    st.markdown(
                                        "**Possible causes**:\n"
                                        "- Mismatch between regulon names and network node names (case, abbreviations)\n"
                                        "- The AUCell file is from a different species\n"
                                        "- The network contains only the target gene and no TFs (e.g. a multi-target network)"
                                    )
                                return

                            st.write(f"##### Network Overlay ({len(diff_map)} TFs matched)")

                            # Visualize network with AUCell overlay
                            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
                            undirected = fn.to_undirected()
                            pos = get_network_layout(
                                fn, layout_type=static_layout,
                                target_gene=target_gene,
                                scale=layout_scale, min_dist=min_node_dist,
                            )

                            # Color by log2FC, size by -log10(padj)
                            node_colors = []
                            node_sizes = []
                            node_labels = {}
                            max_abs_fc = max(abs(v['log2FC']) for v in diff_map.values()) if diff_map else 1

                            for node in fn.nodes():
                                if node in diff_map:
                                    fc = diff_map[node]['log2FC']
                                    padj_val = diff_map[node]['padj']
                                    # Diverging colormap: blue (down) - white - red (up)
                                    norm_fc = fc / max_abs_fc if max_abs_fc > 0 else 0
                                    node_colors.append(norm_fc)
                                    node_sizes.append(200 + min(-np.log10(max(padj_val, 1e-50)), 20) * 30)
                                    sig_mark = "*" if padj_val < padj_threshold else ""
                                    node_labels[node] = f"{node}{sig_mark}"
                                else:
                                    node_colors.append(0)
                                    node_sizes.append(100)
                                    node_labels[node] = node

                            cmap_diverging = plt.cm.RdBu_r
                            norm = plt.Normalize(vmin=-1, vmax=1)

                            nodes_draw = nx.draw_networkx_nodes(
                                fn, pos, node_color=node_colors, cmap=cmap_diverging,
                                node_size=node_sizes, vmin=-1, vmax=1, alpha=0.85, ax=ax
                            )
                            nx.draw_networkx_edges(fn, pos, alpha=0.3, ax=ax,
                                                   connectionstyle="arc3,rad=0.1",
                                                   arrows=True, arrowsize=10)
                            nx.draw_networkx_labels(fn, pos, labels=node_labels, font_size=7, ax=ax)

                            sm = plt.cm.ScalarMappable(cmap=cmap_diverging, norm=norm)
                            sm.set_array([])
                            cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
                            cbar.set_label(f"log2FC ({group2} / {group1})")

                            ax.set_title(f"AUCell Differential Activity ({group2} vs {group1})\n"
                                         f"Color: log2FC, Size: -log10(padj), * = padj < {padj_threshold}")
                            ax.axis('off')
                            st.pyplot(fig)
                            _fig_download_buttons(fig, f"aucell_diff_{group2}_vs_{group1}", "dl_aucell_diff")
                            plt.close(fig)

                            # Store results
                            st.session_state.aucell_diff_results = diff_df
                            st.session_state.aucell_diff_map = diff_map

                    aucell_fragment()

                # --- Tab 4: Loop Detection ---
                with tab_loops:
                    @st.fragment
                    def loop_fragment():
                        st.write("#### Autoregulatory & Feedback Loop Detection")
                        st.write("Detect self-regulating TFs and mutual/feedback regulation cycles.")

                        if st.button("Detect Loops", key="btn_loops"):
                            fn = st.session_state.filtered_network
                            if fn is None:
                                st.warning("No network available.")
                                return

                            with st.spinner("Detecting loops..."):
                                auto_loops = detect_autoregulatory_loops(fn, regulon_data)
                                feedback_loops = detect_feedback_loops(fn)

                            # Autoregulatory loops
                            st.write("##### Autoregulatory TFs")
                            st.write("TFs whose own gene is among their regulon targets (self-regulation).")
                            if auto_loops:
                                auto_df = pd.DataFrame(auto_loops)
                                auto_df = auto_df.sort_values('n_targets', ascending=False).reset_index(drop=True)
                                st.dataframe(auto_df, use_container_width=True)
                            else:
                                st.info("No autoregulatory loops found.")

                            # Feedback loops
                            st.write("##### Mutual Regulation & Feedback Cycles")
                            if feedback_loops:
                                # Separate mutual and longer cycles
                                mutual = [l for l in feedback_loops if l['cycle_length'] == 2]
                                longer = [l for l in feedback_loops if l['cycle_length'] > 2]

                                if mutual:
                                    st.write(f"**Mutual regulation pairs (TF_A ⇄ TF_B):** {len(mutual)}")
                                    mutual_df = pd.DataFrame([{
                                        'TF_A': l['nodes'][0],
                                        'TF_B': l['nodes'][1],
                                        'Weight A→B': f"{l['weights'][0]:.4f}" if l['weights'] else "N/A",
                                        'Weight B→A': f"{l['weights'][1]:.4f}" if len(l['weights']) > 1 else "N/A"
                                    } for l in mutual])
                                    st.dataframe(mutual_df, use_container_width=True)

                                if longer:
                                    st.write(f"**Longer feedback cycles (length 3-6):** {len(longer)}")
                                    cycle_df = pd.DataFrame([{
                                        'Cycle': l['display'],
                                        'Length': l['cycle_length']
                                    } for l in longer[:50]])  # Limit display
                                    st.dataframe(cycle_df, use_container_width=True)

                                if not mutual and not longer:
                                    st.info("No feedback loops found.")
                            else:
                                st.info("No feedback loops found in the current network.")

                    loop_fragment()

                # --- Tab 5: TF Annotation ---
                with tab_tf_annot:
                    @st.fragment
                    def tf_annot_fragment():
                        st.write("#### TF Family Annotation")
                        st.write("Classify TFs in the network by their structural/functional family.")

                        if st.button("Annotate TFs", key="btn_tf_annot"):
                            fn = st.session_state.filtered_network
                            if fn is None:
                                st.warning("No network available.")
                                return

                            annotations = annotate_network_tfs(fn)
                            family_colors = get_tf_family_colors()

                            # Summary table
                            annot_df = pd.DataFrame([
                                {'TF': tf, 'Family': family}
                                for tf, family in sorted(annotations.items())
                            ])

                            # Family count
                            family_counts = annot_df['Family'].value_counts()

                            st.write("##### Family Distribution")
                            col_a1, col_a2 = st.columns(2)

                            with col_a1:
                                st.dataframe(annot_df, use_container_width=True)

                            with col_a2:
                                fig, ax = plt.subplots(figsize=(6, 4))
                                bars = ax.barh(range(len(family_counts)), family_counts.values)
                                ax.set_yticks(range(len(family_counts)))
                                ax.set_yticklabels(family_counts.index)
                                for i, (family_name, count) in enumerate(family_counts.items()):
                                    bars[i].set_color(family_colors.get(family_name, '#999999'))
                                ax.set_xlabel("Number of TFs")
                                ax.set_title("TF Family Distribution")
                                ax.invert_yaxis()
                                plt.tight_layout()
                                st.pyplot(fig)
                                _fig_download_buttons(fig, "tf_family_distribution", "dl_tf_family_dist")
                                plt.close(fig)

                            # Network colored by family
                            st.write("##### Network Colored by TF Family")
                            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
                            undirected = fn.to_undirected()
                            pos = get_network_layout(
                                fn, layout_type=static_layout,
                                target_gene=target_gene,
                                scale=layout_scale, min_dist=min_node_dist,
                            )

                            node_colors_fam = [family_colors.get(annotations.get(n, 'Other/Unknown'), '#999999')
                                               for n in fn.nodes()]

                            nx.draw_networkx_nodes(fn, pos, node_color=node_colors_fam,
                                                   node_size=300, alpha=0.85, ax=ax)
                            nx.draw_networkx_edges(fn, pos, alpha=0.3, ax=ax,
                                                   connectionstyle="arc3,rad=0.1",
                                                   arrows=True, arrowsize=10)
                            nx.draw_networkx_labels(fn, pos, font_size=7, ax=ax)

                            # Legend
                            present_families = set(annotations.values())
                            for family_name in sorted(present_families):
                                color = family_colors.get(family_name, '#999999')
                                ax.scatter([], [], c=[color], s=100, label=family_name)
                            ax.legend(title="TF Family", loc='upper left', fontsize=7,
                                      bbox_to_anchor=(1.0, 1.0))
                            ax.set_title("TF Network Colored by Family")
                            ax.axis('off')
                            plt.tight_layout()
                            st.pyplot(fig)
                            _fig_download_buttons(fig, "tf_family_network", "dl_tf_family_net")
                            plt.close(fig)

                            # Store annotations
                            st.session_state.tf_annotations = annotations

                    tf_annot_fragment()

                # --- Tab 6: Causal Inference ---
                with tab_causal:
                    @st.fragment
                    def causal_fragment():
                        st.write("#### Causal Network Inference")
                        st.warning("**Note: this analysis can take a very long time depending on the number of TFs and cells.**"
                                   " In particular, the PC algorithm can take several minutes to tens of minutes when the number of TFs is large (>50).")
                        st.write("Detects indirect edges using partial correlation, and "
                                 "estimates the causal direction using the PC algorithm.")

                        if aucell_file is None:
                            st.info("An AUCell matrix (AUC_per_cell.txt) upload is required.")
                            return

                        fn = st.session_state.filtered_network
                        if fn is None or fn.number_of_nodes() < 3:
                            st.warning("The network is too small (at least 3 nodes are required).")
                            return

                        causal_col1, causal_col2 = st.columns(2)
                        with causal_col1:
                            run_partial = st.checkbox("Partial Correlation Analysis", value=True,
                                                      key="causal_partial_check",
                                                      help="Estimates partial correlations with Graphical Lasso to identify indirect edges")
                        with causal_col2:
                            run_pc = st.checkbox("PC Algorithm (causal direction)", value=False,
                                                  key="causal_pc_check",
                                                  help="Estimates the causal direction of edges via conditional independence testing")

                        causal_opt1, causal_opt2 = st.columns(2)
                        with causal_opt1:
                            pc_alpha = st.slider("PC algorithm alpha (significance level)", 0.01, 0.5, 0.2, 0.01,
                                                 key="causal_alpha_slider",
                                                 help="Significance level for the PC algorithm. Set higher (0.1-0.3 recommended) when there are many TFs. Too low removes all edges.")
                        with causal_opt2:
                            causal_max_tfs = st.slider("Max number of TFs", 10, 100, 50, 5,
                                                       key="causal_max_tfs",
                                                       help="Upper limit on the number of TFs to include in the computation. Selects the top TFs by variance. More TFs increases computation time exponentially.")

                        if st.button("Run Causal Analysis", key="btn_causal"):
                            auc_mtx = load_aucell_data(aucell_file)
                            network_tfs = list(fn.nodes())

                            st.write(f"Network TFs: {len(network_tfs)}, "
                                     f"AUCell regulons: {auc_mtx.shape[1]}")

                            if run_partial:
                                st.write("##### Partial Correlation Analysis")
                                with st.spinner("Estimating partial correlations with Graphical Lasso..."):
                                    parcorr_df = compute_partial_correlation_network(
                                        auc_mtx, network_tfs, alpha=pc_alpha,
                                        max_tfs=causal_max_tfs
                                    )

                                if parcorr_df.empty:
                                    st.warning("Partial correlation computation failed (too few matching regulons).")
                                else:
                                    st.write(f"TF pairs with non-zero partial correlation: **{len(parcorr_df)}**")

                                    # Display partial correlation table
                                    display_pc = parcorr_df.copy()
                                    display_pc['partial_corr'] = display_pc['partial_corr'].map('{:+.4f}'.format)
                                    display_pc['abs_partial_corr'] = display_pc['abs_partial_corr'].map('{:.4f}'.format)
                                    st.dataframe(display_pc, use_container_width=True)

                                    # Validate existing edges
                                    st.write("##### Edge Validation")
                                    st.write("Checking whether current network edges are supported by partial correlation:")
                                    validation_df = validate_network_edges(fn, parcorr_df)
                                    if not validation_df.empty:
                                        n_direct = (validation_df['supported'] == 'Direct').sum()
                                        n_indirect = (validation_df['supported'] == 'Indirect/Spurious').sum()
                                        st.write(f"- **Direct** (partial correlation ≠ 0): {n_direct} edges")
                                        st.write(f"- **Indirect/Spurious** (partial correlation ≈ 0): {n_indirect} edges")

                                        val_display = validation_df.copy()
                                        val_display['edge_weight'] = val_display['edge_weight'].map('{:.4f}'.format)
                                        val_display['partial_corr'] = val_display['partial_corr'].map('{:+.4f}'.format)
                                        st.dataframe(val_display, use_container_width=True)

                                    # Visualization
                                    st.write("##### Partial Correlation Network")
                                    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
                                    pos = get_network_layout(
                                        fn, layout_type=static_layout,
                                        target_gene=target_gene,
                                        scale=layout_scale, min_dist=min_node_dist,
                                    )

                                    # Draw all nodes
                                    nx.draw_networkx_nodes(fn, pos, node_color='lightgray',
                                                           node_size=300, alpha=0.8, ax=ax)
                                    nx.draw_networkx_labels(fn, pos, font_size=7, ax=ax)

                                    # Draw original edges in gray
                                    nx.draw_networkx_edges(fn, pos, alpha=0.15, edge_color='gray',
                                                           ax=ax, connectionstyle="arc3,rad=0.1",
                                                           arrows=True, arrowsize=8)

                                    # Overlay partial correlation edges
                                    if not parcorr_df.empty:
                                        pc_edges = []
                                        pc_colors = []
                                        pc_widths = []
                                        max_pc = parcorr_df['abs_partial_corr'].max()
                                        for _, row in parcorr_df.iterrows():
                                            if row['TF_A'] in pos and row['TF_B'] in pos:
                                                pc_edges.append((row['TF_A'], row['TF_B']))
                                                pc_val = float(row['partial_corr']) if isinstance(row['partial_corr'], str) else row['partial_corr']
                                                pc_colors.append('red' if pc_val > 0 else 'blue')
                                                pc_widths.append(1 + 3 * float(row['abs_partial_corr']) / max_pc if isinstance(row['abs_partial_corr'], str) else 1 + 3 * row['abs_partial_corr'] / max_pc)

                                        if pc_edges:
                                            pc_graph = nx.Graph()
                                            pc_graph.add_edges_from(pc_edges)
                                            for idx, (u, v) in enumerate(pc_edges):
                                                nx.draw_networkx_edges(
                                                    pc_graph, pos,
                                                    edgelist=[(u, v)],
                                                    edge_color=[pc_colors[idx]],
                                                    width=pc_widths[idx],
                                                    alpha=0.6, ax=ax,
                                                    style='solid'
                                                )

                                    ax.set_title("Partial Correlation Overlay\n"
                                                 "Gray: original edges, Red: positive parcorr, Blue: negative parcorr")
                                    ax.axis('off')
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                    _fig_download_buttons(fig, "partial_correlation_overlay", "dl_parcorr")
                                    plt.close(fig)

                            if run_pc:
                                st.write("##### PC Algorithm (Causal Direction)")
                                with st.spinner("Running PC algorithm (can take several minutes depending on TF count)..."):
                                    pc_df = run_pc_algorithm(auc_mtx, network_tfs, alpha=pc_alpha,
                                                             max_tfs=causal_max_tfs)

                                if pc_df is None:
                                    st.warning("causal-learn is not installed. "
                                               "Install it with `pip install causal-learn`.")
                                elif pc_df.empty:
                                    st.info("No edges were detected by the PC algorithm.")
                                else:
                                    # Count directions
                                    dir_counts = pc_df['direction'].value_counts()
                                    st.write(f"Estimated edges: **{len(pc_df)}**")
                                    for d, c in dir_counts.items():
                                        st.write(f"- {d}: {c}")

                                    st.dataframe(pc_df, use_container_width=True)

                    causal_fragment()

            else:
                st.warning("No edges remain after filtering. Try adjusting the parameters.")
    else:
        if use_equal_weights:
            if not regulon_file:
                st.info("Please upload Regulon data file to start the analysis.")
        else:
            if edge_weight_source == "Sequential (CSI + Adjacencies)":
                if not (csi_file and adjacencies_file):
                    st.info("Please upload both CSI and Adjacencies data files to use sequential filtering.")
            elif edge_weight_source == "CSI Data" and not csi_file:
                st.info("Please upload CSI data file to start the analysis.")
            elif edge_weight_source == "Adjacencies Data" and not adjacencies_file:
                st.info("Please upload Adjacencies data file to start the analysis.")

            if not regulon_file:
                st.info("Please also upload Regulon data file.")


if __name__ == "__main__":
    main()
