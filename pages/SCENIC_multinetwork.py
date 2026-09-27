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
from scipy import stats
import base64
import requests
import time
import hashlib
from io import StringIO, BytesIO
import re as _re
import pyvis as _pyvis
from helper_func import server_file_tree_browser, ServerUploadedFile, SCALA_PF_ROOT


def _inline_pyvis_utils_js(html_content: str) -> str:
    """
    Inline-embed the <script src="lib/bindings/utils.js"> tag found in pyvis 0.3+ HTML output.
    This is necessary because Streamlit cannot resolve local relative paths.
    """
    try:
        pyvis_path = os.path.dirname(_pyvis.__file__)
        utils_js_path = os.path.join(pyvis_path, 'templates', 'lib', 'bindings', 'utils.js')
        if not os.path.exists(utils_js_path):
            cand = os.path.join(pyvis_path, 'lib', 'bindings', 'utils.js')
            if os.path.exists(cand):
                utils_js_path = cand
        if os.path.exists(utils_js_path):
            with open(utils_js_path, 'r', encoding='utf-8') as _f:
                utils_js = _f.read()
            html_content = _re.sub(
                r'<script[^>]*src=["\']lib/bindings/utils\.js["\'][^>]*></script>',
                f'<script type="text/javascript">\n{utils_js}\n</script>',
                html_content,
            )
    except Exception:
        pass
    return html_content


def _generate_pyvis_html(net) -> Optional[str]:
    """Generate an HTML string from a pyvis Network (with API fallback)."""
    html_content = None
    try:
        html_content = net.generate_html(notebook=False)
    except Exception:
        try:
            html_content = net.generate_html()
        except Exception:
            html_content = None
    if html_content is None:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html', mode='w', encoding='utf-8') as f:
                tmp_path = f.name
            try:
                net.write_html(tmp_path)
            except Exception:
                net.save_graph(tmp_path)
            with open(tmp_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            os.unlink(tmp_path)
        except Exception:
            return None
    return _inline_pyvis_utils_js(html_content)


def _detect_communities(network: nx.DiGraph, method: str = "louvain", resolution: float = 1.0) -> Dict[str, int]:
    """Community detection (Louvain / Leiden)."""
    undirected = network.to_undirected()
    if method == "louvain":
        try:
            import community as community_louvain
            return community_louvain.best_partition(undirected, weight='weight', resolution=resolution, random_state=42)
        except ImportError:
            communities = nx.community.louvain_communities(undirected, weight='weight', resolution=resolution, seed=42)
            partition = {}
            for i, comm in enumerate(communities):
                for node in comm:
                    partition[node] = i
            return partition
    elif method == "leiden":
        try:
            import leidenalg
            import igraph as ig
            mapping = {node: i for i, node in enumerate(undirected.nodes())}
            reverse_mapping = {i: node for node, i in mapping.items()}
            edges = [(mapping[u], mapping[v]) for u, v in undirected.edges()]
            weights = [undirected[u][v].get('weight', 1.0) for u, v in undirected.edges()]
            g = ig.Graph(n=len(mapping), edges=edges, directed=False)
            g.es['weight'] = weights
            part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition,
                                             weights='weight', resolution_parameter=resolution, seed=42)
            partition = {}
            for i, comm in enumerate(part):
                for node_idx in comm:
                    partition[reverse_mapping[node_idx]] = i
            return partition
        except ImportError:
            st.warning("leidenalg not installed. Falling back to Louvain.")
            return _detect_communities(network, method="louvain", resolution=resolution)
    return {}


def _compute_community_stats(network: nx.DiGraph, partition: Dict[str, int]) -> pd.DataFrame:
    communities = defaultdict(list)
    for node, comm_id in partition.items():
        communities[comm_id].append(node)
    results = []
    for comm_id, members in sorted(communities.items()):
        subgraph = network.subgraph(members)
        results.append({
            'Community': comm_id,
            'Size': len(members),
            'Internal Edges': subgraph.number_of_edges(),
            'Density': nx.density(subgraph) if len(members) > 1 else 0,
            'Members': ', '.join(sorted(members))
        })
    return pd.DataFrame(results)


def _detect_autoregulatory_loops(network: nx.DiGraph, regulon_data: dict) -> List[dict]:
    loops = []
    for tf in network.nodes():
        if tf in regulon_data and tf in regulon_data[tf]:
            loops.append({'TF': tf, 'type': 'autoregulatory', 'n_targets': len(regulon_data[tf])})
    return loops


def _detect_feedback_loops(network: nx.DiGraph) -> List[dict]:
    results = []
    for u, v in network.edges():
        if network.has_edge(v, u) and u < v:
            w_uv = network[u][v].get('weight', 0)
            w_vu = network[v][u].get('weight', 0)
            results.append({
                'type': 'mutual_regulation', 'nodes': [u, v], 'cycle_length': 2,
                'weights': [w_uv, w_vu], 'display': f"{u} ⇄ {v}"
            })
    sccs = list(nx.strongly_connected_components(network))
    for scc in sccs:
        if len(scc) >= 3:
            subg = network.subgraph(scc)
            try:
                for cycle in nx.simple_cycles(subg):
                    if 3 <= len(cycle) <= 6:
                        results.append({
                            'type': f'feedback_loop_{len(cycle)}', 'nodes': list(cycle),
                            'cycle_length': len(cycle), 'weights': [],
                            'display': ' → '.join(cycle) + f' → {cycle[0]}'
                        })
            except Exception:
                pass
    return results


_TF_FAMILY_DB = {
    'bHLH': {'MYC','MYCN','MYCL','MAX','MAD','MXI1','ARNT','ARNT2','HIF1A','EPAS1','HIF3A','AHR','CLOCK','BMAL1',
             'TWIST1','TWIST2','HAND1','HAND2','TCF3','TCF4','TCF12','ID1','ID2','ID3','ID4',
             'HEY1','HEY2','HEYL','HES1','HES5','OLIG1','OLIG2','NEUROD1','ASCL1','ASCL2',
             'MYOD1','MYOG','MYF5','MYF6','TAL1','TAL2','LYL1','TFAP4','USF1','USF2',
             'MITF','TFE3','TFEB','TFEC','BHLHE40','BHLHE41'},
    'Zinc Finger (C2H2)': {'KLF1','KLF2','KLF3','KLF4','KLF5','KLF6','KLF7','KLF8','KLF9','KLF10','KLF11','KLF12','KLF13','KLF14','KLF15','KLF16','KLF17',
                            'SP1','SP2','SP3','SP4','SP5','SP6','SP7','SP8','SP9',
                            'WT1','EGR1','EGR2','EGR3','EGR4','GLI1','GLI2','GLI3','ZIC1','ZIC2','ZIC3',
                            'ZBTB7A','ZBTB7B','ZBTB16','ZBTB20','ZBTB40','BCL6','BCL11A','BCL11B','PRDM1','PRDM5','PRDM16',
                            'PLAG1','PLAGL1','PLAGL2','SNAI1','SNAI2','OSR1','OSR2','GATA1','GATA2','GATA3','GATA4','GATA5','GATA6','GFI1','GFI1B',
                            'IKZF1','IKZF2','IKZF3','IKZF4','IKZF5'},
    'Homeobox': {'PBX1','PBX2','PBX3','MEIS1','MEIS2','MEIS3','HOXA1','HOXA2','HOXA3','HOXA4','HOXA5','HOXA6','HOXA7','HOXA9','HOXA10','HOXA11','HOXA13',
                 'HOXB1','HOXB2','HOXB3','HOXB4','HOXB5','HOXB6','HOXB7','HOXB8','HOXB9','HOXB13',
                 'HOXC4','HOXC5','HOXC6','HOXC8','HOXC9','HOXC10','HOXC11','HOXC12','HOXC13',
                 'HOXD1','HOXD3','HOXD4','HOXD8','HOXD9','HOXD10','HOXD11','HOXD12','HOXD13',
                 'NKX2-1','NKX2-2','NKX2-3','NKX2-5','NKX2-8','NKX3-1','LHX1','LHX2','LHX3','LHX4','LHX5','LHX6','LHX8','LHX9',
                 'POU2F1','POU2F2','POU3F2','POU4F1','POU5F1','PAX5','PAX6','MNX1','PDX1','SIX1','SIX2','EVX1','EVX2',
                 'CDX1','CDX2','MSX1','MSX2','DLX1','DLX2','DLX3','DLX4','DLX5','DLX6'},
    'ETS': {'ELF1','ELF2','ELF3','ELF4','ELF5','SPI1','SPIB','SPIC','ETS1','ETS2','ELK1','ELK3','ELK4',
            'ERG','FLI1','GABPA','GABPB1','EHF','ETV1','ETV2','ETV3','ETV4','ETV5','ETV6','ETV7'},
    'Nuclear Receptor': {'NR4A1','NR4A2','NR4A3','NR3C1','NR3C2','NR1D1','NR1D2','NR1H2','NR1H3','NR1H4','NR1I2','NR1I3',
                          'NR2C1','NR2C2','NR2E1','NR2E3','NR2F1','NR2F2','NR2F6','NR5A1','NR5A2','NR6A1',
                          'AR','ESR1','ESR2','PGR','PPARA','PPARG','PPARD','RARA','RARB','RARG','RORA','RORB','RORC',
                          'RXRA','RXRB','RXRG','THRA','THRB','VDR','HNF4A'},
    'STAT': {'STAT1','STAT2','STAT3','STAT4','STAT5A','STAT5B','STAT6'},
    'NF-kB': {'NFKB1','NFKB2','RELA','RELB','REL'},
    'SMAD': {'SMAD1','SMAD2','SMAD3','SMAD4','SMAD5','SMAD6','SMAD7','SMAD9'},
    'bZIP (AP-1)': {'JUN','JUNB','JUND','FOS','FOSB','FOSL1','FOSL2','BATF','BATF2','BATF3',
                     'ATF1','ATF2','ATF3','ATF4','ATF5','ATF6','ATF7',
                     'CEBPA','CEBPB','CEBPD','CEBPE','CEBPG','CEBPZ',
                     'MAF','MAFB','MAFF','MAFG','MAFK','BACH1','BACH2','NFE2','NFE2L1','NFE2L2','NFE2L3','XBP1'},
    'Forkhead': {'FOXA1','FOXA2','FOXA3','FOXC1','FOXC2','FOXD1','FOXD3','FOXE1','FOXE3','FOXF1','FOXF2',
                  'FOXG1','FOXJ1','FOXJ2','FOXJ3','FOXK1','FOXK2','FOXL1','FOXL2','FOXM1','FOXN1','FOXN2','FOXN3','FOXN4',
                  'FOXO1','FOXO3','FOXO4','FOXO6','FOXP1','FOXP2','FOXP3','FOXP4','FOXQ1','FOXR1'},
    'SOX/HMG': {'SOX1','SOX2','SOX3','SOX4','SOX5','SOX6','SOX7','SOX8','SOX9','SOX10','SOX11','SOX12','SOX13','SOX14','SOX15','SOX17','SOX18','SOX21',
                 'TCF7','TCF7L1','TCF7L2','LEF1','HMGA1','HMGA2','HMGB1','HMGB2'},
    'IRF': {'IRF1','IRF2','IRF3','IRF4','IRF5','IRF6','IRF7','IRF8','IRF9'},
    'RUNX': {'RUNX1','RUNX2','RUNX3'},
    'T-box': {'TBX1','TBX2','TBX3','TBX4','TBX5','TBX6','TBX21','EOMES'},
    'p53': {'TP53','TP63','TP73'},
    'E2F': {'E2F1','E2F2','E2F3','E2F4','E2F5','E2F6','E2F7','E2F8','TFDP1','TFDP2'},
    'MEF2': {'MEF2A','MEF2B','MEF2C','MEF2D'},
}


def _annotate_tf_family(tf_name: str) -> str:
    tf_upper = tf_name.upper()
    for family, members in _TF_FAMILY_DB.items():
        if tf_upper in members:
            return family
    return 'Other/Unknown'


def _annotate_network_tfs(network: nx.DiGraph) -> Dict[str, str]:
    return {node: _annotate_tf_family(node) for node in network.nodes()}


def _get_tf_family_colors() -> Dict[str, str]:
    return {
        'bHLH': '#E41A1C', 'Zinc Finger (C2H2)': '#377EB8', 'Homeobox': '#4DAF4A',
        'ETS': '#984EA3', 'Nuclear Receptor': '#FF7F00', 'STAT': '#FFFF33',
        'NF-kB': '#A65628', 'SMAD': '#F781BF', 'bZIP (AP-1)': '#66C2A5',
        'Forkhead': '#FC8D62', 'SOX/HMG': '#8DA0CB', 'IRF': '#E78AC3',
        'RUNX': '#A6D854', 'T-box': '#FFD92F', 'p53': '#E5C494',
        'E2F': '#B3B3B3', 'MEF2': '#CCEBC5', 'Other/Unknown': '#999999',
    }


@st.cache_data
def _load_aucell_from_loom(loom_bytes: bytes) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Extract the AUCell matrix and cell metadata simultaneously from a pySCENIC .loom file.

    Returns:
        (auc_mtx [cells × regulons], cell_meta [cells × annotations] or None)
    """
    try:
        import loompy
    except ImportError:
        raise ImportError("loompy is required to read loom files: pip install loompy")
    import tempfile, os as _os
    with tempfile.NamedTemporaryFile(suffix='.loom', delete=False) as tmp:
        tmp.write(loom_bytes)
        tmp_path = tmp.name
    try:
        # validate=False: pySCENIC's compound dtypes (Regulons, RegulonsAUC) violate
        # the loom spec 3.0.0, but this is not a practical problem -> disable strict validation
        with loompy.connect(tmp_path, mode='r', validate=False) as lf:
            ca_keys = list(lf.ca.keys())
            if 'CellID' not in ca_keys:
                raise ValueError("loom file must have a CellID column attribute")
            cell_ids = list(lf.ca['CellID'])

            # AUCell matrix
            if 'RegulonsAUC' in ca_keys:
                auc_struct = lf.ca['RegulonsAUC']
                regulon_names = list(auc_struct.dtype.names)
                auc_mtx = pd.DataFrame(
                    {r: auc_struct[r] for r in regulon_names},
                    index=cell_ids,
                )
            else:
                raise ValueError(f"RegulonsAUC column attribute not found in loom. Available column attributes: {ca_keys}")

            # Cell metadata: extract column attributes other than AUCell/Regulon/CellID
            EXCLUDE = {'CellID', 'RegulonsAUC', 'Regulons', 'RegulonsCellAUC',
                       'embedding', 'Embeddings_X', 'Embeddings_Y'}
            meta_cols = {}
            for k in ca_keys:
                if k in EXCLUDE:
                    continue
                v = lf.ca[k]
                # skip structured arrays (ndim>1 or dtype.names)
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


def _derive_metadata_from_barcodes(cell_ids: List[str], strategy: str = 'auto',
                                    separator: str = '_', n_parts: int = 1,
                                    custom_regex: str = '') -> pd.DataFrame:
    """Build a metadata DataFrame by deriving group labels from cell barcodes.

    strategy:
      - 'auto': strip the barcode pattern (_[ACGT]+(-[0-9]+)?$) -> sample prefix
      - 'first_n': split on separator and join the first n_parts segments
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


def _load_aucell_data(auc_file_bytes: bytes, filename: str = '') -> pd.DataFrame:
    """Load AUCell matrix (auto-detect orientation).

    Supported formats:
      - TSV/CSV: regulons in rows or columns (auto orientation)
      - .loom (pySCENIC output): extracted from the ca['RegulonsAUC'] structured array
    """
    # Detect loom format: extension or HDF5 magic bytes
    is_loom = filename.lower().endswith('.loom') or auc_file_bytes[:8] == b'\x89HDF\r\n\x1a\n'
    if is_loom:
        df, _ = _load_aucell_from_loom(auc_file_bytes)
        return df  # cells × regulons (orientation already normalized)
    # TSV/CSV
    df = pd.read_csv(StringIO(auc_file_bytes.decode('utf-8')), sep='\t', index_col=0)
    has_regulon_index = any('(+)' in str(idx) or '(-)' in str(idx) for idx in df.index[:20])
    has_regulon_cols = any('(+)' in str(col) or '(-)' in str(col) for col in df.columns[:20])
    if has_regulon_index and not has_regulon_cols:
        df = df.T
    elif df.shape[0] < df.shape[1] and not has_regulon_cols:
        df = df.T
    return df


@st.cache_data
def _load_cell_metadata(meta_file_bytes: bytes) -> pd.DataFrame:
    text = meta_file_bytes.decode('utf-8')
    try:
        df = pd.read_csv(StringIO(text), sep='\t', index_col=0)
        if df.shape[1] == 0:
            df = pd.read_csv(StringIO(text), sep=',', index_col=0)
    except Exception:
        df = pd.read_csv(StringIO(text), sep=',', index_col=0)
    return df


def _run_aucell_differential(auc_mtx: pd.DataFrame, cell_meta: pd.DataFrame,
                              group_col: str, group1: str, group2: str) -> pd.DataFrame:
    from statsmodels.stats.multitest import multipletests
    cells_g1 = [c for c in cell_meta[cell_meta[group_col] == group1].index if c in auc_mtx.index]
    cells_g2 = [c for c in cell_meta[cell_meta[group_col] == group2].index if c in auc_mtx.index]
    if len(cells_g1) < 2 or len(cells_g2) < 2:
        st.error(f"Not enough cells: {group1}={len(cells_g1)}, {group2}={len(cells_g2)}")
        return pd.DataFrame()
    results = []
    for regulon in auc_mtx.columns:
        v1 = auc_mtx.loc[cells_g1, regulon].values.astype(float)
        v2 = auc_mtx.loc[cells_g2, regulon].values.astype(float)
        m1, m2 = float(np.mean(v1)), float(np.mean(v2))
        try:
            _, pval = stats.mannwhitneyu(v2, v1, alternative='two-sided')
        except ValueError:
            pval = 1.0
        log2fc = float(np.log2((m2 + 1e-10) / (m1 + 1e-10)))
        results.append({'regulon': regulon, f'mean_{group1}': m1, f'mean_{group2}': m2,
                        'log2FC': log2fc, 'pvalue': pval})
    df = pd.DataFrame(results)
    if not df.empty:
        df['padj'] = multipletests(df['pvalue'], method='fdr_bh')[1]
        df['direction'] = np.where(df['log2FC'] > 0, 'UP', 'DOWN')
        df = df.sort_values('padj')
    return df


def _extract_tf_from_regulon(name: str) -> str:
    """'Stat1(+)' / 'Klf6(+) 361' / 'Stat1(+)_extended' → 'Stat1'"""
    s = _re.sub(r'\s+\d+$', '', str(name))
    for suffix in ['(+)', '(-)', '_extended', '_direct']:
        s = s.replace(suffix, '')
    return s.strip()


def _render_pyvis_inline(html_content: str, height: int = 600):
    """Render pyvis HTML inline in Streamlit.

    Since `st.components.v1.html` is scheduled for deprecation on 2026-06-01,
    fall back in this order: `st.iframe` (via file path) -> `st.html` (inline) -> `components.html`.
    """
    # 1) st.iframe with temp file (the replacement recommended by Streamlit)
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


# ============================================================
# Color refactor helpers (multi-target support)
# ============================================================
from collections import deque as _deque


def _bfs_distance(target: str, regulon_data: Dict[str, Set[str]],
                  all_tfs: Set[str], max_depth: int, direction: str) -> Dict[str, int]:
    """One-directional BFS from target giving the shortest distance to each TF node."""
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
    """Classify node into one of 6 categories."""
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


# Pastel palette
COLOR_MAP_V2 = {
    ('target', 0):           '#6EE7B7',  # mint
    ('upstream', 1):         '#60A5FA',  # pastel blue
    ('upstream', 2):         '#93C5FD',
    ('upstream', 3):         '#DBEAFE',
    ('upstream_only', 1):    '#60A5FA',
    ('upstream_only', 2):    '#93C5FD',
    ('upstream_only', 3):    '#DBEAFE',
    ('downstream', 1):       '#F87171',  # pastel coral
    ('downstream', 2):       '#FCA5A5',
    ('downstream', 3):       '#FECACA',
    ('downstream_only', 1):  '#F87171',
    ('downstream_only', 2):  '#FCA5A5',
    ('downstream_only', 3):  '#FECACA',
    ('feedback', 1):         '#C084FC',  # pastel lavender
    ('feedback', 2):         '#D8B4FE',
    ('feedback', 3):         '#EDE9FE',
    ('cross_chain', 99):     '#D1D5DB',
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
    if category == 'target':
        return COLOR_MAP_V2[('target', 0)]
    if category == 'cross_chain':
        return COLOR_MAP_V2[('cross_chain', 99)]
    eff_level = min(max(level, 1), 3)
    return COLOR_MAP_V2.get((category, eff_level), '#9CA3AF')


def _representative_classification(node: str, per_target_classifications: Dict[str, Tuple]) -> Tuple:
    """Multi-target: return the representative classification based on the nearest target.

    Args:
        per_target_classifications: {target_gene: (cat, lvl, up, down)}
    Returns:
        (category, level, up, down) — the classification for the nearest target (smallest level)
        If the classification is None for every target: ('cross_chain', 99, None, None)
    """
    best = None
    for tgt, cls in per_target_classifications.items():
        if cls is None:
            continue
        # the target itself always takes top priority
        if cls[0] == 'target':
            return cls
        cat, lvl = cls[0], cls[1]
        if best is None or (lvl is not None and (best[1] is None or lvl < best[1])):
            best = cls
    if best is None:
        return ('cross_chain', 99, None, None)
    return best


def _format_multi_target_tooltip(node: str, per_target_classifications: Dict[str, Tuple]) -> str:
    """Multi-target tooltip: display the per-target classification as a table."""
    lines = [f"<b>{node}</b>"]
    for tgt, cls in per_target_classifications.items():
        if cls is None:
            lines.append(f"<i>{tgt}</i>: not in network")
            continue
        cat, lvl, u, d = cls
        if cat == 'target':
            lines.append(f"<b>{tgt}</b>: target")
            continue
        u_str = u if u is not None else '∞'
        d_str = d if d is not None else '∞'
        cat_label = CATEGORY_LABEL.get(cat, cat)
        lines.append(f"<i>{tgt}</i>: {cat_label} (up={u_str}, down={d_str})")
    return "<br>".join(lines)


def _fig_download_buttons(fig, filename_base: str, key_prefix: str, dpi: int = 300):
    """Display PDF / PNG download buttons for a matplotlib Figure in two columns."""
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


# =============================================================================
# Advanced layout helpers (sfdp / forceatlas2 / netgraph)
# =============================================================================

def _layout_sfdp(G: nx.Graph, scale: float = 3.0) -> Optional[Dict]:
    """graphviz sfdp layout — explicitly separates disconnected components."""
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog='sfdp')
    except Exception:
        try:
            from networkx.drawing.nx_pydot import graphviz_layout as _pydot_gv
            pos = _pydot_gv(G, prog='sfdp')
        except Exception as e:
            return None
    # Normalize + scale
    if not pos:
        return None
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_range = max(xs) - min(xs) or 1.0
    y_range = max(ys) - min(ys) or 1.0
    cx = (max(xs) + min(xs)) / 2
    cy = (max(ys) + min(ys)) / 2
    norm = max(x_range, y_range) / 2
    pos = {n: np.array([(p[0] - cx) / norm * scale, (p[1] - cy) / norm * scale])
           for n, p in pos.items()}
    return pos


def _layout_forceatlas2(G: nx.Graph, iterations: int = 2000, scale: float = 3.0,
                         gravity: float = 1.0, scaling_ratio: float = 2.0) -> Optional[Dict]:
    """ForceAtlas2 layout (equivalent to Gephi) — produces clean community separation.

    Prefers fa2_modified (compatible with newer networkx); falls back to the legacy fa2 package on failure.
    """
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
            outboundAttractionDistribution=False,
            linLogMode=False,
            adjustSizes=False,
            edgeWeightInfluence=1.0,
            jitterTolerance=1.0,
            barnesHutOptimize=True,
            barnesHutTheta=1.2,
            scalingRatio=scaling_ratio,
            strongGravityMode=False,
            gravity=gravity,
            verbose=False,
        )
        # fa2 expects an undirected graph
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
    """netgraph community layout — temporarily inserts dummy edges to make the graph connected, working around a bug with disconnected graphs."""
    try:
        from netgraph._node_layout import get_community_layout
    except ImportError:
        try:
            from netgraph import get_community_layout
        except ImportError:
            return None
    G_und = G.to_undirected() if G.is_directed() else G

    # Community detection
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
        # Workaround for the netgraph 4.13.2 disconnected-graph bug:
        # insert dummy edges between connected components to merge them into a single component
        components = list(nx.connected_components(G_und))
        edges = list(G_und.edges())
        if len(components) > 1:
            comp_list = [list(c) for c in components]
            anchors = [c[0] for c in comp_list]
            for a, b in zip(anchors, anchors[1:]):
                edges.append((a, b))

        # netgraph 4.13.2: node_to_community must be passed as a keyword arg
        # (works around a bug where the decorator absorbs the 2nd positional arg as `nodes`)
        pos = get_community_layout(edges, node_to_community=partition,
                                    origin=(0, 0), scale=(1, 1))
        if not pos:
            return None
        # Normalize + scale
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
    """Compute sfdp / forceatlas2 / netgraph_community layout. Falls back on failure.

    layout_kwargs:
        forceatlas2: iterations, gravity, scaling_ratio
        netgraph_community: seed (can be overridden)

    Returns:
        (pos dict, name of the layout actually used)
    """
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
        # fallback
        if fallback == 'kamada_kawai':
            try:
                pos = nx.kamada_kawai_layout(G, scale=scale)
                return pos, 'kamada_kawai (fallback)'
            except Exception:
                pass
        pos = nx.spring_layout(G, k=2.0, scale=scale, seed=seed)
        return pos, 'spring (fallback)'
    return pos, layout_type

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
    
    # Step 2: Identify only transcription factors among the direct targets of the target gene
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
        # Criterion 1: Not included in existing network
        if tf in existing_nodes:
            continue
        
        # Criterion 2: Has PPI interaction with target gene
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

    
    # Step 4: Network extension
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

def cleanup_network_multi(network: nx.DiGraph, target_genes: List[str]) -> Tuple[nx.DiGraph, List[Tuple[str, str]]]:
    """
    Clean up network for multiple target genes.
    Path verification is performed independently for each target gene.

    Path conditions:
    1. Nodes on paths reaching any of the target genes (upstream)
    2. Nodes on paths reachable from any of the target genes (downstream)
    """
    cleaned_network = network.copy()
    nodes_to_keep = set(target_genes)  # Keep all target genes

    # 1. Check paths individually for each target gene
    for target_gene in target_genes:
        if target_gene not in network.nodes():
            continue
        # Check upstream paths
        for node in network.nodes():
            if node != target_gene:
                try:
                    # Check if a path exists from node to target
                    if nx.has_path(network, node, target_gene):
                        path = nx.shortest_path(network, node, target_gene)
                        nodes_to_keep.update(path)
                except nx.NetworkXError:
                    # Skip if an error occurs
                    continue
        # Check downstream paths
        # Add all nodes reachable from target_gene
        try:
            descendants = nx.descendants(network, target_gene)
            nodes_to_keep.update(descendants)
        except nx.NetworkXError:
            continue
    
    # 2. Also add downstream nodes from nodes to keep
    current_nodes = nodes_to_keep.copy()
    for node in current_nodes:
        try:
            descendants = nx.descendants(network, node)
            nodes_to_keep.update(descendants)
        except nx.NetworkXError:
            continue
    
    # 3. Identify nodes to remove
    nodes_to_remove = set(network.nodes()) - nodes_to_keep
    
    # 4. Record edges to be excluded
    removed_edges = []
    for u, v in network.edges():
        if u in nodes_to_remove or v in nodes_to_remove:
            removed_edges.append((u, v))
    
    # 5. Remove nodes
    cleaned_network.remove_nodes_from(nodes_to_remove)
    
    # 6. Display results
    if removed_edges:
        st.markdown("### Removing disconnected subnetworks:")
        st.write(f"Nodes removed: {len(nodes_to_remove)}")
        st.write(f"Nodes kept: {len(nodes_to_keep)}")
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


def create_interactive_multi_target_network(
    tf_network: nx.DiGraph,
    regulators_by_level: Dict[str, Set[str]],
    target_genes: List[str],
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
    node_classification: Optional[Dict[str, Tuple]] = None,
    per_target_classifications: Optional[Dict[str, Dict[str, Tuple]]] = None,
) -> None:
    height_px = f"{height}px"
    net = Network(height=height_px, width="100%", bgcolor="#ffffff",
                 font_color="black", directed=True)

    # Handle case when ppi_tfs is None
    ppi_tfs = ppi_tfs or []

    # Define color map
    target_colors = [
        '#ff0000',  # Red
        '#ff6b6b',  # Light red
        '#ff9999',  # Lighter red
        '#ffb366',  # Orange
        '#ffcc00',  # Yellow
    ]

    color_map = {
        'upstream_1': '#add8e6',  # Light blue
        'upstream_2': '#90ee90',  # Light green
        'downstream_1': '#ffff00', # Yellow
        'downstream_2': '#ffc0cb', # Pink
        'target_genes': '#d3d3d3', # Light gray
        'hub_node': '#FBBF24',    # Amber gold
        'ppi_node': '#800080',    # Purple
        'ppi_edge': '#8B4513',    # Saddle Brown
        'regular_edge': '#add8e6'  # Light blue
    }

    # Add colors for target genes
    for i, target in enumerate(target_genes):
        color_idx = min(i, len(target_colors) - 1)
        color_map[f'target_{target}'] = target_colors[color_idx]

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
                    "sortMethod": "hubsize",
                    "levelSeparation": _ui_kwargs.get('h_level_separation', 75),
                    "nodeSpacing": _ui_kwargs.get('h_node_spacing', 100),
                    "treeSpacing": 100,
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
        }
    }

    # Calculate hub-centric layout
    # advanced layouts (sfdp/fa2/netgraph) use static coordinates, physics off
    _STATIC_POS_LAYOUTS = {"static_spring", "sfdp", "forceatlas2", "netgraph_community"}

    if hub_centric and hubs:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub genes and target genes at the center
        hub_nodes = set(hubs) | set(target_genes)
        n_hubs = len(hub_nodes)

        # Arrange in a circle near the center
        for i, hub in enumerate(hub_nodes):
            angle = 2 * np.pi * i / n_hubs
            r = 0.3  # Distance from center
            pos[hub] = np.array([
                center_x + r * np.cos(angle),
                center_y + r * np.sin(angle)
            ])

        # Place other nodes on the outside
        for node in tf_network.nodes():
            if node not in hub_nodes:
                current_pos = pos[node]
                direction = current_pos - np.array([center_x, center_y])
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    pos[node] = np.array([center_x, center_y]) + direction * 1.0
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        _layout_kwargs = st.session_state.get('layout_kwargs', {}) if hasattr(st, 'session_state') else {}
        pos, used = _compute_advanced_layout(tf_network, layout_type, scale=1.0, fallback='kamada_kawai', **_layout_kwargs)
        if used != layout_type:
            try:
                st.caption(f"⚠ {layout_type} unavailable, using {used} instead")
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

        if node in target_genes:
            color = color_map[f'target_{node}']
            size *= 2
        elif node in ppi_tfs:
            color = color_map['ppi_node']
            size *= 1.5
        elif hubs and node in hubs and (hub_centric or color_hubs):
            color = color_map['hub_node']
            size *= 2
        elif node_classification and node in node_classification and node_classification[node] is not None:
            cls = node_classification[node]
            cat = cls[0]
            lvl = cls[1]
            color = _get_node_color_v2(cat, lvl)
            if lvl == 1:
                size *= 1.5
        elif node in regulators_by_level.get('upstream_1', set()):
            color = color_map['upstream_1']
            size *= 1.5
        elif node in regulators_by_level.get('upstream_2', set()):
            color = color_map['upstream_2']
        elif node in regulators_by_level.get('downstream_1', set()):
            color = color_map['downstream_1']
            size *= 1.5
        elif node in regulators_by_level.get('downstream_2', set()):
            color = color_map['downstream_2']

        # tooltip (multi-target support): per_target_classifications is {node: {target: cls}}, so pass the inner dict for this node
        if per_target_classifications and node in per_target_classifications:
            tooltip = _format_multi_target_tooltip(node, per_target_classifications[node])
        else:
            tooltip = node

        if layout_type in _STATIC_POS_LAYOUTS:
            x, y = pos[node]
            x = x * 500
            y = y * 500
            net.add_node(node, label=node, color=color, size=size,
                        font={'size': font_size}, x=x, y=y, physics=False,
                        title=tooltip)
        else:
            net.add_node(node, label=node, color=color, size=size,
                        font={'size': font_size}, title=tooltip)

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

    # Add edges
    for u, v in regular_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.0 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}})

    for u, v in ppi_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        net.add_edge(u, v, width=width, color=color_map['ppi_edge'],
                    arrows={'to': {'enabled': False}},
                    dashes=True)

    for u, v in regulation_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}})

    # JavaScript control code
    stabilization_script = '''
    <script>
    window.addEventListener('load', function() {
        let stabilizationTimeout;
        let isStabilized = false;
        let forceStopTimeout;

        function disablePhysics() {
            if (!isStabilized && typeof network !== 'undefined') {
                network.setOptions({physics: {enabled: false}});
                network.stabilize(0);
                isStabilized = true;
            }
        }

        stabilizationTimeout = setTimeout(disablePhysics, 5000);
        forceStopTimeout = setTimeout(function() {
            if (!isStabilized) {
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
                if (progress >= 80) {
                    clearTimeout(stabilizationTimeout);
                    clearTimeout(forceStopTimeout);
                    disablePhysics();
                }
            });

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

    # Save and display the network (with utils.js inlining + pyvis API fallback applied)
    content = _generate_pyvis_html(net)
    if content is None:
        st.error("Failed to generate interactive network HTML")
    else:
        content = content.replace('</head>', f'{stabilization_script}</head>')
        _render_pyvis_inline(content, height=height)
def build_multi_target_network(
    regulon_data: Dict[str, Set[str]],
    csi_data: Dict[str, Dict[str, float]],
    all_tfs: Set[str],
    target_genes: List[str],
    max_upstream: int,
    max_downstream: int,
    network_mode: bool,
    use_equal_weights: bool = False,
    csi_threshold: float = None,
    max_tfs_per_level: int = None,
    show_all_relationships: bool = False,
) -> Tuple[nx.DiGraph, Dict[str, Set[str]], Dict[str, Tuple], Dict[str, Dict[str, Tuple]]]:
    """Build network for multiple target genes.

    Returns:
        combined_network: nx.DiGraph
        combined_regulators: Dict[level, Set[node]]
        node_classification: Dict[node, (cat, lvl, up, down)] — representative classification (nearest target)
        per_target_classifications: Dict[node, Dict[target, (cat, lvl, up, down)]] — for tooltips
    """
    combined_network = nx.DiGraph()
    combined_regulators = {
        'target_genes': set(target_genes),
        'upstream_1': set(),
        'upstream_2': set(),
        'downstream_1': set(),
        'downstream_2': set(),
        'additional_tfs': set()
    }

    # Per-target distance maps for classification
    per_target_dists = {}  # {target: (up_dist, down_dist)}

    for target_gene in target_genes:
        network, regulators = build_expanded_tf_network(
            regulon_data=regulon_data,
            csi_data=csi_data,
            all_tfs=all_tfs,
            target_gene=target_gene,
            max_upstream=max_upstream,
            max_downstream=max_downstream,
            network_mode=network_mode,
            use_equal_weights=use_equal_weights,
            csi_threshold=csi_threshold,
            max_tfs_per_level=max_tfs_per_level
        )

        # Integrate networks
        combined_network.add_nodes_from(network.nodes())
        for u, v, data in network.edges(data=True):
            if combined_network.has_edge(u, v):
                existing_weight = combined_network[u][v]['weight']
                new_weight = data['weight']
                combined_network[u][v]['weight'] = max(existing_weight, new_weight)
            else:
                combined_network.add_edge(u, v, **data)

        for level, tfs in regulators.items():
            if level != 'target_genes':
                combined_regulators[level].update(tfs)

        # Separate BFS for each target (for classification, matching the expansion depth)
        up_dist = _bfs_distance(target_gene, regulon_data, all_tfs, max_upstream, 'upstream')
        down_dist = _bfs_distance(target_gene, regulon_data, all_tfs, max_downstream, 'downstream')
        per_target_dists[target_gene] = (up_dist, down_dist)

    # show_all_relationships: add all intermediate edges as an induced subgraph
    if show_all_relationships:
        nodes_in_network = set(combined_network.nodes())
        for u in nodes_in_network:
            if u in regulon_data:
                for v in regulon_data[u]:
                    if v in nodes_in_network and not combined_network.has_edge(u, v):
                        weight = 1.0 if use_equal_weights else csi_data.get(u, {}).get(v, 1.0)
                        combined_network.add_edge(u, v, weight=weight)

    # Classification per node
    per_target_classifications = {}  # {node: {target: classification}}
    node_classification = {}          # {node: representative classification}
    for node in combined_network.nodes():
        per_node = {}
        for tgt, (up_d, down_d) in per_target_dists.items():
            per_node[tgt] = _classify_node(node, tgt, up_d, down_d)
        per_target_classifications[node] = per_node
        # Representative: closest target
        node_classification[node] = _representative_classification(node, per_node)

    return combined_network, combined_regulators, node_classification, per_target_classifications
def build_expanded_tf_network(
    regulon_data: Dict[str, Set[str]], 
    csi_data: Dict[str, Dict[str, float]], 
    all_tfs: Set[str],
    target_gene: str,
    max_upstream: int,
    max_downstream: int,
    network_mode: bool,
    use_equal_weights: bool = False,
    csi_threshold: float = None,
    max_tfs_per_level: int = None
) -> Tuple[nx.DiGraph, Dict[str, Set[str]]]:
    """Build network for a single target gene (modified from existing function)"""
    tf_network = nx.DiGraph()
    regulators_by_level = {
        'target_genes': {target_gene},
        'upstream_1': set(),
        'upstream_2': set(),
        'downstream_1': set(),
        'downstream_2': set(),
        'additional_tfs': set()
    }
    
    def get_connected_tfs_for_level(current_tf: str, direction: str) -> List[Tuple[str, float, str]]:
        connected_tfs = []
        
        for tf, genes in regulon_data.items():
            if direction in ['upstream', 'both']:
                if current_tf in genes and tf in all_tfs:
                    weight = 1.0 if use_equal_weights else csi_data[tf].get(current_tf, 0.0)
                    if csi_threshold is None or weight >= csi_threshold:
                        connected_tfs.append((tf, weight, 'upstream'))
            
            if direction in ['downstream', 'both']:
                if current_tf in regulon_data and tf in regulon_data[current_tf] and tf in all_tfs:
                    weight = 1.0 if use_equal_weights else csi_data[current_tf].get(tf, 0.0)
                    if csi_threshold is None or weight >= csi_threshold:
                        connected_tfs.append((tf, weight, 'downstream'))
        
        connected_tfs.sort(key=lambda x: x[1], reverse=True)
        if max_tfs_per_level is not None:
            connected_tfs = connected_tfs[:max_tfs_per_level]
        
        return connected_tfs

    # Search upstream
    current_level_tfs = {target_gene}
    for level in range(1, max_upstream + 1):
        next_level_tfs = set()
        level_key = f'upstream_{level}'
        
        for current_tf in current_level_tfs:
            direction = 'upstream' if not network_mode else 'both'
            connected_tfs = get_connected_tfs_for_level(current_tf, direction)
            
            for tf, weight, conn_direction in connected_tfs:
                if tf not in all_tfs:
                    regulators_by_level['additional_tfs'].add(tf)
                else:
                    regulators_by_level[level_key].add(tf)
                
                if conn_direction == 'upstream':
                    tf_network.add_edge(tf, current_tf, weight=weight)
                else:
                    tf_network.add_edge(current_tf, tf, weight=weight)
                
                next_level_tfs.add(tf)
        
        current_level_tfs = next_level_tfs

    # Search downstream
    if target_gene in regulon_data and max_downstream > 0:
        current_level_tfs = {target_gene}
        for level in range(1, max_downstream + 1):
            next_level_tfs = set()
            level_key = f'downstream_{level}'
            
            for current_tf in current_level_tfs:
                direction = 'downstream' if not network_mode else 'both'
                connected_tfs = get_connected_tfs_for_level(current_tf, direction)
                
                for tf, weight, conn_direction in connected_tfs:
                    if tf not in all_tfs:
                        regulators_by_level['additional_tfs'].add(tf)
                    else:
                        regulators_by_level[level_key].add(tf)
                    
                    if conn_direction == 'downstream':
                        tf_network.add_edge(current_tf, tf, weight=weight)
                    else:
                        tf_network.add_edge(tf, current_tf, weight=weight)
                    
                    next_level_tfs.add(tf)
            
            current_level_tfs = next_level_tfs
    
    return tf_network, regulators_by_level

def get_network_layout_multi(
    tf_network: nx.DiGraph,
    target_genes: List[str],
    layout_type: str = "spring",
    hub_centric: bool = False,
    hubs: Optional[Set[str]] = None,
    scale: float = 3.0,
    k: float = 2.0,
    min_dist: float = 0.2,
    iterations: int = 100
) -> Dict[str, np.ndarray]:
    """Generate layout for multiple target genes

    Args:
        tf_network: Network graph
        target_genes: List of target genes
        layout_type: Layout type
        hub_centric: Whether to place hub nodes at the center
        hubs: Set of hub nodes
        scale: Layout scale
        k: Distance coefficient between nodes
        min_dist: Minimum distance between nodes
        iterations: Number of iterations for layout algorithm

    Returns:
        Dict[str, np.ndarray]: Node position information
    """
    # Generate basic layout
    if layout_type == "spring":
        pos = nx.spring_layout(tf_network, k=k, scale=scale, iterations=iterations)
    elif layout_type == "kamada_kawai":
        try:
            pos = nx.kamada_kawai_layout(tf_network, scale=scale, weight='weight')
            pos = adjust_node_positions(pos, min_dist=min_dist)
        except:
            pos = nx.spring_layout(tf_network, k=k, scale=scale)
    elif layout_type == "fruchterman_reingold":
        pos = nx.fruchterman_reingold_layout(tf_network, k=k, scale=scale, iterations=iterations)
    elif layout_type == "spectral":
        try:
            pos = nx.spectral_layout(tf_network, scale=scale)
            pos = nx.fruchterman_reingold_layout(tf_network, pos=pos, k=k/2, iterations=50)
            pos = adjust_node_positions(pos, min_dist=min_dist)
        except:
            pos = nx.spring_layout(tf_network, k=k, scale=scale)
    elif layout_type == "shell":
        pos = nx.shell_layout(tf_network, scale=scale)
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        _layout_kwargs = st.session_state.get('layout_kwargs', {}) if hasattr(st, 'session_state') else {}
        pos, used = _compute_advanced_layout(
            tf_network, layout_type, scale=scale, fallback='kamada_kawai',
            **_layout_kwargs,
        )
        if used != layout_type:
            st.caption(f"⚠ {layout_type} unavailable, using {used} instead (requires install: pygraphviz / fa2 / netgraph)")
        pos = adjust_node_positions(pos, min_dist=min_dist)
    else:
        pos = nx.spring_layout(tf_network, k=k, scale=scale)

    # Apply hub-centric layout
    if hub_centric and (hubs or target_genes):
        # Calculate center point
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub nodes and target genes at the center
        central_nodes = set(hubs or set()) | set(target_genes)
        n_central = len(central_nodes)

        if n_central > 0:
            # Arrange in a circle near the center
            for i, node in enumerate(central_nodes):
                angle = 2 * np.pi * i / n_central
                r = 0.3 * scale  # Radius according to scale
                pos[node] = np.array([
                    center_x + r * np.cos(angle),
                    center_y + r * np.sin(angle)
                ])

            # Place other nodes on the outside
            for node in tf_network.nodes():
                if node not in central_nodes:
                    current_pos = pos[node]
                    direction = current_pos - np.array([center_x, center_y])
                    if np.linalg.norm(direction) > 0:
                        direction = direction / np.linalg.norm(direction)
                        pos[node] = np.array([center_x, center_y]) + direction * scale

            # Final position adjustment
            pos = adjust_node_positions(pos, min_dist=min_dist)

    return pos
def extend_multi_target_network_with_ppi(
    tf_network: nx.DiGraph, 
    target_genes: List[str], 
    regulon_data: Dict[str, Set[str]], 
    string_data: Dict[str, Dict[str, float]],
    ppi_score_threshold: float = 0.4
) -> Tuple[nx.DiGraph, List[Tuple[str, str]], List[str]]:
    """Extend PPI network for multiple target genes"""
    extended_network = tf_network.copy()
    added_edges = []
    ppi_tfs = []
    
    for target_gene in target_genes:
        network, edges, tfs = extend_network_with_ppi(
            tf_network=extended_network,
            target_gene=target_gene,
            regulon_data=regulon_data,
            string_data=string_data,
            ppi_score_threshold=ppi_score_threshold
        )
        
        extended_network = network
        added_edges.extend(edges)
        ppi_tfs.extend(tfs)
    
    # Remove duplicates
    ppi_tfs = list(set(ppi_tfs))
    
    return extended_network, added_edges, ppi_tfs



def visualize_multi_target_network(
   tf_network: nx.DiGraph,
   regulators_by_level: Dict[str, Set[str]],
   target_genes: List[str],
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
   height: int=800,
   display_in_streamlit: bool = True,
   node_classification: Optional[Dict[str, Tuple]] = None,
) -> None:
   # Colors for target genes
   target_colors = [
       '#ff0000',  # Red
       '#ff6b6b',  # Light red
       '#ff9999',  # Lighter red
       '#ffb366',  # Orange
       '#ffcc00',  # Yellow
   ]

   # Basic color map
   color_map = {
       'upstream_1': '#add8e6',  # Light blue
       'upstream_2': '#90ee90',  # Light green
       'downstream_1': '#ffff00', # Yellow
       'downstream_2': '#ffc0cb', # Pink
       'target_genes': '#d3d3d3', # Light gray
       'hub_node': '#FBBF24',    # Amber gold
       'ppi_node': '#800080',    # Purple
       'ppi_edge': '#8B4513',    # Saddle Brown
       'regular_edge': '#add8e6'  # Light blue
   }

   # Add colors for target genes
   for i, target in enumerate(target_genes):
       color_idx = min(i, len(target_colors) - 1)
       color_map[f'target_{target}'] = target_colors[color_idx]

   plt.clf()
 #  fig = plt.figure(figsize=(15, 12))
   width = height * (15/12)  # 16:9 aspect ratio
   fig = plt.figure(figsize=(width/96, height/96))  # Convert to inches for matplotlib
   pos = get_network_layout_multi(
       tf_network=tf_network,
       layout_type=layout_type,
       hub_centric=hub_centric,
       hubs=hubs,
       target_genes=target_genes,
       scale=layout_scale,
       min_dist=min_node_dist
   )

   # Set node colors and sizes
   node_colors = []
   node_sizes = []

   for node in tf_network.nodes():
       size = 1000 * node_size_factor
       color = color_map['target_genes']

       if node in target_genes:
           color = color_map[f'target_{node}']
           size *= 2
       elif node in ppi_tfs:
           color = color_map['ppi_node']
           size *= 1.5
       elif hubs and node in hubs and (hub_centric or color_hubs):
           color = color_map['hub_node']
           size *= 2
       elif node_classification and node in node_classification:
           # New classification logic (based on representative classification)
           cls = node_classification[node]
           cat, lvl = cls[0], cls[1]
           color = _get_node_color_v2(cat, lvl)
           if lvl == 1:
               size *= 1.5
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

   # Draw each edge individually
   if regular_edges:
       for u, v in regular_edges:
           edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
           nx.draw_networkx_edges(tf_network, pos,
                                edgelist=[(u, v)],
                                width=2.0 * edge_width_factor,
                                edge_color=[edge_color],
                                arrows=True,
                                arrowsize=20,
                                alpha=edge_alpha,
                                 min_source_margin=15,
                                 min_target_margin=20)

   if ppi_edges:
       for u, v in ppi_edges:
           nx.draw_networkx_edges(tf_network, pos,
                                edgelist=[(u, v)],
                                width=2.5 * edge_width_factor,
                                edge_color=[color_map['ppi_edge']],
                                arrows=False,
                                alpha=edge_alpha,
                                style='dashed',
                                 min_source_margin=15,
                                 min_target_margin=15)

   if regulation_edges:
       for u, v in regulation_edges:
           edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
           nx.draw_networkx_edges(tf_network, pos,
                                edgelist=[(u, v)],
                                width=2.5 * edge_width_factor,
                                edge_color=[edge_color],
                                arrows=True,
                                arrowsize=20,
                                alpha=edge_alpha,
                                min_source_margin=15,
                                min_target_margin=20)

   # Draw labels
   nx.draw_networkx_labels(tf_network, pos, font_size=font_size,
                         font_weight='bold')

   # Create legend
   legend_elements = []

   # Legend for target genes
   for i, target_gene in enumerate(target_genes):
       color_idx = min(i, len(target_colors) - 1)
       legend_elements.append(
           plt.Line2D([0], [0], marker='o', color='w',
                     label=f'Target: {target_gene}',
                     markerfacecolor=target_colors[color_idx], markersize=15)
       )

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
                     linewidth=3, linestyle='--'),
           plt.Line2D([0], [0], color=color_map['ppi_edge'],
                     label='PPI TF Regulations',
                     linewidth=3, marker='>', markersize=10)
       ])

   if node_classification:
       # New classification-based legend (only categories/levels actually present)
       present = set()
       for cls in node_classification.values():
           if cls is None:
               continue
           cat = cls[0]
           lvl = cls[1] if cls[1] is not None else 99
           if cat == 'target':
               continue
           base_cat = cat.replace('_only', '')
           present.add((base_cat, min(lvl, 3)))

       legend_specs = [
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
               legend_elements.append(
                   plt.Line2D([0], [0], marker='o', color='w', label=label,
                             markerfacecolor=_get_node_color_v2(cat, lvl), markersize=size)
               )
       legend_elements.append(
           plt.Line2D([0], [0], marker='o', color='w', label='Other Genes',
                     markerfacecolor=color_map['target_genes'], markersize=15)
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
                     label='Other Genes',
                     markerfacecolor=color_map['target_genes'], markersize=15)
       ])

   plt.legend(handles=legend_elements, loc='center left',
             bbox_to_anchor=(1, 0.5))
   plt.title(f"Gene Regulatory Network for Multiple Targets")
   plt.axis('off')
   if display_in_streamlit:
       st.pyplot(fig)
       _fig_download_buttons(fig, "multitarget_network", "dl_multitarget_network")

def get_string_interactions(
    proteins: List[str],
    species: Optional[str] = None,
    score_threshold: float = 0.4
) -> Dict[str, Dict[str, float]]:
    """Get PPI data from STRING-db (case-insensitive exact match)"""
    # Determine species (if not provided, determine from uppercase/lowercase pattern)
    if not species:
        is_mostly_uppercase = all(p.isupper() for p in proteins)
        species = "9606" if is_mostly_uppercase else "10090"  # Human/Mouse

    # Convert species name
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
            # Case-insensitive exact match check with input protein list
            if (protein1.upper() in normalized_proteins and
                protein2.upper() in normalized_proteins):

                # Preserve original case
                orig_p1 = next(p for p in proteins if p.upper() == protein1.upper())
                orig_p2 = next(p for p in proteins if p.upper() == protein2.upper())

                interactions[orig_p1][orig_p2] = score
                interactions[orig_p2][orig_p1] = score  # Add bidirectional interactions
                found_interactions += 1
        
        st.write(f"Found {found_interactions} relevant interactions between input proteins")
        
        if not interactions:
            st.warning(f"No {species_name} protein interactions found in STRING-db for the input proteins.")
        else:
            # Display example interactions found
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
    # Normalize symbols
    symbol_map = {}
    for protein in proteins:
        # Basic cleaning (convert to uppercase as needed)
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
            # Set score threshold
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
        # Skip PPI edges and keep them as is
        if data.get('type') == 'ppi':
            filtered_network.add_edge(source, target, **data)
            kept_edges.append((source, target))
            continue

        # Check interactions in STRING-db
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

    # Results summary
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
        filtered_network: Filtered network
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

            # Histogram of score distribution
            with col2:
                fig, ax = plt.subplots()
                ax.hist(scores, bins=20, edgecolor='black')
                ax.set_xlabel("STRING Interaction Score")
                ax.set_ylabel("Frequency")
                ax.set_title("Distribution of STRING Interaction Scores")
                plt.tight_layout()
                st.pyplot(fig)
                _fig_download_buttons(fig, "string_score_distribution", "dl_string_score")
                plt.close()


@st.cache_data
def load_trrust_data(species: str) -> Dict[str, List[Tuple[str, str, str]]]:
    """Load TRRUST data

    Args:
        species: 'mouse' or 'human'

    Returns:
        Dict[str, List[Tuple[str, str, str]]]: Dictionary with transcription factor as key,
        and list of (target gene, interaction type, PMID) as value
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
                # Remove line breaks and extra whitespace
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

        # Check both uppercase and lowercase for case differences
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
            # Check if selected interaction types and minimum PMID count are satisfied
            valid_interactions = [
                (t, it, pmid) for (t, it, pmid) in trrust_interactions
                if it in interaction_types
            ]

            if valid_interactions:
                # Calculate number of unique PMIDs
                unique_pmids = set()
                for _, _, pmid_str in valid_interactions:
                    pmids = pmid_str.split(';')
                    unique_pmids.update(pmids)

                # If number of PMIDs meets minimum requirement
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
    # For mouse, capitalize first letter and lowercase the rest
    if species == "mouse":
        if tf_name.startswith("Zfp") or tf_name.startswith("ZFP"):
            # Special handling for Zfp
            return f"{tf_name[0].upper()}{tf_name[1:].lower()}"
        return f"{tf_name[0].upper()}{tf_name[1:].lower()}"

    # For human, all uppercase
    return tf_name.upper()


def get_chip_atlas_data(tf: str, species: str = "mouse", distance: int = 1000) -> pd.DataFrame:
    """Get ChIP-Atlas data. Prioritize local files, download from API if not available"""
    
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
        
        # If local file doesn't exist, get from API
        url = f"https://chip-atlas.dbcls.jp/data/{genome}/target/{tf}.{distance_kb}.tsv"
        response = requests.get(url)
        response.raise_for_status()

        if response.text:
            # Create directory if it doesn't exist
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
    """Get ChIP-Atlas data for all TFs in the network"""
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
        time.sleep(1)  # Consider API load
    
    progress_text.empty()
    progress_bar.empty()
    
    if len(No_TF) > 0:
        st.markdown(f"##### No data available in ChIp-Atlas for { ', '.join(No_TF)}")
    return chip_data


def get_edge_chip_scores(tf_network: nx.DiGraph,
                        chip_data: Dict[str, pd.DataFrame]) -> Dict[Tuple[str, str], float]:
    """Get ChIP-Atlas score for each edge in the network"""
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

@st.cache_data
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


@st.cache_data
def load_tfs_list(file) -> Set[str]:
    """
    Load appropriate TF list based on uppercase/lowercase pattern of regulon data

    Args:
        file: Uploaded regulon file

    Returns:
        Set[str]: List of TFs
    """
    # Read file contents
    content = file.getvalue().decode('utf-8').splitlines()

    # Skip first line and process data
    # Check uppercase/lowercase pattern of gene names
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
def load_adjacencies_data(file) -> Dict[str, Dict[str, float]]:
    """
    Load SCENIC adjacencies.tsv (GRNBoost2 output) and return TF -> target importance.
    Returns: Dict[TF, Dict[target, importance]]
    """
    adjacencies_data = defaultdict(dict)
    content = file.getvalue().decode('utf-8').splitlines()
    if not content:
        return adjacencies_data
    header = content[0].split('\t')
    try:
        tf_idx = header.index('TF')
        target_idx = header.index('target')
        importance_idx = header.index('importance')
    except ValueError:
        tf_idx, target_idx, importance_idx = 0, 1, 2
        st.warning("Adjacencies header does not match the standard format. Treating columns 1/2/3 as TF/target/importance.")
    for line in content[1:]:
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


@st.cache_data
def normalize_adjacency_importance(adjacencies_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Normalize importance via log10 transform + 0-1 scaling (to a range compatible with CSI)."""
    all_imp = []
    for targets in adjacencies_data.values():
        all_imp.extend([v for v in targets.values() if v > 0])
    if not all_imp:
        return adjacencies_data
    log_imp = np.log10(np.array(all_imp) + 1e-9)
    log_min, log_max = log_imp.min(), log_imp.max()
    if log_max == log_min:
        return adjacencies_data
    normalized = defaultdict(dict)
    for tf, targets in adjacencies_data.items():
        for target, imp in targets.items():
            if imp > 0:
                norm = (np.log10(imp + 1e-9) - log_min) / (log_max - log_min)
                normalized[tf][target] = float(norm)
            else:
                normalized[tf][target] = 0.0
    return normalized


@st.cache_data
def load_regulon_data(file) -> Tuple[Dict[str, Set[str]], Set[str], bool]:
    """
    Load regulon data

    (+)/(-) regulons produced by pySCENIC --all_modules are merged (union) into the same TF's
    targets. This ensures hub identification reflects each TF's overall regulator role,
    including both its activator and repressor functions.

    Returns:
        Tuple[Dict[str, Set[str]], Set[str], bool]:
            (regulon_data, all_genes, has_repressor)
    """
    regulon_data = defaultdict(set)
    all_genes = set()
    has_repressor = False

    content = file.getvalue().decode('utf-8').splitlines()
    for line in content[1:]:  # Skip header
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

    For the (+)/(-) regulons produced by pySCENIC --all_modules, the CSI values for the
    same TF pair are merged by taking the max (i.e. the strongest relationship is kept).
    """
    csi_data = defaultdict(dict)
    has_repressor = False
    content = file.getvalue().decode('utf-8').splitlines()
    for line in content[1:]:  # Skip header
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
    """Get all TFs connected to a TF and their CSI values"""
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
    
    # Also get downstream if in network_mode
    if network_mode and source_tf in regulon_data:
        for target in regulon_data[source_tf]:
            if target in regulon_data:  # Only if TF
                weight = csi_data[source_tf].get(target, 0.0)
                print(f"Potential downstream TF: {target}, CSI: {weight}")
                if csi_threshold is None or weight >= csi_threshold:
                    connected_tfs.append((target, weight, 'downstream'))
    
    # Sort by CSI value and select top ones
    connected_tfs.sort(key=lambda x: x[1], reverse=True)
    if max_tfs is not None:
        connected_tfs = connected_tfs[:max_tfs]
    
    print(f"Connected TFs: {connected_tfs}")
    return connected_tfs





def calculate_weighted_centrality(tf_network: nx.DiGraph,
                                  use_equal_weights: bool = False) -> Tuple[Dict, Dict, Dict, Dict]:
    """Calculate various centrality measures for a weighted network"""
    try:
        # Set edge weight to 1.0 if not present in network
        if use_equal_weights:
            for u, v, data in tf_network.edges(data=True):
                if 'weight' not in data:
                    data['weight'] = 1.0

        # Precompute weight -> distance (1/weight) for betweenness
        for u, v, data in tf_network.edges(data=True):
            w = data.get('weight', 1.0)
            data['distance'] = 1.0 / w if w > 0 else float('inf')

        weighted_degree = {}
        for node in tf_network.nodes():
            in_weight = sum(d['weight'] for u, v, d in tf_network.in_edges(node, data=True))
            out_weight = sum(d['weight'] for u, v, d in tf_network.out_edges(node, data=True))
            weighted_degree[node] = (in_weight + out_weight) / (2 * tf_network.number_of_nodes() - 2)

        # Betweenness: use distance (1/weight)
        betweenness_centrality = nx.betweenness_centrality(tf_network, weight='distance')
        pagerank = nx.pagerank(tf_network, weight='weight')
        eigenvector_centrality = nx.eigenvector_centrality(tf_network, weight='weight')

    except Exception as e:
        # Fallback
        weighted_degree = nx.degree_centrality(tf_network)
        betweenness_centrality = nx.betweenness_centrality(tf_network)
        pagerank = nx.pagerank(tf_network)
        eigenvector_centrality = pagerank

    return weighted_degree, betweenness_centrality, pagerank, eigenvector_centrality

def identify_hubs_weighted(tf_network: nx.DiGraph, weight_threshold: float = 0.9) -> Set[str]:
    """Identify hubs in a weighted network"""
    weighted_degrees = {}
    for node in tf_network.nodes():
        in_weight = sum(d['weight'] for u, v, d in tf_network.in_edges(node, data=True))
        out_weight = sum(d['weight'] for u, v, d in tf_network.out_edges(node, data=True))
        weighted_degrees[node] = in_weight + out_weight

    threshold = np.percentile(list(weighted_degrees.values()), weight_threshold*100)
    hubs = {node for node, degree in weighted_degrees.items() if degree >= threshold}
    return hubs


def identify_bottlenecks_weighted(tf_network: nx.DiGraph, betweenness_threshold: float = 0.9) -> Set[str]:
    """Identify bottlenecks in a weighted network"""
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
    _fig_download_buttons(fig, "csi_distribution", "dl_csi_dist")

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

def get_edge_color(source_node, node_categories, color_scheme, target_genes, ppi_tfs=None, hubs=None):
    """Get edge color

    Args:
        source_node (str): Source node of the edge
        node_categories (dict): Set of nodes by category
        color_scheme (dict): Dictionary of colors by category
        target_genes (list): List of target genes
        ppi_tfs (list, optional): List of PPI transcription factors
        hubs (set, optional): Set of hub nodes
    """

    # Set to empty list if ppi_tfs is None
    ppi_tfs = ppi_tfs or []
    
    # Special handling for PPI transcription factors
    if source_node in ppi_tfs:
        return color_scheme['ppi_edge']
    
    # Prioritize edges from target genes
    if source_node in target_genes:
        color_idx = f'target_{source_node}'
        return color_scheme.get(color_idx, color_scheme['target_genes'])  # Changed 'target' to 'target_genes'
    
    # Check hub node (excluding target genes)
    if hubs and source_node in hubs and source_node not in target_genes:
        return color_scheme['hub_node']
    
    # Check other node categories
    if source_node in node_categories['upstream_1']:
        return color_scheme['upstream_1']
    elif source_node in node_categories['upstream_2']:
        return color_scheme['upstream_2']
    elif source_node in node_categories['downstream_1']:
        return color_scheme['downstream_1']
    elif source_node in node_categories['downstream_2']:
        return color_scheme['downstream_2']
    
    return color_scheme['target_genes']  # Default color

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
                # Repel nodes if distance is less than minimum
                direction = (pos1 - pos2) / dist
                adjustment = direction * (min_dist - dist) / 2
                
                adjusted_pos[node1] = pos1 + adjustment
                adjusted_pos[node2] = pos2 - adjustment
    
    return adjusted_pos



def add_visualization_settings(st):
    """
    Adds visualization settings UI elements to the Streamlit app

    Returns:
        tuple: (static_layout, interactive_layout, layout_scale, min_node_dist,
                hub_centric, color_hubs, enable_cleanup, layout_kwargs)
            layout_kwargs: dict of layout-specific extras (iterations, gravity, etc.)
    """
    st.subheader("Visualization Settings")

    # Parameters that are meaningful for each layout
    USES_MIN_DIST = {"spring", "kamada_kawai", "spectral",
                      "sfdp", "forceatlas2", "netgraph_community"}
    PYTHON_SIDE_LAYOUTS = {"sfdp", "forceatlas2", "netgraph_community"}

    # Layout settings
    static_options = ["spring", "kamada_kawai", "fruchterman_reingold", "spectral", "shell",
                      "sfdp", "forceatlas2", "netgraph_community"]
    interactive_options = ["static_spring", "barnes_hut", "hierarchical", "force_atlas2", "repulsion",
                           "sfdp", "forceatlas2", "netgraph_community"]

    st.info(
        "💡 **When multiple targets share no common regulating TF** (subnetworks disconnected): "
        "choosing **sfdp** / forceatlas2 / netgraph_community will display the subnetworks separated. "
        "With spring/kamada_kawai, disconnected components overlap at the center."
    )
    col1, col2 = st.columns(2)
    with col1:
        static_layout = st.selectbox(
            "Static network layout type",
            static_options,
            index=static_options.index("spring"),  # default = spring
            help=("If the targets share no common regulating TF and the subnetworks become "
                  "completely disconnected, choose **sfdp** "
                  "(spring cannot separate disconnected components, so they overlap). "
                  "forceatlas2 / netgraph_community can separate them as well.")
        )
    with col2:
        interactive_layout = st.selectbox(
            "Interactive network layout type",
            interactive_options,
            index=interactive_options.index("static_spring"),  # default = static_spring
            help=("For disconnected multi-target networks, static_spring/barnes_hut/repulsion etc. "
                  "will overlap the subnetworks. Choosing **sfdp** computes coordinates on the "
                  "Python side and places nodes with physics off, so disconnected components are "
                  "reliably separated.")
        )

    layout_kwargs = {}
    with st.expander("Static Layout Options", expanded=False):
        # Common: layout_scale (meaningful for all layouts)
        layout_scale = st.slider(
            "Layout scale", 1.0, 5.0, 3.0,
            help="Overall scale of the network layout (applies to all layouts)"
        )

        # min_node_dist: only meaningful for spring-family and the new layouts
        if static_layout in USES_MIN_DIST:
            min_node_dist = st.slider(
                "Minimum node distance", 0.1, 1.0, 0.2,
                help=f"Post-process: nudge nodes apart when closer than this. "
                     f"Applied for {static_layout}."
            )
        else:
            min_node_dist = 0.2  # default (unused for fruchterman_reingold/shell)
            st.caption(f"ℹ {static_layout} does not use post-process node spacing")

        # Layout-specific parameters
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
            st.caption("ℹ sfdp lets the graphviz binary control all parameters internally (nothing to tune)")
        elif static_layout in ("spring", "fruchterman_reingold"):
            st.caption("ℹ Internal iteration count / k are fixed values")
        elif static_layout == "kamada_kawai":
            st.caption("ℹ Kamada-Kawai is energy minimization; no additional parameters")
        elif static_layout in ("spectral", "shell"):
            st.caption("ℹ Structure-based layout; no additional parameters")

    # Interactive-layout-specific options
    with st.expander("Interactive Layout Options", expanded=False):
        if interactive_layout == "static_spring":
            st.caption("ℹ Pre-computed spring layout (physics off). No additional tuning.")
        elif interactive_layout in PYTHON_SIDE_LAYOUTS:
            if interactive_layout == static_layout:
                st.caption(
                    f"ℹ {interactive_layout} uses the **same Python-side computation** "
                    f"as the static layout. The parameters from Static Layout Options apply directly."
                )
            else:
                st.caption(
                    f"ℹ {interactive_layout} is computed on the Python side with physics off. "
                    f"If you've already set {interactive_layout} parameters in Static Layout Options, they are shared."
                )
        elif interactive_layout == "barnes_hut":
            st.markdown("**Barnes-Hut (pyvis built-in physics)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['bh_gravitational_constant'] = st.slider(
                    "Gravitational constant", -2000, -50, -500, 50,
                    help="Repulsion strength (more negative = stronger repulsion)"
                )
            with cols[1]:
                layout_kwargs['bh_spring_length'] = st.slider(
                    "Spring length", 20, 300, 80, 10,
                    help="Edge target length"
                )
            with cols[2]:
                layout_kwargs['bh_damping'] = st.slider(
                    "Damping", 0.0, 1.0, 0.5, 0.05,
                    help="Higher = settle faster"
                )
        elif interactive_layout == "hierarchical":
            st.markdown("**Hierarchical (pyvis built-in)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['h_direction'] = st.selectbox(
                    "Direction", ["UD", "DU", "LR", "RL"], index=0,
                    help="Layout direction"
                )
            with cols[1]:
                layout_kwargs['h_level_separation'] = st.slider(
                    "Level separation", 30, 300, 75, 5
                )
            with cols[2]:
                layout_kwargs['h_node_spacing'] = st.slider(
                    "Node spacing", 30, 300, 100, 5
                )
        elif interactive_layout == "force_atlas2":
            st.markdown("**ForceAtlas2 (pyvis built-in JS)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['fa_gravitational_constant'] = st.slider(
                    "Gravitational constant", -200, -10, -50, 5
                )
            with cols[1]:
                layout_kwargs['fa_central_gravity'] = st.slider(
                    "Central gravity", 0.0, 1.0, 0.01, 0.01
                )
            with cols[2]:
                layout_kwargs['fa_spring_length'] = st.slider(
                    "Spring length", 30, 300, 100, 5
                )
        elif interactive_layout == "repulsion":
            st.markdown("**Repulsion (pyvis built-in)**")
            cols = st.columns(3)
            with cols[0]:
                layout_kwargs['rp_node_distance'] = st.slider(
                    "Node distance", 50, 500, 200, 10
                )
            with cols[1]:
                layout_kwargs['rp_central_gravity'] = st.slider(
                    "Central gravity", 0.0, 1.0, 0.2, 0.05
                )
            with cols[2]:
                layout_kwargs['rp_spring_length'] = st.slider(
                    "Spring length", 50, 500, 200, 10
                )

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

    # Add network cleanup option
    with st.expander("Network Cleanup Options", expanded=False):
        enable_cleanup = st.checkbox(
            "Enable network cleanup",
            value=True,
            help="Remove nodes and edges that are not connected to the target gene"
        )

    return (static_layout, interactive_layout, layout_scale, min_node_dist,
            hub_centric, color_hubs, enable_cleanup, layout_kwargs)
def save_static_network(tf_network: nx.DiGraph,
                       regulators_by_level: Dict[str, Set[str]],
                       target_genes: List[str],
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
                       layout_scale: float = 3.0,  # Added
                       min_node_dist: float = 0.2,  # Added
                       height: int = 800,
                       node_classification: Optional[Dict[str, Tuple]] = None) -> None:
    
    # Same as previous code below
    if format.lower() not in ['png', 'pdf']:
        raise ValueError("Format must be either 'png' or 'pdf'")
    
    if not output_path.lower().endswith(f'.{format}'):
        output_path = f"{output_path}.{format}"
    
    plt.clf()
    #fig = plt.figure(figsize=(15, 12))
    width = height * (15/12)  # 16:9 aspect ratio
    fig = plt.figure(figsize=(width/96, height/96))  # Convert to inches for matplotlib

    
    visualize_multi_target_network(
        tf_network=tf_network,
        regulators_by_level=regulators_by_level,
        target_genes=target_genes,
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
        height=height,
        display_in_streamlit=False,  # save path: skip st.pyplot/download_button to avoid key collisions
        node_classification=node_classification,
    )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight',
                dpi=300 if format == 'png' else 600)
    plt.close(fig)


def save_interactive_network(tf_network: nx.DiGraph,
                            regulators_by_level: Dict[str, Set[str]],
                            target_genes: List[str],
                            output_path: str,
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
                            node_classification: Optional[Dict[str, Tuple]] = None,
                            per_target_classifications: Optional[Dict[str, Dict[str, Tuple]]] = None) -> None:
    height_px = f"{height}px"
    net = Network(height=height_px, width="100%", bgcolor="#ffffff",
                 font_color="black", directed=True)

    # Handle case when ppi_tfs is None
    ppi_tfs = ppi_tfs or []

    # Define color map
    target_colors = [
        '#ff0000',  # Red
        '#ff6b6b',  # Light red
        '#ff9999',  # Lighter red
        '#ffb366',  # Orange
        '#ffcc00',  # Yellow
    ]

    color_map = {
        'upstream_1': '#add8e6',  # Light blue
        'upstream_2': '#90ee90',  # Light green
        'downstream_1': '#ffff00', # Yellow
        'downstream_2': '#ffc0cb', # Pink
        'target_genes': '#d3d3d3', # Light gray
        'hub_node': '#FBBF24',    # Amber gold
        'ppi_node': '#800080',    # Purple
        'ppi_edge': '#8B4513',    # Saddle Brown
        'regular_edge': '#add8e6'  # Light blue
    }

    # Add colors for target genes
    for i, target in enumerate(target_genes):
        color_idx = min(i, len(target_colors) - 1)
        color_map[f'target_{target}'] = target_colors[color_idx]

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
                    "sortMethod": "hubsize",
                    "levelSeparation": _ui_kwargs.get('h_level_separation', 75),
                    "nodeSpacing": _ui_kwargs.get('h_node_spacing', 100),
                    "treeSpacing": 100,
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
        }
    }

    # Calculate hub-centric layout
    # advanced layouts (sfdp/fa2/netgraph) use static coordinates, physics off
    _STATIC_POS_LAYOUTS = {"static_spring", "sfdp", "forceatlas2", "netgraph_community"}

    if hub_centric and hubs:
        pos = nx.spring_layout(tf_network, k=2, iterations=50)
        center_x = sum(pos[node][0] for node in tf_network.nodes()) / len(tf_network.nodes())
        center_y = sum(pos[node][1] for node in tf_network.nodes()) / len(tf_network.nodes())

        # Place hub genes and target genes at the center
        hub_nodes = set(hubs) | set(target_genes)
        n_hubs = len(hub_nodes)

        # Arrange in a circle near the center
        for i, hub in enumerate(hub_nodes):
            angle = 2 * np.pi * i / n_hubs
            r = 0.3  # Distance from center
            pos[hub] = np.array([
                center_x + r * np.cos(angle),
                center_y + r * np.sin(angle)
            ])

        # Place other nodes on the outside
        for node in tf_network.nodes():
            if node not in hub_nodes:
                current_pos = pos[node]
                direction = current_pos - np.array([center_x, center_y])
                if np.linalg.norm(direction) > 0:
                    direction = direction / np.linalg.norm(direction)
                    pos[node] = np.array([center_x, center_y]) + direction * 1.0
    elif layout_type in ("sfdp", "forceatlas2", "netgraph_community"):
        _layout_kwargs = st.session_state.get('layout_kwargs', {}) if hasattr(st, 'session_state') else {}
        pos, used = _compute_advanced_layout(tf_network, layout_type, scale=1.0, fallback='kamada_kawai', **_layout_kwargs)
        if used != layout_type:
            try:
                st.caption(f"⚠ {layout_type} unavailable, using {used} instead")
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

        if node in target_genes:
            color = color_map[f'target_{node}']
            size *= 2
        elif node in ppi_tfs:
            color = color_map['ppi_node']
            size *= 1.5
        elif hubs and node in hubs and (hub_centric or color_hubs):
            color = color_map['hub_node']
            size *= 2
        elif node_classification and node in node_classification and node_classification[node] is not None:
            cls = node_classification[node]
            cat = cls[0]
            lvl = cls[1]
            color = _get_node_color_v2(cat, lvl)
            if lvl == 1:
                size *= 1.5
        elif node in regulators_by_level.get('upstream_1', set()):
            color = color_map['upstream_1']
            size *= 1.5
        elif node in regulators_by_level.get('upstream_2', set()):
            color = color_map['upstream_2']
        elif node in regulators_by_level.get('downstream_1', set()):
            color = color_map['downstream_1']
            size *= 1.5
        elif node in regulators_by_level.get('downstream_2', set()):
            color = color_map['downstream_2']

        # tooltip (multi-target support): per_target_classifications is {node: {target: cls}}, so pass the inner dict for this node
        if per_target_classifications and node in per_target_classifications:
            tooltip = _format_multi_target_tooltip(node, per_target_classifications[node])
        else:
            tooltip = node

        if layout_type in _STATIC_POS_LAYOUTS:
            x, y = pos[node]
            x = x * 500
            y = y * 500
            net.add_node(node, label=node, color=color, size=size,
                        font={'size': font_size}, x=x, y=y, physics=False,
                        title=tooltip)
        else:
            net.add_node(node, label=node, color=color, size=size,
                        font={'size': font_size}, title=tooltip)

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

    # Add edges
    for u, v in regular_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.0 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}})

    for u, v in ppi_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        net.add_edge(u, v, width=width, color=color_map['ppi_edge'],
                    arrows={'to': {'enabled': False}},
                    dashes=True)

    for u, v in regulation_edges:
        weight = tf_network[u][v].get('weight', 1.0)
        width = (2.5 * weight * edge_width_factor)
        edge_color = get_edge_color(u, regulators_by_level, color_map, target_genes, ppi_tfs, hubs)
        net.add_edge(u, v, width=width, color=edge_color,
                    arrows={'to': {'enabled': True, 'scaleFactor': 1}})

    # JavaScript control code
    stabilization_script = '''
    <script>
    window.addEventListener('load', function() {
        let stabilizationTimeout;
        let isStabilized = false;
        let forceStopTimeout;

        function disablePhysics() {
            if (!isStabilized && typeof network !== 'undefined') {
                network.setOptions({physics: {enabled: false}});
                network.stabilize(0);
                isStabilized = true;
            }
        }

        stabilizationTimeout = setTimeout(disablePhysics, 5000);
        forceStopTimeout = setTimeout(function() {
            if (!isStabilized) {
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
                if (progress >= 80) {
                    clearTimeout(stabilizationTimeout);
                    clearTimeout(forceStopTimeout);
                    disablePhysics();
                }
            });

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

    # save HTML with utils.js inline + pyvis API fallback
    content = _generate_pyvis_html(net)
    if content is None:
        with open(output_path, 'w', encoding='utf-8') as out_file:
            out_file.write('<html><body>Failed to generate network HTML</body></html>')
    else:
        content = content.replace('</head>', f'{stabilization_script}</head>')
        with open(output_path, 'w', encoding='utf-8') as out_file:
            out_file.write(content)
def add_save_buttons_to_main(st, filtered_network, regulators_by_level, target_genes,
                             font_size, node_size, edge_width, viz_height,
                             interactive_layout, static_layout, static_format,
                             ppi_tfs=None, hub_centric=False, color_hubs=True, hubs=None,
                             node_alpha=0.7, edge_alpha=0.6,
                             layout_scale=3.0,  # Added
                             min_node_dist=0.2,  # Added
                             node_classification=None,
                             per_target_classifications=None):

    """Save buttons for network visualizations"""
    import tempfile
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
                    target_genes=target_genes,
                    output_path=tmp_file.name,
                    ppi_tfs=ppi_tfs,
                    font_size=font_size,
                    node_size_factor=node_size,
                    edge_width_factor=edge_width,
                    hub_centric=hub_centric,
                    color_hubs=color_hubs,
                    hubs=hubs,
                    format=static_format,
                    node_alpha=node_alpha,
                    edge_alpha=edge_alpha,
                    layout_type=static_layout,
                    layout_scale=layout_scale,  # Added
                    min_node_dist=min_node_dist,
                    height=viz_height,
                    node_classification=node_classification,
                )
                tmp_file_path = tmp_file.name

            with open(tmp_file_path, "rb") as file:
                base64_file = base64.b64encode(file.read()).decode('utf-8')

            # Change filename to include all target genes
            target_names = '_'.join(target_genes)
            href = f'<a href="data:application/octet-stream;base64,{base64_file}" download="network_{target_names}.{static_format}">Download Static Network ({static_format.upper()})</a>'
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
                    target_genes=target_genes,  # Fixed: target_gene -> target_genes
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
                    per_target_classifications=per_target_classifications,
                )
                tmp_file_path = tmp_file.name

            with open(tmp_file_path, "rb") as file:
                base64_file = base64.b64encode(file.read()).decode('utf-8')

            # Change filename to include all target genes
            target_names = '_'.join(target_genes)
            href = f'<a href="data:text/html;base64,{base64_file}" download="network_{target_names}.html">Download Interactive Network (HTML)</a>'
            st.markdown(href, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error creating interactive network file: {e}")
        finally:
            if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)

def get_hub_nodes(method: str, network: nx.DiGraph,
                  centrality_data: Dict[str, Dict],
                  n: int = 5, percentile: float = 0.9) -> Set[str]:
    """
    Identify hub nodes using specified method

    Args:
        method: Hub identification method
        network: Network
        centrality_data: Centrality measure data
            (weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector)
        n: Top N (for centrality-based methods)
        percentile: Percentile threshold (for traditional hub methods)
    """
    weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector = centrality_data
    
    if method == "top_degree":
        return {node for node, _ in sorted(weighted_degree.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_pagerank":
        return {node for node, _ in sorted(weighted_pagerank.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_betweenness":
        return {node for node, _ in sorted(weighted_between.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "top_eigenvector":
        return {node for node, _ in sorted(weighted_eigenvector.items(), key=lambda x: x[1], reverse=True)[:n]}
    elif method == "degree_hub":
        return identify_hubs_weighted(network, weight_threshold=percentile/100)
    elif method == "bottleneck_hub":
        return identify_bottlenecks_weighted(network, betweenness_threshold=percentile/100)
    elif method == "common_hub":
        hubs = identify_hubs_weighted(network, weight_threshold=percentile/100)
        bottlenecks = identify_bottlenecks_weighted(network, betweenness_threshold=percentile/100)
        return hubs & bottlenecks
    
    return set()
def main():
    st.title("Multi-target SCENIC TF Network Analysis")

    # Initialize session state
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

    st.header("Data Upload")

    with st.expander("Cache Control when previous data remain"):
        if st.button("Clear Cache and Reset", key="multi_clear_cache"):
            st.cache_data.clear()
            for key in list(st.session_state.keys()):
                if (key.startswith("multi_adjacencies_") or
                    key in ["multi_normalized_adjacencies_data", "multi_raw_adjacencies_data"]):
                    del st.session_state[key]
            st.rerun()

    with st.expander("📖 CSI vs Adjacency detailed guide", expanded=False):
        st.markdown("""
### 1. What each metric measures

|  | **CSI** (Connection Specificity Index) | **Adjacency** (Importance score) |
|---|---|---|
| Measures | Co-activation specificity between regulons | Expression dependency of TF -> target |
| Directionality | Undirected (symmetric) | Directed (TF -> target) |
| Sign | Positive co-activation only | Both activation and repression |
| Cell context | Co-activation observed across cells | Expression correlation across all cells |
| Biological meaning | **Functional coordination** | **Direct regulation** |

### 2. Choosing an edge filter (threshold)

| Purpose | Recommended | Reason |
|------|------|------|
| Master regulator / lineage module discovery | **CSI** | Captures functional modules |
| Comprehensive regulatory inference | **Adjacency** | Also includes repressive regulation |
| Analyses including repressors | **Adjacency** | CSI excludes repression |
| Sparse network visualization | CSI > 0.7 (Suo 2018) | Literature standard |

⚠ **Note**: because the CSI threshold represents co-activation specificity, edges involving repressive regulation tend to be excluded. Use the Adjacency threshold for comprehensive regulatory inference.

### 3. Choosing a hub-identification metric

| Hub type | Recommended metric | Biological concept | Example (hematopoiesis) |
|-----------|---------|-----------|----------|
| **Master regulator (orchestrator)** | **CSI** | Center of the lineage program | Spi1, Gata1, Ikzf1 |
| **Transcriptional driver** | **Adjacency** | Mechanistic driver | Hlf, Mecom, Klf6 |
| **Bottleneck (commitment switch)** | Either + betweenness | TF that determines lineage transitions | (Yu 2007 PLoS CB) |

🟢 **Best practice**: **compute and compare both** CSI hubs and Adjacency hubs

### 4. Choosing a CSI threshold

| Approach | Value | Source |
|----------|-----|------|
| **Literature standard** | CSI > 0.7 | Suo 2018 (Cell Reports) |
| **Data-driven** | 90-95th percentile | Recommended |
| **Exploratory** | CSI > 0.5 | Looser |

### 5. Notes on the CSI implementation

- This implementation is a Python port of [FloWuenne/scFunctions](https://github.com/FloWuenne/scFunctions) (R)
- De facto standard in the SCENIC community
- There are minor differences from the formula in the Suo 2018 paper text in how mixed cases are handled (essentially identical in the high-CSI range)

### 6. Standard usage of CSI

🟢 **The intended standard usage is "module discovery via clustering"** (Bass 2013, Suo 2018, FloWuenne):
```
CSI matrix → hierarchical clustering (Euclidean) → regulon modules (M1-Mn)
```
Threshold-based edge filtering is a **secondary, visualization-oriented** usage.

### Summary table

| Question | Answer |
|------|------|
| Which represents direct regulation, CSI or Adjacency? | **Adjacency** |
| Which to use for master regulators (lineage orchestrators)? | **CSI** |
| Which to use if repressive regulation should be included? | **Adjacency** |
| What is the literature-standard threshold? | **CSI > 0.7** (Suo 2018) |
| What is the intended use of CSI? | **Module discovery via clustering** |
| Should both be used for hub identification? | 🟢 **YES** (they capture different kinds of hubs) |
""")

    # ===== Edge weight data source selection (aligned with network analysis) =====
    st.markdown("##### Select edge weight data source:")
    edge_weight_source = st.radio(
        "Data type:",
        ["Adjacencies Data", "CSI Data", "Equal Weights (No edge weight data)"],
        index=0,
        key="multinetwork_edge_data_source_radio",
        help="""CSI: how specific the similarity in activity pattern is between two regulons. Regulons sharing a high CSI likely co-regulate downstream genes.
Adjacencies: the strength of the regulatory relationship between a TF and its target (importance score). Higher values suggest a stronger regulatory relationship.

⚠ Note: because the CSI threshold represents co-activation specificity, edges involving repressive regulation tend to be excluded. Use the Adjacencies threshold for comprehensive regulatory inference.
CSI is well suited for exploring master regulators / lineage-specific modules."""
    )

    use_equal_weights = (edge_weight_source == "Equal Weights (No edge weight data)")

    st.markdown("##### Upload Regulon Data")
    regulon_file = st.file_uploader(
        "regulons.json (pySCENIC) or regulons.seurat_object.filtered_by_pySCENIC.txt or regulons.seurat_object.filtered_by_AUCell_exploreThresholds.txt or regulons.seurat_object.txt",
        type=['txt', 'tsv', 'json'],
        help='regulons.seurat_object.filtered_by_pySCENIC.txt is filtered by pySCENIC; regulons.seurat_object.filtered_by_AUCell_exploreThresholds.txt excludes regulons judged to be active in 10 or fewer cells'
    )

    csi_file = False
    adjacencies_file = False
    if edge_weight_source == "CSI Data":
        csi_file = st.file_uploader(
            "**Upload CSI Data (e.g., csi_results.csv)**",
            type=['csv'],
            key="multinetwork_csi_uploader"
        )
        st.write("CSI: connection specificity index")
    elif edge_weight_source == "Adjacencies Data":
        adjacencies_file = st.file_uploader(
            "**Upload Adjacencies Data (e.g., adjacencies.tsv)**",
            type=['tsv', 'txt'],
            key="multinetwork_adj_uploader"
        )
        st.caption("Adjacencies: TF-target importance score (TSV) output by GRNBoost2")

    edge_weights_loaded = (
        (edge_weight_source == "CSI Data" and csi_file)
        or (edge_weight_source == "Adjacencies Data" and adjacencies_file)
        or use_equal_weights
    )

    if regulon_file and edge_weights_loaded:
        # Load data
        regulon_data, all_genes, reg_has_repressor = load_regulon_data(regulon_file)
        if reg_has_repressor:
            st.warning(
                "⚠ **Detected repressor regulons (-) in Regulon data**: TF_(+) and TF_(-) are treated as the same TF and their "
                "targets are **merged via union**. Hub identification therefore reflects each TF's overall regulator role, "
                "including both its activator and repressor functions. Use SCENICcsi.py / SCENICviewer.py for a separate activator/repressor analysis."
            )
        if edge_weight_source == "CSI Data":
            csi_data, csi_has_repressor = load_csi_data(csi_file)
            if csi_has_repressor:
                st.warning("⚠ Detected repressor regulons (-) in the CSI data. CSI values for a TF pair are **merged by taking the max**.")
        elif edge_weight_source == "Adjacencies Data":
            # Same session_state + md5 hash cache pattern as network2.py
            # Bypass @st.cache_data's dict hashing, which becomes slow for large adjacencies
            adj_file_content = adjacencies_file.getvalue()
            adj_hash = hashlib.md5(adj_file_content).hexdigest()
            if ('multi_adjacencies_hash' not in st.session_state
                    or st.session_state.multi_adjacencies_hash != adj_hash):
                with st.spinner('Processing adjacencies file (this may take a while)...'):
                    adj_raw = load_adjacencies_data(adjacencies_file)
                    with st.spinner('Normalizing adjacencies importance scores...'):
                        st.session_state.multi_normalized_adjacencies_data = normalize_adjacency_importance(adj_raw)
                    st.session_state.multi_raw_adjacencies_data = adj_raw
                    st.session_state.multi_adjacencies_hash = adj_hash
                    st.info(f"Processed and normalized adjacencies (hash: {adj_hash[:8]})")
            csi_data = st.session_state.multi_normalized_adjacencies_data
            adj_raw_cached = st.session_state.multi_raw_adjacencies_data
            st.info(
                f"📊 Adjacencies data ({sum(len(t) for t in adj_raw_cached.values())} edges)."
                f" Converted to a scale compatible with CSI via log10 + 0-1 normalization."
            )
        else:
            csi_data = defaultdict(dict)

        # Automatically load TF list
        all_tfs = load_tfs_list(regulon_file)
        # Determine species
        species = determine_species(regulon_file)

        # Get visualization settings
        (static_layout, interactive_layout, layout_scale, min_node_dist,
         hub_centric, color_hubs, enable_cleanup, layout_kwargs) = add_visualization_settings(st)
        # Store layout_kwargs in session_state (propagated to the visualize functions)
        st.session_state['layout_kwargs'] = layout_kwargs

        # Visualization parameters
        with st.expander("Visualization Parameters", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                font_size = st.slider("Font Size", 8, 30, 12)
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

            static_format = st.selectbox("Static network format", ["pdf", 'png'])

        # all_genes can be large (10000+), so sort + listify only once (cached outside the form)
        if 'multi_sorted_all_genes' not in st.session_state \
                or st.session_state.get('multi_sorted_all_genes_count') != len(all_genes):
            st.session_state.multi_sorted_all_genes = sorted(list(all_genes))
            st.session_state.multi_sorted_all_genes_count = len(all_genes)
        sorted_all_genes = st.session_state.multi_sorted_all_genes

        with st.form("network_settings"):
            st.subheader("Basic Settings")

            # Change to multiselect for target genes
            target_genes = st.multiselect(
                "Select TFs of Interest/Target Genes",
                sorted_all_genes,
                default=[sorted_all_genes[0]] if sorted_all_genes else [],
                help="Select one or more target genes (max 5)",
                max_selections=5  # Up to 5 selections allowed
            )

            col1, col2 = st.columns(2)
            with col1:
                max_upstream = st.number_input(
                    "Max Upstream Level",
                    min_value=0,
                    max_value=4,
                    value=2
                )
            with col2:
                max_downstream = st.number_input(
                    "Max Downstream Level",
                    min_value=0,
                    max_value=4,
                    value=2
                )

            # Network mode
            network_mode = st.checkbox(
                "Enable Network Mode",
                value=False,
                help="If enabled, search both upstream and downstream connections for each TF"
            )

            show_all_relationships = st.checkbox(
                "Show all relationships among discovered nodes (induced subgraph)",
                value=False,
                help="OFF (default): edges traversed during BFS expansion only. "
                     "ON: also include all regulatory relationships among the discovered TFs. "
                     "Network becomes denser; weight threshold filtering recommended."
            )

            # Filtering settings
            st.subheader("Filtering Settings")
            # Switch the edge weight label according to edge_weight_source
            if edge_weight_source == "Adjacencies Data":
                weight_name = "Adjacency"
                weight_helper = "GRNBoost2 importance, normalized via log10 + 0-1 scaling"
            elif edge_weight_source == "CSI Data":
                weight_name = "CSI"
                weight_helper = "Connection Specificity Index (0-1)"
            else:
                weight_name = "Edge Weight"
                weight_helper = "Equal weights mode (filter disabled)"
            with st.expander(f"{weight_name} Filtering", expanded=True):
                if use_equal_weights:
                    st.caption("Weight-based filters are not applied in equal weights mode. Only Max TFs is active.")
                    filtering_method = "Max TFs"
                else:
                    filtering_method = st.radio(
                        "Filtering Method",
                        options=[f"{weight_name} Threshold", "Max TFs"],
                        help=f"Choose how to filter TFs. {weight_helper}",
                        key="multinetwork_filtering_method",
                    )

                if filtering_method == f"{weight_name} Threshold":
                    csi_threshold = st.slider(
                        f"{weight_name} Threshold", 0.0, 1.0, 0.0,
                        help=f"Exclude edges below this score. {weight_helper}",
                        key="multinetwork_weight_threshold",
                    )
                    max_tfs = None

                    # === Edge weight distribution plot (same as network2.py) ===
                    scores = []
                    for tf1, targets in csi_data.items():
                        for tf2, sc in targets.items():
                            if tf1 != tf2 and sc > 0.0:
                                scores.append(sc)
                    if scores:
                        st.subheader(f"{weight_name} Score Distribution")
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
                            ax_dist.axvline(x=csi_threshold, color='red', linestyle='--',
                                            label=f'Threshold: {csi_threshold}')
                            ax_dist.set_xlabel(f"{weight_name}")
                            ax_dist.set_ylabel("Frequency")
                            ax_dist.set_title(f"Distribution of {weight_name} Scores")
                            ax_dist.legend()
                            st.pyplot(fig_dist)
                            plt.close(fig_dist)
                    else:
                        st.warning("No score data available (for visualization).")
                else:
                    max_tfs = st.slider(
                        "Max TFs per level", 1, 50, 20,
                        key="multinetwork_max_tfs",
                    )
                    csi_threshold = None

            # Other options
            trrust_options = add_trrust_options(st, species)
            chip_atlas_options = add_chip_atlas_options(st, species)
            string_db_options = add_string_db_options(st, species)

            # PPI Extension
            st.subheader("PPI Extension")
            with st.expander("PPI Extension Settings", expanded=False):
                ppi_options = {
                    "enable": st.checkbox(
                        "Extend network with STRING-db PPI data",
                        help='Add TFs that interact with target genes and regulate their targets'
                    ),
                    "score_threshold": st.slider(
                        "PPI Score Threshold",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.4,
                        step=0.1
                    )
                }

            # Hub Selection
            st.subheader("Hub Selection")
            with st.expander("Hub Settings", expanded=False):
                hub_methods = {
                    "Top Weighted Degree Centrality": "top_degree",
                    "Top Weighted PageRank": "top_pagerank",
                    "Top Weighted Betweenness Centrality": "top_betweenness",
                    "Top Weighted Eigenvector Centrality": "top_eigenvector",
                    "Weighted Degree-based Hubs": "degree_hub",
                    "Weighted Bottleneck Nodes": "bottleneck_hub",
                    "Common Weighted Hubs": "common_hub"
                }

                col1, col2 = st.columns(2)
                with col1:
                    selected_hub_method = st.selectbox(
                        "Select hub method",
                        options=list(hub_methods.keys()),
                        index=list(hub_methods.keys()).index("Common Weighted Hubs")
                    )

                    top_n = st.number_input(
                        "Number of top nodes",
                        min_value=1,
                        max_value=20,
                        value=5
                    )

                with col2:
                    percentile_threshold = st.slider(
                        "Percentile threshold",
                        min_value=80,
                        max_value=99,
                        value=90
                    )

            # Yellow Submit button style (aligned with network analysis)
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

        if len(target_genes) == 0:
            st.warning("Please select at least one target gene.")
            return

        # Fallback for initial viz parameters (only for variables not set inside the form)
        # NOTE: static_layout / interactive_layout / layout_scale / min_node_dist /
        # hub_centric / color_hubs are already obtained above via add_visualization_settings(),
        # so they are not overwritten here (this avoids a bug that would clobber the user's selection).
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
                with st.spinner('Analyzing network...'):
                    # Build multi-target network
                    tf_network, regulators_by_level, node_classification, per_target_classifications = build_multi_target_network(
                        regulon_data, csi_data, all_tfs,
                        target_genes, max_upstream, max_downstream,
                        network_mode, use_equal_weights, csi_threshold, max_tfs,
                        show_all_relationships=show_all_relationships,
                    )
                    st.session_state.node_classification = node_classification
                    st.session_state.per_target_classifications = per_target_classifications

                    # Apply filters
                    filtered_network = filter_network_by_csi(tf_network, csi_threshold)

                    # PPI extension
                    ppi_tfs = []
                    if ppi_options["enable"]:
                        tf_list = list(regulon_data.keys())
                        string_data = get_string_interactions(
                            tf_list,
                            species,
                            string_db_options["score_threshold"]
                        )

                        if string_data:
                            filtered_network, ppi_edges, ppi_tfs = extend_multi_target_network_with_ppi(
                                filtered_network,
                                target_genes,
                                regulon_data,
                                string_data,
                                ppi_options["score_threshold"]
                            )

                    # Additional filters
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

                    # Cleanup network
                    if enable_cleanup:
                        filtered_network, disconnected_edges = cleanup_network_multi(filtered_network, target_genes)


                    # Network analysis if enough nodes
                    if filtered_network.number_of_nodes() >= 2:
                        st.markdown("---")
                        st.subheader("Network Analysis Results")

                        # Calculate centrality measures
                        weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector = \
                            calculate_weighted_centrality(filtered_network, use_equal_weights)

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

                        # Added section
                        hub_methods = {
                            "Top Weighted Degree Centrality": "top_degree",
                            "Top Weighted PageRank": "top_pagerank",
                            "Top Weighted Betweenness Centrality": "top_betweenness",
                            "Top Weighted Eigenvector Centrality": "top_eigenvector",
                            "Weighted Degree-based Hubs": "degree_hub",
                            "Weighted Bottleneck Nodes": "bottleneck_hub",
                            "Common Weighted Hubs": "common_hub"
                        }

                        # Identify hub nodes for visualization
                        hub_method = hub_methods[selected_hub_method]
                        centrality_data = (weighted_degree, weighted_between, weighted_pagerank, weighted_eigenvector)
                        hub_nodes_for_viz = get_hub_nodes(
                            hub_method, filtered_network, centrality_data,
                            n=top_n, percentile=percentile_threshold
                        )

                        # Display identified hub nodes
                        st.write(f"\n### Identified Hub Nodes ({selected_hub_method})")
                        if hub_nodes_for_viz:
                            # Create a DataFrame for hub nodes with their centrality metrics
                            hub_data = []
                            for node in hub_nodes_for_viz:
                                hub_data.append({
                                    'Node': node,
                                    'Degree Centrality': weighted_degree.get(node, 0),
                                    'Betweenness Centrality': weighted_between.get(node, 0),
                                    'PageRank': weighted_pagerank.get(node, 0),
                                    'Eigenvector Centrality': weighted_eigenvector.get(node, 0)
                                })

                            hub_df = pd.DataFrame(hub_data)
                            hub_df = hub_df.round(4)  # Round to 4 decimal places
                            st.dataframe(hub_df, hide_index=True)

                            # Display hub statistics
                            st.write("\n**Hub Statistics:**")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"Total number of hub nodes: {len(hub_nodes_for_viz)}")
                                st.write(f"Percentage of network: {(len(hub_nodes_for_viz) / filtered_network.number_of_nodes() * 100):.1f}%")
                            with col2:
                                # Calculate average connectivity for hub nodes
                                hub_connectivity = sum(filtered_network.degree(node) for node in hub_nodes_for_viz) / len(hub_nodes_for_viz)
                                st.write(f"Average hub connectivity: {hub_connectivity:.2f}")
                                st.write(f"Network nodes: {filtered_network.number_of_nodes()}")
                        else:
                            st.warning("No hub nodes identified with current settings.")

                        # Store results in session state
                        st.session_state.filtered_network = filtered_network
                        st.session_state.regulators_by_level = regulators_by_level
                        st.session_state.ppi_tfs = ppi_tfs
                        st.session_state.hub_nodes_for_viz = hub_nodes_for_viz
                        st.session_state.network_analyzed = True
                    else:
                        st.warning("Not enough nodes for analysis after filtering.")
                        return

            # Visualization
            if st.session_state.filtered_network.number_of_edges() > 0:
                st.subheader("Network Visualization")

                _node_classification = st.session_state.get('node_classification')
                _per_target_classifications = st.session_state.get('per_target_classifications')

                # Static network visualization
                visualize_multi_target_network(
                    tf_network=st.session_state.filtered_network,
                    regulators_by_level=st.session_state.regulators_by_level,
                    target_genes=target_genes,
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
                    height=viz_height,
                    node_classification=_node_classification,
                )

                # Interactive network visualization
                create_interactive_multi_target_network(
                    tf_network=st.session_state.filtered_network,
                    regulators_by_level=st.session_state.regulators_by_level,
                    target_genes=target_genes,
                    ppi_tfs=st.session_state.ppi_tfs,
                    font_size=font_size,
                    node_size_factor=node_size,
                    edge_width_factor=edge_width,
                    height=viz_height,
                    layout_type=interactive_layout,
                    hub_centric=hub_centric,
                    color_hubs=color_hubs,
                    hubs=st.session_state.hub_nodes_for_viz,
                    node_classification=_node_classification,
                    per_target_classifications=_per_target_classifications,
                )

                add_save_buttons_to_main(
                    st=st,
                    filtered_network=st.session_state.filtered_network,
                    regulators_by_level=st.session_state.regulators_by_level,
                    target_genes=target_genes,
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
                    layout_scale=layout_scale,  # Added
                    min_node_dist=min_node_dist,
                    node_classification=_node_classification,
                    per_target_classifications=_per_target_classifications,
                )

                # ============================================================
                # Additional Analyses (ported from network2.py)
                # ============================================================
                st.divider()
                st.header("🔬 Additional Network Analyses")
                st.caption(
                    "Additional analyses on the filtered network. Community Detection / Feedback Loops / "
                    "TF Family Annotation / AUCell Differential Activity."
                )

                fn = st.session_state.filtered_network
                if fn is None or fn.number_of_nodes() == 0:
                    st.info("Network is empty. Please review the filtering parameters.")
                else:
                    tab_comm, tab_fb, tab_fam, tab_auc = st.tabs([
                        "Community Detection",
                        "Feedback Loops",
                        "TF Family",
                        "AUCell Differential",
                    ])

                    # ---- Tab: Community Detection ----
                    with tab_comm:
                        @st.fragment
                        def _multi_community_fragment():
                            st.write("#### Community Detection")
                            c1, c2 = st.columns(2)
                            with c1:
                                comm_method = st.selectbox("Method", ["louvain", "leiden"], key="multi_comm_method")
                            with c2:
                                comm_resolution = st.slider("Resolution", 0.1, 3.0, 1.0, 0.1, key="multi_comm_res")
                            if st.button("Detect Communities", key="multi_btn_comm"):
                                with st.spinner("Running community detection..."):
                                    partition = _detect_communities(fn, method=comm_method, resolution=comm_resolution)
                                if not partition:
                                    st.warning("Community detection failed.")
                                    return
                                stats_df = _compute_community_stats(fn, partition)
                                st.dataframe(stats_df, use_container_width=True)
                                fig, ax = plt.subplots(figsize=(10, 8))
                                pos = get_network_layout_multi(
                                    fn, target_genes,
                                    layout_type=static_layout,
                                    scale=layout_scale,
                                    min_dist=min_node_dist,
                                )
                                cmap = plt.get_cmap('tab20')
                                comm_ids = sorted(set(partition.values()))
                                color_map = {cid: cmap(i % 20) for i, cid in enumerate(comm_ids)}
                                node_colors = [color_map[partition.get(n, -1)] for n in fn.nodes()]
                                nx.draw_networkx_nodes(fn, pos, node_color=node_colors, node_size=200, alpha=0.85, ax=ax)
                                nx.draw_networkx_edges(fn, pos, alpha=0.3, ax=ax, arrows=True, arrowsize=8,
                                                        connectionstyle="arc3,rad=0.1")
                                nx.draw_networkx_labels(fn, pos, font_size=7, ax=ax)
                                for cid in comm_ids:
                                    members = [n for n, c in partition.items() if c == cid]
                                    ax.scatter([], [], c=[color_map[cid]], s=100, label=f"C{cid} ({len(members)})")
                                ax.legend(title="Communities", loc='upper left', fontsize=7)
                                ax.set_title(f"Community Detection ({comm_method}, resolution={comm_resolution})")
                                ax.axis('off')
                                st.pyplot(fig)
                                _fig_download_buttons(fig, f"multi_community_{comm_method}_res{comm_resolution}", "dl_multi_comm")
                                plt.close(fig)
                                csv_buf = StringIO()
                                stats_df.to_csv(csv_buf, index=False)
                                st.download_button("📥 Community stats CSV", csv_buf.getvalue(),
                                                   f"multi_communities_{comm_method}.csv", mime='text/csv',
                                                   key="dl_multi_comm_csv")
                        _multi_community_fragment()

                    # ---- Tab: Feedback Loops ----
                    with tab_fb:
                        @st.fragment
                        def _multi_feedback_fragment():
                            st.write("#### Autoregulatory & Feedback Loop Detection")
                            st.caption("Autoregulation (TF regulating itself) + mutual regulation (TF_A ⇄ TF_B) + longer feedback cycles (3-6 nodes).")
                            if st.button("Detect Loops", key="multi_btn_fb"):
                                with st.spinner("Detecting loops..."):
                                    auto_loops = _detect_autoregulatory_loops(fn, regulon_data)
                                    feedback_loops = _detect_feedback_loops(fn)
                                if auto_loops:
                                    st.success(f"✅ Autoregulatory TFs: {len(auto_loops)}")
                                    st.dataframe(pd.DataFrame(auto_loops), use_container_width=True)
                                else:
                                    st.info("No autoregulatory TFs")
                                if feedback_loops:
                                    mutual = [l for l in feedback_loops if l['cycle_length'] == 2]
                                    longer = [l for l in feedback_loops if l['cycle_length'] > 2]
                                    st.success(f"✅ Mutual regulation: {len(mutual)}, Longer cycles: {len(longer)}")
                                    st.dataframe(
                                        pd.DataFrame([{
                                            'type': l['type'], 'cycle_length': l['cycle_length'],
                                            'nodes': ', '.join(l['nodes']) if isinstance(l['nodes'], list) else l['nodes'],
                                            'display': l['display']
                                        } for l in feedback_loops]),
                                        use_container_width=True,
                                    )
                                    fb_csv_buf = StringIO()
                                    pd.DataFrame(feedback_loops).to_csv(fb_csv_buf, index=False)
                                    st.download_button("📥 Feedback loops CSV", fb_csv_buf.getvalue(),
                                                       "multi_feedback_loops.csv", mime='text/csv',
                                                       key="dl_multi_fb_csv")
                                else:
                                    st.info("No feedback loops")
                        _multi_feedback_fragment()

                    # ---- Tab: TF Family ----
                    with tab_fam:
                        @st.fragment
                        def _multi_family_fragment():
                            st.write("#### TF Family Annotation")
                            st.caption("Built-in DB (bHLH, Zinc Finger, Homeobox, ETS, NR, STAT, NF-κB, AP-1, Forkhead, SOX/HMG, IRF, RUNX, T-box, p53, E2F, MEF2)")
                            if st.button("Annotate Families", key="multi_btn_fam"):
                                annotations = _annotate_network_tfs(fn)
                                family_colors = _get_tf_family_colors()
                                annot_df = pd.DataFrame(
                                    [{'Node': n, 'Family': annotations[n]} for n in fn.nodes()]
                                ).sort_values(['Family', 'Node']).reset_index(drop=True)
                                family_counts = annot_df['Family'].value_counts()
                                ca, cb = st.columns(2)
                                with ca:
                                    st.write("##### Annotation table")
                                    st.dataframe(annot_df, use_container_width=True)
                                with cb:
                                    st.write("##### Family Distribution")
                                    fig, ax = plt.subplots(figsize=(6, 4))
                                    bars = ax.barh(range(len(family_counts)), family_counts.values)
                                    ax.set_yticks(range(len(family_counts)))
                                    ax.set_yticklabels(family_counts.index)
                                    for i, (fname, _cnt) in enumerate(family_counts.items()):
                                        bars[i].set_color(family_colors.get(fname, '#999999'))
                                    ax.set_xlabel("Number of TFs")
                                    ax.set_title("TF Family Distribution")
                                    ax.invert_yaxis()
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                    _fig_download_buttons(fig, "multi_tf_family_distribution", "dl_multi_fam_dist")
                                    plt.close(fig)
                                st.write("##### Network Colored by Family")
                                fig2, ax2 = plt.subplots(figsize=(10, 8))
                                pos = get_network_layout_multi(
                                    fn, target_genes,
                                    layout_type=static_layout,
                                    scale=layout_scale,
                                    min_dist=min_node_dist,
                                )
                                node_colors_fam = [family_colors.get(annotations.get(n, 'Other/Unknown'), '#999999')
                                                    for n in fn.nodes()]
                                nx.draw_networkx_nodes(fn, pos, node_color=node_colors_fam, node_size=300, alpha=0.85, ax=ax2)
                                nx.draw_networkx_edges(fn, pos, alpha=0.3, ax=ax2,
                                                        connectionstyle="arc3,rad=0.1", arrows=True, arrowsize=10)
                                nx.draw_networkx_labels(fn, pos, font_size=7, ax=ax2)
                                present = sorted(set(annotations.values()))
                                for fname in present:
                                    ax2.scatter([], [], c=[family_colors.get(fname, '#999999')], s=100, label=fname)
                                ax2.legend(title="TF Family", loc='upper left', fontsize=7, bbox_to_anchor=(1.0, 1.0))
                                ax2.set_title("TF Network Colored by Family")
                                ax2.axis('off')
                                plt.tight_layout()
                                st.pyplot(fig2)
                                _fig_download_buttons(fig2, "multi_tf_family_network", "dl_multi_fam_net")
                                plt.close(fig2)
                                fam_csv_buf = StringIO()
                                annot_df.to_csv(fam_csv_buf, index=False)
                                st.download_button("📥 TF family annotation CSV", fam_csv_buf.getvalue(),
                                                   "multi_tf_family.csv", mime='text/csv', key="dl_multi_fam_csv")
                        _multi_family_fragment()

                    # ---- Tab: AUCell Differential ----
                    with tab_auc:
                        @st.fragment
                        def _multi_aucell_fragment():
                            st.write("#### AUCell Differential Activity")
                            st.caption("Applies a Wilcoxon rank-sum test to AUCell scores between 2 groups.")
                            a1, a2 = st.columns(2)
                            with a1:
                                multi_aucell_file = st.file_uploader(
                                    "AUC_per_cell.txt or scenic.loom", type=['tsv', 'csv', 'txt', 'loom'],
                                    help=("Supported formats: TSV/CSV (rows=regulon, columns=cellbarcode) "
                                          "or .loom (pySCENIC output; AUCell matrix and cell metadata extracted together)"),
                                    key="multi_aucell_upload",
                                )
                                if multi_aucell_file is None:
                                    _server_loom = server_file_tree_browser(
                                        label="Or select a loom from the server (SCALA Personal Folders)",
                                        root_dir=SCALA_PF_ROOT, file_extensions=(".loom",),
                                        key_prefix="smn_loom", multiple=False)
                                    if _server_loom:
                                        multi_aucell_file = ServerUploadedFile(_server_loom)
                            with a2:
                                multi_meta_file = st.file_uploader(
                                    "cell_metadata.tsv (optional when using .loom)", type=['tsv', 'csv', 'txt'],
                                    help="Column 1 = cellbarcode, including a group column. Not needed if metadata is included in the .loom.",
                                    key="multi_meta_upload",
                                )
                            if multi_aucell_file is None:
                                st.info("Please upload an AUCell matrix (TSV/CSV/loom).")
                                return
                            try:
                                # For loom: extract AUCell + metadata together
                                fname = multi_aucell_file.name
                                is_loom = fname.lower().endswith('.loom') or multi_aucell_file.getvalue()[:8] == b'\x89HDF\r\n\x1a\n'
                                if is_loom:
                                    auc_mtx, cell_meta_from_loom = _load_aucell_from_loom(multi_aucell_file.getvalue())
                                    if multi_meta_file is not None:
                                        cell_meta = _load_cell_metadata(multi_meta_file.getvalue())
                                        st.success("✅ Using .loom + external metadata (external metadata takes priority)")
                                    elif cell_meta_from_loom is not None and not cell_meta_from_loom.empty:
                                        cell_meta = cell_meta_from_loom
                                        st.success(
                                            f"✅ Using the cell metadata embedded in the .loom "
                                            f"({cell_meta.shape[1]} columns: {', '.join(cell_meta.columns[:8])}{'...' if len(cell_meta.columns) > 8 else ''})"
                                        )
                                    else:
                                        cell_meta = None  # fall through to the barcode parser
                                else:
                                    if multi_meta_file is not None:
                                        auc_mtx = _load_aucell_data(multi_aucell_file.getvalue(), fname)
                                        cell_meta = _load_cell_metadata(multi_meta_file.getvalue())
                                    else:
                                        auc_mtx = _load_aucell_data(multi_aucell_file.getvalue(), fname)
                                        cell_meta = None  # fall through to the barcode parser

                                # No cell_meta -> offer cellbarcode parsing
                                if cell_meta is None:
                                    st.warning(
                                        "Cell metadata not found. Please extract the group from the cellbarcode, "
                                        "or upload an external metadata file."
                                    )
                                    with st.expander("🔧 Extract group from cellbarcode", expanded=True):
                                        st.caption(f"Example of leading cellbarcode: `{auc_mtx.index[0]}`")
                                        bc_strategy = st.radio(
                                            "Strategy",
                                            ['auto', 'first_n', 'last_n_strip', 'regex'],
                                            index=0,
                                            help=("auto: strip the barcode segment (_AAAGCT...-1) to get the sample prefix. "
                                                  "first_n: split on separator and take the leading N parts. "
                                                  "last_n_strip: drop the trailing N parts. regex: custom regex (group(1))"),
                                            key="multi_bc_strategy",
                                        )
                                        bc_sep = '_'
                                        bc_n = 1
                                        bc_regex = ''
                                        if bc_strategy in ('first_n', 'last_n_strip'):
                                            bcc1, bcc2 = st.columns(2)
                                            with bcc1:
                                                bc_sep = st.text_input("Separator", value='_', key="multi_bc_sep")
                                            with bcc2:
                                                bc_n = st.number_input("N parts", min_value=1, max_value=10, value=1, key="multi_bc_n")
                                        elif bc_strategy == 'regex':
                                            bc_regex = st.text_input(
                                                "Regex (uses group(1))",
                                                value=r'^([^_]+_[^_]+)_',
                                                help="Example: ^([^_]+_[^_]+)_  → extracts the first 2 segments",
                                                key="multi_bc_regex",
                                            )
                                        cell_meta = _derive_metadata_from_barcodes(
                                            list(auc_mtx.index),
                                            strategy=bc_strategy,
                                            separator=bc_sep,
                                            n_parts=int(bc_n),
                                            custom_regex=bc_regex,
                                        )
                                        # Preview
                                        counts = cell_meta['sample'].value_counts()
                                        st.write(f"**Detected {len(counts)} groups**:")
                                        st.dataframe(counts.rename('cell count').to_frame(),
                                                     use_container_width=True, height=min(300, 50 + len(counts) * 35))
                                st.write(f"AUCell matrix: {auc_mtx.shape[0]} cells × {auc_mtx.shape[1]} regulons")
                                st.write(f"Cell metadata: {cell_meta.shape[0]} cells × {cell_meta.shape[1]} columns")

                                group_col = st.selectbox("Group column", cell_meta.columns.tolist(),
                                                         key="multi_aucell_group_col")
                                groups = cell_meta[group_col].dropna().astype(str).unique().tolist()

                                gcol1, gcol2 = st.columns(2)
                                with gcol1:
                                    group1 = st.selectbox("Group 1 (reference)", groups, key="multi_aucell_g1")
                                with gcol2:
                                    group2 = st.selectbox(
                                        "Group 2 (comparison)",
                                        [g for g in groups if g != group1] if len(groups) > 1 else groups,
                                        key="multi_aucell_g2",
                                    )

                                padj_threshold = st.slider(
                                    "Significance threshold (padj)",
                                    0.001, 0.2, 0.05, 0.001,
                                    key="multi_aucell_padj_thresh",
                                )

                                if st.button("Run Differential Analysis", key="multi_btn_auc"):
                                    if fn is None:
                                        st.warning("No network available.")
                                        return
                                    with st.spinner("Running Wilcoxon test for each regulon..."):
                                        diff_df = _run_aucell_differential(
                                            auc_mtx, cell_meta, group_col, group1, group2
                                        )
                                    if diff_df.empty:
                                        return

                                    st.write(f"##### Results: {group2} vs {group1}")
                                    n_sig = int((diff_df['padj'] < padj_threshold).sum())
                                    st.write(
                                        f"Significant regulons (padj < {padj_threshold}): "
                                        f"**{n_sig}** / {len(diff_df)}"
                                    )

                                    # Detect mean column names (group1/group2 specific)
                                    mean_g1_col = next((c for c in diff_df.columns if c.startswith('mean_') and c != 'mean_g2'), 'mean_g1')
                                    mean_g2_col = next((c for c in diff_df.columns if c.startswith('mean_') and c != mean_g1_col), 'mean_g2')

                                    display_df = diff_df.copy()
                                    if mean_g1_col in display_df.columns:
                                        display_df[mean_g1_col] = display_df[mean_g1_col].map('{:.4f}'.format)
                                    if mean_g2_col in display_df.columns:
                                        display_df[mean_g2_col] = display_df[mean_g2_col].map('{:.4f}'.format)
                                    display_df['log2FC'] = display_df['log2FC'].map('{:+.4f}'.format)
                                    display_df['pvalue'] = display_df['pvalue'].map('{:.2e}'.format)
                                    display_df['padj'] = display_df['padj'].map('{:.2e}'.format)
                                    st.dataframe(display_df, use_container_width=True)

                                    # Map regulon names to TF names in network
                                    diff_map = {}
                                    for _, row in diff_df.iterrows():
                                        tf_name = _extract_tf_from_regulon(row['regulon'])
                                        if tf_name in fn.nodes():
                                            diff_map[tf_name] = {
                                                'log2FC': float(row['log2FC']),
                                                'padj': float(row['padj']),
                                                'direction': row.get('direction', 'UP' if row['log2FC'] > 0 else 'DOWN'),
                                            }

                                    if not diff_map:
                                        st.warning("No regulons matched network TF nodes.")
                                        return

                                    st.write(f"##### Network Overlay ({len(diff_map)} TFs matched)")

                                    # Network with AUCell overlay (same as network2.py)
                                    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
                                    # Apply the user-selected layout (including sfdp/forceatlas2/netgraph_community)
                                    pos = get_network_layout_multi(
                                        fn, target_genes,
                                        layout_type=static_layout,
                                        scale=layout_scale,
                                        min_dist=min_node_dist,
                                    )

                                    node_colors = []
                                    node_sizes = []
                                    node_labels = {}
                                    max_abs_fc = max(abs(v['log2FC']) for v in diff_map.values()) if diff_map else 1

                                    for node in fn.nodes():
                                        if node in diff_map:
                                            fc = diff_map[node]['log2FC']
                                            padj_val = diff_map[node]['padj']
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

                                    nx.draw_networkx_nodes(
                                        fn, pos, node_color=node_colors, cmap=cmap_diverging,
                                        node_size=node_sizes, vmin=-1, vmax=1, alpha=0.85, ax=ax,
                                    )
                                    nx.draw_networkx_edges(fn, pos, alpha=0.3, ax=ax,
                                                           connectionstyle="arc3,rad=0.1",
                                                           arrows=True, arrowsize=10)
                                    nx.draw_networkx_labels(fn, pos, labels=node_labels, font_size=7, ax=ax)

                                    sm = plt.cm.ScalarMappable(cmap=cmap_diverging, norm=norm)
                                    sm.set_array([])
                                    cbar = plt.colorbar(sm, ax=ax, shrink=0.6)
                                    cbar.set_label(f"log2FC ({group2} / {group1})")

                                    ax.set_title(
                                        f"AUCell Differential Activity ({group2} vs {group1})\n"
                                        f"Color: log2FC, Size: -log10(padj), * = padj < {padj_threshold}"
                                    )
                                    ax.axis('off')
                                    st.pyplot(fig)
                                    _fig_download_buttons(
                                        fig, f"multi_aucell_diff_{group2}_vs_{group1}", "dl_multi_aucell_diff"
                                    )
                                    plt.close(fig)

                                    # CSV download
                                    csv_buf = StringIO()
                                    diff_df.to_csv(csv_buf, index=False)
                                    st.download_button(
                                        "📥 Differential results CSV",
                                        csv_buf.getvalue(),
                                        f"multi_aucell_diff_{group2}_vs_{group1}.csv",
                                        mime='text/csv',
                                        key="dl_multi_auc_csv",
                                    )

                                    # Store in session state
                                    st.session_state.multi_aucell_diff_results = diff_df
                                    st.session_state.multi_aucell_diff_map = diff_map
                            except Exception as e:
                                st.error(f"AUCell analysis error: {e}")
                        _multi_aucell_fragment()
            else:
                st.warning("No edges remain after filtering. Try adjusting the parameters.")
    else:
        st.info("Please upload both Regulon and CSI data files to start the analysis.")

if __name__ == "__main__":
    main()
