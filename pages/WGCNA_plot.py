import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from pathlib import Path
import tempfile
import io
from adjustText import adjust_text
import math


def _render_pyvis_inline(html_content: str, height: int = 600, width=None):
    """Display self-contained HTML (e.g. from pyvis) inline (width is optional).

    Since `st.components.v1.html` is scheduled for removal on 2026-06-01, we
    fall back in the order `st.iframe` (temp file) -> `st.html` (inline) ->
    the legacy components.html (a safety net until the removal date).
    """
    import tempfile
    # 1) st.iframe with temp file (Streamlit's recommended replacement)
    try:
        if hasattr(st, 'iframe'):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.html',
                                             mode='w', encoding='utf-8') as f:
                f.write(html_content)
                tmp_path = f.name
            kw = {'height': height}
            if width:
                kw['width'] = width
            st.iframe(tmp_path, **kw)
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
    # 3) Legacy fallback (a safety net until 2026-06-01)
    import streamlit.components.v1 as _components
    _components.html(html_content, height=height, width=width, scrolling=True)


# ForceAtlas2 layout implementation - use fa2 package
FA2_AVAILABLE = False
fa2_ForceAtlas2 = None

# Try fa2 package
try:
    from fa2 import ForceAtlas2
    fa2_ForceAtlas2 = ForceAtlas2
    FA2_AVAILABLE = True
    print("fa2 package imported successfully")
except ImportError as e:
    print(f"fa2 import failed: {e}")
    FA2_AVAILABLE = False

# Edge colors for Matplotlib (tuple format)
EDGE_COLORS = {
    'regular': (0.4, 0.4, 0.4, 0.3),      # Dark grey
    'hub': (1.0, 0.08, 0.58, 0.4),        # Dark deeppink
    'highlight': (1.0, 0.55, 0.0, 0.4)     # Dark orange
}

# Edge colors for SVG (string format)
SVG_EDGE_COLORS = {
    'regular': "rgba(100,100,100,0.3)",    # Dark grey
    'hub': "rgba(255,20,147,0.4)",         # Dark deeppink
    'highlight': "rgba(255,140,0,0.4)"     # Dark orange
}

# Mapping of all colors that may be used in WGCNA
# Extracted from R WGCNA's labels2colors function
WGCNA_COLORS = {
    # Standard colors
    'white': '#FFFFFF',
    'black': '#000000',
    'grey': '#808080',
    'red': '#FF0000',
    'green': '#00FF00',
    'blue': '#0000FF',
    'yellow': '#FFFF00',
    'magenta': '#FF00FF',
    'cyan': '#00FFFF',
    'brown': '#A52A2A',
    'pink': '#FFC0CB',
    'turquoise': '#40E0D0',
    'midnightblue': '#191970',
    'purple': '#800080',
    'greenyellow': '#ADFF2F',
    'tan': '#D2B48C',
    'salmon': '#FA8072',
    'lightcyan': '#E0FFFF',
    'royalblue': '#4169E1',
    'darkred': '#8B0000',
    'darkgreen': '#006400',
    'darkturquoise': '#00CED1',
    'darkgrey': '#404040',
    'orange': '#FFA500',
    'darkorange': '#FF8C00',
    'lightgreen': '#90EE90',
    'darkmagenta': '#8B008B',
    'darkolivegreen': '#556B2F',
    'lightsteelblue': '#B0C4DE',
    'darkviolet': '#9400D3',
    'skyblue': '#87CEEB',
    'saddlebrown': '#8B4513',
    'steelblue': '#4682B4',
    'paleturquoise': '#AFEEEE',
    'violet': '#EE82EE',
    'darkcyan': '#008B8B',
    'lightyellow': '#FFFFE0',
    'thistle': '#D8BFD8',
    'plum': '#DDA0DD',
    'palevioletred': '#DB7093',
    'orchid': '#DA70D6',
    'sienna': '#A0522D',
    'coral': '#FF7F50',
    'chocolate': '#D2691E',
    'maroon': '#800000',
    'ivory': '#FFFFF0',
    'floralwhite': '#FFFAF0',
    'peru': '#CD853F',
    'gold': '#FFD700',
    'cornsilk': '#FFF8DC',
    'firebrick': '#B22222',
    'forestgreen': '#228B22',
    'indianred': '#CD5C5C',
    'khaki': '#F0E68C',
    'lawngreen': '#7CFC00',
    'lightblue': '#ADD8E6',
    'lightpink': '#FFB6C1',
    'mediumpurple': '#9370DB',
    'navajowhite': '#FFDEAD',
    'navy': '#000080',
    'olive': '#808000',
    'orangered': '#FF4500',
    'rosybrown': '#BC8F8F',
    'seagreen': '#2E8B57',
    'tomato': '#FF6347',
    'wheat': '#F5DEB3',
    # Grey scale colors
    'darkgrey': '#404040',
    'dimgrey': '#696969',
    'lightgrey': '#A9A9A9',
    'silver': '#C0C0C0',
    # Additional colors for large networks
    'antiquewhite': '#FAEBD7',
    'aqua': '#00FFFF',
    'aquamarine': '#7FFFD4',
    'azure': '#F0FFFF',
    'beige': '#F5F5DC',
    'bisque': '#FFE4C4',
    'blanchedalmond': '#FFEBCD',
    'burlywood': '#DEB887',
    'cadetblue': '#5F9EA0',
    'chartreuse': '#7FFF00',
    'cornflowerblue': '#6495ED',
    'crimson': '#DC143C',
    'cyan2': '#00FFFF',
    'cyan3': '#00CED1',
    'darkblue': '#00008B',
    'darkgoldenrod': '#B8860B',
    'darkkhaki': '#BDB76B',
    'darkseagreen': '#8FBC8F',
    'darkslateblue': '#483D8B',
    'darkslategray': '#2F4F4F',
    'deeppink': '#FF1493',
    'deepskyblue': '#00BFFF',
    'dodgerblue': '#1E90FF',
    'hotpink': '#FF69B4',
    'lavender': '#E6E6FA',
    'lavenderblush': '#FFF0F5',
    'lemonchiffon': '#FFFACD',
    'lime': '#00FF00',
    'limegreen': '#32CD32',
    'mediumblue': '#0000CD',
    'mediumorchid': '#BA55D3',
    'mediumseagreen': '#3CB371',
    'mediumslateblue': '#7B68EE',
    'mediumspringgreen': '#00FA9A',
    'mediumturquoise': '#48D1CC',
    'mediumvioletred': '#C71585',
    'mintcream': '#F5FFFA',
    'mistyrose': '#FFE4E1',
    'moccasin': '#FFE4B5',
    'oldlace': '#FDF5E6',
    'olivedrab': '#6B8E23',
    'palegoldenrod': '#EEE8AA',
    'palegreen': '#98FB98',
    'peachpuff': '#FFDAB9',
    'powderblue': '#B0E0E6',
    'rebeccapurple': '#663399',
    'sandybrown': '#F4A460',
    'seashell': '#FFF5EE',
    'slateblue': '#6A5ACD',
    'slategray': '#708090',
    'springgreen': '#00FF7F',
    'teal': '#008080',
    'yellowgreen': '#9ACD32'
}


@st.cache_data
def generate_network_plots(tom_array, gene_names, module_colors, threshold, 
                         selected_modules, n_hubs, highlight_indices, 
                         minimum_component_size, plot_type):
    """Generate and cache plots based on plot type"""
    if plot_type == "Interactive":
        # Generate interactive plot
        html_content = plot_network_svg(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        # Generate static plot (for PDF and PNG)
        fig_static = plot_network(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        return html_content, fig_static
    elif plot_type == "Interactive ForceAtlas2":
        # Generate interactive ForceAtlas2 plot
        html_content = plot_network_svg_forceatlas2(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        # Generate static plot (for PDF and PNG)
        fig_static = plot_network_forceatlas2(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        return html_content, fig_static

    elif plot_type == "Force-Directed":
        # Generate Force-directed plot
        fig = plot_network(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        return fig

    elif plot_type == "ForceAtlas2":
        # Generate ForceAtlas2 plot
        fig = plot_network_forceatlas2(
            tom_array, gene_names, module_colors, threshold,
            selected_modules, n_hubs, highlight_indices, minimum_component_size
        )
        return fig

    elif plot_type == "Circular Layout":
        # Generate Circular Layout plot
        fig = plot_circular_layout(
            tom_array, gene_names, module_colors,
            selected_modules, threshold
        )
        return fig

    elif plot_type == "Hive Plot":
        # Generate Hive Plot
        fig = plot_hive_layout(
            tom_array, gene_names, module_colors,
            selected_modules, threshold,
            max_nodes=500
        )
        return fig

def plot_hive_layout(tom_array, gene_names, module_colors=None, selected_modules=None, threshold=0.1, max_nodes=500):
    """
    Create a Hive Plot visualization of the network
    
    Parameters:
    - tom_array: Topological Overlap Matrix
    - gene_names: List of gene names
    - module_colors: List of module colors for each gene
    - selected_modules: List of modules to visualize
    - threshold: Minimum TOM value to create an edge
    - max_nodes: Maximum number of nodes to process
    """
    # Create graph
    G = nx.Graph()
    
    # Add nodes and edges based on TOM threshold
    for i in range(min(len(tom_array), max_nodes)):
        for j in range(i+1, min(len(tom_array), max_nodes)):
            if tom_array[i,j] > threshold:
                G.add_edge(i, j, weight=tom_array[i,j])
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                         if color in selected_modules][:max_nodes]
        G = G.subgraph(nodes_to_keep).copy()
    
    # Check if graph has nodes and edges
    if len(G.nodes()) == 0:
        st.warning("No nodes found with the current settings.")
        return None
    
    if len(G.edges()) == 0:
        st.warning("No edges found with the current threshold. Try lowering the threshold.")
        return None
    
    # Compute node properties
    degrees = dict(G.degree())
    
    # Organize nodes into different axes based on node degree
    node_axes = {}
    max_degree = max(degrees.values()) if degrees else 0
    
    for node in G.nodes():
        degree = degrees[node]
        # Categorize nodes into 3 axes based on their degree
        if degree <= max_degree / 3:
            axis = 0
        elif degree <= 2 * max_degree / 3:
            axis = 1
        else:
            axis = 2
        node_axes[node] = axis
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'), facecolor='white')
    ax.set_facecolor('white')
    
    # Prepare axes
    axes_angles = [0, 2*np.pi/3, 4*np.pi/3]
    axes_colors = ['red', 'green', 'blue']
    
    # Draw axes
    for angle, color in zip(axes_angles, axes_colors):
        ax.plot([angle, angle], [0, 1], color=color, linestyle='--', alpha=0.5)
    
    # Compute centrality once for all nodes
    try:
        centrality = nx.betweenness_centrality(G)
    except:
        # Fallback to degree centrality if betweenness fails
        centrality = {node: degrees[node] / max_degree for node in G.nodes()}
    
    # Draw nodes
    for node in G.nodes():
        axis = node_axes[node]
        
        # Compute radial position based on centrality
        radius = max(0.1, centrality[node])  # Ensure minimum radius
        
        # Compute angle
        angle = axes_angles[axis]
        
        # Color nodes based on module (if available)
        if module_colors is not None and node < len(module_colors):
            node_color = get_color(module_colors[node])
        else:
            node_color = 'grey'
        
        # Plot node
        ax.scatter(angle, radius, 
                   color=node_color, 
                   alpha=0.7, 
                   s=50)
        
        # Optionally add labels for some nodes
        if centrality[node] > 0.1:
            ax.text(angle, radius*1.1, gene_names[node], 
                    rotation=np.degrees(angle), 
                    ha='center', va='center', 
                    fontsize=8)
    
    # Draw edges
    for u, v in G.edges():
        u_axis = node_axes[u]
        v_axis = node_axes[v]
        
        # Only draw edges between nodes on different axes
        if u_axis != v_axis:
            u_centrality = max(0.1, centrality[u])
            v_centrality = max(0.1, centrality[v])
            
            u_angle = axes_angles[u_axis]
            v_angle = axes_angles[v_axis]
            
            # Plot curved edge
            ax.plot([u_angle, v_angle], 
                    [u_centrality, v_centrality], 
                    color='grey', 
                    alpha=0.2,
                    linewidth=tom_array[u,v]*2)
    
    ax.set_title('WGCNA Network - Hive Plot Layout', fontsize=14, pad=20)
    plt.tight_layout()
    return fig

def plot_network_svg_forceatlas2(tom_array, gene_names, module_colors=None, threshold=0.1, 
                                  selected_modules=None, n_hubs=10, highlight_nodes=None,
                                  minimum_component_size=20):
    """Create interactive ForceAtlas2 network visualization with hover"""
    if tom_array is None:
        return None
    
    # Create graph
    G = nx.Graph()
    
    # Get hub genes before filtering nodes
    hub_indices = get_hub_genes(tom_array, module_colors, selected_modules, n_hubs)
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                        if color in selected_modules]
    else:
        nodes_to_keep = range(len(tom_array))
    
    # Add edges that meet the threshold with weights
    for i in nodes_to_keep:
        for j in nodes_to_keep:
            if i < j and tom_array[i,j] > threshold:
                G.add_edge(i, j, weight=tom_array[i,j], tom_value=tom_array[i,j])
    
    # Process components
    components = list(nx.connected_components(G))
    if components:
        significant_components = [comp for comp in components 
                               if len(comp) >= minimum_component_size]
        if significant_components:
            largest_component = max(significant_components, key=len)
            G = G.subgraph(largest_component).copy()
            st.write(f"Original network size: {len(nodes_to_keep)} nodes")
            st.write(f"Largest component size: {len(largest_component)} nodes")
        else:
            st.warning(f"No components with size >= {minimum_component_size} nodes found.")
            return None
    
    # Calculate ForceAtlas2 layout - fa2 package only
    if FA2_AVAILABLE:
        # Convert NetworkX graph to fa2 format
        nodes_list = list(G.nodes())
        edges = list(G.edges(data=True))
        
        # Create adjacency matrix for fa2
        n_nodes = len(nodes_list)
        node_to_idx = {node: i for i, node in enumerate(nodes_list)}
        
        # Create adjacency matrix with weights
        import numpy as np
        adj_matrix = np.zeros((n_nodes, n_nodes))
        for u, v, data in edges:
            i, j = node_to_idx[u], node_to_idx[v]
            weight = data.get('weight', 1.0)
            adj_matrix[i][j] = weight
            adj_matrix[j][i] = weight  # Symmetric for undirected graph
        
        # Initialize ForceAtlas2
        forceatlas2 = fa2_ForceAtlas2(
            outboundAttractionDistribution=True,
            linLogMode=False,
            adjustSizes=False,
            edgeWeightInfluence=1.0,
            jitterTolerance=1.0,
            barnesHutOptimize=True,
            barnesHutTheta=1.2,
            multiThreaded=False,
            scalingRatio=2.0,
            strongGravityMode=False,
            gravity=1.0,
            verbose=False
        )
        
        # Run ForceAtlas2 layout
        positions = forceatlas2.forceatlas2(adj_matrix, pos=None, iterations=100)
        
        # Convert back to NetworkX format
        pos = {nodes_list[i]: (positions[i][0], positions[i][1]) for i in range(len(nodes_list))}
        st.success("✅ Using ForceAtlas2 algorithm for interactive layout")
            
    else:
        # fa2 package required
        st.error("❌ fa2 package is required for ForceAtlas2 interactive layout")
        return None
    
    # Scale positions to SVG size
    scale = 700  # Slightly smaller than 800 to leave margin
    margin = 50
    
    # Find position ranges
    pos_array = np.array(list(pos.values()))
    x_min, y_min = pos_array.min(axis=0)
    x_max, y_max = pos_array.max(axis=0)
    
    def scale_pos(pos_coord):
        x = (pos_coord[0] - x_min) / (x_max - x_min) * scale + margin
        y = (pos_coord[1] - y_min) / (y_max - y_min) * scale + margin
        return x, y

    # Create HTML content with white background
    html_content = f'''
    <div id="network-container" style="position: relative; width: 800px; height: 800px;">
        <div id="tooltip" style="display: none; position: absolute; background: white; 
             padding: 5px; border: 1px solid black; border-radius: 5px; pointer-events: none;"></div>
        <svg width="800" height="800" xmlns="http://www.w3.org/2000/svg">
        <rect width="800" height="800" fill="white"/>
    '''

    # Prepare nodes and edges like force-directed
    nodes = list(G.nodes())
    if module_colors is not None:
        colors = [get_color(module_colors[n]) for n in nodes]
    else:
        colors = ['skyblue'] * len(nodes)

    # Node classification
    regular_nodes = []
    important_nodes = []
    regular_colors = []
    important_colors = []
    regular_sizes = []
    important_sizes = []
    important_edges = []

    # Size settings (match force-directed)
    REGULAR_SIZE = 7     # Regular nodes
    HIGHLIGHT_SIZE = 12   # Highlighted nodes
    HUB_SIZE = 16        # Hub nodes

    # Categorize nodes
    for node in nodes:
        if node in hub_indices:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HUB_SIZE)
            important_edges.append(EDGE_COLORS['hub'])
        elif highlight_nodes and node in highlight_nodes:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HIGHLIGHT_SIZE)
            important_edges.append(EDGE_COLORS['highlight'])
        else:
            regular_nodes.append(node)
            regular_colors.append(colors[nodes.index(node)])
            regular_sizes.append(REGULAR_SIZE)

    # Draw edges first (behind nodes)
    for edge in G.edges(data=True):
        node1, node2 = edge[0], edge[1]
        x1, y1 = scale_pos(pos[node1])
        x2, y2 = scale_pos(pos[node2])
        
        # Determine edge color
        if node1 in hub_indices or node2 in hub_indices:
            edge_color = SVG_EDGE_COLORS['hub']
        elif (highlight_nodes and node1 in highlight_nodes) or (highlight_nodes and node2 in highlight_nodes):
            edge_color = SVG_EDGE_COLORS['highlight']
        else:
            edge_color = SVG_EDGE_COLORS['regular']
        
        html_content += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{edge_color}" stroke-width="1"/>\n'

    # Draw regular nodes
    for i, node in enumerate(regular_nodes):
        x, y = scale_pos(pos[node])
        color = regular_colors[i]
        size = regular_sizes[i]
        gene_name = gene_names[node]
        
        html_content += f'''<circle cx="{x:.1f}" cy="{y:.1f}" r="{size/2}" fill="{color}" stroke="black" stroke-width="0.5" 
                           onmouseover="showTooltip(event, '{gene_name} (Regular)')" 
                           onmouseout="hideTooltip()"/>\n'''

    # Draw important nodes (on top)
    for i, node in enumerate(important_nodes):
        x, y = scale_pos(pos[node])
        color = important_colors[i]
        size = important_sizes[i]
        gene_name = gene_names[node]
        node_type = "Hub" if node in hub_indices else "Highlighted"
        
        html_content += f'''<circle cx="{x:.1f}" cy="{y:.1f}" r="{size/2}" fill="{color}" stroke="black" stroke-width="1" 
                           onmouseover="showTooltip(event, '{gene_name} ({node_type})')" 
                           onmouseout="hideTooltip()"/>\n'''

    # Close SVG and add JavaScript for tooltip
    html_content += '''
        </svg>
    </div>
    <script>
        function showTooltip(event, text) {
            const tooltip = document.getElementById('tooltip');
            tooltip.innerHTML = text;
            tooltip.style.left = (event.pageX + 10) + 'px';
            tooltip.style.top = (event.pageY - 30) + 'px';
            tooltip.style.display = 'block';
        }
        
        function hideTooltip() {
            document.getElementById('tooltip').style.display = 'none';
        }
    </script>
    '''
    
    return html_content

def plot_network_svg(tom_array, gene_names, module_colors=None, threshold=0.1, 
                     selected_modules=None, n_hubs=10, highlight_nodes=None,
                     minimum_component_size=20):
    """Create interactive network visualization with hover that matches force-directed appearance"""
    if tom_array is None:
        return None
    
    # Create graph
    G = nx.Graph()
    
    # Get hub genes before filtering nodes
    hub_indices = get_hub_genes(tom_array, module_colors, selected_modules, n_hubs)
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                        if color in selected_modules]
    else:
        nodes_to_keep = range(len(tom_array))
    
    # Add edges that meet the threshold with weights
    for i in nodes_to_keep:
        for j in nodes_to_keep:
            if i < j and tom_array[i,j] > threshold:
                G.add_edge(i, j, weight=1/tom_array[i,j], tom_value=tom_array[i,j])
    
    # Process components
    components = list(nx.connected_components(G))
    if components:
        significant_components = [comp for comp in components 
                               if len(comp) >= minimum_component_size]
        if significant_components:
            largest_component = max(significant_components, key=len)
            G = G.subgraph(largest_component).copy()
            st.write(f"Original network size: {len(nodes_to_keep)} nodes")
            st.write(f"Largest component size: {len(largest_component)} nodes")
        else:
            st.warning(f"No components with size >= {minimum_component_size} nodes found.")
            return None
    
    # Calculate layout using TOM-based weights
    pos = nx.spring_layout(G, k=1/np.sqrt(len(G.nodes())), 
                          iterations=50, 
                          weight='weight',
                          seed=42)
    
    # Scale positions to SVG size
    scale = 700  # Slightly smaller than 800 to leave margin
    margin = 50
    
    # Find position ranges
    pos_array = np.array(list(pos.values()))
    x_min, y_min = pos_array.min(axis=0)
    x_max, y_max = pos_array.max(axis=0)
    
    def scale_pos(pos):
        x = (pos[0] - x_min) / (x_max - x_min) * scale + margin
        y = (pos[1] - y_min) / (y_max - y_min) * scale + margin
        return x, y

    # Create HTML content with white background
    html_content = f'''
    <div id="network-container" style="position: relative; width: 800px; height: 800px;">
        <div id="tooltip" style="display: none; position: absolute; background: white; 
             padding: 5px; border: 1px solid black; border-radius: 5px; pointer-events: none;"></div>
        <svg width="800" height="800" xmlns="http://www.w3.org/2000/svg">
        <rect width="800" height="800" fill="white"/>
    '''

    # Prepare nodes and edges like force-directed
    nodes = list(G.nodes())
    if module_colors is not None:
        colors = [get_color(module_colors[n]) for n in nodes]
    else:
        colors = ['skyblue'] * len(nodes)

    # Node classification
    regular_nodes = []
    important_nodes = []
    regular_colors = []
    important_colors = []
    regular_sizes = []
    important_sizes = []
    important_edges = []

    # Size settings (match force-directed)
    REGULAR_SIZE = 7     # Regular nodes
    HIGHLIGHT_SIZE = 12   # Highlighted nodes
    HUB_SIZE = 16        # Hub nodes

    # Categorize nodes
    for node in nodes:
        if node in hub_indices:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HUB_SIZE)
            important_edges.append(EDGE_COLORS['hub'])
        elif highlight_nodes and node in highlight_nodes:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HIGHLIGHT_SIZE)
            important_edges.append(EDGE_COLORS['highlight'])
        else:
            regular_nodes.append(node)
            regular_colors.append(colors[nodes.index(node)])
            regular_sizes.append(REGULAR_SIZE)

    # Draw edges with TOM-based width
    for (u, v, data) in G.edges(data=True):
        start = scale_pos(pos[u])
        end = scale_pos(pos[v])
        tom_value = data['tom_value']
        edge_width = tom_value * 5  # Set edge width based on TOM value

        if u in hub_indices or v in hub_indices:
            edge_color = SVG_EDGE_COLORS['hub']  # Fixed here
        elif highlight_nodes and (u in highlight_nodes or v in highlight_nodes):
            edge_color = SVG_EDGE_COLORS['highlight']  # Fixed here
        else:
            edge_color = SVG_EDGE_COLORS['regular']  # Fixed here
        
        html_content += f'<line class="edge" x1="{start[0]}" y1="{start[1]}" x2="{end[0]}" y2="{end[1]}" ' \
                       f'stroke="{edge_color}" stroke-width="{edge_width}"/>'
    
    # Draw regular nodes first
    for node, color, size in zip(regular_nodes, regular_colors, regular_sizes):
        x, y = scale_pos(pos[node])
        html_content += f'''<circle class="node" cx="{x}" cy="{y}" r="{size/2}"
                           fill="{color}" stroke="none"
                           data-gene="{gene_names[node]}" data-type="Regular"
                           data-connections="{len(list(G.neighbors(node)))}"
                           data-tom-sum="{sum(tom_array[node, n] for n in G.neighbors(node)):.3f}"/>'''

    # Draw important nodes with border
    for node, color, size, edge_color in zip(important_nodes, important_colors, important_sizes, important_edges):
        x, y = scale_pos(pos[node])
        node_type = "Hub" if node in hub_indices else "Highlighted"
        html_content += f'''<circle class="node" cx="{x}" cy="{y}" r="{size/2}"
                           fill="{color}" stroke="rgba{edge_color}" stroke-width="2"
                           data-gene="{gene_names[node]}" data-type="{node_type}"
                           data-connections="{len(list(G.neighbors(node)))}"
                           data-tom-sum="{sum(tom_array[node, n] for n in G.neighbors(node)):.3f}"/>'''


    # Add labels for important nodes with white background
    for node in important_nodes:
        x, y = scale_pos(pos[node])
        # Adjust background width based on text length
        text_length = len(gene_names[node])
        rect_width = text_length * 6  # Adjust width based on character count
        rect_height = 14  # Smaller height
        html_content += f'''
            <g class="label-group">
                <rect x="{x-rect_width/2}" y="{y-rect_height/2}" 
                      width="{rect_width}" height="{rect_height}" 
                      fill="white" fill-opacity="0.7" rx="3"/>
                <text x="{x}" y="{y+4}" text-anchor="middle" 
                      font-family="Arial" font-size="10px">
                    {gene_names[node]}
                </text>
            </g>
        '''



    # Add title
    if hub_indices:
        connected_hubs = [i for i in hub_indices if i in nodes]
        if connected_hubs:
            hub_info = "\\nHub genes:\\n" + ", ".join([gene_names[i] for i in connected_hubs])
        else:
            hub_info = "\\nNo connected hub genes"
    else:
        hub_info = ""

    html_content += f'''
        <text x="400" y="30" text-anchor="middle" font-family="Arial" font-size="12px">
            Network Visualization (threshold > {threshold:.3f})
        </text>
        <text x="400" y="50" text-anchor="middle" font-family="Arial" font-size="12px">
            Showing modules: {", ".join(selected_modules) if selected_modules else "all"}
        </text>
        <text x="400" y="70" text-anchor="middle" font-family="Arial" font-size="12px">
            {len(G.nodes())} nodes, {len(G.edges())} edges{hub_info}
        </text>
    '''

    # Close SVG
    html_content += '</svg>'
    
    # Add JavaScript for hover functionality
    html_content += '''
        <script>
            document.addEventListener("DOMContentLoaded", function() {
                const tooltip = document.getElementById("tooltip");
                const nodes = document.getElementsByClassName("node");
                const container = document.getElementById("network-container");
                
                Array.from(nodes).forEach(node => {
                    node.addEventListener("mouseover", function(e) {
                        const gene = this.getAttribute("data-gene");
                        const type = this.getAttribute("data-type");
                        const connections = this.getAttribute("data-connections");
                        const tomSum = this.getAttribute("data-tom-sum");
                        tooltip.innerHTML = `Gene: ${gene}<br>` +
                                          `Type: ${type}<br>` +
                                          `Connections: ${connections}<br>` +
                                          `Total TOM: ${tomSum}`;
                        tooltip.style.display = "block";
                        tooltip.style.left = (e.clientX - container.getBoundingClientRect().left + 10) + "px";
                        tooltip.style.top = (e.clientY - container.getBoundingClientRect().top + 10) + "px";
                    });
                    
                    node.addEventListener("mousemove", function(e) {
                        tooltip.style.left = (e.clientX - container.getBoundingClientRect().left + 10) + "px";
                        tooltip.style.top = (e.clientY - container.getBoundingClientRect().top + 10) + "px";
                    });
                    
                    node.addEventListener("mouseout", function() {
                        tooltip.style.display = "none";
                    });
                });
            });
        </script>
    </div>
    '''
    
    return html_content

def plot_circular_layout(tom_array, gene_names, module_colors=None, selected_modules=None, threshold=0.1):
    """
    Create a Circular Layout visualization of the network
    
    Parameters:
    - tom_array: Topological Overlap Matrix
    - gene_names: List of gene names
    - module_colors: List of module colors for each gene
    - selected_modules: List of modules to visualize
    - threshold: Minimum TOM value to create an edge
    """
    # Create graph
    G = nx.Graph()
    
    # Add nodes and edges based on TOM threshold
    for i in range(len(tom_array)):
        for j in range(i+1, len(tom_array)):
            if tom_array[i,j] > threshold:
                G.add_edge(i, j, weight=tom_array[i,j])
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                         if color in selected_modules]
        G = G.subgraph(nodes_to_keep).copy()
    
    # Compute node centrality
    centrality = nx.eigenvector_centrality(G)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Compute circular layout
    pos = nx.circular_layout(G)
    
    # Draw edges first (with weight-based thickness)
    for (u, v, d) in G.edges(data=True):
        plt.plot([pos[u][0], pos[v][0]], 
                 [pos[u][1], pos[v][1]], 
                 color='lightgrey', 
                 alpha=0.3,
                 linewidth=d['weight']*3)
    
    # Draw nodes
    node_sizes = [centrality[node]*5000 for node in G.nodes()]
    
    # Color nodes based on module
    node_colors = []
    for node in G.nodes():
        if module_colors is not None and len(module_colors) > 0 and node < len(module_colors):
            node_colors.append(module_colors[node])
        else:
            node_colors.append('grey')
    
    nx.draw_networkx_nodes(G, pos, 
                            node_color=node_colors, 
                            node_size=node_sizes, 
                            alpha=0.7)
    
    # Add labels for top centrality nodes
    top_nodes = sorted(centrality, key=centrality.get, reverse=True)[:10]
    labels = {node: gene_names[node] for node in top_nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=8)
    
    plt.title('Circular Layout Network Visualization')
    plt.axis('off')
    plt.tight_layout()
    return fig


def get_color(module_color):
    """Convert module color name to matplotlib color"""
    return WGCNA_COLORS.get(module_color, '#808080')  # Return grey for unknown colors

@st.cache_data()
def calculate_tom_distribution(tom_array, module_colors=None, selected_modules=None):
    """Calculate TOM distribution data"""
    if selected_modules and module_colors is not None:
        # Get indices for selected modules
        selected_indices = [i for i, color in enumerate(module_colors) 
                          if color in selected_modules]
        # Get submatrix for selected modules
        sub_tom = tom_array[np.ix_(selected_indices, selected_indices)]
        # Get upper triangle values
        upper_tri = sub_tom[np.triu_indices_from(sub_tom, k=1)]
    else:
        upper_tri = tom_array[np.triu_indices_from(tom_array, k=1)]
    
    # Calculate statistics
    stats = {
        "values": upper_tri[upper_tri > 0],
        "percentiles": {
            "90th": np.percentile(upper_tri, 90),
            "95th": np.percentile(upper_tri, 95),
            "99th": np.percentile(upper_tri, 99)
        },
        "mean": np.mean(upper_tri)
    }
    return stats

def plot_tom_distribution_from_stats(stats, selected_modules=None):
    """Plot TOM distribution from pre-calculated statistics"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot distribution
    sns.histplot(stats["values"], bins=50, ax=ax)
    ax.set_xlabel('TOM value')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of TOM values' + 
                (f' for modules: {", ".join(selected_modules)}' if selected_modules else ''))
    
    # Add vertical lines for percentiles
    colors = ['r', 'g', 'b']
    percentiles = ['90th', '95th', '99th']
    for p, c in zip(percentiles, colors):
        val = stats["percentiles"][p]
        ax.axvline(x=val, color=c, linestyle='--', 
                  label=f'{p} percentile: {val:.3f}')
    
    ax.legend()
    return fig

@st.cache_data()
def get_hub_genes(tom_array, module_colors=None, selected_modules=None, n_hubs=10):
    """Get hub genes based on connectivity"""
    if selected_modules and module_colors is not None:
        # Get indices for selected modules
        node_indices = [i for i, color in enumerate(module_colors) 
                       if color in selected_modules]
        sub_tom = tom_array[np.ix_(node_indices, node_indices)]
        connectivity = np.sum(sub_tom, axis=1)
        if n_hubs == 0:
            return []
        else:
            # Get top n hub genes
            hub_indices = np.argsort(connectivity)[-n_hubs:]
            # Map back to original indices
            return [node_indices[i] for i in hub_indices]
    else:
        connectivity = np.sum(tom_array, axis=1)
        return np.argsort(connectivity)[-n_hubs:]

def plot_network(tom_array, gene_names, module_colors=None, threshold=0.1, 
               selected_modules=None, n_hubs=10, highlight_nodes=None,
               minimum_component_size=20):
    """Plot network visualization with hub genes and highlighted nodes"""
    if tom_array is None:
        return None
    
    # Create graph
    G = nx.Graph()
    
    # Get hub genes before filtering nodes
    hub_indices = get_hub_genes(tom_array, module_colors, selected_modules, n_hubs)
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                        if color in selected_modules]
    else:
        nodes_to_keep = range(len(tom_array))
    
    # Add edges that meet the threshold with weights
    for i in nodes_to_keep:
        for j in nodes_to_keep:
            if i < j and tom_array[i,j] > threshold:
                # Use inverse of TOM value as weight (higher TOM = shorter distance)
                G.add_edge(i, j, weight=1/tom_array[i,j], tom_value=tom_array[i,j])
    
    # Process components
    components = list(nx.connected_components(G))
    if components:
        significant_components = [comp for comp in components 
                               if len(comp) >= minimum_component_size]
        
        if significant_components:
            largest_component = max(significant_components, key=len)
            G = G.subgraph(largest_component).copy()
            
            st.write(f"Original network size: {len(nodes_to_keep)} nodes")
            st.write(f"Largest component size: {len(largest_component)} nodes")
        else:
            st.warning(f"No components with size >= {minimum_component_size} nodes found.")
            return None
    
    # Create plot with white background
    fig, ax = plt.subplots(figsize=(15, 15), facecolor='white')
    ax.set_facecolor('white')
    
    # Calculate layout using TOM-based weights
    pos = nx.spring_layout(G, k=1/np.sqrt(len(G.nodes())), 
                          iterations=50, 
                          weight='weight',
                          seed=42)
    
    # Draw nodes
    nodes = list(G.nodes())
    if module_colors is not None:
        colors = [get_color(module_colors[n]) for n in nodes]
    else:
        colors = ['skyblue'] * len(nodes)

    # Node classification
    regular_nodes = []
    important_nodes = []
    regular_colors = []
    important_colors = []
    regular_sizes = []
    important_sizes = []
    important_edges = []

    # Size settings
    REGULAR_SIZE = 30     # Regular nodes
    HIGHLIGHT_SIZE = 45  # Highlighted nodes
    HUB_SIZE = 60       # Hub nodes



    # Classify nodes
    for node in nodes:
        if node in hub_indices:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HUB_SIZE)
            important_edges.append(EDGE_COLORS['hub'])
        elif highlight_nodes and node in highlight_nodes:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HIGHLIGHT_SIZE)
            important_edges.append(EDGE_COLORS['highlight'])
        else:
            regular_nodes.append(node)
            regular_colors.append(colors[nodes.index(node)])
            regular_sizes.append(REGULAR_SIZE)

    # Classify and draw edges
    regular_edge_list = []
    hub_edge_list = []
    highlight_edge_list = []

    # Also store edge widths
    regular_widths = []
    hub_widths = []
    highlight_widths = []
    
    for (u, v, data) in G.edges(data=True):
        tom_value = data['tom_value']
        edge_width = tom_value * 5  # Set edge width based on TOM value

        if u in hub_indices or v in hub_indices:
            hub_edge_list.append((u, v))
            hub_widths.append(edge_width)
        elif (highlight_nodes and 
             (u in highlight_nodes or v in highlight_nodes)):
            highlight_edge_list.append((u, v))
            highlight_widths.append(edge_width)
        else:
            regular_edge_list.append((u, v))
            regular_widths.append(edge_width)
   
    # Draw edges
    if regular_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=regular_edge_list,
                            width=regular_widths,
                            edge_color=[EDGE_COLORS['regular'][:3]] * len(regular_edge_list),  # RGB only
                            alpha=EDGE_COLORS['regular'][3])  # Set alpha separately

    if hub_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=hub_edge_list,
                            width=hub_widths,
                            edge_color=[EDGE_COLORS['hub'][:3]] * len(hub_edge_list),
                            alpha=EDGE_COLORS['hub'][3])

    if highlight_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=highlight_edge_list,
                            width=highlight_widths,
                            edge_color=[EDGE_COLORS['highlight'][:3]] * len(highlight_edge_list),
                            alpha=EDGE_COLORS['highlight'][3])



    # Draw regular nodes first
    nx.draw_networkx_nodes(G, pos,
                        nodelist=regular_nodes,
                        node_color=regular_colors,
                        node_size=regular_sizes,
                        edgecolors='none',  # Keep this as 'none'
                        linewidths=0)

    # Draw important nodes (hubs and highlighted) with border
    if important_nodes:
        # Set edgecolors for each node
        edge_colors = []
        for node in important_nodes:
            if node in hub_indices:
                edge_colors.append(EDGE_COLORS['hub'])
            else:  # highlight node
                edge_colors.append(EDGE_COLORS['highlight'])
                
        nx.draw_networkx_nodes(G, pos,
                           nodelist=important_nodes,
                           node_color=important_colors,
                           node_size=important_sizes,
                           edgecolors=edge_colors,  # Specify colors as a list
                           linewidths=2)
    # Add labels for important nodes
    texts = []
    for node in important_nodes:
        x, y = pos[node]
        texts.append(plt.text(x, y, gene_names[node],
                    bbox=dict(facecolor='white',
                           edgecolor='none',
                           alpha=0.7,
                           pad=0.5),
                    fontsize=10))

    # Adjust label positions
    adjust_text(texts,
               arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5),
               expand_points=(1.5, 1.5))
    
    # Title and hub genes info
    if hub_indices:
        connected_hubs = [i for i in hub_indices if i in nodes]
        if connected_hubs:
            hub_info = "\nHub genes:\n" + ", ".join([gene_names[i] for i in connected_hubs])
        else:
            hub_info = "\nNo connected hub genes"
    else:
        hub_info = ""
    
    plt.title(f'Network Visualization (threshold > {threshold:.3f})\n'
            f'Showing modules: {", ".join(selected_modules) if selected_modules else "all"}\n'
            f'{len(G.nodes())} nodes, {len(G.edges())} edges'
            f'{hub_info}')
    
    plt.axis('off')
    return fig


def plot_network_forceatlas2(tom_array, gene_names, module_colors=None, threshold=0.1, 
                             selected_modules=None, n_hubs=10, highlight_nodes=None,
                             minimum_component_size=20):
    """Plot network visualization using ForceAtlas2 layout"""
    if tom_array is None:
        return None
    
    # Create graph
    G = nx.Graph()
    
    # Get hub genes before filtering nodes
    hub_indices = get_hub_genes(tom_array, module_colors, selected_modules, n_hubs)
    
    # Filter nodes by module if specified
    if selected_modules is not None and module_colors is not None:
        nodes_to_keep = [i for i, color in enumerate(module_colors) 
                        if color in selected_modules]
    else:
        nodes_to_keep = range(len(tom_array))
    
    # Add edges that meet the threshold with weights
    for i in nodes_to_keep:
        for j in nodes_to_keep:
            if i < j and tom_array[i,j] > threshold:
                # In ForceAtlas2, larger weights represent stronger attraction, so use TOM value directly
                G.add_edge(i, j, weight=tom_array[i,j], tom_value=tom_array[i,j])
    
    # Process components
    components = list(nx.connected_components(G))
    if components:
        significant_components = [comp for comp in components 
                               if len(comp) >= minimum_component_size]
        
        if significant_components:
            largest_component = max(significant_components, key=len)
            G = G.subgraph(largest_component).copy()
            
            st.write(f"Original network size: {len(nodes_to_keep)} nodes")
            st.write(f"Largest component size: {len(largest_component)} nodes")
        else:
            st.warning(f"No components with size >= {minimum_component_size} nodes found.")
            return None
    
    # Create plot with white background
    fig, ax = plt.subplots(figsize=(15, 15), facecolor='white')
    ax.set_facecolor('white')
    
    # Calculate ForceAtlas2 layout - fa2 package only
    if FA2_AVAILABLE:
        # Convert NetworkX graph to fa2 format
        nodes = list(G.nodes())
        edges = list(G.edges(data=True))
        
        # Create adjacency matrix for fa2
        n_nodes = len(nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        # Create adjacency matrix with weights
        import numpy as np
        adj_matrix = np.zeros((n_nodes, n_nodes))
        for u, v, data in edges:
            i, j = node_to_idx[u], node_to_idx[v]
            weight = data.get('weight', 1.0)
            adj_matrix[i][j] = weight
            adj_matrix[j][i] = weight  # Symmetric for undirected graph
        
        # Initialize ForceAtlas2
        forceatlas2 = fa2_ForceAtlas2(
            outboundAttractionDistribution=True,
            linLogMode=False,
            adjustSizes=False,
            edgeWeightInfluence=1.0,
            jitterTolerance=1.0,
            barnesHutOptimize=True,
            barnesHutTheta=1.2,
            multiThreaded=False,
            scalingRatio=2.0,
            strongGravityMode=False,
            gravity=1.0,
            verbose=False
        )
        
        # Run ForceAtlas2 layout
        positions = forceatlas2.forceatlas2(adj_matrix, pos=None, iterations=100)
        
        # Convert back to NetworkX format
        pos = {nodes[i]: (positions[i][0], positions[i][1]) for i in range(len(nodes))}
        st.success("✅ Using ForceAtlas2 algorithm (fa2)")
            
    else:
        # fa2 package required
        st.error("❌ fa2 package is required for ForceAtlas2 layout")
        st.error("💡 Please install fa2 package and restart")
        return None
    
    # Draw nodes (same as regular plot_network function)
    nodes = list(G.nodes())
    if module_colors is not None:
        colors = [get_color(module_colors[n]) for n in nodes]
    else:
        colors = ['skyblue'] * len(nodes)

    # Node classification
    regular_nodes = []
    important_nodes = []
    regular_colors = []
    important_colors = []
    regular_sizes = []
    important_sizes = []
    important_edges = []

    # Size settings
    REGULAR_SIZE = 30
    HIGHLIGHT_SIZE = 45
    HUB_SIZE = 60

    # Categorize nodes
    for node in nodes:
        if node in hub_indices:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HUB_SIZE)
            important_edges.append(EDGE_COLORS['hub'])
        elif highlight_nodes and node in highlight_nodes:
            important_nodes.append(node)
            important_colors.append(colors[nodes.index(node)])
            important_sizes.append(HIGHLIGHT_SIZE)
            important_edges.append(EDGE_COLORS['highlight'])
        else:
            regular_nodes.append(node)
            regular_colors.append(colors[nodes.index(node)])
            regular_sizes.append(REGULAR_SIZE)

    # Draw edges with classification (same as regular plot)
    regular_edge_list = []
    hub_edge_list = []
    highlight_edge_list = []
    
    regular_widths = []
    hub_widths = []
    highlight_widths = []
    
    for (u, v, data) in G.edges(data=True):
        tom_value = data['tom_value']
        edge_width = tom_value * 5
        
        if u in hub_indices or v in hub_indices:
            hub_edge_list.append((u, v))
            hub_widths.append(edge_width)
        elif (highlight_nodes and 
             (u in highlight_nodes or v in highlight_nodes)):
            highlight_edge_list.append((u, v))
            highlight_widths.append(edge_width)
        else:
            regular_edge_list.append((u, v))
            regular_widths.append(edge_width)

    # Draw edges
    if regular_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=regular_edge_list,
                            width=regular_widths,
                            edge_color=[EDGE_COLORS['regular'][:3]] * len(regular_edge_list),
                            alpha=EDGE_COLORS['regular'][3])

    if hub_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=hub_edge_list,
                            width=hub_widths,
                            edge_color=[EDGE_COLORS['hub'][:3]] * len(hub_edge_list),
                            alpha=EDGE_COLORS['hub'][3])

    if highlight_edge_list:
        nx.draw_networkx_edges(G, pos,
                            edgelist=highlight_edge_list,
                            width=highlight_widths,
                            edge_color=[EDGE_COLORS['highlight'][:3]] * len(highlight_edge_list),
                            alpha=EDGE_COLORS['highlight'][3])

    # Draw regular nodes first
    nx.draw_networkx_nodes(G, pos,
                        nodelist=regular_nodes,
                        node_color=regular_colors,
                        node_size=regular_sizes,
                        edgecolors='none',
                        linewidths=0)

    # Draw important nodes with border
    if important_nodes:
        edge_colors = []
        for node in important_nodes:
            if node in hub_indices:
                edge_colors.append(EDGE_COLORS['hub'])
            else:
                edge_colors.append(EDGE_COLORS['highlight'])
                
        nx.draw_networkx_nodes(G, pos,
                           nodelist=important_nodes,
                           node_color=important_colors,
                           node_size=important_sizes,
                           edgecolors=edge_colors,
                           linewidths=2)

    # Add labels for important nodes
    texts = []
    for node in important_nodes:
        x, y = pos[node]
        texts.append(plt.text(x, y, gene_names[node],
                    bbox=dict(facecolor='white',
                           edgecolor='none',
                           alpha=0.7,
                           pad=0.5),
                    fontsize=10))

    # Adjust label positions
    if texts:  # Only adjust if there are labels
        adjust_text(texts,
                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5),
                   expand_points=(1.5, 1.5))
    
    # Title and info
    layout_info = "ForceAtlas2" if FA2_AVAILABLE else "Spring Layout (ForceAtlas2 approximation)"
    
    if hub_indices:
        connected_hubs = [i for i in hub_indices if i in nodes]
        if connected_hubs:
            hub_info = "\nHub genes:\n" + ", ".join([gene_names[i] for i in connected_hubs])
        else:
            hub_info = "\nNo connected hub genes"
    else:
        hub_info = ""
    
    plt.title(f'Network Visualization - {layout_info} (threshold > {threshold:.3f})\n'
            f'Showing modules: {", ".join(selected_modules) if selected_modules else "all"}\n'
            f'{len(G.nodes())} nodes, {len(G.edges())} edges'
            f'{hub_info}')
    
    plt.axis('off')
    return fig


def main():
    st.title('WGCNA Network Visualization')
    st.markdown("#### Upload WGCNA object ---.p file")
    uploaded_file = st.file_uploader("Upload WGCNA object SCENIC---.p file", type=['p'], label_visibility = 'collapsed')
    
    if uploaded_file is not None:
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                temp_path = Path(tmp_dir) / "temp.p"
                with open(temp_path, 'wb') as f:
                    f.write(uploaded_file.getvalue())
                
                with open(temp_path, 'rb') as f:
                    pywgcna_obj = pickle.load(f)
            
            if hasattr(pywgcna_obj, 'TOM'):
                st.success("File loaded successfully!")
                
                # Get TOM and gene names
                if isinstance(pywgcna_obj.TOM, pd.DataFrame):
                    tom_array = pywgcna_obj.TOM.values
                    gene_names = pywgcna_obj.TOM.index.tolist()
                else:
                    tom_array = pywgcna_obj.TOM
                    # Get gene names from datExpr.var.index
                    gene_names = pywgcna_obj.datExpr.var.index.tolist()
                
                # Get module colors
                module_colors = None
                if hasattr(pywgcna_obj, 'datExpr'):
                    if hasattr(pywgcna_obj.datExpr, 'var'):
                        if 'moduleColors' in pywgcna_obj.datExpr.var:
                            module_colors = pywgcna_obj.datExpr.var['moduleColors'].values
                            # Print debug information
                            st.write("Module colors found:")
                            st.write(pd.Series(module_colors).value_counts())


                # Module selection
                if module_colors is not None:
                    unique_modules = sorted(set(module_colors))
                    st.subheader("Module Selection")
                    show_all = st.checkbox("Show all modules", value=False)
                    if not show_all:
                        selected_modules = st.multiselect(
                            "Select modules",
                            unique_modules,
                            default=[unique_modules[0]] if unique_modules else None
                        )
                    else:
                        selected_modules = unique_modules


                # Calculate TOM Distribution and Statistics based on selected modules
                # Calculation part (cached)
                tom_stats = calculate_tom_distribution(tom_array, module_colors,
                                                    selected_modules if not show_all else None)
                
                # TOM Distribution
                st.header("TOM Value Distribution")
                fig_dist = plot_tom_distribution_from_stats(tom_stats, 
                                                          selected_modules if not show_all else None)
                st.pyplot(fig_dist)
                
                # TOM Statistics
                st.subheader("TOM Matrix Statistics")
                stats_display = {
                    "Total nodes": tom_array.shape[0],
                    "Mean TOM value": f"{tom_stats['mean']:.4f}",
                    "90th percentile": f"{tom_stats['percentiles']['90th']:.4f}",
                    "95th percentile": f"{tom_stats['percentiles']['95th']:.4f}",
                    "99th percentile": f"{tom_stats['percentiles']['99th']:.4f}"
                }
                st.write(stats_display)
                

                                  # Hub genes and node selection

                # Display only genes from selected modules
                if selected_modules and not show_all:
                    # Get gene indices for selected modules
                    selected_indices = [i for i, color in enumerate(module_colors)
                                      if color in selected_modules]
                    # Create list of available gene names
                    available_genes = [gene_names[i] for i in selected_indices]
                else:
                    # Display all genes when all modules are selected
                    available_genes = gene_names


                # Settings form
                with st.form("network_settings"):
                    
                    if selected_modules and not show_all:
                        # Get TOM submatrix for selected modules
                        selected_indices = [i for i, color in enumerate(module_colors)
                                          if color in selected_modules]
                        sub_tom = tom_array[np.ix_(selected_indices, selected_indices)]

                        # Set threshold based on selected module data
                        threshold = st.number_input(
                            "TOM similarity threshold",
                            min_value=0.0000,
                            max_value=1.0000,
                            value=float(tom_stats['percentiles']['90th']),  # 90th percentile of selected modules
                            format="%.4f",
                            step=0.0100
                        )
                    else:
                        # Set threshold based on overall data
                        threshold = st.number_input(
                            "TOM similarity threshold",
                            min_value=0.0000,
                            max_value=1.0000,
                            value=float(tom_stats['percentiles']['90th']),
                            format="%.4f",
                            step=0.0100
                        )




                    st.subheader("Node Highlighting")
                    n_hubs = st.number_input("Number of hub genes to show", 
                                       min_value=0, max_value=50, value=10)

                    # Gene selection for highlighting
                    if module_colors is not None:
                        # Display only genes from selected modules
                        if selected_modules and not show_all:
                            selected_indices = [i for i, color in enumerate(module_colors)
                                              if color in selected_modules]
                            available_genes = [gene_names[i] for i in selected_indices]
                        else:
                            available_genes = gene_names
                        
                        selected_genes = st.multiselect(
                            "Select genes to highlight",
                            available_genes,
                            key="highlight_genes"
                        )
                        highlight_indices = [gene_names.index(gene) for gene in selected_genes]
                    else:
                        highlight_indices = None

                                                                # Visualization type selection
                    vis_type = st.selectbox(
                        "Select Network Visualization Type",
                        ["Force-Directed", "ForceAtlas2", "Interactive", "Interactive ForceAtlas2", "Circular Layout", "Hive Plot"],
                        key="vis_type_select",index=2
                    )
                    if not FA2_AVAILABLE and vis_type == "ForceAtlas2":
                        st.error("❌ fa2 package is required for ForceAtlas2 layout")
                        st.error("💡 Please install fa2 package and restart")
                    if not FA2_AVAILABLE and vis_type == "Interactive ForceAtlas2":
                        st.error("❌ fa2 package is required for Interactive ForceAtlas2 layout")
                        st.error("💡 Please install fa2 package and restart")
                    if vis_type == "Interactive ForceAtlas2" and FA2_AVAILABLE:
                        st.info("🔗 Interactive ForceAtlas2 with hover tooltips and SVG rendering")
                    if vis_type == "Hive Plot":
                        st.info("📊 Hive Plot organizes nodes into 3 axes based on degree centrality")
                        st.warning("⏰ Hive Plot can be slow for large networks")

                    submitted = st.form_submit_button("Update Network")


                if submitted:
                    st.header("Network Visualization")

                    # Generate plot (cached)
                    if vis_type == "Interactive" or vis_type == "Interactive ForceAtlas2":
                        html_content, fig_static = generate_network_plots(
                            tom_array, gene_names, module_colors, threshold,
                            selected_modules, n_hubs, highlight_indices,
                            minimum_component_size=20, plot_type=vis_type
                        )
                        
                        if html_content and fig_static:
                            _render_pyvis_inline(html_content, height=800, width=800)
                            
                            download_container = st.container()
                            with download_container:
                                st.download_button(
                                    "Download Interactive HTML",
                                    html_content,
                                    "interactive_network.html",
                                    "text/html"
                                )
                                
                                col1, col2 = st.columns(2)
                                # Save as PDF
                                pdf = io.BytesIO()
                                fig_static.savefig(pdf, format='pdf', bbox_inches='tight')
                                col1.download_button(
                                    "Download PDF",
                                    pdf.getvalue(),
                                    "network.pdf",
                                    "application/pdf"
                                )
                                
                                # Save as PNG
                                png = io.BytesIO()
                                fig_static.savefig(png, format='png', dpi=300, bbox_inches='tight')
                                col2.download_button(
                                    "Download PNG",
                                    png.getvalue(),
                                    "network.png",
                                    "image/png"
                                )


                    else:  # Other plot types
                        fig = generate_network_plots(
                            tom_array, gene_names, module_colors, threshold,
                            selected_modules, n_hubs, highlight_indices,
                            minimum_component_size=20, plot_type=vis_type
                        )
                        
                        if fig:
                            st.pyplot(fig)
                            col1, col2 = st.columns(2)
                            
                            # Save as PDF
                            pdf = io.BytesIO()
                            fig.savefig(pdf, format='pdf', bbox_inches='tight')
                            col1.download_button(
                                "Download PDF",
                                pdf.getvalue(),
                                f"{vis_type.lower().replace(' ', '_')}_network.pdf",
                                "application/pdf"
                            )
                            
                            # Save as PNG
                            png = io.BytesIO()
                            fig.savefig(png, format='png', dpi=300, bbox_inches='tight')
                            col2.download_button(
                                "Download PNG",
                                png.getvalue(),
                                f"{vis_type.lower().replace(' ', '_')}_network.png",
                                "image/png"
                            )


      
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            import traceback
            st.write("Error traceback:", traceback.format_exc())


if __name__ == "__main__":
    main()
