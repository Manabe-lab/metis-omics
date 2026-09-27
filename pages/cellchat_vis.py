import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from networkx.algorithms.centrality import current_flow_betweenness_centrality, current_flow_closeness_centrality
from matplotlib.lines import Line2D
import scanpy as sc
import re
import matplotlib.cm as cm
import matplotlib.gridspec as gridspec

def netAnalysis_signalingRole_scatter(
    net,
    signaling=None,
    color_use=None,
    slot_name="netP",
    group=None,
    weight_MinMax=None,
    dot_size=(2, 6),
    point_shape=('o', 's', '^', 'D', 'v', '<', '>', 'p', 'X'),
    label_size=3,
    dot_alpha=0.6,
    x_measure="outdeg",
    y_measure="indeg",
    xlabel="Outgoing interaction strength",
    ylabel="Incoming interaction strength",
    title=None,
    font_size=10,
    font_size_title=10,
    do_label=True,
    show_legend=True,
    show_axes=True,
    width=8,
    height=5,
    xlim=None,
    ylim=None,
    use_count=False,
    sources_use=None,
    targets_use=None,
    sorted_order=None
):
    """
    2D visualization of dominant senders (sources) and receivers (targets)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D
    import traceback
    
    # Transform function for simplification
    def transform_size(size):
        return size**2 * 10
    
    try:
        # Check that centrality info exists
        if slot_name not in net or 'centr' not in net[slot_name]:
            raise ValueError("Please run netAnalysis_computeCentrality to compute network centrality scores")
        
        centr = net[slot_name]['centr']
        
        # Get cell types
        if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 0:
            all_cell_types = net['net']['dimnames'][0]
        else:
            raise ValueError("Cell type information not found in network data")
        
        # Apply filtering if specified - for signaling role, show selected cells in full analysis
        if sources_use is not None or targets_use is not None:
            if sources_use is not None and targets_use is not None:
                # Keep union of sources and targets
                filtered_cells = list(set(sources_use) | set(targets_use))
            elif sources_use is not None:
                # Keep only sources
                filtered_cells = sources_use
            elif targets_use is not None:
                # Keep only targets
                filtered_cells = targets_use
            else:
                filtered_cells = all_cell_types
            
            # Filter to existing cells only
            cell_types = [ct for ct in all_cell_types if ct in filtered_cells]
        else:
            cell_types = all_cell_types
        
        n_cells = len(cell_types)
        
        # Create mapping from original indices to filtered indices
        cell_type_indices = {ct: i for i, ct in enumerate(all_cell_types)}
        filtered_indices = [cell_type_indices[ct] for ct in cell_types]
        
        # Get centrality values - initialize with all cells first
        n_all_cells = len(all_cell_types)
        outgoing_cells_all = np.zeros(n_all_cells)
        incoming_cells_all = np.zeros(n_all_cells)
        
        # Aggregate mode
        if signaling is None:
            print("Signaling role analysis on the aggregated cell-cell communication network")
            if isinstance(centr, dict) and "aggregate" in centr:
                outgoing_cells_all = np.array(centr["aggregate"][x_measure])
                incoming_cells_all = np.array(centr["aggregate"][y_measure])
            else:
                for path_idx in centr:
                    if x_measure in centr[path_idx] and y_measure in centr[path_idx]:
                        try:
                            out_vals = np.array(centr[path_idx][x_measure])
                            in_vals = np.array(centr[path_idx][y_measure])
                            # Handle length mismatch
                            if len(out_vals) == n_all_cells:
                                outgoing_cells_all += out_vals
                            else:
                                print(f"Warning: Pathway {path_idx} has {len(out_vals)} cells, expected {n_all_cells}")
                            if len(in_vals) == n_all_cells:
                                incoming_cells_all += in_vals
                        except Exception as e:
                            print(f"Error processing pathway {path_idx}: {e}")
            
            # Extract only filtered cells
            outgoing_cells = outgoing_cells_all[filtered_indices]
            incoming_cells = incoming_cells_all[filtered_indices]
        
        # Specific pathway mode
        else:
            print(f"Signaling role analysis on pathway: {signaling}")
            
            # Convert string to array
            if isinstance(signaling, str):
                signaling = [signaling]
            
            # Get pathway info
            if 'pathways' in net[slot_name]:
                pathways = net[slot_name]['pathways']
                if isinstance(pathways, np.ndarray):
                    pathways = pathways.tolist()
                
                # Search for matching pathways
                valid_pathways = []
                for s in signaling:
                    if s in pathways:
                        valid_pathways.append(s)
                
                if valid_pathways:
                    print(f"Found valid pathways: {valid_pathways}")
                    
                    # Aggregate centrality per pathway
                    for path in valid_pathways:
                        path_idx = pathways.index(path)
                        print(f"Processing pathway: {path} (index: {path_idx})")
                        
                        # Access centrality values (dict format)
                        if isinstance(centr, dict):
                            for key in centr:
                                if (str(key) == str(path) or 
                                    key == path or 
                                    (isinstance(key, int) and key == path_idx)):
                                    print(f"Found centrality for key: {key}")
                                    if x_measure in centr[key] and y_measure in centr[key]:
                                        # Filter centrality values to selected cells only
                                        full_outgoing = np.array(centr[key][x_measure])
                                        full_incoming = np.array(centr[key][y_measure])
                                        
                                        # Initialize values for all cells
                                        temp_outgoing = np.zeros(n_all_cells)
                                        temp_incoming = np.zeros(n_all_cells)
                                        
                                        # Set values
                                        if len(full_outgoing) == n_all_cells:
                                            temp_outgoing = full_outgoing
                                        else:
                                            print(f"Warning: Pathway {key} has {len(full_outgoing)} cells, expected {n_all_cells}")
                                        
                                        if len(full_incoming) == n_all_cells:
                                            temp_incoming = full_incoming
                                        
                                        # Add only filtered cells
                                        outgoing_cells_all[filtered_indices] += temp_outgoing[filtered_indices]
                                        incoming_cells_all[filtered_indices] += temp_incoming[filtered_indices]
                        
                        # Access centrality values (list format)
                        elif path_idx < len(centr):
                            if isinstance(centr[path_idx], dict):
                                if x_measure in centr[path_idx] and y_measure in centr[path_idx]:
                                    # Filter centrality values to selected cells only
                                    full_outgoing = np.array(centr[path_idx][x_measure])
                                    full_incoming = np.array(centr[path_idx][y_measure])
                                    
                                    # Array length check and filtering
                                    if len(full_outgoing) == n_all_cells:
                                        outgoing_cells += full_outgoing[filtered_indices]
                                    elif len(full_outgoing) == len(filtered_indices):
                                        outgoing_cells += full_outgoing
                                    else:
                                        print(f"Warning: Outgoing array length {len(full_outgoing)} doesn't match expected {n_all_cells} or {len(filtered_indices)}")
                                    
                                    if len(full_incoming) == n_all_cells:
                                        incoming_cells += full_incoming[filtered_indices]
                                    elif len(full_incoming) == len(filtered_indices):
                                        incoming_cells += full_incoming
                                    else:
                                        print(f"Warning: Incoming array length {len(full_incoming)} doesn't match expected {n_all_cells} or {len(filtered_indices)}")
                else:
                    print(f"Warning: No valid pathways found for: {signaling}")
                    # Add some value to avoid an empty plot
                    # Scan all centrality entries and use whatever is found
                    if isinstance(centr, dict):
                        for key in centr:
                            if x_measure in centr[key] and y_measure in centr[key]:
                                full_outgoing = np.array(centr[key][x_measure])
                                full_incoming = np.array(centr[key][y_measure])
                                
                                # Array length check and filtering (for fallback)
                                if len(full_outgoing) == n_all_cells:
                                    outgoing_cells += full_outgoing[filtered_indices] * 0.0001
                                elif len(full_outgoing) == len(filtered_indices):
                                    outgoing_cells += full_outgoing * 0.0001
                                
                                if len(full_incoming) == n_all_cells:
                                    incoming_cells += full_incoming[filtered_indices] * 0.0001
                                elif len(full_incoming) == len(filtered_indices):
                                    incoming_cells += full_incoming * 0.0001
            
            # When pathway is specified directly
            else:
                for path in signaling:
                    if path in centr:
                        if x_measure in centr[path] and y_measure in centr[path]:
                            full_outgoing = np.array(centr[path][x_measure])
                            full_incoming = np.array(centr[path][y_measure])
                            
                            # Array length check and filtering (for direct pathway specification)
                            if len(full_outgoing) == n_all_cells:
                                outgoing_cells += full_outgoing[filtered_indices]
                            elif len(full_outgoing) == len(filtered_indices):
                                outgoing_cells += full_outgoing
                            else:
                                print(f"Warning: Path {path} outgoing array length {len(full_outgoing)} doesn't match expected {n_all_cells} or {len(filtered_indices)}")
                            
                            if len(full_incoming) == n_all_cells:
                                incoming_cells += full_incoming[filtered_indices]
                            elif len(full_incoming) == len(filtered_indices):
                                incoming_cells += full_incoming
                            else:
                                print(f"Warning: Path {path} incoming array length {len(full_incoming)} doesn't match expected {n_all_cells} or {len(filtered_indices)}")
        
        # Calculate number of links
        if use_count:
            if 'network' in net and 'count_matrix' in net['network']:
                count_matrix = net['network']['count_matrix']
            elif 'net' in net and 'count' in net['net']:
                count_matrix = net['net']['count']
            else:
                prob = net['net']['prob']
                count_matrix = np.sum(prob, axis=2) > 0
        else:
            prob = net['net']['prob']
            count_matrix = np.sum(prob, axis=2) > 0
        
        # Convert to numpy array if DataFrame
        if hasattr(count_matrix, 'values'):
            count_matrix = count_matrix.values

        num_link = np.zeros(n_cells)
        for i, cell_idx in enumerate(filtered_indices):
            num_link[i] = np.sum(count_matrix[cell_idx, :]) + np.sum(count_matrix[:, cell_idx]) - count_matrix[cell_idx, cell_idx]
        
        # Create data frame
        df = pd.DataFrame({
            'x': outgoing_cells,
            'y': incoming_cells,
            'labels': cell_types,
            'Count': num_link
        })
        
        # Apply sorted_order if provided
        if sorted_order is not None:
            # Get valid cell types from sorted_order (those that are in the data)
            valid_sorted = [cell for cell in sorted_order if cell in df['labels'].values]
            
            # Get remaining cells (those not in sorted_order)
            remaining_cells = [cell for cell in df['labels'].values if cell not in valid_sorted]
            
            # Create new order combining valid_sorted and remaining_cells
            new_order = valid_sorted + remaining_cells
            
            # Reorder dataframe to match sorted_order
            df['sort_key'] = df['labels'].map({cell: i for i, cell in enumerate(new_order)})
            df = df.sort_values('sort_key').drop('sort_key', axis=1).reset_index(drop=True)
            
            # Update cell_types to match the new order
            cell_types = new_order
        
        print(f"Data ranges - X: {min(outgoing_cells)}-{max(outgoing_cells)}, Y: {min(incoming_cells)}-{max(incoming_cells)}")
        
        # Add group information
        if group is not None:
            if isinstance(group, dict):
                df['Group'] = df['labels'].map(lambda x: group.get(x, "Others"))
            else:
                df['Group'] = group
        
        # Set up color mapping
        if color_use is None:
            cmap = plt.cm.tab10
            node_colors = [cmap(i % 10) for i in range(n_cells)]
            color_map_dict = {ct: node_colors[i] for i, ct in enumerate(cell_types)}
        elif isinstance(color_use, str):
            try:
                cmap = plt.cm.get_cmap(color_use)
                node_colors = [cmap(i / max(1, n_cells - 1)) for i in range(n_cells)]
                color_map_dict = {ct: node_colors[i] for i, ct in enumerate(cell_types)}
            except:
                cmap = plt.cm.tab10
                node_colors = [cmap(i % 10) for i in range(n_cells)]
                color_map_dict = {ct: node_colors[i] for i, ct in enumerate(cell_types)}
        elif isinstance(color_use, dict):
            color_map_dict = color_use
        else:
            color_map_dict = {ct: color_use[i % len(color_use)] for i, ct in enumerate(cell_types)}
        
        # Marker settings (when group info is present)
        marker_dict = {}
        if group is not None:
            unique_groups = sorted(df['Group'].unique())
            marker_dict = {g: point_shape[i % len(point_shape)] for i, g in enumerate(unique_groups)}
        
        # Normalize dot size
        sizes = df['Count'].values.astype(float)
        if weight_MinMax is not None:
            min_w, max_w = weight_MinMax
            sizes = np.clip(sizes, min_w, max_w)
        size_min, size_max = np.min(sizes), np.max(sizes)
        if size_max > size_min:
            sizes_norm = (sizes - size_min) / (size_max - size_min)
        else:
            sizes_norm = np.ones_like(sizes) * 0.5
            
        dot_size_min, dot_size_max = dot_size
        sizes_plot = dot_size_min + (dot_size_max - dot_size_min) * sizes_norm
        
        # Adjust data for single-signaling mode (if needed)
        if signaling is not None:
            # Case where axis range needs adjusting to align the center position
            # Adjust when outgoing_cells and incoming_cells have very small values
            
            # Get the smallest non-zero value
            nonzero_x = outgoing_cells[outgoing_cells > 0]
            nonzero_y = incoming_cells[incoming_cells > 0]
            
            if len(nonzero_x) > 0 and len(nonzero_y) > 0:
                min_nonzero_x = np.min(nonzero_x)
                min_nonzero_y = np.min(nonzero_y)
                
                # Scale when values are extremely small (e.g. below 10^-7)
                if max(outgoing_cells) < 1e-7 or max(incoming_cells) < 1e-7:
                    scale_factor = 1e5
                    outgoing_cells = outgoing_cells * scale_factor
                    incoming_cells = incoming_cells * scale_factor
                    df['x'] = outgoing_cells
                    df['y'] = incoming_cells
                    
                    print(f"Applied scaling factor {scale_factor} to pathway data")
                    print(f"New data ranges - X: {min(outgoing_cells)}-{max(outgoing_cells)}, Y: {min(incoming_cells)}-{max(incoming_cells)}")
        
        # Switch to a single-plot layout (no GridSpec)
        fig, ax = plt.subplots(figsize=(width, height))
        
        # Plot the scatter plot
        if group is not None:
            for g in df['Group'].unique():
                group_df = df[df['Group'] == g]
                for idx in group_df.index:
                    row = group_df.loc[idx]
                    marker = marker_dict.get(g, 'o')
                    color = color_map_dict.get(row['labels'], 'gray')
                    ax.scatter(
                        row['x'], row['y'],
                        s=sizes_plot[idx] ** 2 * 10,
                        c=[color],
                        marker=marker,
                        alpha=dot_alpha,
                        edgecolor='black',
                        linewidth=0.5
                    )
        else:
            for idx, row in df.iterrows():
                color = color_map_dict.get(row['labels'], 'gray')
                ax.scatter(
                    row['x'], row['y'],
                    s=transform_size(sizes_plot[idx]),
                    c=[color],
                    marker='o',
                    alpha=dot_alpha,
                    edgecolor='black',
                    linewidth=0.5
                )
        
        # Labels (cell names in black, placed slightly above)
        if do_label:
            for idx, row in df.iterrows():
                # Adjust label position in single-signaling mode
                y_offset = 0.4
                if signaling is not None and max(incoming_cells) < 0.2:  # for small-value ranges
                    y_offset = max(incoming_cells) * 0.02  # smaller offset
                
                ax.text(
                    row['x'], row['y'] + y_offset,  # offset adjustment
                    row['labels'],
                    fontsize=label_size,
                    ha='center', va='bottom',
                    color='black',
                    fontweight='bold',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0)
                )
        
        # Set title and axis labels
        if title:
            # Place the title above the plot (increase the margin)
            plt.subplots_adjust(top=0.85)  # reserve margin for the title
            ax.set_title(title, fontsize=font_size_title, pad=20)
        
        ax.set_xlabel(xlabel, fontsize=font_size)
        ax.set_ylabel(ylabel, fontsize=font_size)
        
        # Set axis ranges
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
            
        # Auto-adjust axis range in single-signaling mode
        if signaling is not None:
            # Set an appropriate margin between 0 and the max value
            x_max = max(outgoing_cells)
            y_max = max(incoming_cells)
            
            # Also account for the min value if it's well above 0
            x_min = min(outgoing_cells)
            y_min = min(incoming_cells)
            
            # Compute margin (5% of the data range)
            x_margin = (x_max - x_min) * 0.05
            y_margin = (y_max - y_min) * 0.05
            
            # Start from 0 if the min value is barely different from 0
            if x_min < 0.001:
                ax.set_xlim(-x_margin, x_max + x_margin)
            else:
                ax.set_xlim(x_min - x_margin, x_max + x_margin)
                
            if y_min < 0.001:
                ax.set_ylim(-y_margin, y_max + y_margin)
            else:
                ax.set_ylim(y_min - y_margin, y_max + y_margin)
        
        # Grid and style
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Create and place the legend
        if show_legend:
            # Cell-type legend elements
            cell_legend_elements = []
            for ct in cell_types:
                color = color_map_dict.get(ct, 'gray')
                cell_legend_elements.append(
                    Line2D([0], [0], marker='o', color='w', label=ct,
                         markerfacecolor=color, markersize=8, alpha=dot_alpha)
                )
            
            # Group legend elements
            if group is not None:
                for g in sorted(marker_dict.keys()):
                    marker = marker_dict.get(g, 'o')
                    cell_legend_elements.append(
                        Line2D([0], [0], marker=marker, color='w', label=f"Group: {g}",
                              markerfacecolor='gray', markersize=8)
                    )
            
            # Size legend elements
            size_legend_elements = []
            if size_max > size_min:
                min_count = df['Count'].min()
                max_count = df['Count'].max()
                mid_count = (min_count + max_count) / 2
                
                # Compute sizes for the legend
                min_size = dot_size_min
                mid_size = (dot_size_min + dot_size_max)/2
                max_size = dot_size_max
                
                # Create size legend elements
                for count, size in zip([min_count, mid_count, max_count], [min_size, mid_size, max_size]):
                    adjusted_size = np.sqrt(transform_size(size))
                    size_legend_elements.append(
                        Line2D([0], [0], marker='o', color='w', label=f"Count: {count:.1f}",
                              markerfacecolor='gray', markersize=adjusted_size, alpha=0.7)
                    )
            
            # Place the cell-type legend to the right of the plot
            if len(cell_legend_elements) > 0:
                first_legend = ax.legend(
                    handles=cell_legend_elements,
                    loc='center left',
                    bbox_to_anchor=(1.05, 0.5),
                    fontsize=font_size-1,
                    title="Cell Types"
                )
                ax.add_artist(first_legend)
            
            # Place the size legend below the plot
            if len(size_legend_elements) > 0:
                second_legend = ax.legend(
                    handles=size_legend_elements,
                    loc='upper center',
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=len(size_legend_elements),
                    fontsize=font_size-1,
                    title="Circle Size",
                    frameon=True
                )
        
        # Adjust layout
        plt.tight_layout()

        # Add margin so the legend isn't cut off
        fig.subplots_adjust(right=0.75, bottom=0.2)  # added this line
        
        return fig
        
    except Exception as e:
        print(f"Error in netAnalysis_signalingRole_scatter: {str(e)}")
        print(traceback.format_exc())
        
        # Return a simple figure on error
        fig, ax = plt.subplots(figsize=(width, height))
        ax.text(0.5, 0.5, f"Error plotting data: {str(e)}", 
               ha='center', va='center', wrap=True)
        ax.axis('off')
        return fig


def compute_flow_betweenness(G):
    """
    Calculate flow betweenness centrality by calling R's sna::flowbet function directly via rpy2
    This function ensures precise matching with R's implementation of CellChat
    """
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        from rpy2.robjects import numpy2ri
        import numpy as np
        
        # Activate automatic conversion between R and NumPy arrays
        numpy2ri.activate()
        
        # Import the required R packages
        sna = importr('sna')
        
        # Build the adjacency matrix directly from the original graph (fixed part)
        adj_matrix = nx.to_numpy_array(G, weight='weight')
        
        # Create the R matrix
        r_adj_matrix = ro.r.matrix(adj_matrix, nrow=adj_matrix.shape[0], ncol=adj_matrix.shape[1])
        
        # Call sna::flowbet directly
        flowbet_result = sna.flowbet(r_adj_matrix)
        
        # Convert the result back to a Python dictionary
        flowbet_dict = {node: float(flowbet_result[i]) for i, node in enumerate(G.nodes())}
        
        return flowbet_dict
        
    except Exception as e:
        print(f"Error calling R's flowbet function: {str(e)}")
        traceback_info = traceback.format_exc()
        print(f"Traceback: {traceback_info}")
        
        # Improved fallback that attempts to match R's behavior better
        # Instead of using NetworkX's betweenness, we create zeros to be consistent with the info centrality fallback
        st.warning("R's flowbet error")
        return {node: 0.0 for node in G.nodes()}


def compute_information_centrality(G):
    """
    Calculate information centrality by calling R's sna::infocent function directly via rpy2
    This function ensures precise matching with R's implementation
    """
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
        from rpy2.robjects import numpy2ri
        import numpy as np
        import traceback
        
        # Activate automatic conversion between R and NumPy arrays
        numpy2ri.activate()
        
        # Import the required R packages
        sna = importr('sna')
        base = importr('base')

        # Build the adjacency matrix directly from the original graph (fixed part)
        adj_matrix = nx.to_numpy_array(G, weight='weight')
        
        # Create the R matrix
        r_adj_matrix = ro.r.matrix(adj_matrix, nrow=adj_matrix.shape[0], ncol=adj_matrix.shape[1])
        
        # Use the same parameters as R CellChat
        infocent_result = sna.infocent(r_adj_matrix, diag=True, rescale=True, cmode="lower")
        
        # Changed G_u to G (fixed part)
        infocent_dict = {node: float(infocent_result[i]) for i, node in enumerate(G.nodes())}
        
        return infocent_dict
            
    except Exception as e:
        print(f"Error calling R's infocent function: {str(e)}")
        traceback_info = traceback.format_exc()
        print(f"Traceback: {traceback_info}")
        
        # Fallback to zeros
        return {node: 0.0 for node in G.nodes()}

def netAnalysis_signalingRole_network(
    net, 
    signaling=None, 
    font_size=10, 
    width=10, 
    height=4, 
    color_heatmap="OrBr", 
    sorted_order=None,
    show_value=False,
    cmap_name="tab10",
    hide_color_bar=False,
    color_use=None  # newly added parameter
):
    """
    Function to visualize signaling network role analysis as a heatmap
    
    Parameters
    ----------
    net : dict
        Network object.
    signaling : str, optional
        Signaling pathway name. Aggregate mode if None.
    font_size : int, optional
        Font size for labels, etc.
    width : int, optional
        Plot width (in inches)
    height : int, optional
        Plot height (in inches)
    color_heatmap : str, optional
        Heatmap color scheme
    sorted_order : list, optional
        List specifying the display order of cells
    show_value : bool, optional
        Whether to display values on the heatmap
    cmap_name : str, optional
        Colormap name
    hide_color_bar : bool, optional
        Whether to hide the top cell-type color bar
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object with the rendered heatmap
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import matplotlib.gridspec as gridspec
    from scipy.cluster.hierarchy import linkage, leaves_list
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    import matplotlib.patches as patches
    
    # --- 1. Determine aggregate mode vs. per-pathway mode ---
    if signaling == "Aggregate":
        if 'net' not in net or 'centr' not in net['net']:
            raise ValueError("Aggregate network centrality data not found.")
        centrality = net['net']['centr']
        title_prefix = "Aggregated "
        
        # Get the adjacency matrix for aggregate mode
        adj = np.array(net['net']['prob'])
        if adj.ndim == 3:
            adj = np.sum(adj, axis=2)
    else:
        if 'netP' not in net:
            raise ValueError("Network object must contain 'netP' data for pathway analysis")
        if 'pathways' not in net['netP']:
            raise ValueError("Pathways not found in network object")
        
        pathways = net['netP']['pathways']
        if isinstance(pathways, np.ndarray):
            pathways = pathways.tolist()
            
        if signaling not in pathways:
            raise ValueError(f"Pathway '{signaling}' not found in the dataset")
            
        pathway_idx = pathways.index(signaling)
        
        if 'centr' not in net['netP']:
            raise ValueError("Centrality data not found in network object")
            
        centrality = net['netP']['centr'][pathway_idx]
        title_prefix = f"{signaling} "
        
        # Get the adjacency matrix for per-pathway mode
        adj_all = np.array(net['netP']['prob'])
        if adj_all.ndim == 3:
            adj = adj_all[:, :, pathway_idx]
        else:
            adj = adj_all
    
    # --- 2. Get cell type information ---
    if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 0:
        cell_types = list(net['net']['dimnames'][0])
    else:
        if 'outdeg' in centrality:
            cell_types = [f"Cell{i+1}" for i in range(len(centrality['outdeg']))]
        else:
            raise ValueError("Cannot determine cell types from network object")
    
    # --- 3. Get centrality metrics ---
    measures = ["outdeg", "indeg", "flowbet", "info"]
    measure_names = ["Sender", "Receiver", "Mediator", "Influencer"]
    
    # Pre-allocate the data array
    data_array = np.zeros((len(measure_names), len(cell_types)), dtype=float)
    
    # Insert centrality metrics into the array
    for i, m in enumerate(measures):
        if m in centrality and isinstance(centrality[m], (list, np.ndarray)):
            # Convert to numeric to guarantee float type
            data_array[i, :] = np.array([float(val) if val is not None else 0.0 
                                        for val in centrality[m]], dtype=float)
    
    # --- 4. Handle display order ---
    # Keep the original cell order
    original_cell_types = cell_types.copy()
    
    # Reorder if a display order is specified
    if sorted_order is not None:
        # Only use elements of sorted_order that actually exist in cell_types
        valid_sorted = [cell for cell in sorted_order if cell in cell_types]
        
        # Remaining cell types not included in sorted_order
        remaining_cells = [cell for cell in cell_types if cell not in valid_sorted]
        
        # Build the final display order
        display_cell_types = valid_sorted + remaining_cells
        
        # Build an index mapping
        original_indices = {cell: i for i, cell in enumerate(cell_types)}
        
        # Reorder the display data
        display_data = np.zeros_like(data_array)
        for i, cell in enumerate(display_cell_types):
            if cell in original_indices:
                orig_idx = original_indices[cell]
                display_data[:, i] = data_array[:, orig_idx]
    else:
        # Use the original data as-is when there is no reordering
        display_cell_types = cell_types
        display_data = data_array
    
    # --- 5. Normalize each row to 0-1 ---
    for i in range(display_data.shape[0]):
        max_val = np.max(display_data[i, :])
        if max_val > 0:
            display_data[i, :] = display_data[i, :] / max_val
    
    # --- 6. Build the heatmap ---
    fig = plt.figure(figsize=(width, height))
    
    # GridSpec setup - adjusted depending on whether a color bar is shown
    if hide_color_bar:
        # Simple grid layout when the color bar is hidden
        gs = gridspec.GridSpec(1, 2, width_ratios=[10, 1], wspace=0.05)
        ax_heatmap = plt.subplot(gs[0])
        cbar_ax = plt.subplot(gs[1])
    else:
        # Layout with a color bar
        gs = gridspec.GridSpec(2, 2, width_ratios=[10, 1], height_ratios=[1, 10],
                              wspace=0.05, hspace=0)  # set hspace to 0
        ax_heatmap = plt.subplot(gs[1, 0])
        cbar_ax = plt.subplot(gs[1, 1])
        ax_colors = plt.subplot(gs[0, 0])
    
    # Colormap setup
    if color_heatmap == "OrBr":
        colors = [(1, 1, 1), (0.996, 0.941, 0.851), (0.992, 0.8, 0.6), 
                 (0.992, 0.6, 0.4), (0.8, 0.4, 0.2), (0.6, 0.2, 0.1)]
        cmap = mcolors.LinearSegmentedColormap.from_list("custom_OrBr", colors)
    else:
        cmap = plt.get_cmap(color_heatmap)
    
    # Draw the heatmap
    im = ax_heatmap.imshow(display_data, cmap=cmap, aspect='auto', vmin=0, vmax=1)
 
    if show_value: 
        # Display values in each cell
        for i in range(display_data.shape[0]):
            for j in range(display_data.shape[1]):
                # Show 3 decimal places
                text = ax_heatmap.text(j, i, f"{display_data[i, j]:.3f}",
                                   ha="center", va="center", color="black",
                                   fontsize=font_size)
    
    # Set axis labels
    ax_heatmap.set_xticks(np.arange(len(display_cell_types)))
    ax_heatmap.set_yticks(np.arange(len(measure_names)))
    ax_heatmap.set_xticklabels(display_cell_types, rotation=90, fontsize=font_size)
    ax_heatmap.set_yticklabels(measure_names, fontsize=font_size)
    
    # Add borders to separate cells
    for edge, spine in ax_heatmap.spines.items():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.5)
    
    # Add the color bar
    cbar = plt.colorbar(im, cax=cbar_ax, shrink=0.5)
    cbar.set_label('Importance', fontsize=font_size)
    cbar.ax.tick_params(labelsize=font_size-2)
    
    # Add the cell-type color bar (unless the hide option is set)

    # Cell-type color bar section (fixed)
    if not hide_color_bar:
        # Assign colors
        if color_use is not None and isinstance(color_use, dict):
            # Use the provided color mapping
            original_colors = {}
            for cell in original_cell_types:
                original_colors[cell] = color_use.get(cell, (0.7, 0.7, 0.7, 1.0))
        else:
            # Generate from a colormap as before
            try:
                cmap = cm.get_cmap(cmap_name)
            except:
                cmap = cm.get_cmap('tab10')
            
            original_colors = {}
            for i, cell in enumerate(original_cell_types):
                idx = i % 20 if cmap.N > 20 else i % cmap.N
                color = cmap(idx / max(1, min(20, cmap.N) - 1))
                original_colors[cell] = color
        
        # Build the color list following the display order (each cell keeps its original color)
        cell_colors = []
        for cell in display_cell_types:
            if cell in original_colors:
                cell_colors.append(original_colors[cell])
            else:
                # Cell not in the original list (should not normally happen)
                cell_colors.append((0.7, 0.7, 0.7, 1.0))
            
        # Draw the color bar as an image (most precise way to render it without margins)
        color_array = np.array([cell_colors])
        ax_colors.imshow(color_array, aspect='auto', interpolation='nearest')
        ax_colors.set_xticks([])
        ax_colors.set_yticks([])
        ax_colors.axis('off')
    
    # Title
    plt.suptitle(f"{title_prefix}Signaling Role Analysis", fontsize=font_size+4, y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.9, bottom=0.1)
    
    return fig

# Python implementation of R's colorRamp3 function
def colorRamp3(breaks, colors, alpha=1.0):
    """
    Implements functionality equivalent to R's colorRamp3 function
    
    Parameters
    ----------
    breaks : list or np.ndarray
        List of values at which colors change
    colors : list
        List of colors corresponding to breaks
    alpha : float, optional
        Alpha/transparency (0.0-1.0)
    
    Returns
    -------
    function
        Function that takes a numeric value and returns a color
    """
    import numpy as np
    import matplotlib.colors as mcolors
    
    breaks = np.array(breaks)
    
    # Convert colors to RGBA format
    rgba_colors = []
    for color in colors:
        # If the color is already an RGBA tuple
        if isinstance(color, tuple) and len(color) in [3, 4]:
            if len(color) == 3:
                rgba_colors.append(color + (alpha,))
            else:
                rgba_colors.append(color)
        # If the color is a string
        else:
            rgba = mcolors.to_rgba(color, alpha=alpha)
            rgba_colors.append(rgba)
    
    # Function that returns a color
    def color_mapper(x):
        x = np.asarray(x)
        
        # For a scalar value
        if np.isscalar(x) or x.size == 1:
            if np.isnan(x):
                return (1, 1, 1, 0)  # make NaN transparent
                
            # Handle values below the min or above the max
            if x <= breaks[0]:
                return rgba_colors[0]
            elif x >= breaks[-1]:
                return rgba_colors[-1]
                
            # Find the appropriate interval
            for i in range(len(breaks) - 1):
                if breaks[i] <= x <= breaks[i + 1]:
                    # Linear interpolation
                    t = (x - breaks[i]) / (breaks[i + 1] - breaks[i])
                    r = rgba_colors[i][0] * (1 - t) + rgba_colors[i + 1][0] * t
                    g = rgba_colors[i][1] * (1 - t) + rgba_colors[i + 1][1] * t
                    b = rgba_colors[i][2] * (1 - t) + rgba_colors[i + 1][2] * t
                    a = rgba_colors[i][3] * (1 - t) + rgba_colors[i + 1][3] * t
                    return (r, g, b, a)
        
        # For arrays, process element-wise
        else:
            result = []
            for val in x.flatten():
                result.append(color_mapper(val))
            return np.array(result).reshape(x.shape + (4,))
    
    return color_mapper

def netVisual_circle_individual(
    net, 
    vertex_weight=None, 
    weight_scale=True, 
    edge_weight_max=8, 
    edge_width_max=6,
    arrow=True, 
    vertex_size_max=5, 
    ncols=4, 
    measure="weight",
    pathway_name=None,
    title_name=None,
    cmap_name="tab10",
    sorted_order=None,
    alpha_edge=0.6,
    color_use=None  # added mapping dict of cell names to colors
):
    """
    Draws a circle plot for each cell type as multiple subplots.
    Node colors are assigned via the color_use mapping or from cmap_name,
    and edges are drawn in a semi-transparent version of the source node's color.

    Parameters
    ----------
    net : dict or DataFrame or np.ndarray
        Interaction matrix or dict containing interaction matrices.
        For a dict, if 'net' key is present, it should contain either a 'weight' or 'count' key.
    vertex_weight : list or np.ndarray, optional
        Weights for each vertex/node (e.g., cell counts) used to scale node sizes.
    weight_scale : bool, optional
        Whether to scale edge width by weights (default: True).
    edge_weight_max : float, optional
        Maximum edge weight for scaling. If None, computed automatically.
    arrow : bool, optional
        Whether to add arrowheads to edges.
    vertex_size_max : float, optional
        Maximum vertex size.
    ncols : int, optional
        Number of columns in the subplot grid.
    measure : str, optional
        "weight" or "count". Determines which interaction matrix to use.
    pathway_name : str or list, optional
        A specific pathway name or a list of pathway names. Uses the aggregate network if None or "Aggregate".
    title_name : str or None
        Overall title for the entire figure (optional).
    cmap_name : str
        matplotlib colormap name (default "tab10").
    sorted_order : list or None
        Display order of cell types. If given, cell_types and the network matrix are reordered accordingly.
    alpha_edge : float, optional
        Edge transparency (default: 0.6).
    color_use : dict, optional
        Dict keyed by cell name with color values. If given, takes priority.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object containing individual circle plots.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import networkx as nx
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import math

    # Always treat pathway_name as a list
    if pathway_name is not None and not isinstance(pathway_name, list):
        pathway_name = [pathway_name]

    net_array = None
    cell_types = None

    # When a pathway is specified and it is not "Aggregate"
    if pathway_name is not None and pathway_name[0] != "Aggregate" and pathway_name[0] is not None:
        # Handling for multiple pathways
        if isinstance(net, dict) and 'netP' in net and 'pathways' in net['netP'] and 'prob' in net['netP']:
            pathways = net['netP']['pathways']
            if isinstance(pathways, np.ndarray):
                pathways = pathways.tolist()
            
            # Get pathway indices
            pathway_indices = []
            valid_pathways = []
            
            for p in pathway_name:
                try:
                    idx = pathways.index(p)
                    pathway_indices.append(idx)
                    valid_pathways.append(p)
                except ValueError:
                    print(f"Warning: Pathway '{p}' not found in dataset")
            
            if not pathway_indices:
                raise ValueError(f"None of the specified pathways were found.")
            
            # Aggregate probability matrices across multiple pathways
            prob_arrays = []
            for idx in pathway_indices:
                prob_arrays.append(net['netP']['prob'][:, :, idx])
            
            # Sum the probability matrices
            net_array = np.sum(prob_arrays, axis=0)
            
            # Get cell types
            if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                cell_types = net['net']['dimnames'][0]
            
            # Set title (if not specified)
            if title_name is None:
                if len(valid_pathways) == 1:
                    title_name = f"Cell-Cell Interaction: {valid_pathways[0]}"
                else:
                    if len(valid_pathways) <= 3:
                        title_name = f"Combined Pathways: {', '.join(valid_pathways)}"
                    else:
                        title_name = f"Combined {len(valid_pathways)} Pathways"

    # 1. If net is a dict, get the matrix corresponding to measure
    if net_array is None and isinstance(net, dict) and 'net' in net:
        if measure == "weight" and 'weight' in net['net']:
            net_array = net['net']['weight']
            if 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                cell_types = net['net']['dimnames'][0]
        elif measure == "count" and 'count' in net['net']:
            net_array = net['net']['count']
            if 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                cell_types = net['net']['dimnames'][0]

    if net_array is None and isinstance(net, dict) and 'network' in net:
        if measure == "weight" and 'strength_matrix' in net['network']:
            net_array = net['network']['strength_matrix']
            if hasattr(net_array, 'index'):
                cell_types = list(net_array.index)
        elif measure == "count" and 'count_matrix' in net['network']:
            net_array = net['network']['count_matrix']
            if hasattr(net_array, 'index'):
                cell_types = list(net_array.index)

    if net_array is None and isinstance(net, dict):
        if measure == "weight" and 'weight' in net:
            net_array = net['weight']
            if hasattr(net_array, 'index'):
                cell_types = list(net_array.index)
        elif measure == "count" and 'count' in net:
            net_array = net['count']
            if hasattr(net_array, 'index'):
                cell_types = list(net_array.index)

    if net_array is None and not isinstance(net, dict):
        net_array = net

    if net_array is None:
        raise ValueError("Network matrix data not found.")

    # 2. Auto-generate cell_types if undefined
    if cell_types is None:
        if hasattr(net_array, 'index'):  # for a DataFrame
            cell_types = list(net_array.index)
        else:
            cell_types = [f"Cell{i+1}" for i in range(net_array.shape[0])]

    if not isinstance(cell_types, list):
        cell_types = list(cell_types)

    # DataFrame → values
    if hasattr(net_array, 'values'):
        net_array = net_array.values

    net_array = np.array(net_array)

    # --- Apply reordering (sorted_order) if present ---
    if sorted_order is not None:
        reorder_idx = []
        for cell in sorted_order:
            if cell in cell_types:
                reorder_idx.append(cell_types.index(cell))
        if reorder_idx:
            cell_types = [cell_types[i] for i in reorder_idx]
            net_array = net_array[np.ix_(reorder_idx, reorder_idx)]

    n_cells = len(cell_types)

    # 3. Auto-compute edge_weight_max
    if edge_weight_max is None:
        edge_weight_max = np.max(net_array)
    
    # 4. Set node colors (generate base colors from cmap, override with color_use if given)
    node_colors_dict = {}
    try:
        cmap = cm.get_cmap(cmap_name)
    except Exception:
        cmap = cm.get_cmap('tab10')
    for i, cell in enumerate(cell_types):
        n_colors = min(cmap.N, 20) if hasattr(cmap, 'N') else 10
        node_colors_dict[cell] = cmap(i % n_colors / max(1, n_colors - 1))
    if color_use is not None and isinstance(color_use, dict):
        for cell, color in color_use.items():
            if cell in node_colors_dict:
                node_colors_dict[cell] = color
    
    # 5. Subplot layout
    nrows = int(np.ceil(n_cells / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
    if nrows * ncols == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    # 6. Draw each subplot
    for i, cell_type in enumerate(cell_types):
        if i < len(axes):
            # For each cell type, extract only row i
            individual_net = np.zeros_like(net_array)
            individual_net[i, :] = net_array[i, :]

            # Build the NetworkX graph
            G = nx.DiGraph()
            for j, ct in enumerate(cell_types):
                G.add_node(ct)
            for j, source in enumerate(cell_types):
                if j == i:  # row i only
                    for k, target in enumerate(cell_types):
                        w = individual_net[j, k]
                        if w > 0:
                            G.add_edge(source, target, weight=w)
            
            # Node placement: arranged clockwise starting at 12 o'clock
            pos = {}
            radius = 5.0
            for k, ct in enumerate(cell_types):
                angle = math.pi/2 - (2 * math.pi * k / n_cells)
                x = radius * math.cos(angle)
                y = radius * math.sin(angle)
                pos[ct] = (x, y)

            # Node size
            if vertex_weight is not None and len(vertex_weight) == len(cell_types):
                vw = np.array(vertex_weight)
                vmax = vw.max() if vw.max() > 0 else 1
                node_sizes = vw / vmax * vertex_size_max * 100 + 100
            else:
                node_sizes = [300] * n_cells

            # Build the node color list for the subplot
            node_colors_plot = []
            for ct in cell_types:
                if ct in node_colors_dict:
                    node_colors_plot.append(node_colors_dict[ct])
                else:
                    node_colors_plot.append((0.7, 0.7, 0.7, 1.0))
                    print(f"Warning: No color defined for cell type '{ct}', using default gray")

            # Draw nodes
            nx.draw_networkx_nodes(
                G, pos,
                node_color=node_colors_plot,
                node_size=node_sizes,
                alpha=0.9,
                ax=axes[i]
            )
            nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=axes[i])

            # Draw edges (semi-transparent version of the source node's color)
            edges = list(G.edges(data=True))
            edge_colors = []
            widths = []
            for (u, v, data) in edges:
                w = data['weight']
                if weight_scale and edge_weight_max > 0:
                    w_scaled = 0.3 + (w / edge_weight_max) * edge_width_max
                else:
                    w_scaled = 0.3 + edge_width_max * w
                widths.append(w_scaled)

                # Make the color of source node u (from color_use or cmap) semi-transparent
                if u in node_colors_dict:
                    c = node_colors_dict[u]
                else:
                    c = (0.7, 0.7, 0.7, 1.0)
                if len(c) == 4:
                    edge_colors.append((c[0], c[1], c[2], alpha_edge))
                else:
                    c_rgba = mcolors.to_rgba(c)
                    edge_colors.append((c_rgba[0], c_rgba[1], c_rgba[2], alpha_edge))

            if edges:
                if arrow:
                    nx.draw_networkx_edges(
                        G, pos,
                        edgelist=edges,
                        width=widths,
                        edge_color=edge_colors,
                        arrows=True,
                        arrowstyle='-|>',
                        arrowsize=15,
                        connectionstyle='arc3,rad=0.1',
                        ax=axes[i]
                    )
                else:
                    nx.draw_networkx_edges(
                        G, pos,
                        edgelist=edges,
                        width=widths,
                        edge_color=edge_colors,
                        arrows=False,
                        connectionstyle='arc3,rad=0.1',
                        ax=axes[i]
                    )
            
            axes[i].set_title(cell_type, fontsize=12)
            axes[i].axis('off')

    # Remove unused subplots
    for i in range(n_cells, len(axes)):
        fig.delaxes(axes[i])

    if title_name:
        fig.suptitle(title_name, fontsize=14)

    plt.tight_layout()
    return fig



def netVisual_circle(
    net, 
    measure="weight",
    pathway_name=None,
    vertex_weight=None, 
    weight_scale=True, 
    edge_weight_max=None, 
    arrow=True, 
    vertex_size_max=5,
    sorted_order=None,
    title_name=None,
    cmap_name="tab10",
    alpha_edge=0.6,
    edge_width_max=8,
    color_use=None,  # mapping dict of cell names to colors
    sources_use=None,  # new parameter: list of source cell types to use
    targets_use=None  # new parameter: list of target cell types to use
):
    """
    Function that generates a single circular network diagram.
    """
    import networkx as nx
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import math


    # Always treat pathway_name as a list
    if pathway_name is not None and not isinstance(pathway_name, list):
        pathway_name = [pathway_name]

    net_array = None
    cell_types = None

    # 1) If net is a dict, look for the matrix corresponding to measure
    if isinstance(net, dict):
        # When a pathway is specified and it is not "Aggregate"
        if pathway_name is not None and pathway_name[0] != "Aggregate" and pathway_name[0] is not None:
            # Handling for multiple pathways
            if 'netP' in net and 'pathways' in net['netP'] and 'prob' in net['netP']:
                pathways = net['netP']['pathways']
                if isinstance(pathways, np.ndarray):
                    pathways = pathways.tolist()
                
                # Get pathway indices
                pathway_indices = []
                valid_pathways = []
                
                for p in pathway_name:
                    try:
                        idx = pathways.index(p)
                        pathway_indices.append(idx)
                        valid_pathways.append(p)
                    except ValueError:
                        print(f"Warning: Pathway '{p}' not found in dataset")
                
                if not pathway_indices:
                    raise ValueError(f"None of the specified pathways were found.")
                
                # Aggregate probability matrices across multiple pathways
                prob_arrays = []
                for idx in pathway_indices:
                    prob_arrays.append(net['netP']['prob'][:, :, idx])
                
                # Sum the probability matrices
                net_array = np.sum(prob_arrays, axis=0)
                
                # Get cell types
                if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                    cell_types = net['net']['dimnames'][0]
                
                # Set title (if not specified)
                if title_name is None:
                    if len(valid_pathways) == 1:
                        title_name = f"Cell-Cell Interaction: {valid_pathways[0]}"
                    else:
                        if len(valid_pathways) <= 3:
                            title_name = f"Combined Pathways: {', '.join(valid_pathways)}"
                        else:
                            # Abbreviate when too long
                            title_name = f"Combined {len(valid_pathways)} Pathways"
        
        # Handling for Aggregate or when no pathway is specified
        if net_array is None:
            # 1-a) When net['net'] has weight or count
            if 'net' in net:
                if measure == "weight" and 'weight' in net['net']:
                    net_array = net['net']['weight']
                    if 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                        cell_types = net['net']['dimnames'][0]
                elif measure == "count" and 'count' in net['net']:
                    net_array = net['net']['count']
                    if 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                        cell_types = net['net']['dimnames'][0]

            # 1-b) When aggregated (net['network']) has strength_matrix / count_matrix
            if net_array is None and 'network' in net:
                if measure == "weight" and 'strength_matrix' in net['network']:
                    net_array = net['network']['strength_matrix']
                    if hasattr(net_array, 'index'):
                        cell_types = list(net_array.index)
                elif measure == "count" and 'count_matrix' in net['network']:
                    net_array = net['network']['count_matrix']
                    if hasattr(net_array, 'index'):
                        cell_types = list(net_array.index)

            # 1-c) When weight / count exists directly under net
            if net_array is None:
                if measure == "weight" and 'weight' in net:
                    net_array = net['weight']
                    if hasattr(net_array, 'index'):
                        cell_types = list(net_array.index)
                elif measure == "count" and 'count' in net:
                    net_array = net['count']
                    if hasattr(net_array, 'index'):
                        cell_types = list(net_array.index)

    # 2) If net is not a dict, treat net itself as the matrix
    if net_array is None and not isinstance(net, dict):
        net_array = net

    if net_array is None:
        raise ValueError("Network matrix data not found.")

    # 3) Auto-generate cell_types if undefined
    if cell_types is None:
        if hasattr(net_array, 'index'):  # for a DataFrame
            cell_types = list(net_array.index)
        else:
            cell_types = [f"Cell{i+1}" for i in range(net_array.shape[0])]

    # Convert to a list
    if not isinstance(cell_types, list):
        cell_types = list(cell_types)

    # Convert to values if a DataFrame
    if hasattr(net_array, 'values'):
        net_array = net_array.values

    # Convert to a numpy array
    net_array = np.array(net_array)
    
    # Filter by sources_use and targets_use if specified
    if sources_use is not None or targets_use is not None:
        # Create a DataFrame for easier filtering
        df_matrix = pd.DataFrame(net_array, index=cell_types, columns=cell_types)
        
        # Determine which cell types to keep based on filtering
        if sources_use is not None and targets_use is not None:
            # Keep only the specified sources and targets
            all_cells = list(set(sources_use) | set(targets_use))
            cells_to_keep = [c for c in cell_types if c in all_cells]
        elif sources_use is not None:
            # Keep only specified sources (for all targets)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        elif targets_use is not None:
            # Keep only specified targets (for all sources)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        else:
            cells_to_keep = cell_types
        
        # Filter the DataFrame and ensure consistency
        if sources_use is not None:
            # Set non-source rows to 0
            for idx in df_matrix.index:
                if idx not in sources_use:
                    df_matrix.loc[idx, :] = 0
        
        if targets_use is not None:
            # Set non-target columns to 0
            for col in df_matrix.columns:
                if col not in targets_use:
                    df_matrix.loc[:, col] = 0
        
        # Keep only cells that have connections after filtering
        if sources_use is not None and targets_use is not None:
            # When both are specified, keep only the union of sources and targets
            cells_with_connections = cells_to_keep
        else:
            # Find cells that still have connections
            row_sums = df_matrix.sum(axis=1)
            col_sums = df_matrix.sum(axis=0)
            cells_with_connections = list(set(
                list(df_matrix.index[row_sums > 0]) + 
                list(df_matrix.columns[col_sums > 0])
            ))
            # Preserve original order
            cells_with_connections = [c for c in cell_types if c in cells_with_connections]
        
        if cells_with_connections:
            df_matrix = df_matrix.loc[cells_with_connections, cells_with_connections]
            net_array = df_matrix.values
            cell_types = cells_with_connections
    
    # ===== Color mapping setup =====
    # Generate colors for all cell types from the colormap (fallback guaranteed)
    node_colors_dict = {}
    try:
        cmap = cm.get_cmap(cmap_name)
    except Exception:
        cmap = cm.get_cmap('tab10')
    for i, cell in enumerate(cell_types):
        n_colors = min(cmap.N, 20) if hasattr(cmap, 'N') else 10
        node_colors_dict[cell] = cmap(i % n_colors / max(1, n_colors - 1))

    # Override with the provided color mapping if given (takes priority)
    if color_use is not None and isinstance(color_use, dict):
        for cell, color in color_use.items():
            if cell in node_colors_dict:
                node_colors_dict[cell] = color

    # 4) Exclude isolated nodes
    total_weights = [net_array[i, :].sum() + net_array[:, i].sum() for i in range(len(cell_types))]
    connected_indices = [i for i, w in enumerate(total_weights) if w > 0]
    if not connected_indices:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.text(0.5, 0.5, "No matching cell-cell interactions found", ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig

    # Filtering
    cell_types = [cell_types[i] for i in connected_indices]
    net_array = net_array[np.ix_(connected_indices, connected_indices)]

    # 5) Reorder if sorted_order is given
    if sorted_order is not None:
        reorder_idx = []
        for cell in sorted_order:
            if cell in cell_types:
                reorder_idx.append(cell_types.index(cell))
        if reorder_idx:
            cell_types = [cell_types[i] for i in reorder_idx]
            net_array = net_array[np.ix_(reorder_idx, reorder_idx)]

    # 6) Build the graph
    G = nx.DiGraph()
    for i, cell in enumerate(cell_types):
        G.add_node(cell)
    for i, source in enumerate(cell_types):
        for j, target in enumerate(cell_types):
            w = net_array[i, j]
            if w > 0:
                G.add_edge(source, target, weight=w)

    # 7) ===== Important change: explicitly set positions clockwise starting at 12 o'clock =====
    pos = {}
    radius = 5.0
    n_cells = len(cell_types)
    
    # Arrange nodes clockwise starting at 12 o'clock
    for i, cell in enumerate(cell_types):
        # Angle calculation: increases clockwise from 3π/2 (270 degrees, the 12 o'clock position)
        angle = math.pi/2 - (2 * math.pi * i / n_cells)  # fixed here
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        pos[cell] = (x, y)

    # 8) Auto-fetch the max value if edge_weight_max is not specified
    if edge_weight_max is None:
        edge_weight_max = net_array.max() if net_array.size > 0 else 1

    # 9) Color setup (nodes)
    node_colors = []
    for cell in cell_types:
        if cell in node_colors_dict:
            node_colors.append(node_colors_dict[cell])
        else:
            # Default color is gray
            node_colors.append((0.7, 0.7, 0.7, 1.0))
            # Debug info
            print(f"Warning: No color defined for cell type '{cell}', using default gray")

    # 10) Node size calculation
    if vertex_weight is not None and len(vertex_weight) == len(cell_types):
        vw = np.array(vertex_weight)
        vmax = vw.max() if vw.max() > 0 else 1
        node_sizes = vw / vmax * vertex_size_max * 200 + 200
    else:
        node_sizes = [300] * len(cell_types)

    # 11) Drawing
    fig, ax = plt.subplots(figsize=(8, 8))
    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.9,
        ax=ax
    )
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)

    # 12) Draw edges
    edges = list(G.edges(data=True))
    edge_colors = []
    widths = []
    if edges:
        for (u, v, data) in edges:
            w = data['weight']
            if weight_scale and edge_weight_max > 0:
                w_scaled = 0.3 + (w / edge_weight_max) * edge_width_max
            else:
                w_scaled = 0.3 + edge_width_max * w
            widths.append(w_scaled)
            
            # Edge color = color of source node u
            if u in node_colors_dict:
                c = node_colors_dict[u]
            else:
                c = (0.7, 0.7, 0.7, 1.0)  # default color
                
            if len(c) == 4:
                edge_colors.append((c[0], c[1], c[2], alpha_edge))
            else:
                c_rgba = mcolors.to_rgba(c)
                edge_colors.append((c_rgba[0], c_rgba[1], c_rgba[2], alpha_edge))

    if arrow:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=edges,
            width=widths,
            edge_color=edge_colors,
            arrows=True,
            arrowstyle='-|>',
            arrowsize=15,
            connectionstyle='arc3,rad=0.1',
            ax=ax
        )
    else:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=edges,
            width=widths,
            edge_color=edge_colors,
            arrows=False,
            connectionstyle='arc3,rad=0.1',
            ax=ax
        )

    if title_name:
        ax.set_title(title_name, fontsize=12, pad=20)
    ax.axis('off')
    ax.set_aspect('equal')
    fig.tight_layout()
    return fig

def netVisual_aggregate(object, signaling, signaling_name=None, color_use=None, thresh=0.05, vertex_receiver=None, sources_use=None, targets_use=None, idents_use=None, top=1, remove_isolate=False,
                           vertex_weight=1, vertex_weight_max=None, vertex_size_max=None,
                           weight_scale=True, edge_weight_max=None, edge_width_max=8,
                           layout="circle",
                           pt_title=12, title_space=6, vertex_label_cex=0.8,
                           sample_use=None, alpha_image=0.15, point_size=1.5,
                           group=None, cell_order=None, small_gap=1, big_gap=10, scale=False, reduce=-1, show_legend=False, legend_pos_x=20, legend_pos_y=20):
    """
    Draws the aggregated network as a graph
    
    Parameters
    ----------
    object : dict
        Dictionary of CellChat results
    signaling : str
        Signaling pathway name
    signaling_name : str, optional
        Alternate signaling pathway name (for display)
    color_use : dict or list, optional
        Color for each cell group
    ... (other parameters) ...
    
    Returns
    -------
    gg : matplotlib.figure.Figure or plotly.graph_objects.Figure
        Plot figure
    """
    layout = layout.lower()  # normalize to lowercase to simplify processing
    
    if signaling_name is None:
        signaling_name = signaling
    
    # Look up signaling pathway information
    pairLR = None  # implement as needed
    
    # Get network information
    net = object.get('net', {})
    netP = object.get('netP', {})
    
    # Get probability and p-value
    prob = net.get('prob', np.array([]))
    pval = net.get('pval', np.array([]))
    
    if prob.size == 0 or pval.size == 0:
        raise ValueError("No probability or p-value data available")
    
    # Filter by threshold
    prob_filtered = prob.copy()
    prob_filtered[pval > thresh] = 0
    
    # Filter by signaling or L-R pair (as needed)
    
    # Branch processing based on layout
    if layout == "hierarchy":
        # Handling for hierarchy layout (implement as needed)
        gg = None  # needs implementation
        
    elif layout == "circle":
        # Handling for circle layout
        prob_sum = np.sum(prob_filtered, axis=2)
        if edge_weight_max is None:
            edge_weight_max = np.max(prob_sum)

        gg = netVisual_circle(prob_sum, sources_use=sources_use, targets_use=targets_use, 
                             idents_use=idents_use, remove_isolate=remove_isolate, 
                             top=top, color_use=color_use, 
                             vertex_weight=vertex_weight, vertex_weight_max=vertex_weight_max, 
                             vertex_size_max=vertex_size_max, weight_scale=weight_scale, 
                             edge_weight_max=edge_weight_max, edge_width_max=8,
                             title_name=f"{signaling_name} signaling pathway network", 
                             vertex_label_cex=vertex_label_cex)
    
    elif layout == "chord":
        # Handling for chord diagram (implement as needed)
        gg = None  # needs implementation
        
    elif layout == "spatial":
        # Handling for spatial plot (implement as needed)
        gg = None  # needs implementation
    
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    
    return gg


def netVisual_chord(net, group_colors=None, title="Cell-Cell Communication Network", figsize=(10, 10), sources_use=None, targets_use=None):
    """
    Create a chord diagram for the cell-cell communication network using matplotlib
    
    Parameters
    ----------
    net : dict
        Network object containing communication data
    group_colors : dict or list, optional
        Colors for each cell group
    title : str, optional
        Title for the plot
    figsize : tuple, optional
        Figure size (width, height) in inches
    sources_use : list or None
        List of source cell types to use. If None, use all
    targets_use : list or None
        List of target cell types to use. If None, use all
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import networkx as nx
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path
    import matplotlib.patches as patches
    import math
    
    # Extract the appropriate matrix and cell types
    weight_matrix = None
    cell_types = None
    
    # Check various possible data structures
    # 1. Check for 'net' with 'prob'
    if isinstance(net, dict) and 'net' in net:
        if 'prob' in net['net']:
            # Sum across all interactions if it's a 3D array
            prob = net['net']['prob']
            if prob.ndim == 3:
                weight_matrix = np.sum(prob, axis=2)
            else:
                weight_matrix = prob
            
            # Get cell types if available
            if 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
                cell_types = net['net']['dimnames'][0]
    
    # 2. Check for 'network' with 'strength_matrix'
    if weight_matrix is None and isinstance(net, dict) and 'network' in net:
        if 'strength_matrix' in net['network']:
            weight_matrix = net['network']['strength_matrix']
            # Try to get cell types
            if hasattr(weight_matrix, 'index'):
                cell_types = weight_matrix.index
    
    # 3. Check if net itself has these keys directly
    if weight_matrix is None and isinstance(net, dict):
        for key in ['strength_matrix', 'weight', 'count']:
            if key in net:
                weight_matrix = net[key]
                if hasattr(weight_matrix, 'index'):
                    cell_types = weight_matrix.index
                break
    
    # 4. If net is the matrix directly
    if weight_matrix is None and not isinstance(net, dict):
        weight_matrix = net
    
    # If still no matrix found, raise error
    if weight_matrix is None:
        raise ValueError("Weight matrix not found in network object")
    
    # Generate cell types if not found
    if cell_types is None:
        if hasattr(weight_matrix, 'index'):  # It's a DataFrame
            cell_types = weight_matrix.index
        else:
            # Create generic names
            cell_types = [f"Cell{i+1}" for i in range(weight_matrix.shape[0])]
    
    # Convert to list if not already
    if not isinstance(cell_types, list):
        cell_types = list(cell_types)
    
    # Filter by sources_use and targets_use if specified
    if sources_use is not None or targets_use is not None:
        # Convert to DataFrame for easier filtering
        if not hasattr(weight_matrix, 'index'):
            df_matrix = pd.DataFrame(weight_matrix, index=cell_types, columns=cell_types)
        else:
            df_matrix = weight_matrix.copy()
        
        # Determine which cell types to keep based on filtering
        if sources_use is not None and targets_use is not None:
            # Keep only the specified sources and targets
            all_cells = list(set(sources_use) | set(targets_use))
            cells_to_keep = [c for c in cell_types if c in all_cells]
        elif sources_use is not None:
            # Keep only specified sources (for all targets)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        elif targets_use is not None:
            # Keep only specified targets (for all sources)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        else:
            cells_to_keep = cell_types
        
        # Filter the DataFrame and ensure consistency
        if sources_use is not None:
            # Set non-source rows to 0
            for idx in df_matrix.index:
                if idx not in sources_use:
                    df_matrix.loc[idx, :] = 0
        
        if targets_use is not None:
            # Set non-target columns to 0
            for col in df_matrix.columns:
                if col not in targets_use:
                    df_matrix.loc[:, col] = 0
        
        # Keep only cells that have connections after filtering
        if sources_use is not None and targets_use is not None:
            # When both are specified, keep only the union of sources and targets
            cells_with_connections = cells_to_keep
        else:
            # Find cells that still have connections
            row_sums = df_matrix.sum(axis=1)
            col_sums = df_matrix.sum(axis=0)
            cells_with_connections = list(set(
                list(df_matrix.index[row_sums > 0]) + 
                list(df_matrix.columns[col_sums > 0])
            ))
            # Preserve original order
            cells_with_connections = [c for c in cell_types if c in cells_with_connections]
        
        if cells_with_connections:
            df_matrix = df_matrix.loc[cells_with_connections, cells_with_connections]
            weight_matrix = df_matrix.values
            cell_types = cells_with_connections
    
    # If weight_matrix is a DataFrame, convert to numpy array
    if hasattr(weight_matrix, 'values'):
        weight_matrix = weight_matrix.values
    
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes
    for i, cell in enumerate(cell_types):
        G.add_node(cell)
    
    # Add edges with weights
    for i, source in enumerate(cell_types):
        for j, target in enumerate(cell_types):
            if i != j and weight_matrix[i, j] > 0:
                G.add_edge(source, target, weight=float(weight_matrix[i, j]))
    
    # Remove isolated nodes if any
    G.remove_nodes_from(list(nx.isolates(G)))
    
    # If no nodes left (all isolated), return empty figure with message
    if len(G) == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No communication links found above threshold", 
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        plt.title(title, fontsize=16)
        return fig
    
    # Update cell_types to only include connected nodes
    cell_types = list(G.nodes())
    n_cells = len(cell_types)
    
    # Generate colors if not provided
    if group_colors is None:
        cmap = plt.cm.tab20
        group_colors = {cell: cmap(i % 20) for i, cell in enumerate(cell_types)}
    elif isinstance(group_colors, list):
        group_colors = {cell: group_colors[i % len(group_colors)] for i, cell in enumerate(cell_types)}
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculate node positions in a circle
    pos = {}
    radius = 5
    for i, node in enumerate(cell_types):
        theta = 2 * math.pi * i / n_cells
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        pos[node] = (x, y)
    
    # Calculate edge widths based on weights
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
    max_weight = max(edge_weights) if edge_weights else 1
    
    # Scale widths for visibility
    scaled_widths = [1 + (w / max_weight) * 5 for w in edge_weights]
    
    # Draw nodes
    for node in G.nodes():
        x, y = pos[node]
        node_color = group_colors.get(node, (0.7, 0.7, 0.7, 1.0))
        
        # Draw node as circle
        circle = plt.Circle((x, y), 0.5, facecolor=node_color, edgecolor='black', zorder=10)
        ax.add_patch(circle)
        
        # Add node label
        offset = 0.2  # Label offset from node
        label_x = x * (1 + offset/radius)
        label_y = y * (1 + offset/radius)
        ax.text(label_x, label_y, node, ha='center', va='center', fontsize=12, 
                fontweight='bold', zorder=15)
    
    # Draw edges as curved arrows
    for i, (source, target) in enumerate(G.edges()):
        sx, sy = pos[source]
        tx, ty = pos[target]
        
        # Calculate control points for curved path
        # Find midpoint
        mx, my = (sx + tx) / 2, (sy + ty) / 2
        
        # Calculate perpendicular offset based on edge weight
        dx, dy = tx - sx, ty - sy
        length = math.sqrt(dx**2 + dy**2)
        
        # Make curves stronger for more visual separation
        curve_strength = 0.3 + (scaled_widths[i] - 1) * 0.1
        
        # Calculate control point by moving perpendicular to the line
        nx, ny = -dy/length, dx/length  # Normalized perpendicular vector
        cx = mx + nx * curve_strength * radius
        cy = my + ny * curve_strength * radius
        
        # Create curved path
        path = Path([(sx, sy), (cx, cy), (tx, ty)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        
        # Arrow width and style based on weight
        width = scaled_widths[i] * 0.1
        
        # Use the source node color for the edge
        edge_color = group_colors.get(source, (0.7, 0.7, 0.7, 0.7))
        alpha = 0.7  # Transparency
        
        # Create patch with arrow
        arrow_patch = FancyArrowPatch(
            path=path,
            arrowstyle=f'-|>,head_length=10,head_width={10 + 5*width}',
            connectionstyle=f'arc3,rad=0.3',
            linewidth=width*3,
            color=edge_color,
            alpha=alpha,
            zorder=5
        )
        ax.add_patch(arrow_patch)
    
    # Add title
    plt.title(title, fontsize=16)
    
    # Create legend
    legend_elements = []
    for node, color in group_colors.items():
        if node in G:  # Only include connected nodes
            legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                             markerfacecolor=color, markersize=10, label=node))
    
    # Add legend outside the main plot area
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
    
    # Set limits and remove axes
    margin = 1.5
    ax.set_xlim(-radius*margin, radius*margin)
    ax.set_ylim(-radius*margin, radius*margin)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout()
    return fig

def netVisual_chord_by_pathway(net, pathway_name, group_colors=None, 
                                         title_prefix="Signaling Pathway: ", figsize=(10, 10)):
    """
    Create a chord diagram for a specific pathway using matplotlib
    
    Parameters
    ----------
    net : dict
        Dictionary containing interaction data with 'netP' and pathway information
    pathway_name : str
        Name of the pathway to visualize
    group_colors : dict or list, optional
        Colors for each cell group
    title_prefix : str, optional
        Prefix for the plot titles
    figsize : tuple, optional
        Figure size (width, height) in inches
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import networkx as nx
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path
    import matplotlib.patches as patches
    import math
    
    try:
        # Find the pathway index in the netP list
        if 'netP' not in net or 'pathways' not in net['netP']:
            raise ValueError("No pathway information found in the provided network data")
        
        pathways = net['netP']['pathways']
        if isinstance(pathways, np.ndarray):
            pathways = pathways.tolist()
        
        if pathway_name not in pathways:
            raise ValueError(f"Pathway '{pathway_name}' not found in the dataset")
        
        pathway_idx = pathways.index(pathway_name)
        
        # Extract interaction matrix for this pathway
        if 'prob' not in net['netP']:
            raise ValueError("Probability information missing for pathways")
        
        pathway_matrix = net['netP']['prob'][:, :, pathway_idx]
        
        # Get cell types
        if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 1:
            cell_types = net['net']['dimnames'][0]
        else:
            cell_types = [f"Cell{i+1}" for i in range(pathway_matrix.shape[0])]
        
        # Convert cell_types to list if it's not already
        if not isinstance(cell_types, list):
            cell_types = list(cell_types)
        
        # Create directed graph
        G = nx.DiGraph()
        
        # Add nodes
        for i, cell in enumerate(cell_types):
            G.add_node(cell)
        
        # Add edges with weights
        for i, source in enumerate(cell_types):
            for j, target in enumerate(cell_types):
                if i != j and pathway_matrix[i, j] > 0:
                    G.add_edge(source, target, weight=float(pathway_matrix[i, j]))
        
        # Remove isolated nodes if any
        G.remove_nodes_from(list(nx.isolates(G)))
        
        # If no nodes left (all isolated), return empty figure with message
        if len(G) == 0:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, f"No communication links found for '{pathway_name}' pathway", 
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
            plt.title(f"{title_prefix}{pathway_name}", fontsize=16)
            return fig
        
        # Update cell_types to only include connected nodes
        cell_types = list(G.nodes())
        n_cells = len(cell_types)
        
        # Generate colors if not provided
        if group_colors is None:
            cmap = plt.cm.tab20
            group_colors = {cell: cmap(i % 20) for i, cell in enumerate(cell_types)}
        elif isinstance(group_colors, list):
            group_colors = {cell: group_colors[i % len(group_colors)] for i, cell in enumerate(cell_types)}
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Calculate node positions in a circle
        pos = {}
        radius = 5
        for i, node in enumerate(cell_types):
            theta = 2 * math.pi * i / n_cells
            x = radius * math.cos(theta)
            y = radius * math.sin(theta)
            pos[node] = (x, y)
        
        # Calculate edge widths based on weights
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        max_weight = max(edge_weights) if edge_weights else 1
        
        # Scale widths for visibility
        scaled_widths = [1 + (w / max_weight) * 5 for w in edge_weights]
        
        # Draw nodes
        for node in G.nodes():
            x, y = pos[node]
            node_color = group_colors.get(node, (0.7, 0.7, 0.7, 1.0))
            
            # Draw node as circle
            circle = plt.Circle((x, y), 0.5, facecolor=node_color, edgecolor='black', zorder=10)
            ax.add_patch(circle)
            
            # Add node label
            offset = 0.2  # Label offset from node
            label_x = x * (1 + offset/radius)
            label_y = y * (1 + offset/radius)
            ax.text(label_x, label_y, node, ha='center', va='center', fontsize=12, 
                   fontweight='bold', zorder=15)
        
        # Draw edges as curved arrows
        for i, (source, target) in enumerate(G.edges()):
            sx, sy = pos[source]
            tx, ty = pos[target]
            
            # Calculate control points for curved path
            # Find midpoint
            mx, my = (sx + tx) / 2, (sy + ty) / 2
            
            # Calculate perpendicular offset based on edge weight
            dx, dy = tx - sx, ty - sy
            length = math.sqrt(dx**2 + dy**2)
            
            # Make curves stronger for more visual separation
            curve_strength = 0.3 + (scaled_widths[i] - 1) * 0.1
            
            # Calculate control point by moving perpendicular to the line
            nx, ny = -dy/length, dx/length  # Normalized perpendicular vector
            cx = mx + nx * curve_strength * radius
            cy = my + ny * curve_strength * radius
            
            # Create curved path
            path = Path([(sx, sy), (cx, cy), (tx, ty)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
            
            # Arrow width and style based on weight
            width = scaled_widths[i] * 0.1
            
            # Use the source node color for the edge
            edge_color = group_colors.get(source, (0.7, 0.7, 0.7, 0.7))
            alpha = 0.7  # Transparency
            
            # Create patch with arrow
            arrow_patch = FancyArrowPatch(
                path=path,
                arrowstyle=f'-|>,head_length=10,head_width={10 + 5*width}',
                connectionstyle=f'arc3,rad=0.3',
                linewidth=width*3,
                color=edge_color,
                alpha=alpha,
                zorder=5
            )
            ax.add_patch(arrow_patch)
        
        # Add title
        plt.title(f"{title_prefix}{pathway_name}", fontsize=16)
        
        # Create legend
        legend_elements = []
        for node, color in group_colors.items():
            if node in G:  # Only include connected nodes
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor=color, markersize=10, label=node))
        
        # Add legend outside the main plot area
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
        
        # Set limits and remove axes
        margin = 1.5
        ax.set_xlim(-radius*margin, radius*margin)
        ax.set_ylim(-radius*margin, radius*margin)
        ax.set_aspect('equal')
        ax.axis('off')
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        import traceback
        print(f"Error generating chord diagram: {str(e)}")
        print(traceback.format_exc())
        
        # Return an empty figure with error message
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Error: {str(e)}", 
               ha='center', va='center', fontsize=14, color='red')
        ax.axis('off')
        plt.title(f"{title_prefix}{pathway_name}", fontsize=16)
        return fig

def netVisual_heatmap(
    net, 
    measure="weight", 
    color_heatmap="Oranges", 
    font_size=14, 
    font_size_title=20, 
    sorted_order=None,
    title=None, 
    annot=True,
    color_use=None,  # mapping dict of cell names to colors
    show_color_bar=False,  # whether to display the color bar
    vmin=None,  # new parameter: minimum of the color scale
    vmax=None,
    figx=12,
    figy=10,  # new parameter: maximum of the color scale
    sources_use=None,  # new parameter: list of source cell types to use
    targets_use=None  # new parameter: list of target cell types to use
):
    """
    Create a heatmap for cell-cell communication
    Similar to netVisual_heatmap in R CellChat package
    
    Parameters
    ----------
    net : dict
        Network object containing communication data
    measure : str, optional
        Measure to use for heatmap, options are 'weight' or 'count'
    color_heatmap : str or list, optional
        Color scheme for the heatmap. Can be a matplotlib colormap name or a list of colors for diverging data
    font_size : int, optional
        Font size for axis labels and text
    font_size_title : int, optional
        Font size for the plot title
    sorted_order : list or None
        Display order of cell types. Changes the order if given
    title : str or None
        Plot title. Auto-generated if None
    annot : bool
        Whether to display data values on the heatmap
    color_use : dict or None
        Mapping dict of cell names to colors. Used for the color bar display
    show_color_bar : bool
        Whether to display the color bar on the axis
    sources_use : list or None
        List of source cell types to use. Uses all if None
    targets_use : list or None
        List of target cell types to use. Uses all if None
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """    
    def mix_colors(color1, color2, ratio):
        """Mix two colors at the given ratio"""
        # Convert colors to RGBA
        c1 = mcolors.to_rgba(color1)
        c2 = mcolors.to_rgba(color2)
        
        # Mix
        mixed = tuple(c1[i] * (1 - ratio) + c2[i] * ratio for i in range(4))
        return mixed
    
    # Extract the appropriate matrix based on different possible structures
    matrix = None
    cell_types = None
    
    # Check if net contains 'network' with 'strength_matrix'/'count_matrix' structure
    if matrix is None and 'network' in net:
        if measure == "weight" and 'strength_matrix' in net['network']:
            matrix = net['network']['strength_matrix']
            if title is None:
                title = "Interaction weights/strength"
        elif measure == "count" and 'count_matrix' in net['network']:
            matrix = net['network']['count_matrix']
            if title is None:
                title = "Number of interactions"
    
    # If no cell types were found earlier, try to extract from matrix
    if cell_types is None:
        if hasattr(matrix, 'index'):  # It's a DataFrame
            cell_types = matrix.index
        else:
            # No cell type info available, create generic names
            cell_types = [f"Cell{i+1}" for i in range(matrix.shape[0])]
    
    # Convert to DataFrame if it's not already
    if not isinstance(matrix, pd.DataFrame):
        matrix = pd.DataFrame(matrix, index=cell_types, columns=cell_types)
    
    # STEP 1: Filter the dataframe by sources (rows) and targets (columns)
    # Both sources_use and targets_use are always specified together when filtering is enabled
    if sources_use is not None and targets_use is not None:
        # Filter sources (rows) and targets (columns)
        valid_sources = [s for s in sources_use if s in matrix.index]
        valid_targets = [t for t in targets_use if t in matrix.columns]
        
        # Filter matrix by sources (rows) and targets (columns)
        if valid_sources and valid_targets:
            matrix = matrix.loc[valid_sources, valid_targets].copy()
        else:
            # No valid cells found, return empty heatmap
            fig = plt.figure(figsize=(figx, figy))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No valid sources or targets found.\nPlease check your cell type selections.', 
                    horizontalalignment='center', verticalalignment='center', transform=ax.transAxes,
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return fig
    
    # STEP 2: Apply sorted_order to both rows and columns separately
    if sorted_order is not None:
        current_sources = list(matrix.index)
        current_targets = list(matrix.columns)
        
        # Reorder sources (rows)
        ordered_sources = [c for c in sorted_order if c in current_sources]
        remaining_sources = [c for c in current_sources if c not in ordered_sources]
        final_source_order = ordered_sources + remaining_sources
        
        # Reorder targets (columns)
        ordered_targets = [c for c in sorted_order if c in current_targets]
        remaining_targets = [c for c in current_targets if c not in ordered_targets]
        final_target_order = ordered_targets + remaining_targets
        
        # Apply reordering
        if final_source_order and final_target_order:
            matrix = matrix.reindex(index=final_source_order, columns=final_target_order)
    
    # Check if matrix is empty or invalid after filtering and ordering
    if matrix is None or matrix.empty or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        fig = plt.figure(figsize=(figx, figy))
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, 'No data available after filtering/ordering.\nPlease check your cell type selections.', 
                horizontalalignment='center', verticalalignment='center', transform=ax.transAxes,
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        return fig
    
    # Layout setup - the value colorbar is always shown
    fig = plt.figure(figsize=(figx, figy))
    
    if show_color_bar and color_use is not None:
        # Layout with a cell-type color bar
        main_width_ratio = max(6, figx * 1.2)  # main plot width ratio (proportional to figx)
        main_height_ratio = max(6, figy * 1.2)  # main plot height ratio (proportional to figy)
        
        gs = plt.GridSpec(6, 4, 
                         width_ratios=[0.6, main_width_ratio, 0.3, 0.6], 
                         height_ratios=[0.6, main_height_ratio * 0.25, main_height_ratio * 0.5, main_height_ratio * 0.25, 0.3, 0.1],
                         wspace=0.01, hspace=0.01)
        
        # Subplots for each region
        ax_corner = fig.add_subplot(gs[0, 0])
        ax_corner.set_visible(False)
        
        # Top color bar (X-axis cell types)
        ax_top = fig.add_subplot(gs[0, 1])
        
        # Left color bar (Y-axis cell types)
        ax_left = fig.add_subplot(gs[1:4, 0])  # same height as the heatmap
        
        # Main heatmap
        ax_heatmap = fig.add_subplot(gs[1:4, 1])  # spans 3 rows
        
        # Right color bar (for the value legend) - roughly half the heatmap's vertical size
        cbar_ax = fig.add_subplot(gs[2, 3])  # uses only the middle row
        
    else:
        # Simple layout (value colorbar only)
        main_width_ratio = max(6, figx * 1.2)
        main_height_ratio = max(6, figy * 1.2)
        
        gs = plt.GridSpec(4, 3, 
                         width_ratios=[main_width_ratio, 0.2, 0.4], 
                         height_ratios=[0.2, main_height_ratio * 0.25, main_height_ratio * 0.5, main_height_ratio * 0.25],
                         wspace=0.05, hspace=0.02)
        
        # Main heatmap
        ax_heatmap = fig.add_subplot(gs[1:4, 0])  # spans 3 rows
        
        # Right color bar (for the value legend) - roughly half the heatmap's vertical size
        cbar_ax = fig.add_subplot(gs[2, 2])  # uses only the middle row
        
        # No cell-type colorbar
        ax_top = None
        ax_left = None

    fmt = ".2f" if measure == "weight" else ".0f"

    # Colormap setup
    # Use a diverging colormap when both positive and negative values are present
    if np.min(matrix.values) < 0:
        # Settings for the diverging colormap
        if isinstance(color_heatmap, str):
            if color_heatmap == "Oranges" or color_heatmap == "Reds":
                # Switch to a blue-red diverging colormap when using the default color
                color_heatmap = ['#2166ac', '#f7f7f7', '#b2182b']
        
        # Create the colormap
        if isinstance(color_heatmap, list) and len(color_heatmap) >= 3:
            # Create a custom colormap
            neg_color = color_heatmap[0]
            mid_color = color_heatmap[1]
            pos_color = color_heatmap[2]
            n_bins = 100
            colors = []
            # Color gradient for the negative portion
            for i in range(n_bins // 2):
                r = i / (n_bins // 2)
                colors.append(mix_colors(neg_color, mid_color, r))
            # Color gradient for the positive portion
            for i in range(n_bins // 2):
                r = i / (n_bins // 2)
                colors.append(mix_colors(mid_color, pos_color, r))
            cmap = LinearSegmentedColormap.from_list('custom_diverging', colors, N=n_bins)
        else:
            # Default diverging colormap
            cmap = 'RdBu_r'
        
        # Boundary values centered on zero
        vmin = np.min(matrix.values)
        vmax = np.max(matrix.values)
        center = 0

        # Pass the cbar_ax parameter directly to seaborn's heatmap
        # Always use cbar_ax (cbar_ax is always defined)
        sns.heatmap(
            matrix,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            square=False,
            linewidths=0.5,
            cbar_ax=cbar_ax,  # always use cbar_ax
            annot=annot,
            fmt=fmt,
            ax=ax_heatmap
        )
    else:
        # Use a regular colormap when only positive values are present
        # Always use cbar_ax (cbar_ax is always defined)
        sns.heatmap(
            matrix,
            cmap=color_heatmap,
            square=False,
            linewidths=0.5,
            cbar_ax=cbar_ax,  # always use cbar_ax
            annot=annot,
            fmt=fmt,
            ax=ax_heatmap,
            vmin=vmin,
            vmax=vmax,
        )
    
    # Draw the cell-type color bar (optional)
    if show_color_bar and color_use is not None:
        # Get the heatmap's position
        heatmap_pos = ax_heatmap.get_position()
        heatmap_width = heatmap_pos.width
        heatmap_height = heatmap_pos.height
        
        # 1. Create the top color bar (X-axis cell types)
        if ax_top is not None:
            # Align the color bar position with the heatmap
            top_pos = ax_top.get_position()
            ax_top.set_position([heatmap_pos.x0, top_pos.y0, heatmap_width, top_pos.height])
            
            # Build the color array
            cell_colors_x = []
            for cell in matrix.columns:
                if cell in color_use:
                    cell_colors_x.append(color_use[cell])
                else:
                    # Default color (gray)
                    cell_colors_x.append((0.7, 0.7, 0.7, 1.0))
            
            # Draw the cell-type color bar
            color_array_x = np.array([cell_colors_x])
            ax_top.imshow(color_array_x, aspect='auto', interpolation='nearest')
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            ax_top.axis('off')
        
        # 2. Create the left color bar (Y-axis cell types)
        if ax_left is not None:
            # Align the color bar position with the heatmap
            left_pos = ax_left.get_position()
            ax_left.set_position([left_pos.x0, heatmap_pos.y0, left_pos.width, heatmap_height])
            
            # Build the color array (transposed for the Y-axis)
            cell_colors_y = []
            for cell in matrix.index:
                if cell in color_use:
                    cell_colors_y.append(color_use[cell])
                else:
                    # Default color (gray)
                    cell_colors_y.append((0.7, 0.7, 0.7, 1.0))
            
            # Transpose the color array for the Y-axis display (vertical direction)
            color_array_y = np.array([cell_colors_y]).T  # transpose to vertical
            ax_left.imshow(color_array_y, aspect='auto', interpolation='nearest')
            ax_left.set_xticks([])
            ax_left.set_yticks([])
            ax_left.axis('off')
    
    # Axis label formatting - make all black
    ax_heatmap.set_xlabel('')
    ax_heatmap.set_ylabel('')
    ax_heatmap.tick_params(axis='both', labelsize=font_size, colors='black')
    
    # Set all labels to black
    for tick_label in ax_heatmap.get_xticklabels():
        tick_label.set_color('black')
    
    for tick_label in ax_heatmap.get_yticklabels():
        tick_label.set_color('black')
    
    # Title setup
    ax_heatmap.set_title(title, fontsize=font_size_title)
    
    # Auto-adjust the heatmap aspect ratio (leave it to matplotlib)
    # Since square=False, it auto-adjusts to match the axis size
    ax_heatmap.set_aspect('auto')
    
    # Rotate X-axis labels
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    ax_heatmap.set_xlabel('Targets (Receiver)', fontsize=font_size+2)
    ax_heatmap.set_ylabel('Sources (Sender)', fontsize=font_size+2)
    
    # Apply tight_layout before final size adjustment
    plt.tight_layout()
    
    # Ensure the figure size is correctly set
    try:
        current_size = fig.get_size_inches()
        if abs(current_size[0] - figx) > 0.1 or abs(current_size[1] - figy) > 0.1:
            fig.set_size_inches(figx, figy, forward=True)
    except Exception as e:
        pass  # Silently continue if size setting fails
    
    return fig


def mix_colors(color1, color2, ratio):
    """
    Mix two colors at the given ratio
    
    Parameters
    ----------
    color1 : str
        First color (HTML color code or name)
    color2 : str
        Second color (HTML color code or name)
    ratio : float
        Mix ratio (0: 100% color1, 1: 100% color2)
    
    Returns
    -------
    tuple
        RGBA tuple of the mixed color
    """
    import matplotlib.colors as mcolors
    
    # Convert colors to RGBA
    c1 = mcolors.to_rgba(color1)
    c2 = mcolors.to_rgba(color2)
    
    # Mix
    mixed = tuple(c1[i] * (1 - ratio) + c2[i] * ratio for i in range(4))
    return mixed



def plotGeneExpression(cellchat, signaling=None, adata=None, features=None, group_by=None, 
                      color_use=None, threshold=0.05, title=None, width=10, height=8):
    """
    Plot the expression of genes involved in a particular signaling pathway
    Similar to plotGeneExpression in R CellChat package
    
    Parameters
    ----------
    cellchat : dict
        CellChat results object
    signaling : str, optional
        Name of the signaling pathway to visualize
    adata : AnnData, optional
        AnnData object with gene expression data
    features : list, optional
        List of genes to visualize (if not using pathway)
    group_by : str, optional
        Column in adata.obs for grouping cells
    color_use : dict, optional
        Colors for each cell group
    threshold : float, optional
        Significance threshold for pathways
    title : str, optional
        Title for the plot
    width : int, optional
        Width of the plot in inches
    height : int, optional
        Height of the plot in inches
    
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """
    try:
        import scanpy as sc
    except ImportError:
        raise ImportError("scanpy is required for plotGeneExpression. Please install it with 'pip install scanpy'.")
    
    # Get the AnnData object from cellchat if not provided
    if adata is None:
        if 'adata' in cellchat:
            adata = cellchat['adata']
        else:
            raise ValueError("AnnData object not found in cellchat and not provided")
    
    # Get group_by information
    if group_by is None:
        # Try to infer from cellchat object
        if hasattr(cellchat, 'groupby'):
            group_by = cellchat.groupby
        elif isinstance(cellchat, dict) and 'groupby' in cellchat:
            group_by = cellchat['groupby']
        else:
            # Try to find a categorical column in adata.obs
            cat_cols = [col for col in adata.obs.columns if pd.api.types.is_categorical_dtype(adata.obs[col])]
            if cat_cols:
                group_by = cat_cols[0]
            else:
                raise ValueError("No grouping variable found; please provide group_by")
    
    # Check if the group_by column exists
    if group_by not in adata.obs.columns:
        raise ValueError(f"Column '{group_by}' not found in adata.obs")
    
    # Get genes to visualize
    genes_to_plot = features
    
    # If signaling pathway is provided, find relevant genes
    if signaling is not None and genes_to_plot is None:
        # Find pathway in cellchat object
        if 'netP' not in cellchat or 'pathways' not in cellchat['netP']:
            raise ValueError("Pathway information not found in cellchat object")
        
        pathways = cellchat['netP']['pathways']
        if signaling not in pathways:
            raise ValueError(f"Pathway '{signaling}' not found in the dataset")
        
        # Get pathway index
        pathway_idx = np.where(pathways == signaling)[0][0]
        
        # Get significant interactions for this pathway
        if 'pval' in cellchat['netP'] and 'prob' in cellchat['netP']:
            pathway_pval = cellchat['netP']['pval'][:, :, pathway_idx]
            pathway_prob = cellchat['netP']['prob'][:, :, pathway_idx]
            
            # Filter by threshold
            sig_idx = np.where((pathway_pval <= threshold) & (pathway_prob > 0))
            
            if len(sig_idx[0]) == 0:
                raise ValueError(f"No significant interactions found for pathway {signaling}")
            
            # Get corresponding LR pairs
            if 'results' in cellchat and not cellchat['results'].empty:
                # Filter results for this pathway and significant interactions
                if 'interaction_name' in cellchat['results'].columns and 'ligand' in cellchat['results'].columns and 'receptor' in cellchat['results'].columns:
                    # Get pathway interactions
                    pathway_interactions = cellchat['results'][
                        cellchat['results']['interaction_name'].str.contains(signaling, case=False, na=False)]
                    
                    # Extract ligands and receptors
                    ligands = pathway_interactions['ligand'].unique()
                    receptors = pathway_interactions['receptor'].unique()
                    
                    # Combine and clean
                    genes_to_plot = list(set(list(ligands) + list(receptors)))
                    genes_to_plot = [g for g in genes_to_plot if g in adata.var_names]
                else:
                    raise ValueError("Required columns not found in results")
            else:
                # Fallback if results are not available
                raise ValueError("Detailed results not found in cellchat object")
    
    if genes_to_plot is None or len(genes_to_plot) == 0:
        raise ValueError("No genes found to plot")
    
    # Filter genes by availability in the AnnData object
    genes_to_plot = [g for g in genes_to_plot if g in adata.var_names]
    
    if len(genes_to_plot) == 0:
        raise ValueError("None of the selected genes found in the AnnData object")
    
    # Calculate mean expression by group
    adata_subset = adata[:, genes_to_plot].copy()
    
    if len(adata_subset) == 0:
        raise ValueError("No data found for the selected genes")
    
    # Use scanpy's function to calculate mean expression by group
    sc.pp.normalize_total(adata_subset, target_sum=1e4)
    sc.pp.log1p(adata_subset)
    
    # Calculate mean expression per group
    group_means = pd.DataFrame(
        {gene: np.zeros(len(adata_subset.obs[group_by].unique())) for gene in genes_to_plot},
        index=sorted(adata_subset.obs[group_by].unique())
    )
    
    for group in group_means.index:
        cells = adata_subset[adata_subset.obs[group_by] == group].X
        # If it's a sparse matrix, convert to dense
        if scipy.sparse.issparse(cells):
            cells = cells.toarray()
        group_means.loc[group] = cells.mean(axis=0)
    
    # Scale expression to 0-1 range for visualization
    scaled_means = group_means.copy()
    for col in scaled_means.columns:
        min_val = scaled_means[col].min()
        max_val = scaled_means[col].max()
        if max_val > min_val:
            scaled_means[col] = (scaled_means[col] - min_val) / (max_val - min_val)
    
    # Determine layout
    n_genes = len(genes_to_plot)
    n_cols = min(5, n_genes)
    n_rows = int(np.ceil(n_genes / n_cols))
    
    # Create figure and subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height))
    
    # Handle case of single gene
    if n_genes == 1:
        axes = np.array([axes])
    
    # Flatten axes for easier iteration
    if n_rows > 1 and n_cols > 1:
        axes = axes.flatten()
    
    # Plot each gene
    for i, gene in enumerate(genes_to_plot):
        if i < len(axes):
            # Get expression data for this gene
            gene_data = pd.DataFrame({'Expression': group_means[gene]})
            gene_data['Group'] = gene_data.index
            
            # Create violin plot
            if len(gene_data) > 1:
                sns.barplot(x='Group', y='Expression', data=gene_data, 
                           palette=color_use, ax=axes[i])
                axes[i].set_title(gene, fontsize=10)
                axes[i].set_ylabel('Mean Expression', fontsize=8)
                axes[i].set_xlabel('')
                
                # Rotate x-axis labels if there are many groups
                if len(gene_data) > 5:
                    axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=45, ha='right')
            else:
                axes[i].text(0.5, 0.5, f"Insufficient data for {gene}", 
                             ha='center', va='center', fontsize=10)
                axes[i].axis('off')
    
    # Remove unused subplots
    for i in range(n_genes, len(axes)):
        fig.delaxes(axes[i])
    
    # Add overall title if provided or signaling is specified
    if title:
        plt.suptitle(title, fontsize=14)
    elif signaling:
        plt.suptitle(f"Gene Expression in {signaling} Signaling Pathway", fontsize=14)
    
    plt.tight_layout()
    
    return fig


def create_chord_diagram_pycirclize(
    net, 
    pathway_name=None, 
    figsize=(10, 10), 
    cmap_name="tab10", 
    sorted_order=None, 
    measure="weight",
    color_use=None,
    space=5,  # spacing between cells (degrees)
    alpha_edge=0.7,  # link transparency
    show_edge_border=True,  # whether to display a black outline on links
    edge_border_width=0.5,
    sources_use=None,  # list of source cell types to use
    targets_use=None  # list of target cell types to use
):
    """
    Create chord diagram using pycirclize
    
    Parameters
    ----------
    net : dict
        Network object
    pathway_name : str or list, optional
        Pathway name (or a list of pathway names)
    figsize : tuple, optional
        Figure size
    cmap_name : str, optional
        Colormap name
    sorted_order : list, optional
        Cell order
    measure : str, optional
        Measure ("weight" or "count")
    color_use : dict, optional
        Mapping dict of cell names to colors
    space : float, optional
        Spacing between cells (degrees)
    alpha_edge : float, optional
        Link transparency (0.0-1.0)
    show_edge_border : bool, optional
        Whether to display a black outline on links
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import traceback

    # Normalize the pathway name
    # Convert to a list if a string; set to ["Aggregate"] if None
    if pathway_name is None:
        pathway_name = ["Aggregate"]
    elif isinstance(pathway_name, str):
        pathway_name = [pathway_name]
    
    # Extract the matrix and cell types
    if pathway_name[0] == "Aggregate":
        # Aggregate mode
        if 'network' not in net:
            raise ValueError("Aggregated network information is not available.")
        if measure == "weight":
            if 'strength_matrix' not in net['network']:
                raise ValueError("Strength matrix is not available.")
            matrix = net['network']['strength_matrix']
        else:
            if 'count_matrix' not in net['network']:
                raise ValueError("Count matrix is not available.")
            matrix = net['network']['count_matrix']
        if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 0:
            cell_types = net['net']['dimnames'][0]
        else:
            cell_types = [f"Cell{i+1}" for i in range(matrix.shape[0])]
        title = "Overall Cell-Cell Interactions (Aggregate)"
    else:
        # Pathway mode
        pathways = net['netP']['pathways']
        if isinstance(pathways, np.ndarray):
            pathways = pathways.tolist()
        
        # Get pathway indices
        pathway_indices = []
        valid_pathways = []
        
        for p in pathway_name:
            try:
                idx = pathways.index(p)
                pathway_indices.append(idx)
                valid_pathways.append(p)
            except ValueError:
                print(f"Warning: Pathway '{p}' not found in dataset")
        
        if not pathway_indices:
            raise ValueError(f"None of the specified pathways were found.")
        
        # Aggregate the probability matrix
        if 'prob' in net['netP']:
            prob_arrays = []
            for idx in pathway_indices:
                prob_arrays.append(net['netP']['prob'][:, :, idx])
            
            matrix = np.sum(prob_arrays, axis=0)
        else:
            raise ValueError("Probability matrix not found in netP")
        
        if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 0:
            cell_types = net['net']['dimnames'][0]
        else:
            cell_types = [f"Cell{i+1}" for i in range(matrix.shape[0])]
        
        # Title
        if len(valid_pathways) == 1:
            title = f"Cell-Cell Interaction: {valid_pathways[0]}"
        else:
            if len(valid_pathways) <= 3:
                title = f"Combined Pathways: {', '.join(valid_pathways)}"
            else:
                title = f"Combined {len(valid_pathways)} Pathways"
    
    # Convert to a list
    if not isinstance(cell_types, list):
        cell_types = list(cell_types)
    
    # Convert to an array
    if not isinstance(matrix, np.ndarray):
        matrix = np.array(matrix)
    
    # Filter by sources_use and targets_use if specified
    if sources_use is not None or targets_use is not None:
        # Create a DataFrame for easier filtering
        df_matrix = pd.DataFrame(matrix, index=cell_types, columns=cell_types)
        
        # Determine which cell types to keep based on filtering
        if sources_use is not None and targets_use is not None:
            # Keep only the specified sources and targets
            all_cells = list(set(sources_use) | set(targets_use))
            cells_to_keep = [c for c in cell_types if c in all_cells]
        elif sources_use is not None:
            # Keep only specified sources (for all targets)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        elif targets_use is not None:
            # Keep only specified targets (for all sources)
            cells_to_keep = cell_types  # Keep all cells but filter matrix later
        else:
            cells_to_keep = cell_types
        
        # Filter the DataFrame and ensure consistency
        if sources_use is not None:
            # Set non-source rows to 0
            for idx in df_matrix.index:
                if idx not in sources_use:
                    df_matrix.loc[idx, :] = 0
        
        if targets_use is not None:
            # Set non-target columns to 0
            for col in df_matrix.columns:
                if col not in targets_use:
                    df_matrix.loc[:, col] = 0
        
        # Keep only cells that have connections after filtering
        if sources_use is not None and targets_use is not None:
            # When both are specified, keep only the union of sources and targets
            cells_with_connections = cells_to_keep
        else:
            # Find cells that still have connections
            row_sums = df_matrix.sum(axis=1)
            col_sums = df_matrix.sum(axis=0)
            cells_with_connections = list(set(
                list(df_matrix.index[row_sums > 0]) + 
                list(df_matrix.columns[col_sums > 0])
            ))
            # Preserve original order
            cells_with_connections = [c for c in cell_types if c in cells_with_connections]
        
        if cells_with_connections:
            df_matrix = df_matrix.loc[cells_with_connections, cells_with_connections]
            matrix = df_matrix.values
            cell_types = cells_with_connections
    
    # Filter out isolated nodes
    total_weights = [matrix[i, :].sum() + matrix[:, i].sum() for i in range(len(cell_types))]
    connected_indices = [i for i, w in enumerate(total_weights) if w > 0]
    
    if not connected_indices:
        # Return an empty figure when there are no connections
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"No connections found for '{title}'", ha='center', va='center', fontsize=14)
        ax.axis('off')
        plt.title(title, fontsize=16)
        return fig
    
    # Keep only cells that have connections
    connected_cell_types = [cell_types[i] for i in connected_indices]
    connected_matrix = matrix[np.ix_(connected_indices, connected_indices)]
    
    # Reordering: match the color order exactly to the cell order
    if sources_use is not None and targets_use is not None:
        # Get the union of cells included in source/target
        relevant_cells = set(sources_use) | set(targets_use)
        
        if sorted_order is not None:
            # From sorted_order, take in order only the cells included in source/target that also have connections
            final_cell_types = [cell for cell in sorted_order 
                              if cell in relevant_cells and cell in connected_cell_types]
            print(f"[CHORD DEBUG] sorted_order: {sorted_order}")
            print(f"[CHORD DEBUG] sources_use: {sources_use}")
            print(f"[CHORD DEBUG] targets_use: {targets_use}")
            print(f"[CHORD DEBUG] relevant_cells (union): {relevant_cells}")
            print(f"[CHORD DEBUG] final_cell_types (sorted by cell order): {final_cell_types}")
        else:
            # Use the order of connected_cell_types when there is no sorted_order
            final_cell_types = [cell for cell in connected_cell_types if cell in relevant_cells]
            print(f"[CHORD DEBUG] Without sorted_order - final_cell_types: {final_cell_types}")
    elif sorted_order is not None:
        # Normal sorted_order handling
        valid_cells = [cell for cell in sorted_order if cell in connected_cell_types]
        remaining_cells = [cell for cell in connected_cell_types if cell not in valid_cells]
        final_cell_types = valid_cells + remaining_cells
        print(f"[CHORD DEBUG] Normal sorted_order - final_cell_types: {final_cell_types}")
    else:
        final_cell_types = connected_cell_types
        print(f"[CHORD DEBUG] No ordering - final_cell_types: {final_cell_types}")
    
    # Build an index mapping and reorder the matrix
    if final_cell_types != connected_cell_types:
        idx_map = {cell: i for i, cell in enumerate(connected_cell_types)}
        reorder_idx = [idx_map[cell] for cell in final_cell_types]
        final_matrix = connected_matrix[np.ix_(reorder_idx, reorder_idx)]
    else:
        final_matrix = connected_matrix
    
    # Set up color mapping (generate base colors from cmap, override with color_use if given)
    try:
        cmap = cm.get_cmap(cmap_name)
    except Exception:
        cmap = cm.get_cmap('tab10')

    new_color_use = {}
    for i, cell in enumerate(final_cell_types):
        n_colors = min(cmap.N, 20) if hasattr(cmap, 'N') else 10
        new_color_use[cell] = cmap(i % n_colors / max(1, n_colors - 1))

    # Override with the provided color mapping if given (takes priority)
    if color_use is not None and isinstance(color_use, dict):
        for cell, col in color_use.items():
            if cell in new_color_use:
                new_color_use[cell] = col

    color_use = new_color_use
    
    # Create the DataFrame
    matrix_df = pd.DataFrame(final_matrix, index=final_cell_types, columns=final_cell_types)
    
    try:
        # Set the figure size
        plt.figure(figsize=figsize)
        
        # Import pycirclize
        from pycirclize import Circos
        from pycirclize.parser import Matrix as PyMatrix
        
        # Build a custom color dict - for sectors
        sector_colors = {}
        for cell in final_cell_types:
            if cell in color_use:
                sector_colors[cell] = color_use[cell]
            else:
                sector_colors[cell] = (0.7, 0.7, 0.7, 1.0)  # default is gray
        
        print(f"[CHORD DEBUG] Final sector_colors: {sector_colors}")
        print(f"[CHORD DEBUG] First 3 sector colors:")
        for i, (cell, color) in enumerate(list(sector_colors.items())[:3]):
            print(f"  {i+1}. {cell}: {color}")
        
        # Set up link_kws for the chord diagram
        link_kws = {
            'direction': 1,
            'alpha': alpha_edge  # set the link transparency
        }
        
        # Whether to display a black outline on links
        if show_edge_border:
            link_kws['ec'] = "black"
            link_kws['lw'] = edge_border_width
        else:
            link_kws['ec'] = "none"
            link_kws['lw'] = 0
        
        # Convert sector_color into a format matplotlib can handle
        converted_sector_colors = {}
        for cell, color in sector_colors.items():
            if isinstance(color, tuple):
                if len(color) == 3:
                    # Convert RGB to a hex color code
                    converted_sector_colors[cell] = mcolors.rgb2hex(color)
                elif len(color) == 4:
                    # Convert RGBA to a hex color code
                    converted_sector_colors[cell] = mcolors.rgb2hex(color[:3])
            else:
                # Use as-is
                converted_sector_colors[cell] = color
        
        # Convert the matrix to pycirclize's Matrix format
        py_matrix = PyMatrix(matrix_df)
        
        # Create the chord diagram (set the space parameter)
        chord_diagram = Circos.chord_diagram(
            py_matrix,
            space=space,  # set spacing between cells
            endspace=True,  # add space after the last cell too
            cmap=converted_sector_colors,  # colormap - specify sector colors
            r_lim=(97, 100),  # radius range
            link_kws=link_kws,  # link properties (includes alpha and outline settings)
        )
        
        # Plot
        chord_diagram.plotfig()
        
        # Set the title
        plt.title(title, fontsize=16, pad=20)
        plt.tight_layout()
        
        # Return the figure
        return plt.gcf()
        
    except Exception as e:
        print(f"Chord diagram generation error: {str(e)}")
        print(traceback.format_exc())
        
        # Return an empty figure on error
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Chord diagram generation error: {str(e)}", 
                ha='center', va='center', fontsize=12, wrap=True)
        ax.axis('off')
        plt.title(title, fontsize=16)
        return fig



def netAnalysis_signalingRole_heatmap(
    net, 
    signaling=None, 
    pattern="outgoing",
    title=None,
    color_heatmap=None,
    thresh=0.05,
    width=10, 
    height=6,
    font_size=10, 
    cluster_rows=True, 
    cluster_cols=True,
    display_numbers=False,
    slot_name="netP",
    sorted_order=None,
    cmap_name=None,
    sources_use=None,
    targets_use=None
):
    """
    Complete redesign of the heatmap function using direct matplotlib control
    to ensure perfect alignment between heatmap and bar plots.
    
    Parameters
    ----------
    net : dict
        CellChat object with network information
    signaling : list or None
        Specific signaling pathways to analyze. If None, analyze all pathways.
    pattern : str
        "outgoing" or "incoming" signaling analysis
    title : str or None
        Title for the plot
    color_heatmap : str or list
        Color mapping for the heatmap
    thresh : float
        Threshold for significance filtering
    width : float
        Width of the plot
    height : float
        Height of the plot
    font_size : float
        Base font size for the plot
    cluster_rows : bool
        Whether to cluster rows
    cluster_cols : bool
        Whether to cluster columns
    display_numbers : bool
        Whether to display the values in the heatmap cells
    slot_name : str
        Slot name where network information is stored
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure with the heatmap
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import matplotlib.gridspec as gridspec
    from scipy.cluster.hierarchy import linkage, leaves_list
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    import traceback
    
    try:
        # Check if necessary data exists
        if slot_name not in net:
            raise ValueError(f"Slot '{slot_name}' not found in net object")
        
        # Get cell types
        if 'net' in net and 'dimnames' in net['net'] and len(net['net']['dimnames']) > 0:
            all_cell_types = list(net['net']['dimnames'][0])  # explicitly convert to a list
        else:
            raise ValueError("Cell type information not found in network data")
        
        # Apply filtering for contribution analysis - pattern-specific filtering
        if sources_use is not None or targets_use is not None:
            if pattern == "outgoing":
                # For outgoing (sources sending), filter by sources_use only
                if sources_use is not None:
                    cell_types = [ct for ct in all_cell_types if ct in sources_use]
                else:
                    cell_types = all_cell_types
            elif pattern == "incoming":
                # For incoming (targets receiving), filter by targets_use only  
                if targets_use is not None:
                    cell_types = [ct for ct in all_cell_types if ct in targets_use]
                else:
                    cell_types = all_cell_types
            else:
                cell_types = all_cell_types
        else:
            cell_types = all_cell_types
        
        # Create mapping from original indices to filtered indices
        cell_type_indices = {ct: i for i, ct in enumerate(all_cell_types)}
        filtered_indices = [cell_type_indices[ct] for ct in cell_types]
        
        # Get pathway information
        if signaling is None:
            if 'pathways' in net[slot_name]:
                pathway_names = list(net[slot_name]['pathways'])
                # Convert to a list of strings
                pathway_names = [str(p) for p in pathway_names]
            else:
                raise ValueError("No pathway information found in the network object")
        else:
            # Filter to specified pathways
            if 'pathways' in net[slot_name]:
                all_paths = list(net[slot_name]['pathways'])
                # Convert to strings
                all_paths = [str(p) for p in all_paths]
                signaling = [str(s) for s in signaling]
                
                pathway_names = [p for p in signaling if p in all_paths]
                if not pathway_names:
                    raise ValueError("None of the specified pathways found in the network")
            else:
                pathway_names = [str(s) for s in signaling]
        
        # Prepare data for the heatmap
        if 'prob' in net[slot_name]:
            prob = net[slot_name]['prob']
        elif 'prob' in net['net']:
            # Use general network probability
            prob = net['net']['prob']
        else:
            raise ValueError("Probability matrix not found in the network object")
        
        # Ensure prob is numpy array
        prob = np.array(prob, dtype=float)
        
        # Filter by pathway if signaling is specified
        pathway_indices = []
        if signaling is not None and 'pathways' in net[slot_name]:
            all_paths = [str(p) for p in net[slot_name]['pathways']]
            
            for p in pathway_names:
                if p in all_paths:
                    idx = all_paths.index(p)
                    if prob.ndim == 3 and idx < prob.shape[2]:
                        pathway_indices.append(idx)
            
            if not pathway_indices:
                raise ValueError("None of the specified pathways found or valid")
            
            # Filter the prob array by pathway indices
            if prob.ndim == 3:
                prob = prob[:, :, pathway_indices]
                # Update pathway names to match filtered probabilities
                pathway_names = [all_paths[i] for i in pathway_indices]
        
        # Apply thresholding if pval is available
        if 'pval' in net[slot_name]:
            pval = net[slot_name]['pval']
            # Apply the same filtering as for prob
            if signaling is not None and 'pathways' in net[slot_name] and pval.ndim == 3:
                pval = pval[:, :, pathway_indices]
            
            # Apply threshold
            prob_filtered = prob.copy()
            prob_filtered[pval > thresh] = 0
        else:
            prob_filtered = prob
        
        # Calculate signaling contribution matrix based on pattern
        if prob_filtered.ndim == 3:
            # 3D case - multiple pathways in prob
            num_pathways = prob_filtered.shape[2]
            
            # Create matrix for heatmap [filtered_cell_types × pathways]
            contribution = np.zeros((len(cell_types), num_pathways), dtype=float)
            
            if pattern == "outgoing":
                # For outgoing, sum over each row (sender) for filtered cells only
                for i, cell_idx in enumerate(filtered_indices):
                    for j in range(num_pathways):
                        contribution[i, j] = np.sum(prob_filtered[cell_idx, :, j])
            else:  # incoming
                # For incoming, sum over each column (receiver) for filtered cells only
                for i, cell_idx in enumerate(filtered_indices):
                    for j in range(num_pathways):
                        contribution[i, j] = np.sum(prob_filtered[:, cell_idx, j])
            
            # Ensure pathway_names is the correct length
            if len(pathway_names) > num_pathways:
                pathway_names = pathway_names[:num_pathways]
            elif len(pathway_names) < num_pathways:
                pathway_names = pathway_names + [f"Pathway_{i}" for i in range(len(pathway_names), num_pathways)]
        else:
            # 2D case - only one pathway in prob
            
            # Create matrix for heatmap [filtered_cell_types × 1]
            if pattern == "outgoing":
                # For outgoing, sum over each row (sender) for filtered cells only
                contribution = np.array([np.sum(prob_filtered[cell_idx, :]) for cell_idx in filtered_indices]).reshape(-1, 1)
            else:  # incoming
                # For incoming, sum over each column (receiver) for filtered cells only
                contribution = np.array([np.sum(prob_filtered[:, cell_idx]) for cell_idx in filtered_indices]).reshape(-1, 1)
            
            # If only one pathway, use its name
            if len(pathway_names) == 1:
                pathway_names = pathway_names
            else:
                pathway_names = ["Pathway"]
        
        # cell_types should now match the contribution matrix rows exactly
        # (no adjustment needed since we filtered properly above)
        
        # Create pandas DataFrame for better handling
        df_contribution = pd.DataFrame(
            contribution, 
            index=cell_types,
            columns=pathway_names
        )
        
        # Convert to float explicitly
        df_contribution = df_contribution.astype(float)
        
        # Check for invalid values
        if np.any(np.isnan(df_contribution.values)) or np.any(np.isinf(df_contribution.values)):
            df_contribution = df_contribution.replace([np.inf, -np.inf], 0).fillna(0)

        # Apply sorted_order if provided
        if sorted_order is not None:
            # Get valid cell types from sorted_order (those that are in the data)
            valid_sorted = [cell for cell in sorted_order if cell in df_contribution.index]
            
            # Get remaining cells (those not in sorted_order)
            remaining_cells = [cell for cell in df_contribution.index if cell not in valid_sorted]
            
            # Create new order combining valid_sorted and remaining_cells
            new_order = valid_sorted + remaining_cells
            
            # Reindex dataframe
            df_contribution = df_contribution.reindex(new_order)
        
        # Row-scale the values (normalize each row)
        df_norm = pd.DataFrame(index=df_contribution.index, columns=df_contribution.columns, dtype=float)
        for i, row in enumerate(df_contribution.index):
            row_values = df_contribution.loc[row, :].values
            row_max = np.max(row_values)
            if row_max > 0:
                df_norm.loc[row, :] = row_values / row_max
            else:
                df_norm.loc[row, :] = 0.0
        
        # Calculate row and column sums for bar plots
        row_sums = df_contribution.sum(axis=1)  # Cell type totals
        col_sums = df_contribution.sum(axis=0)  # Pathway totals
        
        # Apply clustering if requested
        if cluster_rows or cluster_cols:
            try:
                if cluster_rows and len(df_norm) > 1:
                    # Use scipy's linkage for hierarchical clustering
                    row_data = df_norm.values.astype(float)
                    row_linkage = linkage(row_data, method='average')
                    row_order = leaves_list(row_linkage)
                    # Reorder rows
                    df_norm = df_norm.iloc[row_order, :]
                    row_sums = row_sums.iloc[row_order]
                
                if cluster_cols and df_norm.shape[1] > 1:
                    # Cluster columns (pathways)
                    col_data = df_norm.values.T.astype(float)
                    col_linkage = linkage(col_data, method='average')
                    col_order = leaves_list(col_linkage)
                    # Reorder columns
                    df_norm = df_norm.iloc[:, col_order]
                    col_sums = col_sums.iloc[col_order]
            except Exception as e:
                print(f"Clustering error: {str(e)}")
                # Continue without clustering
        
        # Now we have our final data frame with correct order
        # Store the final cell and pathway orders
        final_cell_order = df_norm.index.tolist()
        final_pathway_order = df_norm.columns.tolist()
        
        # Transpose the data for our visualization
        df_t = df_norm.T
        
        # Prepare colors for heatmap
        if color_heatmap is None:
            # Default to YlOrRd colormap for heatmap
            cmap_name = "YlOrRd"
        else:
            cmap_name = color_heatmap
            
        try:
            cmap = plt.get_cmap(cmap_name)
        except:
            print(f"Warning: Colormap '{cmap_name}' not found, using YlOrRd instead.")
            cmap = plt.get_cmap("YlOrRd")
            
        cmap = plt.get_cmap(cmap_name)
        
        # ==== Create figure with direct matplotlib control ====
        fig = plt.figure(figsize=(width, height))
        
        # Create layout with precise control
        # Main heatmap takes most space, with margins for bars
        heatmap_left = 0.15   # Left margin for y-labels
        heatmap_bottom = 0.15 # Bottom margin for x-labels
        heatmap_width = 0.65  # Width of heatmap
        heatmap_height = 0.65 # Height of heatmap
        
        # Top bar takes same width as heatmap, small height
        top_bar_height = 0.1
        
        # Right bar takes same height as heatmap, small width
        right_bar_width = 0.1
        
        # Create the axes with precise positioning
        ax_heatmap = fig.add_axes([heatmap_left, heatmap_bottom, heatmap_width, heatmap_height])
        ax_top = fig.add_axes([heatmap_left, heatmap_bottom + heatmap_height + 0.01, heatmap_width, top_bar_height])
        ax_right = fig.add_axes([heatmap_left + heatmap_width + 0.01, heatmap_bottom, right_bar_width, heatmap_height])
        
        # Add colorbar
        cbar_ax = fig.add_axes([heatmap_left + heatmap_width + right_bar_width + 0.05, heatmap_bottom, 0.02, heatmap_height])
        
        # Axes for labels/titles
        title_ax = fig.add_axes([0, 0.9, 1, 0.1])
        title_ax.axis('off')
        
        # Draw the main heatmap
        # Convert dataframe to numpy array for direct plotting
        data = df_t.values
        
        # Create a normalized colormap
        norm = mcolors.Normalize(vmin=0, vmax=1)
        
        # Draw heatmap as a pcolormesh
        x_positions = np.arange(len(final_cell_order) + 1)
        y_positions = np.arange(len(final_pathway_order) + 1)
        
        mesh = ax_heatmap.pcolormesh(x_positions, y_positions, data, cmap=cmap, norm=norm)
        
        # Add text annotations if requested
        if display_numbers:
            for i in range(len(final_pathway_order)):
                for j in range(len(final_cell_order)):
                    ax_heatmap.text(j + 0.5, i + 0.5, f"{data[i, j]:.2f}", 
                                   ha="center", va="center", 
                                   fontsize=font_size-2)
        
        # Set labels on the axes
        ax_heatmap.set_xticks(np.arange(len(final_cell_order)) + 0.5)
        ax_heatmap.set_yticks(np.arange(len(final_pathway_order)) + 0.5)
        
        ax_heatmap.set_xticklabels(final_cell_order, rotation=45, ha='right', fontsize=font_size-1)
        ax_heatmap.set_yticklabels(final_pathway_order, fontsize=font_size-1)
        
        # Add a colorbar
        cb = plt.colorbar(mesh, cax=cbar_ax)
        cb.set_label("Relative Signaling Strength", fontsize=font_size-1)
        
        # Draw the top bar (cell types)
        cell_sums = row_sums.reindex(final_cell_order).values
        bars_top = ax_top.bar(np.arange(len(final_cell_order)) + 0.5, cell_sums, 
                             width=0.8, align='center', color='skyblue')
        
        # Make the top axis match the heatmap exactly
        ax_top.set_xlim(0, len(final_cell_order))
        ax_top.set_xticks([])
        ax_top.set_title(f"{pattern.capitalize()} Signaling Strength", fontsize=font_size)
        ax_top.spines['top'].set_visible(False)
        ax_top.spines['right'].set_visible(False)
        
        # Draw the right bar (pathways)
        pathway_sums = col_sums.reindex(final_pathway_order).values
        bars_right = ax_right.barh(np.arange(len(final_pathway_order)) + 0.5, pathway_sums, 
                                 height=0.8, align='center', color='lightgrey')
        
        # Make the right axis match the heatmap exactly
        ax_right.set_ylim(0, len(final_pathway_order))
        ax_right.set_yticks([])
        ax_right.set_title("Pathway\nStrength", fontsize=font_size, rotation=-90, 
                         x=1.4, y=0.5, ha='center', va='center')
        ax_right.spines['top'].set_visible(False)
        ax_right.spines['right'].set_visible(False)
        
        # Add overall title
        if title:
            title_text = title
        else:
            pattern_title = "Outgoing" if pattern == "outgoing" else "Incoming"
            signaling_title = f"Signaling Pathways: {', '.join(final_pathway_order[:3])}" + (f" + {len(final_pathway_order)-3} more" if len(final_pathway_order) > 3 else "")
            title_text = f"{pattern_title} Signaling Contribution - {signaling_title}"
            
        title_ax.text(0.5, 0.5, title_text, ha='center', va='center', fontsize=font_size+2)
        
        return fig
    
    except Exception as e:
        print(f"Error in netAnalysis_signalingRole_heatmap_transpose: {str(e)}")
        print(traceback.format_exc())
        
        # Create an error figure
        fig, ax = plt.subplots(figsize=(width, height))
        ax.text(0.5, 0.5, f"Error generating heatmap:\n{str(e)}", 
               ha='center', va='center', fontsize=12, wrap=True)
        ax.axis('off')
        return fig



def plot_network_centrality(network_summary, figsize=(12, 8)):
    """
    Draws network centrality for each cell type
    
    Parameters
    ----------
    network_summary : dict
        Network aggregation results
    figsize : tuple
        Figure size
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object for the plot
    """
    try:
        if 'network_centrality' not in network_summary or network_summary['network_centrality'].empty:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No valid network centrality data available", ha='center', va='center')
            ax.axis('off')
            plt.title('Network Centrality Measures')
            return fig
            
        centrality_df = network_summary['network_centrality']
        
        if len(centrality_df) == 0:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No valid network centrality data available", ha='center', va='center')
            ax.axis('off')
            plt.title('Network Centrality Measures')
            return fig
        
        # Check which columns are available
        available_cols = ['cell_type']
        expected_cols = {
            'degree': ['degree'],
            'in_degree': ['in_degree', 'indeg'],
            'out_degree': ['out_degree', 'outdeg'],
            'betweenness': ['betweenness'],
            'eigenvector': ['eigenvector', 'eigen'],
            'hub': ['hub'],
            'authority': ['authority'],
            'page_rank': ['page_rank'],
            'flowbet': ['flowbet'],
            'info': ['info']
        }
        
        # Determine available centrality metrics based on the DataFrame's columns
        col_mapping = {}
        for display_name, possible_cols in expected_cols.items():
            for col in possible_cols:
                if col in centrality_df.columns:
                    col_mapping[col] = display_name
                    available_cols.append(col)
                    break
        
        if len(available_cols) <= 1:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No centrality metrics found", ha='center', va='center')
            ax.axis('off')
            plt.title('Network Centrality Measures')
            return fig
        
        # Reshape the data
        centrality_df_melt = pd.melt(
            centrality_df, 
            id_vars=['cell_type'], 
            value_vars=[col for col in available_cols if col != 'cell_type'],
            var_name='centrality_type',
            value_name='value'
        )
        
        # Replace column names using the mapping
        centrality_df_melt['centrality_type'] = centrality_df_melt['centrality_type'].map(
            lambda x: col_mapping.get(x, x)
        )
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Draw a grouped bar chart
        sns.barplot(
            data=centrality_df_melt,
            x='cell_type',
            y='value',
            hue='centrality_type',
            ax=ax
        )
        
        plt.title('Network Centrality Measures for Cell Types')
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Centrality Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        return fig
    except Exception as e:
        import traceback
        print(f"Error creating network centrality plot: {str(e)}")
        print(traceback.format_exc())
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Error creating network centrality plot: {str(e)}", ha='center', va='center', wrap=True)
        ax.axis('off')
        plt.title('Network Centrality Measures')
        return fig


def plot_lr_contribution(network_summary, top_n=20, figsize=(12, 8)):
    """
    Draws ligand-receptor pair contributions as a bar chart (improved version)
    
    Parameters
    ----------
    network_summary : dict
        Network aggregation results
    top_n : int
        Number of top pairs to display
    figsize : tuple
        Figure size
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object for the plot
    """

    
    try:
        # Get the contribution data
        if 'lr_contribution' not in network_summary or np.all(network_summary['lr_contribution'] == 0):
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No valid LR contribution data available", ha='center', va='center')
            ax.axis('off')
            plt.title('Ligand-Receptor Contributions')
            return fig
        
        # Get ligand-receptor pair information
        lr_pairs = {}
        
        # 1. Prefer the directly passed LR name dict
        if 'lr_names' in network_summary and isinstance(network_summary['lr_names'], dict):
            lr_pairs = network_summary['lr_names']
        
        # 2. Get LR info from results (backup)
        elif 'results' in network_summary and not network_summary['results'].empty:
            results = network_summary['results']
            # Extract LR info from the results
            if all(col in results.columns for col in ['interaction_name', 'ligand', 'receptor']):
                for idx, row in results.iterrows():
                    lr_pairs[row['interaction_name']] = f"{row['ligand']}-{row['receptor']}"
        
        # Get interaction names
        interaction_names = []
        
        # 1. Prefer the directly passed interaction name list
        if 'interaction_names' in network_summary and isinstance(network_summary['interaction_names'], (list, np.ndarray)):
            interaction_names = network_summary['interaction_names']
        # 2. Get interaction names from dimnames[2] (backup)
        elif 'net' in network_summary and 'dimnames' in network_summary['net'] and len(network_summary['net']['dimnames']) > 2:
            interaction_names = network_summary['net']['dimnames'][2]
        
        # Get LR contribution data and build the DataFrame
        lr_contrib_data = []
        
        for i, val in enumerate(network_summary['lr_contribution']):
            if val > 0:
                # Get the interaction name
                interaction_name = interaction_names[i] if i < len(interaction_names) else f"Interaction_{i+1}"
                
                # Get the LR name
                # 1. Get it from the lr_pairs dict
                if interaction_name in lr_pairs:
                    lr_name = lr_pairs[interaction_name]
                # 2. Use the interaction name itself
                else:
                    lr_name = interaction_name
                    
                # Get pathway info (if available)
                pathway_info = ""
                if 'results' in network_summary and not network_summary['results'].empty:
                    if all(col in network_summary['results'].columns for col in ['interaction_name', 'pathway_name']):
                        matching_rows = network_summary['results'][
                            network_summary['results']['interaction_name'] == interaction_name
                        ]
                        if not matching_rows.empty and 'pathway_name' in matching_rows.iloc[0]:
                            pathway_info = matching_rows.iloc[0]['pathway_name']
                
                # Add to the contribution data
                lr_contrib_data.append({
                    'interaction_name': interaction_name,
                    'lr_name': lr_name,
                    'pathway': pathway_info,
                    'interaction_prob_normalized': val
                })
        
        if not lr_contrib_data:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No valid LR contribution data available", ha='center', va='center')
            ax.axis('off')
            plt.title('Ligand-Receptor Contributions')
            return fig
        
        # Build the DataFrame and sort descending
        lr_contrib_df = pd.DataFrame(lr_contrib_data)
        lr_contrib_df = lr_contrib_df.sort_values('interaction_prob_normalized', ascending=True).tail(top_n)

        
        # Build display labels
        display_labels = lr_contrib_df['lr_name'].tolist()
        
        # Dynamically adjust figure height (proportional to the number of pairs)
        height = max(figsize[1], 0.3 * len(display_labels) + 3)
        adjusted_figsize = (figsize[0], height)
        
        # Create the figure
        fig, ax = plt.subplots(figsize=adjusted_figsize)
        
        # Colormap (with viridis, higher values are brighter)
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(lr_contrib_df)))
        
        # Draw as a horizontal bar chart (displayed in descending order of value)
        bars = ax.barh(
            range(len(display_labels)),  # reverse the Y-axis positions
            lr_contrib_df['interaction_prob_normalized'].values,
            color=colors
        )
        
        # Set the Y-axis labels
        ax.set_yticks(range(len(display_labels)))
        ax.set_yticklabels(display_labels)
        
        # Display values on the bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            label_x_pos = width + 0.05
            ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, f"{width:.2f}", 
                    va='center', fontsize=14)
        
        # Set axis labels, etc.
        ax.set_xlabel('Contribution Strength', fontsize=18)
        ax.set_title(f'Top {min(top_n, len(lr_contrib_df))} Ligand-Receptor Contributions', fontsize=20)
        
        # Adjust Y-axis label settings (to accommodate long names)
        plt.yticks(fontsize=18)
        plt.xticks(fontsize=16)
        plt.tight_layout()
        
        # Style adjustments
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_axisbelow(True)  # put grid lines behind the bars
        
        return fig
    except Exception as e:
        print(f"Error creating LR contribution plot: {str(e)}")
        print(traceback.format_exc())
        
        # On error, return an empty plot with an explanation
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Error creating LR contribution plot: {str(e)}", ha='center', va='center', wrap=True)
        ax.axis('off')
        plt.title('Ligand-Receptor Contributions')
        return fig


def plotGeneExpression(result, signaling, cellchatdb=None, group_by=None, cmap_name='tab10'):
    """
    Function to visualize gene expression using Scanpy violin plots (improved version)
    Combines all genes into a single plot, stacking each violin plot vertically
    
    Parameters
    ----------
    result : dict
        CellChat analysis results
    signaling : str
        Signaling pathway name
    cellchatdb : dict, optional
        CellChatDB data (dict including interaction, complex, cofactor, etc.)
    group_by : str, optional
        Column name in obs used to group cells
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        Plot figure
    """
    import scanpy as sc
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import re
    from matplotlib.backends.backend_pdf import PdfPages
    
    # Grouping setup
    if group_by is None:
        # Find an available categorical column
        cat_cols = [col for col in result['adata'].obs.columns if pd.api.types.is_categorical_dtype(result['adata'].obs[col])]
        if cat_cols:
            group_by = cat_cols[0]  # use the first categorical column
        else:
            # When there is no categorical column
            group_by = result['adata'].obs.columns[0]  # use the first column
            print(f"Warning: Using non-categorical column '{group_by}' for grouping")
    
    print(f"Using column '{group_by}' for cell grouping")
    
    # Choose a method to obtain pathway-related genes
    pathway_genes = []
    
    # Method 1: Get directly from CellChatDB (more reliable)
    if cellchatdb is not None and 'interaction' in cellchatdb:
        print(f"Searching for genes related to pathway '{signaling}' in CellChatDB...")
        
        # Search pathways, including partial matches
        pathway_pattern = re.compile(f".*{re.escape(signaling)}.*", re.IGNORECASE)
        matching_interactions = cellchatdb['interaction'][
            cellchatdb['interaction']['pathway_name'].apply(
                lambda x: bool(pathway_pattern.match(str(x))) if pd.notna(x) else False
            )
        ]
        
        if len(matching_interactions) == 0:
            print(f"Warning: No interactions found for pathway '{signaling}' in CellChatDB")
        else:
            print(f"Found {len(matching_interactions)} interactions for pathway pattern '{signaling}'")
            
            # Extract ligands and receptors
            ligands = set()
            receptors = set()
            
            for _, row in matching_interactions.iterrows():
                if pd.notna(row['ligand']):
                    ligands.add(str(row['ligand']))
                if pd.notna(row['receptor']):
                    receptors.add(str(row['receptor']))
            
            # Split complexes (e.g. "COL1A1_COL1A2" -> ["COL1A1", "COL1A2"])
            all_genes = set()
            for gene in ligands.union(receptors):
                if '_' in gene:
                    all_genes.update(gene.split('_'))
                else:
                    all_genes.add(gene)
            
            pathway_genes = list(all_genes)
            print(f"Extracted {len(pathway_genes)} genes from CellChatDB: {', '.join(pathway_genes[:5])}...")
    
    # Method 2: Extract pathway-related genes from the results (backup)
    if not pathway_genes and 'results' in result and isinstance(result['results'], pd.DataFrame):
        print(f"Searching for genes related to pathway '{signaling}' in results...")
        
        # Try both exact and partial matches
        matching_results = result['results'][
            result['results']['interaction_name'].str.contains(signaling, case=False, na=False)
        ]
        
        if 'pathway_name' in result['results'].columns:
            # Also search the pathway_name column
            pathway_matches = result['results'][
                result['results']['pathway_name'].str.contains(signaling, case=False, na=False)
            ]
            matching_results = pd.concat([matching_results, pathway_matches]).drop_duplicates()
        
        if len(matching_results) == 0:
            print(f"Warning: No results found for pathway '{signaling}'")
        else:
            print(f"Found {len(matching_results)} results for pathway pattern '{signaling}'")
            
            # Extract ligands and receptors
            ligands = set()
            receptors = set()
            
            if 'ligand' in matching_results.columns and 'receptor' in matching_results.columns:
                for _, row in matching_results.iterrows():
                    if pd.notna(row['ligand']):
                        ligands.add(str(row['ligand']))
                    if pd.notna(row['receptor']):
                        receptors.add(str(row['receptor']))
                
                # Split complexes
                all_genes = set()
                for gene in ligands.union(receptors):
                    if '_' in gene:
                        all_genes.update(gene.split('_'))
                    else:
                        all_genes.add(gene)
                
                pathway_genes.extend(list(all_genes))
                print(f"Extracted {len(all_genes)} genes from results")
    
    # Method 3: Last resort - try the pathway name directly as a gene name
    if not pathway_genes:
        print(f"Warning: No genes found for pathway '{signaling}'. Trying pathway name as gene...")
        pathway_genes = [signaling]
    
    # Case-insensitive gene matching
    existing_genes = []
    
    # Debug: compare by lowercasing all gene names
    adata_genes_lower = {gene.lower(): gene for gene in result['adata'].var_names}
    
    for gene in pathway_genes:
        # Try both exact and partial matches
        if gene.lower() in adata_genes_lower:
            # Exact match
            existing_genes.append(adata_genes_lower[gene.lower()])
        else:
            # Try a partial match
            matching_genes = [
                adata_genes_lower[g_lower] 
                for g_lower in adata_genes_lower
                if gene.lower() in g_lower or g_lower in gene.lower()
            ]
            existing_genes.extend(matching_genes[:5])  # up to 5 at most
    
    # Remove duplicates
    existing_genes = list(set(existing_genes))
    
    print(f"Found {len(existing_genes)} matching genes in the dataset")
    print(f"Matching genes: {', '.join(existing_genes[:10])}" + ("..." if len(existing_genes) > 10 else ""))
    
    if not existing_genes:
        raise ValueError(f"No genes for pathway {signaling} were found in the dataset.")
    
    # Maximum number of genes to display (adjust as needed)
    max_genes = 20
    genes_to_plot = existing_genes[:max_genes]
    n_genes = len(genes_to_plot)
    
    # Plot all genes into a single figure
    fig = plt.figure(figsize=(12, n_genes * 1.5))
    
    # Set up the GridSpec (only the last row shows labels)
    gs = fig.add_gridspec(n_genes, 1, hspace=0.05)
    
    # Get unique categories from the categorical data
    categories = list(result['adata'].obs[group_by].cat.categories)
    
    # Plotting loop
    for i, gene in enumerate(genes_to_plot):
        ax = fig.add_subplot(gs[i, 0])
        
        # Create an individual violin plot
        sc.pl.violin(
            result['adata'], 
            keys=gene, 
            groupby=group_by, 
            ax=ax,
            show=False,
            palette=cmap_name
        )
        
        # Hide the spines
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        
        # Hide the X-axis labels for all rows except the last
        if i < n_genes - 1:
            ax.set_xlabel('')
            ax.set_xticklabels([])
            ax.set_xticks([])
        else:
            # Rotate and show the X-axis labels for the last row
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Show only the gene name for each plot
        ax.set_title('')
        
        # Set the Y-axis label to the gene name
        ax.set_ylabel(gene, rotation=0, ha='right', va='center', fontsize=10)
    
    # Set the overall title
    plt.suptitle(f"{signaling} Pathway Gene Expression", y=1.01, fontsize=16)
    
    # Adjust margins
    plt.tight_layout()
    
    return fig



def netAnalysis_signalingChanges_scatter(
    merged_cellchat, 
    idents_use=None, 
    signaling_exclude=None, 
    signaling_include=None,
    color_use="teal", 
    use_color_by_pattern=False,  # new parameter: whether to color by pattern
    color_palette="Set1",  # new parameter: name of the color palette to use
    title=None,
    font_size=12,
    dot_size=3,
    max_label=15,
    use_arrows=True,
    figsize=(8, 6)
):
    """
    Identify the signaling changes of specific cell populations
    
    Parameters
    ----------
    merged_cellchat : dict
        Merged CellChat object containing two datasets
    idents_use : str
        Cell population to analyze
    signaling_exclude : list or str, optional
        Signaling pathways to exclude
    signaling_include : list or str, optional
        Signaling pathways to include (takes precedence over exclude)
    color_use : str or dict, optional
        Color for the scatter points (when use_color_by_pattern=False)
    use_color_by_pattern : bool, optional
        Whether to use different colors for each pattern
    color_palette : str, optional
        Name of the color palette to use (e.g., "Set1", "Tab10", "Dark2")
    title : str, optional
        Title for the plot
    font_size : int, optional
        Font size for the text
    dot_size : int, optional
        Size of the dots
    max_label : int, optional
        Maximum number of pathways to label
    use_arrows : bool, optional
        Whether to use arrows to point to data points instead of text boxes
    figsize : tuple, optional
        Figure size (width, height) in inches
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure with signaling changes scatter plot
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    
    # Check if merged object has the right structure
    if not isinstance(merged_cellchat, dict) or 'group1' not in merged_cellchat or 'group2' not in merged_cellchat:
        raise ValueError("Merged CellChat object must contain 'group1' and 'group2' entries")
    
    # Extract data for each group
    result1 = merged_cellchat['group1']['result']
    result2 = merged_cellchat['group2']['result']
    group1_name = merged_cellchat['group1']['name']
    group2_name = merged_cellchat['group2']['name']
    
    # Check if netP exists in both results
    if 'netP' not in result1 or 'netP' not in result2:
        raise ValueError("Network pathway data not found in both datasets")
    
    # Get all pathways from both datasets
    pathways1 = result1['netP'].get('pathways', [])
    pathways2 = result2['netP'].get('pathways', [])
    
    # Convert to list if they are numpy arrays
    if isinstance(pathways1, np.ndarray):
        pathways1 = list(pathways1)
    if isinstance(pathways2, np.ndarray):
        pathways2 = list(pathways2)
    
    # Combine unique pathways
    all_pathways = list(set(pathways1 + pathways2))
    
    # Filter pathways if specified
    if signaling_include is not None:
        if isinstance(signaling_include, str):
            signaling_include = [signaling_include]
        all_pathways = [p for p in all_pathways if p in signaling_include]
    elif signaling_exclude is not None:
        if isinstance(signaling_exclude, str):
            signaling_exclude = [signaling_exclude]
        all_pathways = [p for p in all_pathways if p not in signaling_exclude]
    
    # Get cell types and check if idents_use is valid
    if 'net' not in result1 or 'dimnames' not in result1['net'] or len(result1['net']['dimnames']) == 0:
        raise ValueError("Cell type information not found in first dataset")
    cell_types1 = result1['net']['dimnames'][0]
    
    if 'net' not in result2 or 'dimnames' not in result2['net'] or len(result2['net']['dimnames']) == 0:
        raise ValueError("Cell type information not found in second dataset")
    cell_types2 = result2['net']['dimnames'][0]
    
    # Check if specified cell population exists in both datasets
    if idents_use is None:
        raise ValueError("Must specify a cell population to analyze")
    
    if idents_use not in cell_types1 or idents_use not in cell_types2:
        available_cells = list(set(cell_types1).intersection(set(cell_types2)))
        raise ValueError(
            f"Cell population '{idents_use}' not found in both datasets. Available cell populations: {', '.join(available_cells)}"
        )
    
    # Find the index of the specified cell type in each dataset
    cell_idx1 = list(cell_types1).index(idents_use)
    cell_idx2 = list(cell_types2).index(idents_use)
    
    # === R-faithful two-axis classification ===
    # specificity.out.in (shape):
    #   Shared: both conditions have nonzero outgoing AND nonzero incoming
    #   Outgoing specific: outgoing nonzero in exactly one condition
    #   Incoming specific: incoming nonzero in exactly one condition
    #   Both specific: Outgoing specific AND Incoming specific
    # specificity (color):
    #   {G2} specific: all diffs >= 0 and specificity.out.in != Shared
    #   {G1} specific: all diffs <= 0 and specificity.out.in != Shared
    #   Shared: otherwise
    diff_data = []
    for pathway in all_pathways:
        pathway_idx1 = pathways1.index(pathway) if pathway in pathways1 else -1
        pathway_idx2 = pathways2.index(pathway) if pathway in pathways2 else -1
        if pathway_idx1 == -1 and pathway_idx2 == -1:
            continue
        if pathway_idx1 != -1 and 'prob' in result1['netP']:
            prob1 = result1['netP']['prob'][:, :, pathway_idx1]
        else:
            prob1 = np.zeros((len(cell_types1), len(cell_types1)))
        if pathway_idx2 != -1 and 'prob' in result2['netP']:
            prob2 = result2['netP']['prob'][:, :, pathway_idx2]
        else:
            prob2 = np.zeros((len(cell_types2), len(cell_types2)))

        # Outdeg / indeg for the focal cell (row-sum, col-sum)
        o1 = float(np.sum(prob1[cell_idx1, :]))
        o2 = float(np.sum(prob2[cell_idx2, :]))
        i1 = float(np.sum(prob1[:, cell_idx1]))
        i2 = float(np.sum(prob2[:, cell_idx2]))

        o_diff = o2 - o1
        i_diff = i2 - i1
        # Skip pathways with no change on either axis
        if o_diff == 0 and i_diff == 0:
            continue

        # Presence flags (R: idx.specific = g1*g2, mat.sum = g1+g2)
        out_sum_nonzero = (o1 + o2) != 0
        in_sum_nonzero = (i1 + i2) != 0
        out_shared = (o1 > 0) and (o2 > 0)
        in_shared = (i1 > 0) and (i2 > 0)
        out_specific = out_sum_nonzero and not out_shared
        in_specific = in_sum_nonzero and not in_shared

        if out_specific and in_specific:
            out_in_cat = "Incoming & Outgoing specific"
        elif out_specific:
            out_in_cat = "Outgoing specific"
        elif in_specific:
            out_in_cat = "Incoming specific"
        else:
            out_in_cat = "Shared"

        # Color specificity axis
        if out_in_cat == "Shared":
            spec_cat = "Shared"
        elif (o_diff >= 0) and (i_diff >= 0):
            spec_cat = f"{group2_name} specific"
        elif (o_diff <= 0) and (i_diff <= 0):
            spec_cat = f"{group1_name} specific"
        else:
            spec_cat = "Shared"

        diff_data.append({
            "pathway": pathway,
            "outgoing_diff": o_diff,
            "incoming_diff": i_diff,
            "pattern": out_in_cat,       # shape axis (kept name for back-compat)
            "specificity": spec_cat,     # color axis (new)
        })
    df = pd.DataFrame(diff_data)
    
    # To avoid issues with saving figures, explicitly set backend to Agg
    # This line might be important for some environments
    import matplotlib
    matplotlib.use('Agg')
    
    # Create figure with specified size and a conservative DPI
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    
    # Early return if no data
    if len(df) == 0:
        ax.text(0.5, 0.5, f"No signaling changes found for {idents_use}", 
               ha='center', va='center', fontsize=font_size+2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Differential outgoing interaction strength", fontsize=font_size)
        ax.set_ylabel("Differential incoming interaction strength", fontsize=font_size)
        if title is None:
            title = f"Signaling changes of {idents_use} ({group2_name} vs. {group1_name})"
        ax.set_title(title, fontsize=font_size+2)
        ax.axis('on')
        ax.grid(True, linestyle='--', alpha=0.3)
        return fig
    
    # Safety check for extreme values - clip to reasonable range if necessary
    max_val = df[['outgoing_diff', 'incoming_diff']].abs().max().max()
    if max_val > 1000:  # If values are extremely large
        # Log a warning
        print(f"Warning: Extreme values detected (max: {max_val}). Clipping to ±1000.")
        # Clip values to prevent scaling issues
        df['outgoing_diff'] = df['outgoing_diff'].clip(-1000, 1000)
        df['incoming_diff'] = df['incoming_diff'].clip(-1000, 1000)
    
    # Constrain dot size to reasonable values
    dot_size = min(max(1, dot_size), 10)  # Between 1 and 10
    
    # Calculate absolute values for magnitude
    df['outgoing_abs'] = df['outgoing_diff'].abs()
    df['incoming_abs'] = df['incoming_diff'].abs()
    df['magnitude'] = df['outgoing_abs'] + df['incoming_abs']
    
    # Shape by specificity.out.in, color by specificity (R's scheme)
    markers = {
        'Shared': 'o',
        'Incoming specific': 's',
        'Outgoing specific': '^',
        'Incoming & Outgoing specific': 'D',
    }
    # R defaults: grey (Shared), red (Group1 specific), cyan (Group2 specific)
    r_colors = {
        'Shared': '#1a1a1a',
        f'{group1_name} specific': '#F8766D',
        f'{group2_name} specific': '#00BFC4',
    }

    scatter_plots = {}

    if use_color_by_pattern:
        spec_order = ['Shared', f'{group1_name} specific', f'{group2_name} specific']
        available_specs = [s for s in spec_order if s in df['specificity'].unique()]
        try:
            cmap = plt.get_cmap(color_palette)
            palette_colors = [cmap(i / max(1, len(available_specs) - 1)) for i in range(len(available_specs))]
            spec_colors = {s: palette_colors[i] for i, s in enumerate(available_specs)}
        except Exception:
            spec_colors = {s: r_colors.get(s, 'grey') for s in available_specs}
    else:
        spec_colors = r_colors

    shape_order = ['Shared', 'Incoming specific', 'Outgoing specific', 'Incoming & Outgoing specific']
    for shape_cat in shape_order:
        for spec_cat, color in spec_colors.items():
            subset = df[(df['pattern'] == shape_cat) & (df['specificity'] == spec_cat)]
            if len(subset) == 0:
                continue
            label = f"{spec_cat} ({shape_cat})" if use_color_by_pattern else spec_cat
            scatter = ax.scatter(
                subset['outgoing_diff'],
                subset['incoming_diff'],
                s=dot_size ** 2 * 10,
                c=[color],
                marker=markers[shape_cat],
                alpha=0.75,
                label=label,
                edgecolors='gray',
                linewidths=0.5,
            )
            scatter_plots[(shape_cat, spec_cat)] = scatter
    
    # Add vertical and horizontal reference lines
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # Sort by magnitude to prioritize points with largest values for labeling
    df_sorted = df.sort_values('magnitude', ascending=False)
    
    # Limit number of labels to prevent overcrowding
    max_label = min(max_label, len(df))
    
    # Add pathway labels for top signaling changes
    if use_arrows and len(df_sorted) > 0:
        # Identify points to label (top max_label by magnitude)
        label_data = df_sorted.head(max_label).copy()
        
        if len(label_data) > 0:
            # Get the plot boundaries for text placement
            x_min, x_max = ax.get_xlim()
            y_min, y_max = ax.get_ylim()
            x_range = x_max - x_min
            y_range = y_max - y_min
            
            # For each label point, determine placement based on quadrant
            for i, row in label_data.iterrows():
                x, y = row['outgoing_diff'], row['incoming_diff']
                text = row['pathway']
                
                # Determine quadrant and set text position
                if x >= 0 and y >= 0:  # Top right
                    text_x = x + 0.05 * x_range
                    text_y = y + 0.05 * y_range
                    ha = 'left'
                    va = 'bottom'
                elif x < 0 and y >= 0:  # Top left
                    text_x = x - 0.05 * x_range
                    text_y = y + 0.05 * y_range
                    ha = 'right'
                    va = 'bottom'
                elif x < 0 and y < 0:  # Bottom left
                    text_x = x - 0.05 * x_range
                    text_y = y - 0.05 * y_range
                    ha = 'right'
                    va = 'top'
                else:  # Bottom right
                    text_x = x + 0.05 * x_range
                    text_y = y - 0.05 * y_range
                    ha = 'left'
                    va = 'top'
                
                # Add arrow line
                ax.plot([x, text_x], [y, text_y], 'k-', linewidth=0.5, alpha=0.5)
                
                # Add label text
                ax.text(text_x, text_y, text, fontsize=font_size-2,
                        ha=ha, va=va, alpha=0.9)
    else:
        # Traditional text display without arrows
        for i, row in df_sorted.head(max_label).iterrows():
            x_offset = 0.02 * ax.get_xlim()[1] if row['outgoing_diff'] >= 0 else -0.02 * ax.get_xlim()[0]
            y_offset = 0.02 * ax.get_ylim()[1] if row['incoming_diff'] >= 0 else -0.02 * ax.get_ylim()[0]
            
            ha = 'left' if row['outgoing_diff'] >= 0 else 'right'
            va = 'bottom' if row['incoming_diff'] >= 0 else 'top'
            
            ax.text(
                row['outgoing_diff'] + x_offset,
                row['incoming_diff'] + y_offset,
                row['pathway'],
                fontsize=font_size-2,
                ha=ha,
                va=va
            )
    
    # Set labels and title
    ax.set_xlabel("Differential outgoing interaction strength", fontsize=font_size)
    ax.set_ylabel("Differential incoming interaction strength", fontsize=font_size)
    
    if title is None:
        title = f"Signaling changes of {idents_use} ({group2_name} vs. {group1_name})"
    ax.set_title(title, fontsize=font_size+2)
    
    # Add legend
    ax.legend(title="Patterns", fontsize=font_size-2)
    
    # Add grid and style
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Auto-scale axes with a small margin
    ax.margins(0.15)

    # Apply tight layout to prevent clipping
    plt.tight_layout()

    return fig


# ============================================================
# New visualization functions
# ============================================================

def netVisual_bubble(
    result,
    signaling=None,
    sources_use=None,
    targets_use=None,
    top_n=20,
    sort_by="prob",
    pval_threshold=0.05,
    color_heatmap="YlOrRd",
    dot_size_range=(20, 200),
    font_size=10,
    figsize=(12, 8),
    title=None
):
    """
    Bubble plot of ligand-receptor communication probabilities.
    Equivalent to CellChat R's netVisual_bubble().

    Parameters
    ----------
    result : dict
        CellChat result dictionary.
    signaling : list of str, optional
        Pathway name(s) to filter.
    sources_use, targets_use : list of str, optional
        Cell types to include as sources/targets.
    top_n : int
        Number of top interactions to show.
    sort_by : str
        "prob" (descending) or "pval" (ascending).
    pval_threshold : float
        Filter interactions with pval >= threshold.
    color_heatmap : str
        Colormap name for communication probability.
    dot_size_range : tuple of (min, max)
        Range for dot sizes.
    font_size : int
        Base font size.
    figsize : tuple
        Figure size.
    title : str, optional
        Plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if 'results' not in result or result['results'].empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No interaction data available", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    df = result['results'].copy()

    # Map interaction_name to pathway_name via netP
    if signaling is not None and 'netP' in result and 'pathways' in result['netP']:
        pathways = list(result['netP']['pathways'])
        dimnames = result['net']['dimnames']
        interaction_names = dimnames[2] if len(dimnames) > 2 else []
        prob_net = result['net']['prob']  # (cells, cells, interactions)
        prob_netP = result['netP']['prob']  # (cells, cells, pathways)

        # Find which interactions belong to which pathway by checking non-zero contribution
        valid_interactions = set()
        for pw in signaling:
            if pw in pathways:
                pw_idx = pathways.index(pw)
                pw_prob = prob_netP[:, :, pw_idx]
                # Find interactions that contribute to this pathway
                for k_idx, iname in enumerate(interaction_names):
                    if k_idx < prob_net.shape[2]:
                        inter_prob = prob_net[:, :, k_idx]
                        # If this interaction has overlap with the pathway probability pattern
                        if np.sum(inter_prob * (pw_prob > 0)) > 0:
                            valid_interactions.add(iname)
        df = df[df['interaction_name'].isin(valid_interactions)]

    # Filter by sources/targets
    if sources_use is not None:
        df = df[df['source'].isin(sources_use)]
    if targets_use is not None:
        df = df[df['target'].isin(targets_use)]

    # Filter by pval
    df = df[df['pval'] < pval_threshold]

    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No significant interactions after filtering", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    # Create display columns
    df['lr_pair'] = df['ligand'] + ' - ' + df['receptor']
    df['cell_pair'] = df['source'] + ' -> ' + df['target']
    df['neg_log10_pval'] = -np.log10(df['pval'].clip(lower=1e-300))

    # Sort and take top N
    if sort_by == "prob":
        df = df.sort_values('prob', ascending=False).head(top_n)
    else:
        df = df.sort_values('pval', ascending=True).head(top_n)

    # Aggregate: for each (lr_pair, cell_pair) keep the best
    df = df.groupby(['lr_pair', 'cell_pair'], as_index=False).agg({
        'prob': 'max', 'pval': 'min', 'neg_log10_pval': 'max'
    })

    # Create categorical axes
    lr_pairs_ordered = df.groupby('lr_pair')['prob'].max().sort_values(ascending=False).index.tolist()
    cell_pairs_ordered = df.groupby('cell_pair')['prob'].max().sort_values(ascending=True).index.tolist()

    lr_to_idx = {lr: i for i, lr in enumerate(lr_pairs_ordered)}
    cell_to_idx = {cp: i for i, cp in enumerate(cell_pairs_ordered)}

    df['x'] = df['lr_pair'].map(lr_to_idx)
    df['y'] = df['cell_pair'].map(cell_to_idx)

    # Scale dot sizes
    size_min, size_max = dot_size_range
    neg_log_min = df['neg_log10_pval'].min()
    neg_log_max = df['neg_log10_pval'].max()
    if neg_log_max > neg_log_min:
        df['dot_size'] = size_min + (df['neg_log10_pval'] - neg_log_min) / (neg_log_max - neg_log_min) * (size_max - size_min)
    else:
        df['dot_size'] = (size_min + size_max) / 2

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    scatter = ax.scatter(
        df['x'], df['y'],
        s=df['dot_size'],
        c=df['prob'],
        cmap=color_heatmap,
        edgecolors='gray', linewidths=0.5,
        alpha=0.85
    )

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Communication Prob.', fontsize=font_size - 1)

    # Size legend
    size_vals = np.linspace(neg_log_min, neg_log_max, 4)
    size_dots = size_min + (size_vals - neg_log_min) / max(neg_log_max - neg_log_min, 1e-10) * (size_max - size_min)
    legend_elements = []
    for sv, sd in zip(size_vals, size_dots):
        legend_elements.append(
            plt.scatter([], [], s=sd, c='gray', alpha=0.5, edgecolors='gray',
                       label=f'{sv:.1f}')
        )
    legend = ax.legend(
        handles=legend_elements,
        title='-log10(p)',
        loc='upper left',
        bbox_to_anchor=(1.15, 1),
        fontsize=font_size - 2,
        title_fontsize=font_size - 1,
        frameon=True
    )

    # Axes
    ax.set_xticks(range(len(lr_pairs_ordered)))
    ax.set_xticklabels(lr_pairs_ordered, rotation=90, ha='center', fontsize=font_size - 1)
    ax.set_yticks(range(len(cell_pairs_ordered)))
    ax.set_yticklabels(cell_pairs_ordered, fontsize=font_size - 1)
    ax.set_xlabel('Ligand - Receptor', fontsize=font_size)
    ax.set_ylabel('Source -> Target', fontsize=font_size)

    if title:
        ax.set_title(title, fontsize=font_size + 2)

    plt.tight_layout()
    return fig


def compareInteractions(
    result1,
    result2,
    group1_name="Group1",
    group2_name="Group2",
    measure="count",
    color_use=None,
    bar_width=0.6,
    font_size=10,
    figsize=(5, 5),
    digits=3,
    title=None,
    ylabel=None,
    show_values=True,
):
    """
    Bar chart comparing total interactions or strength between two conditions.
    R CellChat compareInteractions() equivalent.

    measure='count'  -> number of inferred interactions (sum over all cell-pairs)
    measure='weight' -> total interaction strength
    """
    import matplotlib.pyplot as plt

    def _get_value(result, measure):
        net = result.get('network', {})
        if measure == "count":
            m = net.get('count_matrix')
            default_label = "Number of inferred interactions"
        else:
            m = net.get('strength_matrix')
            default_label = "Interaction strength"
        if m is None:
            return 0.0, default_label
        v = m.values if hasattr(m, 'values') else np.asarray(m)
        return float(np.nansum(v)), default_label

    v1, ylab_default = _get_value(result1, measure)
    v2, _ = _get_value(result2, measure)
    if measure == "weight":
        v1 = round(v1, digits)
        v2 = round(v2, digits)

    if color_use is None:
        color_use = ["#4DBEEE", "#D95319"]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar([group1_name, group2_name], [v1, v2], width=bar_width,
                  color=color_use, edgecolor='white', linewidth=0.5)
    if show_values:
        for b, v in zip(bars, [v1, v2]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.{digits}g}" if measure == "weight" else str(int(v)),
                    ha='center', va='bottom', fontsize=font_size)
    ax.set_ylabel(ylabel or ylab_default, fontsize=font_size)
    ax.tick_params(axis='both', labelsize=font_size)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title:
        ax.set_title(title, fontsize=font_size + 2)
    plt.tight_layout()
    return fig


def netVisual_diffInteraction(
    result1,
    result2,
    group1_name="Group1",
    group2_name="Group2",
    measure="count",
    color_use=None,
    color_edge=("#b2182b", "#2166ac"),
    sources_use=None,
    targets_use=None,
    top=1.0,
    edge_width_max=8,
    vertex_size_max=15,
    vertex_size_min=8,
    alpha_edge=0.6,
    font_size=10,
    figsize=(8, 8),
    title=None,
    cmap_name="tab10",
):
    """
    Circular directed graph showing differential cell-cell interactions
    (group2 - group1). R CellChat netVisual_diffInteraction() equivalent.

    Positive differentials (increased in group2) use color_edge[0] (default red).
    Negative differentials (decreased in group2) use color_edge[1] (default blue).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    def _get_mat(result, measure):
        net = result.get('network', {})
        key = 'count_matrix' if measure == 'count' else 'strength_matrix'
        m = net.get(key)
        if m is None:
            return None, None
        cells = list(m.index) if hasattr(m, 'index') else None
        v = m.values if hasattr(m, 'values') else np.asarray(m)
        return v, cells

    m1, c1 = _get_mat(result1, measure)
    m2, c2 = _get_mat(result2, measure)
    if m1 is None or m2 is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "count/strength matrices missing", ha='center', va='center')
        ax.set_axis_off()
        return fig
    # Align cell order; require matching cell sets
    if c1 != c2:
        common = [c for c in c1 if c in c2]
        idx1 = [c1.index(c) for c in common]
        idx2 = [c2.index(c) for c in common]
        m1 = m1[np.ix_(idx1, idx1)]
        m2 = m2[np.ix_(idx2, idx2)]
        cells = common
    else:
        cells = c1

    net_diff = m2 - m1
    if sources_use is not None:
        keep = [i for i, c in enumerate(cells) if c in sources_use]
        mask = np.ones(len(cells), dtype=bool); mask[keep] = False
        net_diff[mask, :] = 0
    if targets_use is not None:
        keep = [i for i, c in enumerate(cells) if c in targets_use]
        mask = np.ones(len(cells), dtype=bool); mask[keep] = False
        net_diff[:, mask] = 0

    abs_net = np.abs(net_diff)
    nonzero = abs_net[abs_net > 0]
    if nonzero.size == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No differential interactions", ha='center', va='center')
        ax.set_axis_off()
        return fig
    if 0 < top < 1:
        cutoff = np.quantile(nonzero, 1.0 - top)
        net_diff[abs_net < cutoff] = 0

    # Colors for nodes
    cmap = plt.get_cmap(cmap_name)
    if color_use is None:
        node_colors = [cmap(i / max(len(cells) - 1, 1)) for i in range(len(cells))]
    elif isinstance(color_use, dict):
        node_colors = [color_use.get(c, 'grey') for c in cells]
    else:
        node_colors = list(color_use)

    n = len(cells)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos = {cells[i]: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}

    # Node sizes proportional to involvement (sum of abs outgoing+incoming)
    involvement = np.abs(net_diff).sum(axis=0) + np.abs(net_diff).sum(axis=1)
    max_inv = involvement.max() if involvement.max() > 0 else 1.0
    node_sizes = vertex_size_min + (involvement / max_inv) * (vertex_size_max - vertex_size_min)

    fig, ax = plt.subplots(figsize=figsize)

    max_abs = np.abs(net_diff).max()
    if max_abs == 0:
        max_abs = 1.0

    # Draw edges
    for i in range(n):
        for j in range(n):
            v = net_diff[i, j]
            if v == 0:
                continue
            start = pos[cells[i]]
            end = pos[cells[j]]
            width = (abs(v) / max_abs) * edge_width_max
            color = color_edge[0] if v > 0 else color_edge[1]
            if i == j:
                # self-loop: small arc near the node
                cx, cy = start
                loop_r = 0.08
                circ = plt.Circle((cx * 1.08, cy * 1.08), loop_r,
                                  fill=False, ec=color, lw=width, alpha=alpha_edge)
                ax.add_patch(circ)
            else:
                arrow = FancyArrowPatch(
                    start, end,
                    connectionstyle=f"arc3,rad=0.15",
                    arrowstyle='-|>', mutation_scale=10 + width,
                    color=color, alpha=alpha_edge, linewidth=width,
                )
                ax.add_patch(arrow)

    # Draw nodes
    for i, c in enumerate(cells):
        ax.scatter(*pos[c], s=node_sizes[i] ** 2 * 4, c=[node_colors[i]],
                   edgecolors='black', linewidths=0.5, zorder=5)
        # Label outside the circle
        x, y = pos[c]
        label_pos = (x * 1.18, y * 1.18)
        ax.text(label_pos[0], label_pos[1], c, ha='center', va='center',
                fontsize=font_size, zorder=6)

    # Legend for edge colors
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color=color_edge[0], lw=3, label=f'Increased in {group2_name}'),
        Line2D([0], [0], color=color_edge[1], lw=3, label=f'Decreased in {group2_name}'),
    ]
    ax.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.02),
              ncol=2, fontsize=font_size - 1, frameon=False)

    if title is None:
        title = (f"Differential number of interactions ({group2_name} - {group1_name})"
                 if measure == 'count'
                 else f"Differential interaction strength ({group2_name} - {group1_name})")
    ax.set_title(title, fontsize=font_size + 2)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect('equal')
    ax.set_axis_off()
    plt.tight_layout()
    return fig


def netVisual_bubble_comparison(
    result1,
    result2,
    group1_name="Group1",
    group2_name="Group2",
    signaling=None,
    sources_use=None,
    targets_use=None,
    top_n=30,
    sort_by="prob",
    pval_threshold=0.05,
    color_heatmap="Spectral_r",
    dot_size_range=(10, 250),
    font_size=10,
    figsize=(14, 8),
    title=None,
):
    """
    Two-panel bubble plot with shared axes (R CellChat netVisual_bubble
    comparison-mode behaviour): the union of (source→target, LR-pair)
    interactions across both results is plotted on both panels so that
    missing entries in one condition are visibly absent.
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    def _prepare(result, gname):
        if 'results' not in result or result['results'] is None or result['results'].empty:
            return pd.DataFrame()
        df = result['results'].copy()
        if signaling is not None and 'netP' in result and 'pathways' in result['netP']:
            pathways = list(result['netP']['pathways'])
            dimnames = result['net']['dimnames']
            inter_names = dimnames[2] if len(dimnames) > 2 else []
            prob_net = result['net']['prob']
            prob_netP = result['netP']['prob']
            valid = set()
            sig_set = set(signaling) if not isinstance(signaling, str) else {signaling}
            for pw in sig_set:
                if pw in pathways:
                    pw_idx = pathways.index(pw)
                    mask = prob_netP[:, :, pw_idx] > 0
                    for k, iname in enumerate(inter_names):
                        if k < prob_net.shape[2] and (prob_net[:, :, k] * mask).sum() > 0:
                            valid.add(iname)
            df = df[df['interaction_name'].isin(valid)]
        if sources_use is not None:
            df = df[df['source'].isin(sources_use)]
        if targets_use is not None:
            df = df[df['target'].isin(targets_use)]
        df = df[df['pval'] < pval_threshold]
        if df.empty:
            return df
        df['lr_pair'] = df['ligand'] + ' - ' + df['receptor']
        df['cell_pair'] = df['source'] + ' -> ' + df['target']
        df['neg_log10_pval'] = -np.log10(df['pval'].clip(lower=1e-300))
        df = df.groupby(['lr_pair', 'cell_pair'], as_index=False).agg({
            'prob': 'max', 'pval': 'min', 'neg_log10_pval': 'max'
        })
        df['group'] = gname
        return df

    df1 = _prepare(result1, group1_name)
    df2 = _prepare(result2, group2_name)

    if df1.empty and df2.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No significant interactions", ha='center', va='center',
                fontsize=font_size + 2)
        ax.set_axis_off()
        return fig

    # --- UNION of LR pairs and cell pairs for shared axes ---
    combined = pd.concat([df1, df2], ignore_index=True, sort=False)
    key_col = 'prob' if sort_by == 'prob' else 'neg_log10_pval'
    top_lr = (combined.groupby('lr_pair')[key_col].max()
                      .sort_values(ascending=False)
                      .head(top_n).index.tolist())

    df1 = df1[df1['lr_pair'].isin(top_lr)]
    df2 = df2[df2['lr_pair'].isin(top_lr)]

    lr_order = [lr for lr in top_lr
                if lr in set(df1['lr_pair']) | set(df2['lr_pair'])]
    cell_pairs_union = sorted(
        set(df1['cell_pair']).union(set(df2['cell_pair']))
    )

    if not lr_order or not cell_pairs_union:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No interactions to display", ha='center', va='center',
                fontsize=font_size + 2)
        ax.set_axis_off()
        return fig

    lr_idx = {lr: i for i, lr in enumerate(lr_order)}
    cp_idx = {cp: i for i, cp in enumerate(cell_pairs_union)}

    # Color scale across both
    prob_min = combined['prob'].min() if not combined.empty else 0
    prob_max = combined['prob'].max() if not combined.empty else 1
    nl_min = combined['neg_log10_pval'].min() if not combined.empty else 0
    nl_max = combined['neg_log10_pval'].max() if not combined.empty else 1
    size_min, size_max = dot_size_range

    def _size(v):
        if nl_max == nl_min:
            return (size_min + size_max) / 2
        return size_min + (v - nl_min) / (nl_max - nl_min) * (size_max - size_min)

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    cax = fig.add_subplot(gs[0, 2])

    cmap = plt.get_cmap(color_heatmap)
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=prob_min, vmax=prob_max)

    for ax, df, gname in [(ax1, df1, group1_name), (ax2, df2, group2_name)]:
        if not df.empty:
            xs = df['lr_pair'].map(lr_idx).values
            ys = df['cell_pair'].map(cp_idx).values
            sizes = df['neg_log10_pval'].map(_size).values
            ax.scatter(xs, ys, s=sizes, c=df['prob'], cmap=cmap, norm=norm,
                       edgecolors='gray', linewidths=0.4, alpha=0.9)
        ax.set_xticks(range(len(lr_order)))
        ax.set_xticklabels(lr_order, rotation=90, ha='center', fontsize=font_size - 1)
        ax.set_yticks(range(len(cell_pairs_union)))
        ax.set_yticklabels(cell_pairs_union, fontsize=font_size - 1)
        ax.set_title(gname, fontsize=font_size + 1)
        ax.set_xlim(-0.5, len(lr_order) - 0.5)
        ax.set_ylim(-0.5, len(cell_pairs_union) - 0.5)
        ax.grid(True, linestyle=':', linewidth=0.3, alpha=0.5)

    ax2.tick_params(labelleft=False)
    ax1.set_ylabel('Source -> Target', fontsize=font_size)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label('Communication Prob.', fontsize=font_size - 1)

    if title:
        fig.suptitle(title, fontsize=font_size + 2, y=1.02)
    fig.tight_layout()
    return fig


def rankNet(
    result1,
    result2,
    group1_name="Group1",
    group2_name="Group2",
    measure="weight",
    stacked=False,
    sources_use=None,
    targets_use=None,
    signaling=None,
    do_stat=False,
    paired_test=True,
    cutoff_pvalue=0.05,
    tol=0.05,
    thresh=0.05,
    show_raw=False,
    do_flip=True,
    bar_width=0.75,
    font_size=10,
    figsize=(8, 10),
    color1="#4DBEEE",
    color2="#D95319",
    title=None,
    return_data=False,
    top_n=None,
):
    """
    Rank and compare signaling pathway strengths between two conditions.
    Faithful port of CellChat R's rankNet() (mode='comparison', length=2).

    Per pathway:
      1. prob[pval > thresh] := 0  (per condition, on netP)
      2. measure='count' → prob := 1*(prob > 0)
      3. pSum = sum over (source, target)
      4. measure='weight' → pSum_scaled = -1/log(pSum); infinite/negative
         entries are reassigned linearly across [max*1.1, max*1.5] using the
         original-scale rank position (combined across both conditions)
      5. contribution.relative = group2/group1 (drives text colour & sort)
      6. do_stat=True → wilcoxon (paired or unpaired) on flattened prob vectors

    Returns matplotlib Figure (and optional dataframe).
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon, mannwhitneyu

    def get_data(result):
        if 'netP' not in result or 'pathways' not in result['netP']:
            return [], None, None
        pw = list(result['netP']['pathways'])
        prob = np.asarray(result['netP']['prob'], dtype=float).copy()
        pval = result['netP'].get('pval', None)
        if pval is not None:
            pval = np.asarray(pval, dtype=float)
            if pval.shape == prob.shape:
                prob[pval > thresh] = 0
        cells = list(result['net']['dimnames'][0])
        return pw, prob, cells

    pathways1, prob1, cells1 = get_data(result1)
    pathways2, prob2, cells2 = get_data(result2)

    def _filter_st(prob, cells):
        if prob is None:
            return prob
        if sources_use is not None:
            keep = [i for i, c in enumerate(cells) if c in sources_use]
            mask = np.ones(prob.shape[0], dtype=bool)
            mask[keep] = False
            prob[mask, :, :] = 0
        if targets_use is not None:
            keep = [i for i, c in enumerate(cells) if c in targets_use]
            mask = np.ones(prob.shape[1], dtype=bool)
            mask[keep] = False
            prob[:, mask, :] = 0
        return prob

    prob1 = _filter_st(prob1, cells1)
    prob2 = _filter_st(prob2, cells2)

    if measure == "count":
        if prob1 is not None:
            prob1 = (prob1 > 0).astype(float)
        if prob2 is not None:
            prob2 = (prob2 > 0).astype(float)

    pSum_orig = {}
    for pw_list, prob, gi in [(pathways1, prob1, 0), (pathways2, prob2, 1)]:
        if prob is None:
            continue
        for k, pw in enumerate(pw_list):
            pSum_orig.setdefault(pw, [0.0, 0.0])
            pSum_orig[pw][gi] = float(prob[:, :, k].sum())

    all_pathways = list(pSum_orig.keys())
    if signaling is not None:
        sig_set = set(signaling) if not isinstance(signaling, str) else {signaling}
        all_pathways = [p for p in all_pathways if p in sig_set]
    if not all_pathways:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No pathways to compare", ha='center', va='center',
                fontsize=font_size + 2)
        ax.set_axis_off()
        return fig

    pSum1 = np.array([pSum_orig[p][0] for p in all_pathways])
    pSum2 = np.array([pSum_orig[p][1] for p in all_pathways])

    if measure == "weight":
        with np.errstate(divide='ignore', invalid='ignore'):
            ps1 = -1.0 / np.log(pSum1)
            ps2 = -1.0 / np.log(pSum2)
        ps1[np.isnan(ps1)] = 0.0
        ps2[np.isnan(ps2)] = 0.0
        idx1 = np.where(np.isinf(ps1) | (ps1 < 0))[0]
        idx2 = np.where(np.isinf(ps2) | (ps2 < 0))[0]
        finite1 = ps1[(np.isfinite(ps1)) & (ps1 >= 0)]
        finite2 = ps2[(np.isfinite(ps2)) & (ps2 >= 0)]
        finite_all = np.concatenate([finite1, finite2]) if (finite1.size + finite2.size) else np.array([1.0])
        max_val = float(finite_all.max()) if finite_all.size and finite_all.max() > 0 else 1.0
        n_assign = len(idx1) + len(idx2)
        if n_assign > 0:
            values_assign = np.linspace(max_val * 1.1, max_val * 1.5, n_assign)
            orig_concat = np.concatenate([pSum1[idx1], pSum2[idx2]])
            order = np.argsort(orig_concat, kind='stable')
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            ps1[idx1] = values_assign[inv[:len(idx1)]]
            ps2[idx2] = values_assign[inv[len(idx1):]]
    else:
        ps1 = pSum1.copy()
        ps2 = pSum2.copy()

    # --- statistical test ---
    pvalues = np.full(len(all_pathways), np.nan)
    if do_stat and prob1 is not None and prob2 is not None:
        if paired_test and (prob1.shape[0] != prob2.shape[0]):
            raise ValueError(
                "Paired test not applicable to datasets with different cellular compositions. "
                "Set paired_test=False."
            )
        for i, pw in enumerate(all_pathways):
            k1 = pathways1.index(pw) if pw in pathways1 else None
            k2 = pathways2.index(pw) if pw in pathways2 else None
            if k1 is None or k2 is None:
                pvalues[i] = 0.0
                continue
            v1 = prob1[:, :, k1].ravel()
            v2 = prob2[:, :, k2].ravel()
            if paired_test:
                arr = np.column_stack([v1, v2])
                arr = arr[arr.sum(axis=1) != 0]
                if arr.shape[0] > 3 and not np.all(arr[:, 0] == arr[:, 1]):
                    try:
                        pvalues[i] = wilcoxon(arr[:, 0], arr[:, 1]).pvalue
                    except Exception:
                        pvalues[i] = 0.0
                else:
                    pvalues[i] = 0.0
            else:
                v1f = v1[v1 != 0]
                v2f = v2[v2 != 0]
                if len(v1f) > 3 and len(v2f) > 3:
                    try:
                        pvalues[i] = mannwhitneyu(v1f, v2f, alternative='two-sided').pvalue
                    except Exception:
                        pvalues[i] = 0.0
                else:
                    pvalues[i] = 0.0
        pvalues = np.nan_to_num(pvalues, nan=0.0)

    with np.errstate(divide='ignore', invalid='ignore'):
        rel = pSum2 / pSum1
    rel = np.where(np.isfinite(rel), rel, 0.0)

    sort_df = pd.DataFrame({
        '_neg_rel': -rel,
        '_c1': pSum1,
        '_neg_c2': -pSum2,
        '_idx': np.arange(len(all_pathways)),
    })
    order = sort_df.sort_values(['_neg_rel', '_c1', '_neg_c2'])['_idx'].values

    df = pd.DataFrame({
        'name': [all_pathways[i] for i in order],
        'contribution_g1': pSum1[order],
        'contribution_g2': pSum2[order],
        'scaled_g1': ps1[order],
        'scaled_g2': ps2[order],
        'contribution_relative': rel[order],
        'pvalues': pvalues[order],
    })
    df = df[(df['contribution_g1'] + df['contribution_g2']) > 0].reset_index(drop=True)

    if top_n is not None and top_n > 0 and len(df) > top_n:
        df = df.iloc[:top_n].reset_index(drop=True)

    def _text_color(row):
        rv = row['contribution_relative']
        pv = row['pvalues']
        if do_stat:
            if (rv < 1 - tol) and (pv < cutoff_pvalue):
                return color2
            if (rv > 1 + tol) and (pv < cutoff_pvalue):
                return color1
            return 'black'
        if rv < 1 - tol:
            return color2
        if rv > 1 + tol:
            return color1
        return 'black'

    text_colors = [_text_color(r) for _, r in df.iterrows()]
    ylab = 'Information flow' if measure == 'weight' else 'Number of interactions'

    fig, ax = plt.subplots(figsize=figsize)
    n = len(df)
    y_pos = np.arange(n)

    if stacked:
        total = (df['contribution_g1'] + df['contribution_g2']).replace(0, 1)
        f1 = df['contribution_g1'] / total
        f2 = df['contribution_g2'] / total
        if do_flip:
            ax.barh(y_pos, f1, color=color1, label=group1_name, height=bar_width, edgecolor='white', linewidth=0.3)
            ax.barh(y_pos, f2, left=f1, color=color2, label=group2_name, height=bar_width, edgecolor='white', linewidth=0.3)
            ax.axvline(0.5, linestyle='--', color='grey', linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(df['name'], fontsize=font_size)
            for tlbl, c in zip(ax.get_yticklabels(), text_colors):
                tlbl.set_color(c)
            ax.set_xlabel('Relative ' + ylab.lower(), fontsize=font_size)
            ax.invert_yaxis()
        else:
            ax.bar(y_pos, f1, color=color1, label=group1_name, width=bar_width, edgecolor='white', linewidth=0.3)
            ax.bar(y_pos, f2, bottom=f1, color=color2, label=group2_name, width=bar_width, edgecolor='white', linewidth=0.3)
            ax.axhline(0.5, linestyle='--', color='grey', linewidth=0.5)
            ax.set_xticks(y_pos)
            ax.set_xticklabels(df['name'], fontsize=font_size, rotation=45, ha='right')
            for tlbl, c in zip(ax.get_xticklabels(), text_colors):
                tlbl.set_color(c)
            ax.set_ylabel('Relative ' + ylab.lower(), fontsize=font_size)
    else:
        v1 = df['contribution_g1'] if show_raw else df['scaled_g1']
        v2 = df['contribution_g2'] if show_raw else df['scaled_g2']
        h = bar_width / 2
        if do_flip:
            ax.barh(y_pos - h / 2, v1, color=color1, label=group1_name, height=h, edgecolor='white', linewidth=0.3)
            ax.barh(y_pos + h / 2, v2, color=color2, label=group2_name, height=h, edgecolor='white', linewidth=0.3)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(df['name'], fontsize=font_size)
            for tlbl, c in zip(ax.get_yticklabels(), text_colors):
                tlbl.set_color(c)
            ax.set_xlabel(ylab, fontsize=font_size)
            ax.invert_yaxis()
        else:
            ax.bar(y_pos - h / 2, v1, color=color1, label=group1_name, width=h, edgecolor='white', linewidth=0.3)
            ax.bar(y_pos + h / 2, v2, color=color2, label=group2_name, width=h, edgecolor='white', linewidth=0.3)
            ax.set_xticks(y_pos)
            ax.set_xticklabels(df['name'], fontsize=font_size, rotation=45, ha='right')
            for tlbl, c in zip(ax.get_xticklabels(), text_colors):
                tlbl.set_color(c)
            ax.set_ylabel(ylab, fontsize=font_size)

    ax.legend(fontsize=font_size - 1, loc='best', frameon=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if title is None:
        title = f'{ylab}: {group1_name} vs {group2_name}'
    ax.set_title(title, fontsize=font_size + 2)
    plt.tight_layout()

    if return_data:
        out = pd.DataFrame({
            'name': list(df['name']) * 2,
            'contribution': list(df['contribution_g1']) + list(df['contribution_g2']),
            'contribution_scaled': list(df['scaled_g1']) + list(df['scaled_g2']),
            'group': [group1_name] * n + [group2_name] * n,
            'contribution_relative': list(df['contribution_relative']) * 2,
            'pvalues': list(df['pvalues']) * 2,
        })
        return fig, out
    return fig


def netVisual_hierarchy(
    result,
    vertex_receiver=None,
    signaling=None,
    direction="both",
    cmap_name="tab10",
    color_use=None,
    edge_width_max=8,
    alpha_edge=0.6,
    vertex_size_max=6,
    font_size=10,
    figsize=(10, 8),
    sources_use=None,
    targets_use=None,
    sorted_order=None,
    title=None
):
    """
    Hierarchical network centered on a selected cell type.
    Equivalent to CellChat R's netVisual_hierarchy().

    Parameters
    ----------
    result : dict
        CellChat result dictionary.
    vertex_receiver : str
        Central cell type to focus on.
    signaling : list of str, optional
        Pathway(s) to filter. None = aggregate.
    direction : str
        "incoming", "outgoing", or "both".
    color_use : dict, optional
        Cell type -> color mapping.
    edge_width_max : int
        Maximum edge width.
    alpha_edge : float
        Edge transparency.
    vertex_size_max : int
        Maximum node size.
    font_size : int
        Base font size.
    figsize : tuple
        Figure size.
    title : str, optional
        Plot title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if 'net' not in result or 'dimnames' not in result['net']:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No network data available", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    cell_names = list(result['net']['dimnames'][0])
    if vertex_receiver is None:
        vertex_receiver = cell_names[0]
    if vertex_receiver not in cell_names:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Cell type '{vertex_receiver}' not found", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    # Get adjacency matrix
    if signaling is not None and 'netP' in result and 'pathways' in result['netP']:
        pathways = list(result['netP']['pathways'])
        prob = result['netP']['prob']
        adj = np.zeros((len(cell_names), len(cell_names)))
        for pw in signaling:
            if pw in pathways:
                pw_idx = pathways.index(pw)
                adj += prob[:, :, pw_idx]
    else:
        if 'network' in result and 'strength_matrix' in result['network']:
            adj = result['network']['strength_matrix'].values.copy()
        else:
            adj = np.sum(result['netP']['prob'], axis=2)

    recv_idx = cell_names.index(vertex_receiver)

    # Build graph (nodes added only if connected)
    G = nx.DiGraph()

    # Separate incoming and outgoing
    incoming = {}  # source -> weight (source sends TO vertex_receiver)
    outgoing = {}  # target -> weight (vertex_receiver sends TO target)

    for i, src in enumerate(cell_names):
        w = adj[i, recv_idx]
        if w > 0 and src != vertex_receiver:
            incoming[src] = w
    for j, tgt in enumerate(cell_names):
        w = adj[recv_idx, j]
        if w > 0 and tgt != vertex_receiver:
            outgoing[tgt] = w

    # Filter by direction
    if direction == "incoming":
        outgoing = {}
    elif direction == "outgoing":
        incoming = {}

    # Apply source/target filters
    if sources_use is not None:
        incoming = {k: v for k, v in incoming.items() if k in sources_use}
    if targets_use is not None:
        outgoing = {k: v for k, v in outgoing.items() if k in targets_use}

    # Add center node and edges
    G.add_node(vertex_receiver)
    for src, w in incoming.items():
        G.add_edge(src, vertex_receiver, weight=w)
    for tgt, w in outgoing.items():
        G.add_edge(vertex_receiver, tgt, weight=w)

    if not incoming and not outgoing:
        fig, ax = plt.subplots(figsize=figsize)
        pw_str = ', '.join(signaling) if signaling else 'Aggregate'
        ax.text(0.5, 0.5, f"No signaling involving {vertex_receiver}\n({pw_str})",
                ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    # Layout: top = senders, middle = receiver, bottom = receivers
    senders = sorted(incoming.keys())
    receivers = sorted(outgoing.keys())

    # Assign layers
    pos = {}
    # Senders at top (layer 0)
    n_senders = len(senders)
    for i, s in enumerate(senders):
        x = (i + 0.5) / max(n_senders, 1)
        pos[s] = (x, 1.0)

    # Receiver at center
    pos[vertex_receiver] = (0.5, 0.5)

    # Receivers at bottom (layer 2)
    n_receivers = len(receivers)
    for i, r in enumerate(receivers):
        x = (i + 0.5) / max(n_receivers, 1)
        pos[r] = (x, 0.0)

    # Remove isolated nodes (not sender, not receiver, not center)
    isolated = [c for c in G.nodes() if c not in pos]
    for c in isolated:
        G.remove_node(c)

    # Colors - always generate from cmap first as fallback, then override with color_use
    try:
        cmap = plt.get_cmap(cmap_name)
    except Exception:
        cmap = plt.get_cmap('tab10')
    color_map = {c: cmap(i / max(len(cell_names) - 1, 1)) for i, c in enumerate(cell_names)}
    if color_use is not None and isinstance(color_use, dict):
        for c, col in color_use.items():
            if c in color_map:
                color_map[c] = col

    node_colors = [color_map.get(c, 'gray') for c in G.nodes()]
    node_sizes = [vertex_size_max * 200 if c == vertex_receiver else vertex_size_max * 100 for c in G.nodes()]

    # Edge widths
    max_weight = max([d['weight'] for _, _, d in G.edges(data=True)] or [1])
    edge_widths = [d['weight'] / max_weight * edge_width_max for _, _, d in G.edges(data=True)]
    edge_colors = []
    for u, v, d in G.edges(data=True):
        if v == vertex_receiver:
            edge_colors.append(color_map.get(u, 'gray'))
        else:
            edge_colors.append(color_map.get(vertex_receiver, 'gray'))

    fig, ax = plt.subplots(figsize=figsize)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=font_size, ax=ax)

    if G.edges():
        nx.draw_networkx_edges(
            G, pos,
            width=edge_widths,
            edge_color=edge_colors,
            alpha=alpha_edge,
            arrows=True,
            arrowsize=15,
            connectionstyle="arc3,rad=0.1",
            ax=ax
        )

    # Layer labels
    if senders:
        ax.text(0.5, 1.12, "Senders", ha='center', va='center', fontsize=font_size, fontweight='bold', transform=ax.transAxes)
    ax.text(0.5, 0.5, "", ha='center', va='center', fontsize=font_size, transform=ax.transAxes)
    if receivers:
        ax.text(0.5, -0.08, "Receivers", ha='center', va='center', fontsize=font_size, fontweight='bold', transform=ax.transAxes)

    if title is None:
        pw_str = ', '.join(signaling) if signaling else 'Aggregate'
        title = f'Hierarchy: {vertex_receiver} ({pw_str})'
    ax.set_title(title, fontsize=font_size + 2)

    ax.set_axis_off()
    plt.tight_layout()
    return fig


def _jaccard_pathway_similarity(prob, thresh=None):
    """
    R CellChat computeNetSimilarity (type='functional'): Jaccard similarity
    between binarized communication networks per pathway.

    prob : (cells, cells, n_pathways) array
    thresh : optional quantile below which to drop probabilities before binarization
    """
    n = prob.shape[2]
    P = prob.copy()
    if thresh is not None:
        nz = P[P != 0]
        if nz.size > 0:
            q = np.quantile(nz, thresh)
            P[P < q] = 0
    G = (P > 0).astype(np.int32)  # binary, (cells, cells, n)
    # Reshape to (n_pathways, cells*cells) for pairwise Jaccard
    flat = G.reshape(-1, n).T  # (n, cells*cells)
    inter = flat @ flat.T  # (n, n) pairwise intersection counts
    rowsums = flat.sum(axis=1)
    union = rowsums[:, None] + rowsums[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        S = np.where(union > 0, inter / union, 0.0)
    S = np.nan_to_num(S, nan=0.0)
    np.fill_diagonal(S, 1.0)
    return S


def _build_snn(S, k, prune_snn=1/15):
    """
    Shared Nearest Neighbors graph on feature matrix whose rows are
    pathways. Follows the Seurat/CellChat logic: for each row find k-1
    nearest neighbours (by Euclidean distance on S's rows, plus self), then
    SNN[i,j] = |N(i) ∩ N(j)| / (2k - |N(i) ∩ N(j)|). Prune entries < prune_snn.
    """
    from sklearn.neighbors import NearestNeighbors
    n = S.shape[0]
    k_eff = min(k, n)
    nn = NearestNeighbors(n_neighbors=k_eff, metric='euclidean').fit(S)
    _, idx = nn.kneighbors(S)  # idx[i] includes self (the closest)
    # Binary neighbourhood indicator
    A = np.zeros((n, n), dtype=np.int32)
    rows = np.repeat(np.arange(n), k_eff)
    A[rows, idx.ravel()] = 1
    inter = A @ A.T
    # Seurat's SNN score uses Jaccard-like: inter / (2k - inter)
    with np.errstate(divide='ignore', invalid='ignore'):
        snn = inter / (2 * k_eff - inter)
    snn = np.nan_to_num(snn, nan=0.0)
    snn[snn < prune_snn] = 0.0
    np.fill_diagonal(snn, 1.0)
    return snn


def netAnalysis_pathway_similarity(
    result,
    sim_type="functional",
    method=None,
    k=None,
    prune_snn=1/15,
    thresh=None,
    n_clusters=None,
    cluster_method="ward",
    plot_type="dendrogram",
    font_size=10,
    figsize=(12, 8),
    cmap_name="tab10",
    title=None
):
    """
    Compute and visualize pathway similarity.
    R-faithful port of computeNetSimilarity + netEmbedding + netClustering.

    sim_type='functional'  → Jaccard similarity on binary networks, refined by SNN.
    sim_type='structural'  → (approximate) topological distance, refined by SNN.

    Parameters
    ----------
    sim_type : 'functional' or 'structural'
    method : ignored (kept for backward-compat); 'correlation'/'cosine' fall
             back to 'functional'.
    k : SNN neighbours (default: ceil(sqrt(n_pathways)) [+1 if n>25])
    prune_snn : drop SNN entries below this weight (default 1/15, per R)
    thresh : quantile cutoff on nonzero prob before binarization (R default None)
    """
    from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
    from scipy.spatial.distance import squareform

    if method in ("correlation", "cosine"):
        # Legacy values map to functional Jaccard (R-faithful)
        sim_type = "functional"

    if 'netP' not in result or 'pathways' not in result['netP']:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No pathway data available", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    pathways = list(result['netP']['pathways'])
    prob = np.asarray(result['netP']['prob'], dtype=float)

    if len(pathways) < 2:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Need at least 2 pathways for similarity analysis", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    n_pathways = len(pathways)
    if k is None:
        k = int(np.ceil(np.sqrt(n_pathways))) + (1 if n_pathways > 25 else 0)
    k = max(2, min(k, n_pathways))

    if sim_type == "functional":
        S = _jaccard_pathway_similarity(prob, thresh=thresh)
    else:
        # Structural: 1 - normalized edit distance between binarized networks
        P = prob.copy()
        if thresh is not None:
            nz = P[P != 0]
            if nz.size > 0:
                P[P < np.quantile(nz, thresh)] = 0
        G = (P > 0).astype(np.int32)
        flat = G.reshape(-1, n_pathways).T
        # Hamming-like distance normalized by max size, then S = 1 - D
        diff = np.abs(flat[:, None, :] - flat[None, :, :]).sum(axis=2)
        maxsz = np.maximum(flat.sum(axis=1)[:, None], flat.sum(axis=1)[None, :])
        with np.errstate(divide='ignore', invalid='ignore'):
            D = np.where(maxsz > 0, diff / (2 * maxsz), 0.0)
        D = np.nan_to_num(D, nan=0.0)
        np.fill_diagonal(D, 0.0)
        S = 1.0 - D

    # Keep only rows with some variance (nonzero pathways)
    valid = np.array([prob[:, :, i].sum() > 0 for i in range(n_pathways)])
    if valid.sum() < 2:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Not enough non-zero pathways", ha='center', va='center', fontsize=font_size)
        ax.set_axis_off()
        return fig

    valid_pathways = [p for p, v in zip(pathways, valid) if v]
    S = S[np.ix_(valid, valid)]

    # SNN refinement (R: buildSNN with k and prune.SNN)
    SNN = _build_snn(S, k=min(k, S.shape[0]), prune_snn=prune_snn)
    Similarity = S * SNN
    np.fill_diagonal(Similarity, 1.0)

    # Distance matrix for downstream clustering/embedding
    D_mat = 1.0 - Similarity
    np.fill_diagonal(D_mat, 0.0)
    D_mat = (D_mat + D_mat.T) / 2.0  # symmetrize
    D_mat[D_mat < 0] = 0.0
    dist = squareform(D_mat, checks=False)

    # Hierarchical clustering
    Z = linkage(dist, method=cluster_method)

    # Determine clusters
    if n_clusters is None:
        n_clusters = max(2, min(len(valid_pathways) // 3, 10))
    clusters = fcluster(Z, t=n_clusters, criterion='maxclust')

    cmap = plt.get_cmap(cmap_name)
    cluster_colors = {c: cmap(c / max(n_clusters, 1)) for c in range(1, n_clusters + 1)}

    if plot_type == "both":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(figsize[0] * 1.5, figsize[1]))
    elif plot_type == "dendrogram":
        fig, ax1 = plt.subplots(figsize=figsize)
        ax2 = None
    else:  # umap
        fig, ax2 = plt.subplots(figsize=figsize)
        ax1 = None

    # Dendrogram
    if ax1 is not None:
        leaf_colors = {}
        for i, pw in enumerate(valid_pathways):
            c = clusters[i]
            leaf_colors[pw] = mcolors.to_hex(cluster_colors[c])

        def color_func(k, *args, **kwargs):
            return 'gray'

        dendro = dendrogram(
            Z, labels=valid_pathways, ax=ax1,
            orientation='right', leaf_font_size=font_size - 1,
            link_color_func=color_func
        )
        ax1.set_title('Pathway Similarity (Dendrogram)', fontsize=font_size + 1)
        ax1.set_xlabel('Distance', fontsize=font_size)

        # Color the labels by cluster
        xlbls = ax1.get_ymajorticklabels()
        for lbl in xlbls:
            pw = lbl.get_text()
            if pw in leaf_colors:
                lbl.set_color(leaf_colors[pw])

    # UMAP / PCA embedding
    if ax2 is not None:
        try:
            from umap import UMAP
            embedding = UMAP(n_components=2, metric='precomputed', random_state=42).fit_transform(squareform(dist))
            embed_label = "UMAP"
        except ImportError:
            from sklearn.decomposition import PCA
            from sklearn.manifold import MDS
            embedding = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress='auto').fit_transform(squareform(dist))
            embed_label = "MDS"

        for i, pw in enumerate(valid_pathways):
            c = clusters[i]
            ax2.scatter(embedding[i, 0], embedding[i, 1],
                       c=[cluster_colors[c]], s=100, edgecolors='black', linewidths=0.5, zorder=3)
            ax2.annotate(pw, (embedding[i, 0], embedding[i, 1]),
                        fontsize=font_size - 2, ha='left', va='bottom',
                        xytext=(3, 3), textcoords='offset points')

        ax2.set_xlabel(f'{embed_label} 1', fontsize=font_size)
        ax2.set_ylabel(f'{embed_label} 2', fontsize=font_size)
        ax2.set_title(f'Pathway Similarity ({embed_label})', fontsize=font_size + 1)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=font_size + 3, y=1.02)

    plt.tight_layout()
    return fig
    
    return fig