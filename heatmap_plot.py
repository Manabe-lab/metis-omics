"""heatmap_plot.py — Reusable plotting functions extracted from Heatmap.py.

Provides P-value overlays (dots/asterisks/borders) for sns.heatmap / clustermap
and a bubble plot (size=significance, color=value). Imported and shared by
multiple pages such as Heatmap.py and the GSEA comparison app (deduplication).

All functions are self-contained and depend only on np / pd / plt / st.
Byte-identical to the original implementation (Heatmap.py lines 366-872).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


def add_significance_dots(ax, data_matrix, pval_matrix, max_log_p=5,
                         p_thresholds=[0.001, 0.01, 0.05],
                         dot_color='white', dot_alpha=1.0, max_dot_size_percent=100,
                         dot_edge_color='black', dot_edge_width=0.1,
                         p_threshold_visualization=1.0, scale_method='log10',
                         legend_title='P-value', legend_prefix='p'):
    """
    Add P-value-scaled dots to each cell of a heatmap.

    Parameters
    ----------
    ax : matplotlib axes
        Heatmap axes (typically g.ax_heatmap)
    data_matrix : np.ndarray or pd.DataFrame
        Heatmap value data
    pval_matrix : np.ndarray or pd.DataFrame
        P-value data (same shape as data_matrix)
    max_log_p : float
        Maximum -log10(p) value (used for scaling)
    p_thresholds : list
        P-value thresholds shown in the legend
    dot_color : str
        Dot fill color (default: 'white')
    dot_alpha : float
        Dot transparency
    max_dot_size_percent : int
        Maximum dot size as a percentage of the cell height (default: 100)
    dot_edge_color : str
        Dot edge color (default: 'black')
    dot_edge_width : float
        Dot edge width (default: 0.1)
    p_threshold_visualization : float
        Maximum P-value threshold for dot display (default: 1.0)
        P-values larger than this are not drawn
    legend_title, legend_prefix : str
        Title of the size legend and prefix of its entries (e.g. 'FDR' / 'FDR' when passing FDR values)
    """
    from matplotlib.lines import Line2D

    # Convert DataFrame to ndarray
    if isinstance(data_matrix, pd.DataFrame):
        data_matrix = data_matrix.values
    if isinstance(pval_matrix, pd.DataFrame):
        pval_matrix = pval_matrix.values

    # Compute cell height (in points)
    fig = ax.get_figure()
    bbox = ax.get_position()
    fig_height_inches = fig.get_figheight()
    ax_height_inches = bbox.height * fig_height_inches
    ax_height_points = ax_height_inches * 72  # 1 inch = 72 points

    n_rows = data_matrix.shape[0]
    cell_height_points = ax_height_points / n_rows

    # Cap the maximum dot size at the specified fraction of cell height
    max_dot_size = (max_dot_size_percent / 100.0) * cell_height_points

    # Get the smallest P-value present in the data (used by both scaling methods)
    min_p_in_data = None
    # Extract valid P-values from the numpy array
    valid_mask = (~np.isnan(pval_matrix)) & (pval_matrix < 1) & (pval_matrix > 0) & (pval_matrix <= p_threshold_visualization)
    valid_pvals = pval_matrix[valid_mask]
    if len(valid_pvals) > 0:
        min_p_in_data = np.min(valid_pvals)

    # For log10 scaling, compute max_log_p dynamically from the smallest P-value in the data
    dynamic_max_log_p = max_log_p  # default value
    if scale_method == 'log10' and min_p_in_data is not None and min_p_in_data > 0:
        dynamic_max_log_p = -np.log10(min_p_in_data)

    # Draw a dot in each cell
    for i in range(data_matrix.shape[0]):
        for j in range(data_matrix.shape[1]):
            p_val = pval_matrix[i, j]

            # Skip invalid P-values or those above the threshold
            if np.isnan(p_val) or p_val >= 1 or p_val <= 0 or p_val > p_threshold_visualization:
                continue

            # Compute value according to the scaling method
            if scale_method == 'log10':
                # Compute -log10(p) (dynamically scaled from the smallest P-value in the data)
                transformed_val = -np.log10(p_val)
                normalized = transformed_val / dynamic_max_log_p if dynamic_max_log_p > 0 else 0
                normalized = max(0.0, min(1.0, normalized))  # clip to 0-1
            else:  # linear
                # Linear scaling: from p_threshold_visualization (smallest size) to min_p_in_data (largest size)
                if min_p_in_data is not None and p_threshold_visualization > min_p_in_data:
                    # Smaller p_val gives larger normalized value
                    normalized = (p_threshold_visualization - p_val) / (p_threshold_visualization - min_p_in_data)
                    # Clip to 0-1 range
                    normalized = max(0.0, min(1.0, normalized))
                else:
                    normalized = 1.0  # fallback (all maximum size)

            # Continuous scaling (range 0.20 to 1.0)
            scaled_size = 0.20 + 0.80 * normalized
            final_size = max_dot_size * scaled_size  # scale relative to max_dot_size

            # Draw the dot (using the seaborn heatmap coordinate system)
            ax.plot(j + 0.5, i + 0.5, 'o',
                   markersize=final_size,
                   markerfacecolor=dot_color,
                   markeredgecolor=dot_edge_color,
                   markeredgewidth=dot_edge_width,
                   alpha=dot_alpha)

    # Add legend
    legend_elements = []

    for p in sorted(p_thresholds):
        # Compute value according to the scaling method (same logic as the heatmap)
        if scale_method == 'log10':
            transformed_val = -np.log10(p)
            normalized = transformed_val / dynamic_max_log_p if dynamic_max_log_p > 0 else 0
            normalized = max(0.0, min(1.0, normalized))  # clip to 0-1
        else:  # linear
            # Same normalization as the heatmap (scaled between p_threshold_visualization and min_p_in_data)
            if min_p_in_data is not None and p_threshold_visualization > min_p_in_data:
                normalized = (p_threshold_visualization - p) / (p_threshold_visualization - min_p_in_data)
                # A legend P-value above the threshold would be negative, so clip to 0; too small clips to 1
                normalized = max(0.0, min(1.0, normalized))
            else:
                normalized = 1.0  # fallback

        scaled_size = 0.20 + 0.80 * normalized
        # Exactly the same size computation as the heatmap
        legend_size = max_dot_size * scaled_size

        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=dot_color,
                   markeredgecolor=dot_edge_color,
                   markeredgewidth=dot_edge_width,
                   alpha=dot_alpha,
                   markersize=legend_size,
                   label=f'{legend_prefix}={p}')
        )

    # Place the legend (outside the upper right of the figure)
    fig = ax.get_figure()
    p_legend = fig.legend(
        handles=legend_elements,
        title=legend_title,
        loc='upper left',
        bbox_to_anchor=(1.02, 1.0),
        fontsize=9,
        frameon=True,
        title_fontsize=10,
        bbox_transform=fig.transFigure
    )

    return ax


def _classify_significance(p_val, thresholds):
    """Classify a P-value into significance levels 0-3.

    thresholds: tuple (t1, t2, t3) — typically (0.05, 0.01, 0.001)
    Returns:
        0 = ns (p > t1)
        1 = * (t2 < p <= t1)
        2 = ** (t3 < p <= t2)
        3 = *** (p <= t3)
    """
    if p_val is None or np.isnan(p_val) or p_val > thresholds[0]:
        return 0
    if p_val <= thresholds[2]:
        return 3
    if p_val <= thresholds[1]:
        return 2
    return 1


def add_significance_asterisks(ax, data_matrix, pval_matrix,
                                style='tiered',
                                thresholds=(0.05, 0.01, 0.001),
                                color='auto',
                                color_threshold=1.5,
                                font_size=10,
                                font_weight='bold'):
    """Draw significance asterisks in each cell of a heatmap.

    Parameters
    ----------
    style : 'single' | 'tiered'
        'single' = one `*` for every significant cell (threshold is thresholds[0])
        'tiered' = three tiers: `*` / `**` / `***`
    thresholds : tuple of 3 floats
        (t1, t2, t3) — typically (0.05, 0.01, 0.001)
        single mode uses only t1
    color : 'auto' | matplotlib color
        'auto' = white when abs(value) >= color_threshold, black otherwise
    color_threshold : float
        Threshold (absolute value) for auto color switching
    """
    if isinstance(data_matrix, pd.DataFrame):
        data_matrix = data_matrix.values
    if isinstance(pval_matrix, pd.DataFrame):
        pval_matrix = pval_matrix.values

    n_rows, n_cols = data_matrix.shape

    # Index the text artists drawn by sns.heatmap with annot=True
    # (find the Text located at cell position (j+0.5, i+0.5))
    existing_text_at = {}
    for t in list(ax.texts):
        try:
            x, y = t.get_position()
            j_idx = int(x - 0.5 + 0.001)
            i_idx = int(y - 0.5 + 0.001)
            # Treat as "annot text" only if it coincides with a cell center
            if abs(x - (j_idx + 0.5)) < 0.05 and abs(y - (i_idx + 0.5)) < 0.05:
                if 0 <= i_idx < n_rows and 0 <= j_idx < n_cols:
                    existing_text_at[(i_idx, j_idx)] = t
        except Exception:
            continue

    for i in range(n_rows):
        for j in range(n_cols):
            p_val = pval_matrix[i, j]
            level = _classify_significance(p_val, thresholds)
            if level == 0:
                continue
            if style == 'single':
                marker = '*'
            else:
                marker = '*' * level

            # If annot text already exists, merge ("1.85" → "1.85*")
            if (i, j) in existing_text_at:
                t = existing_text_at[(i, j)]
                cur = t.get_text()
                # Append only if no asterisk is present yet (avoid duplicates)
                if not cur.endswith('*'):
                    t.set_text(f'{cur}{marker}')
                continue

            # annot off → draw new text at the center
            if color == 'auto':
                v = data_matrix[i, j]
                if not np.isnan(v) and abs(v) >= color_threshold:
                    txt_color = 'white'
                else:
                    txt_color = 'black'
            else:
                txt_color = color
            ax.text(j + 0.5, i + 0.5, marker,
                    ha='center', va='center',
                    fontsize=font_size, fontweight=font_weight,
                    color=txt_color)
    return ax


def add_significance_borders(ax, data_matrix, pval_matrix,
                              thresholds=(0.05, 0.01, 0.001),
                              vary_by_level=False,
                              color='black',
                              base_width=1.5,
                              level_width_scale=(1.0, 1.5, 2.0)):
    """Draw borders around significant cells.

    Parameters
    ----------
    thresholds : tuple
        (t1, t2, t3) — significance levels
    vary_by_level : bool
        If True, vary the border width by level using level_width_scale
        If False, draw all cells with p < t1 at base_width
    color : matplotlib color
    base_width : float
        Base border width
    level_width_scale : tuple
        Multipliers when vary_by_level is on (level 1, 2, 3 → base * scale)
    """
    from matplotlib.patches import Rectangle
    if isinstance(data_matrix, pd.DataFrame):
        data_matrix = data_matrix.values
    if isinstance(pval_matrix, pd.DataFrame):
        pval_matrix = pval_matrix.values

    n_rows, n_cols = data_matrix.shape
    for i in range(n_rows):
        for j in range(n_cols):
            p_val = pval_matrix[i, j]
            level = _classify_significance(p_val, thresholds)
            if level == 0:
                continue
            if vary_by_level:
                width = base_width * level_width_scale[level - 1]
            else:
                width = base_width
            ax.add_patch(Rectangle((j, i), 1, 1,
                                    fill=False,
                                    edgecolor=color,
                                    linewidth=width,
                                    zorder=10))
    return ax


def draw_bubble_plot(ax, data_matrix, pval_matrix,
                      cmap='RdBu_r', vmin=None, vmax=None, center=None,
                      max_size_pct=80,
                      scale_method='log10',
                      max_log_p=5,
                      p_threshold_visualization=1.0,
                      bg_color='white',
                      show_grid=True,
                      grid_color='lightgray',
                      grid_width=0.5,
                      edge_color='black',
                      edge_width=0.3,
                      xticklabels=None,
                      yticklabels=None,
                      x_font_size=10,
                      y_font_size=10,
                      cbar_label='value',
                      legend_title='P-value (size)',
                      legend_prefix='p'):
    """Alternative to sns.heatmap: display each cell as a bubble (size=significance, color=value).

    Parameters
    ----------
    ax : matplotlib axes
    data_matrix : pd.DataFrame
        Value matrix (index=row labels, columns=col labels)
    pval_matrix : pd.DataFrame
        P-value matrix (same shape and labels as data_matrix)
    legend_title, legend_prefix : str
        Title of the size legend and prefix of its entries (e.g. 'FDR (size)' / 'FDR' when passing FDR values)
    """
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    from matplotlib.lines import Line2D

    if isinstance(data_matrix, pd.DataFrame):
        df_v = data_matrix
        v_arr = data_matrix.values
    else:
        df_v = pd.DataFrame(data_matrix)
        v_arr = data_matrix
    if isinstance(pval_matrix, pd.DataFrame):
        p_arr = pval_matrix.values
    else:
        p_arr = pval_matrix

    n_rows, n_cols = v_arr.shape

    ax.set_facecolor(bg_color)

    if show_grid:
        for i in range(n_rows + 1):
            ax.axhline(i, color=grid_color, linewidth=grid_width, zorder=1)
        for j in range(n_cols + 1):
            ax.axvline(j, color=grid_color, linewidth=grid_width, zorder=1)

    if vmin is None:
        vmin = np.nanmin(v_arr)
    if vmax is None:
        vmax = np.nanmax(v_arr)
    if center is not None:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap

    fig = ax.get_figure()
    bbox = ax.get_position()
    fig_h_in = fig.get_figheight()
    ax_h_in = bbox.height * fig_h_in
    ax_h_pt = ax_h_in * 72
    cell_h_pt = ax_h_pt / max(1, n_rows)
    max_marker = (max_size_pct / 100.0) * cell_h_pt

    valid = (~np.isnan(p_arr)) & (p_arr > 0) & (p_arr < 1) & (p_arr <= p_threshold_visualization)
    valid_p = p_arr[valid]
    min_p = np.min(valid_p) if len(valid_p) > 0 else None
    dyn_max_log_p = max_log_p
    if scale_method == 'log10' and min_p is not None and min_p > 0:
        dyn_max_log_p = max(max_log_p, -np.log10(min_p))

    for i in range(n_rows):
        for j in range(n_cols):
            v = v_arr[i, j]
            p = p_arr[i, j]
            if np.isnan(v) or np.isnan(p) or p > p_threshold_visualization or p <= 0 or p >= 1:
                continue
            if scale_method == 'log10':
                t = -np.log10(p)
                norm_p = t / dyn_max_log_p if dyn_max_log_p > 0 else 0
            else:
                if min_p is not None and p_threshold_visualization > min_p:
                    norm_p = (p_threshold_visualization - p) / (p_threshold_visualization - min_p)
                else:
                    norm_p = 1.0
            norm_p = max(0.0, min(1.0, norm_p))
            scaled = 0.20 + 0.80 * norm_p
            size = max_marker * scaled
            color = cmap_obj(norm(v))
            ax.scatter(j + 0.5, i + 0.5, s=size**2, c=[color],
                        edgecolors=edge_color, linewidths=edge_width, zorder=5)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels, rotation=90, fontsize=x_font_size)
    else:
        ax.set_xticklabels(df_v.columns, rotation=90, fontsize=x_font_size)
    if yticklabels is not None:
        ax.set_yticklabels(yticklabels, fontsize=y_font_size)
    else:
        ax.set_yticklabels(df_v.index, fontsize=y_font_size)
    ax.set_aspect('auto')

    sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    # Place the colorbar (values) at the top right, with the size legend (P-values) stacked below (avoids overlap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, shrink=0.42,
                        anchor=(0.0, 1.0))
    cbar.set_label(cbar_label)

    legend_pvals = [0.05, 0.01, 0.001, 0.0001]
    legend_handles = []
    for lp in legend_pvals:
        if scale_method == 'log10':
            t = -np.log10(lp)
            norm_p = t / dyn_max_log_p if dyn_max_log_p > 0 else 0
        else:
            norm_p = (p_threshold_visualization - lp) / (p_threshold_visualization - (min_p or 1e-6)) if min_p else 1.0
        norm_p = max(0.0, min(1.0, norm_p))
        scaled = 0.20 + 0.80 * norm_p
        sz = max_marker * scaled
        legend_handles.append(
            Line2D([0], [0], marker='o', color='w',
                    markerfacecolor='gray', markeredgecolor='black',
                    markersize=sz, label=f'{legend_prefix}={lp}')
        )
    fig.legend(handles=legend_handles, title=legend_title,
                loc='upper left', bbox_to_anchor=(1.02, 0.46),
                fontsize=9, title_fontsize=10, frameon=True,
                bbox_transform=fig.transFigure)
    return ax


def replace_clustermap_with_bubble(g, data_df, pv_df, bubble_kwargs, fig_size):
    """Reuse the sns.clustermap reordering for a bubble plot (Option B: reorder only, no dendrogram).

    Parameters
    ----------
    g : sns ClusterGrid
    data_df, pv_df : pd.DataFrame
    bubble_kwargs : dict — all kwargs passed to draw_bubble_plot
    fig_size : (width, height)

    Returns
    -------
    matplotlib Figure (bubble plot)
    """
    # Extract row/column order (original order when clustering is off)
    try:
        row_order = list(g.dendrogram_row.reordered_ind) if g.dendrogram_row else list(range(len(data_df)))
    except Exception:
        row_order = list(range(len(data_df)))
    try:
        col_order = list(g.dendrogram_col.reordered_ind) if g.dendrogram_col else list(range(data_df.shape[1]))
    except Exception:
        col_order = list(range(data_df.shape[1]))

    if not isinstance(data_df, pd.DataFrame):
        data_df = pd.DataFrame(data_df)
    if not isinstance(pv_df, pd.DataFrame):
        pv_df = pd.DataFrame(pv_df)

    df_r = data_df.iloc[row_order, col_order]
    pv_r = pv_df.iloc[row_order, col_order]

    # Discard the clustermap rendering
    try:
        plt.close(g.fig)
    except Exception:
        pass

    fig_b, ax_b = plt.subplots(figsize=fig_size)
    draw_bubble_plot(ax_b, df_r, pv_r, **bubble_kwargs)
    return fig_b


def apply_pvalue_overlays(ax, data_matrix, pval_matrix, options):
    """Dispatcher that selectively applies all overlays.

    options dict (each key is optional):
        - circle: dict (arguments for add_significance_dots, the former dot feature)
        - asterisk: dict (arguments for add_significance_asterisks)
        - border: dict (arguments for add_significance_borders)
    """
    if not options:
        return ax
    if options.get('circle') is not None:
        try:
            add_significance_dots(ax, data_matrix, pval_matrix, **options['circle'])
        except Exception as e:
            st.caption(f"⚠ Circle overlay failed: {e}")
    if options.get('asterisk') is not None:
        try:
            add_significance_asterisks(ax, data_matrix, pval_matrix, **options['asterisk'])
        except Exception as e:
            st.caption(f"⚠ Asterisk overlay failed: {e}")
    if options.get('border') is not None:
        try:
            add_significance_borders(ax, data_matrix, pval_matrix, **options['border'])
        except Exception as e:
            st.caption(f"⚠ Border overlay failed: {e}")
    return ax
