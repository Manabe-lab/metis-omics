"""GSEA_compare.py — Dedicated app for comparing multiple GSEApy / GSEA results together
via bubble plots or heatmaps.

Loads GSEA result files for each condition (sample/comparison) in upload order,
builds a Term x condition NES matrix and FDR matrix, and draws a bubble plot
(size = significance -log10(FDR), color = NES) or a heatmap (NES + significance
asterisks).

Main features:
    - Manual reordering of condition columns (multiselect selection order = left to
      right; deselecting hides a condition).
    - Term filtering: FDR threshold + "significant in at least 1 condition / all
      conditions", top N, individual selection via multiselect.
    - Term ordering: "mean NES / NES of a specific condition / FDR of a specific
      condition / peak condition (grouped by the condition with the max |NES|) /
      significance pattern (Early/Sustained/Late) / hierarchical clustering /
      original order".
      "Peak condition" is for time-course data (day1/3/7, etc.) when you want Terms
      ordered from early to late response: each Term is grouped by the condition
      where |NES| is largest, and groups are shown starting from the Terms whose
      peak is in the leftmost condition (within a group, sorted by descending NES
      of the peak condition).
      "Significance pattern" combines the per-cell significance call (FDR/NES
      threshold) with the direction of NES to classify each Term: it determines the
      Term's primary direction (the sign of the mean NES across significant cells),
      then looks at the pattern of significant cells sharing that sign to assign
      Early (significant at the first condition, not significant at the last) /
      Transient (only in the middle) / Sustained (all conditions) / Late
      (significant at the last, not at the first) / Biphasic (first and last, but
      not the middle), labeling each Term with a time pattern x direction combo such
      as "Early activation" or "Late repression". Terms with significant cells in
      the opposite direction are listed in a caption.
      A radio button also lets you switch to "significance only (ignoring
      direction)" (the older behavior that disregards sign).
      Group labels and separator lines are drawn on the left side of the figure
      (can be turned off with a checkbox).
      The classification is also exported as a Pattern column in the combined
      table.
      Hierarchical clustering uses optimal leaf ordering (so Terms with similar NES
      profiles end up adjacent).
    - Term display-name formatting (default ON): removes collection prefixes
      (HALLMARK / REACTOME / GOBP, etc.) and converts case. Formatting uses the
      shared format_term_label function from term_format.py (same logic as
      GSEApy / decoupler).
    - Bubble plot: color = NES (diverging cmap, center=0), size = -log10(FDR).
    - Heatmap: color = NES. Significance display can be chosen from "dot size
      (FDR, bubble centered in cell) / asterisks (*/**/***) / none".
    - Bubble display thresholds (max FDR / min |NES|): cells that do not pass get no
      bubble (both in the bubble plot and for the heatmap dots). Independent of Term
      filtering, so rows are kept. Defaults: FDR 0.05 / |NES| 0 (disabled); FDR 1
      draws every cell.
    - Grid lines (cell borders) toggle, default OFF.
    - Drawing only happens when the "Draw plot" button inside the st.form is
      pressed (the result is kept in session_state so it doesn't disappear when a
      download button triggers a rerun).
    - Output: PNG / PDF (filename suffixed with bubble / heatmap), NES table,
      combined NES+FDR table.

Drawing reuses functions shared with Heatmap.py via heatmap_plot.py (to avoid
duplication):
    draw_bubble_plot / add_significance_asterisks / add_significance_dots

Both input formats are supported (columns are auto-detected):
    - GSEA / GSEApy report:  NAME, SIZE, ES, NES, NOM p-val, FDR q-val, ...
    - gseapy prerank res2d:  Term, ES, NES, NOM p-val, FDR q-val, ...
    - Also picks up DESeq2/limma-style padj / Adjusted P-value columns
"""
import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering

from heatmap_plot import draw_bubble_plot, add_significance_asterisks, add_significance_dots
from term_format import (format_term_label, COLLECTION_PREFIXES, CAPS_MODES,
                         DEFAULT_STRIP_PREFIXES)

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

st.set_page_config(page_title="GSEA comparison", page_icon="🫧")

# ============================================================
#  Automatic column detection (supports both formats)
# ============================================================
# Candidates are listed in priority order. Exact match (case-insensitive) is
# tried first, then substring match.
_TERM_CANDS = ['NAME', 'Term', 'pathway', 'ID', 'Gene_set', 'geneset', 'GS', 'description']
_NES_CANDS  = ['NES']
_FDR_CANDS  = ['FDR q-val', 'FDR q-value', 'FDR', 'padj', 'adjusted p-value',
               'p.adjust', 'q-val', 'qvalue', 'q-value', 'BH', 'fdr_bh']
_PVAL_CANDS = ['NOM p-val', 'NOM p-value', 'pvalue', 'p-val', 'p.value',
               'pval', 'p-value', 'nom p']


def _norm(s):
    return re.sub(r'[\s_.\-]+', '', str(s)).lower()


def _detect_column(columns, candidates, exclude=()):
    """Given a candidate list, return one matching column name: exact match
    (normalized) first, then substring match. Returns None if nothing matches."""
    cols = list(columns)
    norm_map = {_norm(c): c for c in cols}
    excl = {_norm(e) for e in exclude}
    # 1) normalized exact match
    for cand in candidates:
        nc = _norm(cand)
        if nc in norm_map and nc not in excl:
            return norm_map[nc]
    # 2) substring match (candidate is contained in the column name)
    for cand in candidates:
        nc = _norm(cand)
        for ncol, orig in norm_map.items():
            if ncol in excl:
                continue
            if nc and nc in ncol:
                return orig
    return None


def _auto_map(columns):
    """Auto-detect and return (term_col, nes_col, fdr_col, pval_col)."""
    term = _detect_column(columns, _TERM_CANDS)
    nes  = _detect_column(columns, _NES_CANDS)
    fdr  = _detect_column(columns, _FDR_CANDS, exclude=([] if nes is None else []))
    pval = _detect_column(columns, _PVAL_CANDS)
    # If term can't be resolved, fall back to the first non-numeric / index-like column
    return term, nes, fdr, pval


def _read_any(uploaded):
    """Read csv/tsv/txt/xlsx. The delimiter is auto-detected."""
    name = uploaded.name.lower()
    if name.endswith(('.xlsx', '.xls')):
        return pd.read_excel(uploaded)
    # txt/csv/tsv: auto-detect delimiter (sep=None + python engine)
    raw = uploaded.getvalue()
    for kwargs in ({'sep': None, 'engine': 'python'}, {'sep': '\t'}, {'sep': ','}):
        try:
            df = pd.read_csv(io.BytesIO(raw), **kwargs)
            if df.shape[1] >= 2:
                return df
        except Exception:
            continue
    return pd.read_csv(io.BytesIO(raw))


def _dedupe_labels(names):
    """Build non-duplicate default labels from file names (appends a number on
    collision)."""
    out, seen = [], {}
    for n in names:
        stem = re.sub(r'\.(csv|tsv|txt|xlsx|xls)$', '', n, flags=re.I)
        stem = re.sub(r'[._]?gsea[._]?report', '', stem, flags=re.I).strip(' ._-') or stem
        if stem in seen:
            seen[stem] += 1
            stem = f"{stem}_{seen[stem]}"
        else:
            seen[stem] = 1
        out.append(stem)
    return out


# Term name formatting (prefix stripping, acronym-preserving Title Case) is shared
# via term_format.py (also imported by GSEApy / decoupler).

# ============================================================
#  UI
# ============================================================
st.title("🫧 GSEA result comparison")
st.markdown(
    "Compare multiple **GSEA / GSEApy result files** together as a "
    "**Term x condition** **bubble plot** (size = -log10 FDR, color = NES) or "
    "**heatmap**.\n\n"
    "Supported columns (auto-detected): `NAME`/`Term`, `NES`, `FDR q-val`/`padj`, etc."
)

uploaded = st.file_uploader(
    "Upload GSEA result files (multiple allowed; ordered by upload order)",
    type=['csv', 'tsv', 'txt', 'xlsx', 'xls'],
    accept_multiple_files=True,
)

if not uploaded:
    st.info("⬆ Please upload files. Give each file a condition name (label) so they can be compared.")
    st.stop()

st.markdown("### 1. Label each file (condition name)")
st.caption("Even if file names are identical, they are distinguished by label in upload order.")

default_labels = _dedupe_labels([u.name for u in uploaded])

# Read each file and auto-detect columns
file_info = []
for i, u in enumerate(uploaded):
    try:
        df = _read_any(u)
    except Exception as e:
        st.error(f"❌ Failed to read `{u.name}`: {e}")
        continue
    term, nes, fdr, pval = _auto_map(df.columns)
    file_info.append(dict(idx=i, name=u.name, df=df, term=term, nes=nes, fdr=fdr, pval=pval))

if not file_info:
    st.stop()

# Manual column-name override (a global setting, assuming a common schema across
# all files)
all_cols = []
for fi in file_info:
    for c in fi['df'].columns:
        if c not in all_cols:
            all_cols.append(c)

with st.expander("⚙ Specify column names (usually auto-detection is fine)", expanded=False):
    st.caption("Overrides apply to all files. Leave as `(auto)` to auto-detect per file.")
    opt = ['(auto)'] + list(map(str, all_cols))
    ov_term = st.selectbox("Term column", opt, index=0)
    ov_nes  = st.selectbox("NES (value) column", opt, index=0)
    ov_fdr  = st.selectbox("FDR (significance) column", opt, index=0)

labels = []
nes_series_list = []
fdr_series_list = []
ok = True
for fi in file_info:
    c1, c2, c3, c4 = st.columns([2.2, 1.3, 1.3, 1.3])
    with c1:
        lab = st.text_input(f"#{fi['idx']+1} `{fi['name']}` -> label",
                            value=default_labels[fi['idx']], key=f"lab_{fi['idx']}")
    term = ov_term if ov_term != '(auto)' else fi['term']
    nes  = ov_nes  if ov_nes  != '(auto)' else fi['nes']
    fdr  = ov_fdr  if ov_fdr  != '(auto)' else fi['fdr']
    with c2:
        st.caption(f"Term: `{term}`")
    with c3:
        st.caption(f"NES: `{nes}`")
    with c4:
        st.caption(f"FDR: `{fdr}`")

    if term is None or nes is None or fdr is None:
        st.error(f"❌ `{fi['name']}`: could not identify columns (Term/NES/FDR). Please specify them manually above under 'Specify column names'.")
        ok = False
        continue
    df = fi['df']
    try:
        s_nes = pd.to_numeric(df[nes], errors='coerce')
        s_fdr = pd.to_numeric(df[fdr], errors='coerce')
        terms = df[term].astype(str)
    except Exception as e:
        st.error(f"❌ `{fi['name']}`: failed to read columns: {e}")
        ok = False
        continue
    s_nes.index = terms
    s_fdr.index = terms
    # If a Term appears more than once, use the best (smallest) FDR
    s_fdr = s_fdr.groupby(level=0).min()
    s_nes = s_nes.groupby(level=0).first()
    labels.append(lab)
    nes_series_list.append(s_nes.rename(lab))
    fdr_series_list.append(s_fdr.rename(lab))

if not ok or len(nes_series_list) < 1:
    st.stop()

if len(set(labels)) != len(labels):
    st.warning("⚠ Labels are duplicated. Please use unique labels.")

# Term x condition matrix (outer join)
nes_mat = pd.concat(nes_series_list, axis=1)
fdr_mat = pd.concat(fdr_series_list, axis=1).reindex(index=nes_mat.index, columns=nes_mat.columns)

# Manual reordering of condition columns (multiselect preserves selection order;
# deselecting a condition also hides it)
col_order = st.multiselect(
    "Condition column order (left to right in selection order; deselected conditions are hidden)",
    list(nes_mat.columns), default=list(nes_mat.columns))
if col_order:
    nes_mat = nes_mat[col_order]
    fdr_mat = fdr_mat[col_order]
    # Drop Terms that are NaN across all conditions
    keep_rows = nes_mat.notna().any(axis=1)
    nes_mat = nes_mat.loc[keep_rows]
    fdr_mat = fdr_mat.loc[keep_rows]

st.markdown("### 2. Filter / order Terms")
tcol = st.columns(3)
with tcol[0]:
    fdr_thr = st.number_input("FDR threshold", value=0.05, min_value=0.0, max_value=1.0, step=0.01, format="%.3f")
with tcol[1]:
    nes_abs_thr = st.number_input("|NES| threshold (0=disabled)", value=0.0, min_value=0.0, step=0.1, format="%.2f")
with tcol[2]:
    thr_combine = st.selectbox("Threshold combination", ["FDR only", "NES only",
                                            "FDR and NES (AND)", "FDR or NES (OR)"], index=0,
                               help="Condition for a cell to be considered 'significant'. Combines FDR < threshold / |NES| >= threshold with AND/OR.")
ocol = st.columns(3)
with ocol[0]:
    sig_mode = st.radio("Significance requirement", ["Significant in at least 1 condition", "Significant in all conditions"], index=0)
with ocol[1]:
    order_by = st.radio("Term ordering",
                        ["Mean NES", "NES of a specific condition", "FDR of a specific condition",
                         "Peak condition (max |NES|)", "Significance pattern (Early/Sustained/Late)",
                         "Hierarchical clustering", "Original order"], index=0,
                        help="'Peak condition': groups each Term by the condition where |NES| is "
                             "largest, ordering groups starting from Terms whose peak is in the "
                             "leftmost condition (useful for showing early -> late response order "
                             "in time-course data; within a group, sorted by descending NES of the "
                             "peak condition). "
                             "'Significance pattern': combines the significance call from the "
                             "FDR/NES thresholds above with the direction (sign) of NES, classifying "
                             "the pattern of significant cells sharing the primary direction into "
                             "Early / Transient / Sustained / Late / Biphasic x activation/repression, "
                             "with group labels shown on the left of the figure. "
                             "'Hierarchical clustering': places Terms with similar NES profiles "
                             "adjacent to each other.")
with ocol[2]:
    top_n = st.number_input("Top N (0=all)", value=0, min_value=0, step=5)

# Reference condition when ordering by "NES/FDR of a specific condition"
order_col = None
if order_by in ("NES of a specific condition", "FDR of a specific condition"):
    order_col = st.selectbox("Condition to use as the ordering reference", list(nes_mat.columns))

# Classification method when ordering by "significance pattern"
pattern_directional = True
if order_by == "Significance pattern (Early/Sustained/Late)":
    pattern_directional = st.radio(
        "Significance pattern classification method",
        ["Directional (considers NES sign)", "Significance only (ignores direction)"],
        index=0, horizontal=True,
        help="'Directional': determines the time pattern using only the significant cells "
             "that share the sign of the primary direction (the sign of the mean NES across "
             "significant cells), labeling e.g. Early activation / Late repression. "
             "'Significance only': ignores the sign of NES and classifies into "
             "Early / Sustained / Late, etc. based purely on the significance pattern "
             "(so a Term significant at every time point is Sustained even if the sign flips)."
    ) == "Directional (considers NES sign)"

# Significance filter: per-cell significance determined by FDR < threshold / |NES|
# >= threshold combined according to the chosen combination method
fdr_ok = fdr_mat < fdr_thr
nes_ok = nes_mat.abs() >= nes_abs_thr
if thr_combine == "FDR only":
    sig_mask = fdr_ok
elif thr_combine == "NES only":
    sig_mask = nes_ok
elif thr_combine == "FDR and NES (AND)":
    sig_mask = fdr_ok & nes_ok
else:  # FDR or NES (OR)
    sig_mask = fdr_ok | nes_ok

if sig_mode == "Significant in at least 1 condition":
    keep = sig_mask.any(axis=1)
else:
    keep = sig_mask.all(axis=1)
nes_f = nes_mat.loc[keep]
fdr_f = fdr_mat.loc[keep]

if nes_f.shape[0] == 0:
    st.warning(f"⚠ No Terms satisfy the condition ({thr_combine}: FDR<{fdr_thr} / |NES|>={nes_abs_thr}). "
               f"Please relax the thresholds.")
    st.stop()

# Ordering
def _peak_key(nes_df):
    """Return, for each Term, (column position of the peak condition, NES of the
    peak condition). Peak = the condition with the largest |NES|."""
    abs_nes = nes_df.abs().fillna(-np.inf)
    peak_col = abs_nes.idxmax(axis=1)
    col_pos = {c: i for i, c in enumerate(nes_df.columns)}
    peak_nes = pd.Series([nes_df.at[t, c] for t, c in peak_col.items()],
                         index=nes_df.index)
    return peak_col.map(col_pos), peak_nes


row_order = None
term_class = None  # "significance pattern" classification (used as group labels when drawing)
if order_by == "Mean NES":
    row_order = nes_f.mean(axis=1).sort_values(ascending=False).index
elif order_by == "NES of a specific condition" and order_col in nes_f.columns:
    row_order = nes_f[order_col].sort_values(ascending=False).index  # descending NES
elif order_by == "FDR of a specific condition" and order_col in fdr_f.columns:
    row_order = fdr_f[order_col].sort_values(ascending=True).index   # most significant first (small FDR)
elif order_by == "Peak condition (max |NES|)":
    # Group each Term by the condition where |NES| is largest (the peak), placing
    # groups in the order of the condition columns (left = earliest time point).
    # Within a group, sort by descending NES of the peak condition (up-regulated
    # on top, down-regulated at the bottom).
    peak_pos, peak_nes = _peak_key(nes_f)
    sort_key = pd.DataFrame({'pos': peak_pos, 'nes': peak_nes})
    row_order = sort_key.sort_values(['pos', 'nes'],
                                     ascending=[True, False]).index
    n_per = peak_pos.value_counts().sort_index()
    st.caption("Number of Terms per peak condition: " + ", ".join(
        f"{nes_f.columns[i]}: {n}" for i, n in n_per.items()))
elif order_by == "Significance pattern (Early/Sustained/Late)":
    # Combines the per-cell significance call (sig_mask, following the FDR/NES
    # thresholds and combination method above) with the direction (sign) of NES to
    # classify a "directional significance" pattern:
    #   1) primary direction d = sign of the mean NES across significant cells
    #      (up=activation / down=repression)
    #   2) directional significance = significant AND NES sign matches d
    #   3) time pattern: Sustained = all conditions / Early = significant at the
    #      first, not significant at the last / Late = significant at the last,
    #      not at the first / Biphasic = first and last (missing in the middle) /
    #      Transient = only the middle
    #   4) label = time pattern x direction (e.g. "Early activation" / "Late repression")
    # Significant cells in the opposite direction (e.g. a late-activation Term that
    # is significantly negative at the first time point) are excluded from the
    # pattern classification, and such Terms are listed in a caption.
    # With pattern_directional=False ("significance only" mode), the sign of NES is
    # ignored and Terms are classified into Early / Sustained / Late, etc. purely by
    # the significance pattern (no direction suffix).
    # Within a category: sorted by peak-condition position, then descending peak NES.
    sig_f = sig_mask.reindex(index=nes_f.index, columns=nes_f.columns).fillna(False)
    first_c, last_c = nes_f.columns[0], nes_f.columns[-1]

    def _classify(sig_row, nes_row):
        if pattern_directional:
            sig_nes = nes_row[sig_row]
            base = sig_nes if len(sig_nes) else nes_row
            d = 1.0 if base.mean() >= 0 else -1.0
            dir_sig = sig_row & (np.sign(nes_row) == d)
            if not dir_sig.any():
                dir_sig = sig_row
            suffix = " activation" if d > 0 else " repression"
        else:
            # "significance only" mode: ignore the sign of NES and classify purely
            # by the significance pattern
            dir_sig = sig_row
            suffix = ""
        if dir_sig.all():
            pat = "Sustained"
        elif dir_sig[first_c] and dir_sig[last_c]:
            pat = "Biphasic"
        elif dir_sig[first_c]:
            pat = "Early"
        elif dir_sig[last_c]:
            pat = "Late"
        else:
            pat = "Transient"
        return pat + suffix

    term_class = pd.Series(
        [_classify(sig_f.loc[t], nes_f.loc[t]) for t in nes_f.index],
        index=nes_f.index)
    _pats = ("Early", "Transient", "Sustained", "Late", "Biphasic")
    if pattern_directional:
        cat_order = [f"{p} {s}" for p in _pats
                     for s in ("activation", "repression")]
    else:
        cat_order = list(_pats)
    cat_rank = {c: i for i, c in enumerate(cat_order)}
    peak_pos, peak_nes = _peak_key(nes_f)
    sort_key = pd.DataFrame({'cat': term_class.map(cat_rank),
                             'pos': peak_pos, 'nes': peak_nes})
    row_order = sort_key.sort_values(['cat', 'pos', 'nes'],
                                     ascending=[True, True, False]).index
    n_cat = term_class.value_counts()
    st.caption("Number of Terms per pattern: " + ", ".join(
        f"{c}: {n_cat[c]}" for c in cat_order if c in n_cat.index))
    mixed = [t for t in nes_f.index
             if (nes_f.loc[t][sig_f.loc[t]] > 0).any()
             and (nes_f.loc[t][sig_f.loc[t]] < 0).any()]
    if mixed:
        note = "classified by primary direction" if pattern_directional else "sign ignored during classification"
        st.caption(f"⚠ Terms with mixed NES sign (direction) among significant cells ({note}): "
                   + ", ".join(mixed[:15]) + ("…" if len(mixed) > 15 else ""))
elif order_by == "Hierarchical clustering" and nes_f.shape[0] >= 3:
    try:
        X = nes_f.fillna(0).values
        Z = linkage(X, method='average', metric='euclidean')
        # optimal leaf ordering: minimizes the distance between adjacent leaves so
        # that Terms with similar NES profiles end up next to each other
        try:
            Z = optimal_leaf_ordering(Z, X)
        except Exception:
            pass
        order = leaves_list(Z)
        nes_f = nes_f.iloc[order]
        fdr_f = fdr_f.iloc[order]
    except Exception as e:
        st.caption(f"⚠ Clustering failed (falling back to mean-NES order): {e}")
        row_order = nes_f.mean(axis=1).sort_values(ascending=False).index
if row_order is not None:
    nes_f = nes_f.loc[row_order]
    fdr_f = fdr_f.loc[row_order]

# Top N (ranked by the best/smallest FDR)
if top_n and top_n > 0 and nes_f.shape[0] > top_n:
    rank = fdr_f.min(axis=1).sort_values().index[:top_n]
    nes_f = nes_f.loc[[t for t in nes_f.index if t in set(rank)]]
    fdr_f = fdr_f.loc[nes_f.index]

# Manual Term selection
with st.expander(f"Select Terms to display (currently {nes_f.shape[0]})", expanded=False):
    sel = st.multiselect("Term", list(nes_f.index), default=list(nes_f.index))
    if sel:
        nes_f = nes_f.loc[[t for t in nes_f.index if t in set(sel)]]
        fdr_f = fdr_f.loc[nes_f.index]

st.markdown("### 3. Draw")
# Drawing options are grouped in an st.form and only rendered when "Draw plot" is
# pressed (to avoid re-rendering every time a font size etc. is touched).
with st.form("plot_form"):
    pc = st.columns(4)
    with pc[0]:
        plot_type = st.radio("Plot type", ["Bubble plot", "Heatmap"], index=0)
    with pc[1]:
        fig_w = st.number_input("Width (inch)", value=max(3.5, 1.2 + 0.55 * nes_f.shape[1]), step=0.5)
    with pc[2]:
        fig_h = st.number_input("Height (inch)", value=max(3.0, 0.32 * nes_f.shape[0] + 1.0), step=0.5)
    with pc[3]:
        # NES is signed -> use a diverging cmap. RdYlBu_r (yellow-centered) is the
        # default since it's commonly used for GSEA dot plots; white-centered
        # options like RdBu_r are also available.
        cmap = st.selectbox(
            "colormap",
            ["RdYlBu_r", "Spectral_r", "RdYlGn_r", "RdBu_r", "coolwarm",
             "bwr", "vlag", "seismic"],
            index=0)

    fc = st.columns(4)
    with fc[0]:
        y_font = st.number_input("Term font size", value=9, min_value=4, max_value=20)
    with fc[1]:
        x_font = st.number_input("Condition font size", value=10, min_value=4, max_value=20)
    with fc[2]:
        vmax_abs = st.number_input("|NES| color limit (0=auto)", value=0.0, min_value=0.0, step=0.5)
    with fc[3]:
        bubble_max = st.number_input("Bubble max size %", value=80, min_value=10, max_value=150)

    bc = st.columns(2)
    with bc[0]:
        bubble_fdr_thr = st.number_input(
            "FDR threshold for drawing bubbles (1=draw all)", value=0.05, min_value=0.0, max_value=1.0,
            step=0.01, format="%.3f",
            help="Bubbles are drawn only for cells with FDR < threshold. This is a per-cell display setting, "
                 "independent of the Term filter (the FDR threshold above). Also applies to the heatmap dots.")
    with bc[1]:
        bubble_nes_thr = st.number_input(
            "|NES| threshold for drawing bubbles (0=disabled)", value=0.0, min_value=0.0, step=0.1, format="%.2f",
            help="Bubbles are drawn only for cells with |NES| ≥ threshold. Cells must pass both this and the FDR threshold.")

    show_grid = st.checkbox("Show grid lines (cell borders)", value=False,
                            help="Cell-border lines for bubble plots / cell borders for heatmaps. Default OFF.")
    show_class_labels = st.checkbox(
        "Show pattern classification labels on the left of the figure (only with 'significance pattern' ordering)", value=True,
        help="Draws group labels/vertical lines such as Early/Sustained/Late, and separator lines between groups.")
    hm_overlay = st.selectbox(
        "Heatmap significance display", ["Dot size (FDR)", "Asterisks (*/**/***)", "None"],
        index=0,
        help="Only applies in Heatmap mode. 'Dot size' places a bubble at the center of each cell, sized by -log10(FDR).")

    # --- Term name formatting (prefix stripping, case) ---
    tc = st.columns([1.3, 2.4, 1.1])
    with tc[0]:
        caps_mode = st.selectbox(
            "Term capitalization", CAPS_MODES,
            index=CAPS_MODES.index("Title Case (preserve acronyms)"),  # formatting defaults to ON for compare
            help="'Preserve acronyms' keeps DNA/STAT3/E2F/mTOR etc. upper-case while Title Casing the rest.")
    with tc[1]:
        strip_sel = st.multiselect(
            "Collection prefixes to strip", COLLECTION_PREFIXES,
            default=DEFAULT_STRIP_PREFIXES,
            help="Removes leading prefixes such as 'HALLMARK ' / 'GOBP_' from Term names.")
    with tc[2]:
        star_font = st.number_input("Asterisk font size", value=9, min_value=4, max_value=20)
    scol = st.columns(2)
    with scol[0]:
        strip_custom = st.text_input("Additional prefixes to strip (comma-separated, optional)", value="")
    with scol[1]:
        acro_custom = st.text_input(
            "Additional acronyms to preserve (comma-separated, optional)", value="",
            help="Add acronyms not in the built-in dictionary (e.g. SREBP, GSDMD) to keep them upper-case. Only used with Title Case (preserve acronyms).")

    submitted = st.form_submit_button("🎨 Draw plot", type="primary")

# The figure is only (re)generated when "Draw plot" is pressed; the result is kept
# in session_state so it persists across reruns triggered by PNG/PDF downloads.
if submitted:
    strip_prefixes = strip_sel + [x.strip() for x in strip_custom.split(",") if x.strip()]
    extra_acros = [x.strip() for x in acro_custom.split(",") if x.strip()]

    # Matrix with formatted Term names for display (filtering/ordering was already
    # done on the original names)
    disp_index = [format_term_label(t, strip_prefixes, caps_mode, extra_acros) for t in nes_f.index]
    nes_plot = nes_f.copy(); nes_plot.index = disp_index
    fdr_plot = fdr_f.copy(); fdr_plot.index = disp_index

    # NES is signed -> center=0 / symmetric range
    if vmax_abs and vmax_abs > 0:
        vmin, vmax = -vmax_abs, vmax_abs
    else:
        m = np.nanmax(np.abs(nes_f.values)) if np.isfinite(nes_f.values).any() else 1.0
        vmin, vmax = -m, m

    # FDR=0 would not be treated as 0 for bubble size/significance (drawing would
    # be skipped), so clip to a lower bound
    fdr_disp = fdr_plot.copy()
    nz = fdr_disp.values[(fdr_disp.values > 0) & np.isfinite(fdr_disp.values)]
    floor = max(min(nz) / 10.0, 1e-6) if len(nz) else 1e-4
    fdr_disp = fdr_disp.clip(lower=floor, upper=0.9999)

    # Bubble display thresholds: cells that do not pass are set to NaN so drawing is
    # skipped. The check uses the FDR before clipping. Formatted Term names may contain
    # duplicates, so work by position (values) rather than by label.
    has_bubble = np.isfinite(fdr_plot.values) & np.isfinite(nes_plot.values)
    show_bubble = has_bubble.copy()
    if bubble_fdr_thr < 1.0:
        show_bubble &= fdr_plot.values < bubble_fdr_thr
    if bubble_nes_thr > 0:
        show_bubble &= np.abs(nes_plot.values) >= bubble_nes_thr
    fdr_disp = fdr_disp.where(show_bubble)
    bubble_note = None
    uses_bubble = plot_type == "Bubble plot" or hm_overlay == "Dot size (FDR)"
    if uses_bubble and (bubble_fdr_thr < 1.0 or bubble_nes_thr > 0):
        conds = ([f"FDR < {bubble_fdr_thr:g}"] if bubble_fdr_thr < 1.0 else []) + \
                ([f"|NES| ≥ {bubble_nes_thr:g}"] if bubble_nes_thr > 0 else [])
        bubble_note = (f"Bubbles drawn where {' and '.join(conds)}: "
                       f"{int(show_bubble.sum())} of {int(has_bubble.sum())} cells")

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    if plot_type == "Bubble plot":
        draw_bubble_plot(
            ax, nes_plot, fdr_disp,
            cmap=cmap, vmin=vmin, vmax=vmax, center=0.0,
            max_size_pct=bubble_max,
            scale_method='log10',
            p_threshold_visualization=1.0,
            show_grid=show_grid,
            x_font_size=x_font, y_font_size=y_font,
            cbar_label='NES',
            legend_title='FDR (size)', legend_prefix='FDR',
        )
    else:
        sns.heatmap(nes_plot, cmap=cmap, center=0.0, vmin=vmin, vmax=vmax,
                    ax=ax, cbar_kws={'label': 'NES', 'shrink': 0.6},
                    linewidths=0.4 if show_grid else 0, linecolor='lightgray')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=x_font)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=y_font)
        # Significance display (based on FDR). FDR=0 has already been clipped in fdr_disp.
        try:
            if hm_overlay == "Dot size (FDR)":
                # Place a bubble at the center of each cell, sized by -log10(FDR)
                add_significance_dots(ax, nes_plot, fdr_disp,
                                      scale_method='log10',
                                      p_threshold_visualization=1.0,
                                      max_dot_size_percent=bubble_max,
                                      dot_color='white', dot_edge_color='black',
                                      dot_edge_width=0.3,
                                      legend_title='FDR', legend_prefix='FDR')
            elif hm_overlay == "Asterisks (*/**/***)":
                add_significance_asterisks(ax, nes_plot, fdr_plot.fillna(1.0),
                                           style='tiered', thresholds=(0.05, 0.01, 0.001),
                                           color='auto', color_threshold=max(0.5, vmax * 0.5),
                                           font_size=star_font)
        except Exception as e:
            st.caption(f"⚠ Failed to draw significance markers: {e}")

    ax.set_xlabel("")
    ax.set_ylabel("")

    # For "significance pattern" ordering: draw group separator lines + rotated
    # labels on the left (row i's center = i+0.5)
    if term_class is not None and show_class_labels:
        groups = list(term_class.reindex(nes_f.index).values)
        runs, start = [], 0
        for k in range(1, len(groups) + 1):
            if k == len(groups) or groups[k] != groups[start]:
                runs.append((groups[start], start, k))  # (category name, start row, end row)
                start = k
        for _, s, e in runs[1:]:
            ax.axhline(s, color='0.4', lw=0.8, zorder=6)
        try:
            from matplotlib.transforms import blended_transform_factory
            # Measure the left edge of the y tick labels and place labels further left
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            tick_bbs = [t.get_window_extent(renderer)
                        for t in ax.get_yticklabels() if t.get_text()]
            ax_bb = ax.get_window_extent(renderer)
            x0_px = min(b.x0 for b in tick_bbs) if tick_bbs else ax_bb.x0
            x_ax = ax.transAxes.inverted().transform((x0_px, 0))[0] - 0.015
            trans = blended_transform_factory(ax.transAxes, ax.transData)
            cell_px = ax_bb.height / max(1, len(groups))
            for cat, s, e in runs:
                ax.plot([x_ax, x_ax], [s + 0.15, e - 0.15], transform=trans,
                        color='0.2', lw=1.0, clip_on=False)
                # If a rotated label wouldn't fit within the group's height, use horizontal text instead
                est_px = len(str(cat)) * x_font * 0.62 * fig.dpi / 72.0
                if est_px <= (e - s) * cell_px:
                    ax.annotate(str(cat), xy=(x_ax, (s + e) / 2.0), xycoords=trans,
                                xytext=(-10, 0), textcoords='offset points',
                                rotation=90, ha='center', va='center',
                                fontsize=x_font, annotation_clip=False)
                else:
                    ax.annotate(str(cat), xy=(x_ax, (s + e) / 2.0), xycoords=trans,
                                xytext=(-6, 0), textcoords='offset points',
                                rotation=0, ha='right', va='center',
                                fontsize=x_font, annotation_clip=False)
        except Exception as e:
            st.caption(f"⚠ Failed to draw pattern labels: {e}")

    png_buf = io.BytesIO(); fig.savefig(png_buf, format='png', dpi=300, bbox_inches='tight')
    pdf_buf = io.BytesIO(); fig.savefig(pdf_buf, format='pdf', bbox_inches='tight')

    # Wide-format combined table (NES and FDR per condition; can be reloaded into
    # Heatmap.py for redrawing)
    combined = pd.DataFrame(index=nes_f.index)
    if term_class is not None:
        combined["Pattern"] = term_class.reindex(nes_f.index)
    for c in nes_f.columns:
        combined[f"{c}_NES"] = nes_f[c]
        combined[f"{c}_FDR"] = fdr_f[c]
    combined.index.name = "Term"

    # Close the previous figure to free memory
    prev = st.session_state.get("gsea_cmp")
    if prev and prev.get("fig") is not None:
        try:
            plt.close(prev["fig"])
        except Exception:
            pass
    kind = "bubble" if plot_type == "Bubble plot" else "heatmap"
    st.session_state["gsea_cmp"] = dict(
        fig=fig, png=png_buf.getvalue(), pdf=pdf_buf.getvalue(),
        nes=nes_f.copy(), fdr=fdr_f.copy(), combined=combined, kind=kind,
        bubble_note=bubble_note)

# Render the stored result (persists across reruns triggered by downloads)
state = st.session_state.get("gsea_cmp")
if state is None:
    st.info("⬆ Set the drawing options and press '🎨 Draw plot' to render.")
else:
    st.pyplot(state["fig"], bbox_inches='tight')
    if state.get("bubble_note"):
        st.caption(state["bubble_note"])

    st.markdown("### 4. Download")
    kind = state.get("kind", "plot")
    dc = st.columns(4)
    with dc[0]:
        st.download_button("🖼 PNG", state["png"], file_name=f"GSEA_compare_{kind}.png", mime="image/png")
    with dc[1]:
        st.download_button("📄 PDF", state["pdf"], file_name=f"GSEA_compare_{kind}.pdf", mime="application/pdf")
    with dc[2]:
        st.download_button("📊 NES table (Term x condition)", state["nes"].to_csv().encode('utf-8'),
                           file_name="GSEA_NES_table.csv", mime="text/csv")
    with dc[3]:
        st.download_button("📊 combined table (NES+FDR)", state["combined"].to_csv().encode('utf-8'),
                           file_name="GSEA_NES_FDR_combined.csv", mime="text/csv",
                           help="*_NES / *_FDR columns per condition. Can be loaded into Heatmap.py for redrawing.")

    with st.expander("Preview NES matrix / FDR matrix", expanded=False):
        st.write("**NES**"); st.dataframe(state["nes"])
        st.write("**FDR**"); st.dataframe(state["fdr"])
