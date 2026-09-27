import time
import sys
import os
import shutil
import glob
import re

def clear_old_directories(path, date=1):
    now = time.time()
    old_dt = now - date * 86400
    for curdir, dirs, files in os.walk(path):
        for dir in dirs:
            target = os.path.join(curdir, dir)
            if os.path.getmtime(target) < old_dt:
                print(target)
                shutil.rmtree(target, ignore_errors=True)


def clear_old_files(path, date=1):
    now = time.time()
    old_dt = now - date * 86400
    files = glob.glob(path + "/*")
    for file in files:
        epSec = os.path.getctime(file)
        if epSec < old_dt:
            os.remove(file)


# Create temp / res directories. If temp_path is specified, skip creating temp.
# Return values do not have trailing /.
def mk_temp_dir(res_path, temp_path=None):
    if temp_path is None:
        temp_dir = "temp/" + str(round(time.time()))
        if not os.path.exists('temp'):
            os.mkdir('temp')
        else:
            clear_old_directories("temp")
            clear_old_files("temp")
        if not os.path.exists(temp_dir):
            os.mkdir(temp_dir)
    else:
        temp_dir = temp_path
        if not os.path.exists(temp_dir):
            os.mkdir(temp_dir)
    res_dir = temp_dir + '/' +  res_path
    if not os.path.exists(res_dir):
        os.mkdir(res_dir)
    return temp_dir, res_dir




def check_species(lst):
    if not lst:
        return False
    list_str = ''.join(lst[:50])
    uppercase_chars = sum(1 for char in ''.join(lst) if char.isupper())
    if uppercase_chars/len(list_str) > 0.6:
    	return 'human'
    else:
    	return 'mouse'


def check_species_index(lst):
    """Detect species from gene names.

    Returns:
        1 for human (UPPERCASE genes like GAPDH, ACTB)
        0 for mouse (Titlecase genes like Gapdh, Actb)
    """
    if not lst:
        return 0
    # Use first 100 genes for detection
    sample_genes = lst[:100]
    list_str = ''.join(sample_genes)
    if len(list_str) == 0:
        return 0
    uppercase_chars = sum(1 for char in list_str if char.isupper())
    # Human genes are mostly UPPERCASE, mouse genes are Titlecase
    # Titlecase has ~1 uppercase per gene, UPPERCASE has most chars uppercase
    if uppercase_chars / len(list_str) > 0.5:
        return 1  # Human
    else:
        return 0  # Mouse


def make_r_compatible_column_names(df):
    def clean_column_name(name):
        # Prepend X_ if name starts with digit
        if name[0].isdigit():
            name = 'X_' + name

        # Replace spaces with underscores
        name = name.replace(' ', '_')

        # Replace + with Plus
        name = name.replace('+', 'Plus')

        # Remove special characters (keep underscores)
        name = re.sub(r'[^a-zA-Z0-9_]', '', name)

        # Use X_ if name is empty
        if not name:
            name = 'X_'

        return name

    # Apply clean_column_name to all columns
    new_columns = {col: clean_column_name(col) for col in df.columns}

    # Handle duplicate column names
    seen = set()
    for old_name, new_name in new_columns.items():
        if new_name in seen:
            i = 1
            while f"{new_name}_{i}" in seen:
                i += 1
            new_columns[old_name] = f"{new_name}_{i}"
        seen.add(new_columns[old_name])

    # Rename columns
    df.rename(columns=new_columns, inplace=True)

    return df


LATENT_PREFIX_RE = re.compile(r'^(SVA|ISVA|RUVS|RUVG|RUVIII)(\d+)_')


def extract_latent_prefix(col_name):
    """Return the latent prefix of a column name (e.g. 'SVA1', 'ISVA2', 'RUVS3', '').
    "SVA1_LPA_vs_ctrl.log2FC" -> "SVA1". Empty string if there is no prefix."""
    m = LATENT_PREFIX_RE.match(str(col_name))
    return f"{m.group(1)}{m.group(2)}" if m else ""


def strip_latent_prefix(col_name):
    """Return the column name with its latent prefix removed.
    "SVA1_LPA_vs_ctrl.log2FC" -> "LPA_vs_ctrl.log2FC". Unchanged if there is no prefix."""
    return LATENT_PREFIX_RE.sub('', str(col_name))


def list_latent_prefixes(columns):
    """Return the unique latent prefixes in a list of column names, in ascending order.
    "" (= base, no prefix) is placed first if any such column exists."""
    seen = set()
    for c in columns:
        seen.add(extract_latent_prefix(c))
    # base (no prefix) first, then SVA1, SVA2, ..., ISVA1, ..., RUVS1, ...
    def _key(p):
        if p == '':
            return (0, 0)
        m = LATENT_PREFIX_RE.match(p + '_')
        if not m:
            return (99, p)
        order = {'SVA': 1, 'ISVA': 2, 'RUVS': 3, 'RUVG': 4, 'RUVIII': 5}.get(m.group(1), 99)
        return (order, int(m.group(2)))
    return sorted(seen, key=_key)


def filter_columns_by_latent(columns, prefix):
    """Return only the columns carrying the given prefix.
    With prefix='' (base), return the columns that have no latent prefix."""
    if prefix == '':
        return [c for c in columns if not LATENT_PREFIX_RE.match(str(c))]
    return [c for c in columns if extract_latent_prefix(c) == prefix]


def remove_after_space(i):
    # Remove brackets and their contents first
    pattern = r'\s*[\(\[\{\<][^\)\]\}\>]*[\)\]\}\>]'
    while re.search(pattern, i):
        i = re.sub(pattern, '', i)
    # Convert remaining spaces to underscores
    return re.sub(r'\s+', '_', i.strip())

def remove_sample_num(i):
    # Remove trailing digits
    i = re.sub('\d+$', '', i)
    # Remove digits after [_-]
    i = re.sub('[_-][^-_]*\d+$', '', i)
    # Remove trailing _ or - (repeat)
    while i.endswith('_') or i.endswith('-'):
        i = i.rstrip('_-')
    return i

def remove_underscore(i):
    i = re.sub('[_-][^-_]*.+$', '', i)
    return i

def select_underscore(i):
    m = re.match(r'.+[_-]([^-_]*.+)$', i)
    if m is not None:
        return m.group(1)
    else:
        return '1'


# ========================================
# h5ad file loading / saving utilities
# ========================================
import streamlit as st
import hashlib
import tempfile

try:
    import scanpy as sc
    _HAS_SCANPY = True
except ImportError:
    _HAS_SCANPY = False

# --- Server directory definitions ---
# Override these via environment variables for your own deployment
_DATA_BASE = os.environ.get("METIS_DATA_DIR", os.path.expanduser("~/metis_data"))

H5AD_DIRECTORIES = {
    "Upload Folder": os.path.join(_DATA_BASE, "upload"),
    "Data Folder": os.path.join(_DATA_BASE, "data"),
}

H5AD_SAVE_DIRECTORIES = {
    "Upload Folder": os.path.join(_DATA_BASE, "upload"),
}


@st.cache_resource
def _load_h5ad_upload(_file_obj, file_hash):
    """Load h5ad from uploaded file (cache shared across apps by hash)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".h5ad") as tmp:
        tmp.write(_file_obj.getvalue())
        tmp_path = tmp.name
    adata = sc.read_h5ad(tmp_path)
    os.unlink(tmp_path)
    return adata


@st.cache_resource
def _load_h5ad_server(file_path, _mtime):
    """Load h5ad from server path (cache shared across apps, invalidated by mtime)."""
    return sc.read_h5ad(file_path)


def server_h5ad_selector(prefix="", file_extensions=('.h5ad',),
                         file_label="h5ad file"):
    """Server-side file selector UI (tree view). Returns absolute path or None.

    Picks a base directory via a selectbox, then selects a file beneath it
    using server_file_tree_browser (single selection, compact view).
    """
    base_key = f'{prefix}_srv'

    available_dirs = {k: v for k, v in H5AD_DIRECTORIES.items()
                      if os.path.isdir(v)}
    if not available_dirs:
        st.warning("No available server directories found.")
        return None

    base_name = st.selectbox("Directory", list(available_dirs.keys()),
                             key=f'{base_key}_base')
    base_path = available_dirs[base_name]

    # Keep selection state separate per root, so switching roots doesn't
    # leave a stale path from another root behind.
    slug = "".join(c if c.isalnum() else "_" for c in base_name)
    return server_file_tree_browser(
        label=file_label,
        root_dir=base_path,
        file_extensions=tuple(file_extensions),
        key_prefix=f'{base_key}_{slug}',
        multiple=False,
    )


def server_h5ad_saver(adata, default_name, prefix=""):
    """Server-side h5ad file saver UI."""
    base_key = f'{prefix}_save'

    available_dirs = {k: v for k, v in H5AD_SAVE_DIRECTORIES.items()
                      if os.path.isdir(v)}
    if not available_dirs:
        st.warning("No available save directories found.")
        return

    base_name = st.selectbox("Save directory", list(available_dirs.keys()),
                             key=f'{base_key}_base')
    base_path = available_dirs[base_name]

    # Subdirectory navigation
    cur_key = f'{base_key}_cur'
    if cur_key not in st.session_state or \
       not st.session_state[cur_key].startswith(base_path):
        st.session_state[cur_key] = base_path
    cur_path = st.session_state[cur_key]

    if not os.path.isdir(cur_path):
        st.session_state[cur_key] = base_path
        cur_path = base_path

    try:
        subdirs = sorted([d for d in os.listdir(cur_path)
                          if os.path.isdir(os.path.join(cur_path, d))
                          and not d.startswith('.')])
    except PermissionError:
        st.warning("Permission denied.")
        return

    choices = ["(Current folder)"]
    if cur_path != base_path:
        choices.append("Parent folder")
    choices.extend(subdirs)

    nav = st.selectbox("Save folder", choices, key=f'{base_key}_nav')
    if nav == "Parent folder" and cur_path != base_path:
        st.session_state[cur_key] = os.path.dirname(cur_path)
        st.rerun()
    elif nav not in ("(Current folder)", "Parent folder"):
        st.session_state[cur_key] = os.path.join(cur_path, nav)
        st.rerun()

    rel = cur_path.replace(base_path, "") or "/"
    st.caption(f"{base_name}{rel}")

    # Filename input
    fname = st.text_input("Filename", value=default_name, key=f'{base_key}_fname')
    if not fname.endswith('.h5ad'):
        fname += '.h5ad'

    save_path = os.path.join(cur_path, fname)

    # Overwrite warning
    if os.path.exists(save_path):
        st.warning(f"{fname} already exists. It will be overwritten.")

    if st.button("Save to server", key=f'{base_key}_btn', type="primary"):
        with st.spinner("Saving..."):
            adata.write_h5ad(save_path)
        st.success(f"Saved: {save_path}")
        # Invalidate server cache for this file
        _load_h5ad_server.clear()


# =============================================================================
#  Generic server-side file browser / saver
# =============================================================================

NGS_ROOT_DIR = os.environ.get("NGS_DATA_DIR", os.path.expanduser("~/ngs_data"))


def server_file_browser(
    label="Select files",
    root_dir=NGS_ROOT_DIR,
    file_extensions=('.bam',),
    key_prefix="fb",
    multiple=True,
    default_pattern=None,
):
    """Browse and select files from a local directory.

    Args:
        label: Section label
        root_dir: Root directory
        file_extensions: Tuple of allowed extensions
        key_prefix: session_state key prefix (unique per app)
        multiple: True=multi-select, False=single-select
        default_pattern: Pre-select files matching these patterns (list[str])
                         e.g.: ["igg", "input"] -> auto-select IgG/Input

    Returns:
        multiple=True: list[str] (absolute paths)
        multiple=False: str | None
    """
    import streamlit as st

    base_key = f'{key_prefix}_fb'
    st.markdown(f"##### {label}")

    if not os.path.isdir(root_dir):
        st.warning(f"Directory not found: {root_dir}")
        return [] if multiple else None

    # --- Directory navigation ---
    cur_key = f'{base_key}_cur'
    if cur_key not in st.session_state or \
       not st.session_state[cur_key].startswith(root_dir):
        st.session_state[cur_key] = root_dir
    cur_path = st.session_state[cur_key]

    if not os.path.isdir(cur_path):
        st.session_state[cur_key] = root_dir
        cur_path = root_dir

    try:
        subdirs = sorted([d for d in os.listdir(cur_path)
                          if os.path.isdir(os.path.join(cur_path, d))
                          and not d.startswith('.')])
    except PermissionError:
        st.warning("Permission denied.")
        return [] if multiple else None

    choices = ["(Current folder)"]
    if cur_path != root_dir:
        choices.append("Parent folder")
    choices.extend(subdirs)

    # Breadcrumb
    rel = os.path.relpath(cur_path, root_dir)
    if rel == ".":
        rel = "/"
    else:
        rel = "/" + rel
    root_label = os.path.basename(root_dir)
    st.caption(f"{root_label}{rel}")

    # Subfolder tree
    if subdirs:
        cur_name = os.path.basename(cur_path) or root_label
        tree = f"{cur_name}/\n" + "\n".join([f"  {d}/" for d in subdirs[:-1]] +
                                             [f"  {subdirs[-1]}/"])
        st.code(tree, language="text")

    nav = st.selectbox("Folder", choices, key=f'{base_key}_nav')
    if nav == "Parent folder" and cur_path != root_dir:
        st.session_state[cur_key] = os.path.dirname(cur_path)
        st.rerun()
    elif nav not in ("(Current folder)", "Parent folder"):
        st.session_state[cur_key] = os.path.join(cur_path, nav)
        st.rerun()

    # --- File listing ---
    def _match(fname):
        return any(fname.lower().endswith(ext.lower()) for ext in file_extensions)

    try:
        matched = sorted([f for f in os.listdir(cur_path)
                          if os.path.isfile(os.path.join(cur_path, f)) and _match(f)])
    except PermissionError:
        st.warning("Cannot list files.")
        return [] if multiple else None

    if not matched:
        ext_str = ", ".join(file_extensions)
        st.info(f"No matching files ({ext_str}) in this folder.")
        return [] if multiple else None

    # File labels (name + size)
    file_labels = {}
    for f in matched:
        fp = os.path.join(cur_path, f)
        size = os.path.getsize(fp)
        if size >= 1024 * 1024 * 1024:
            size_str = f"{size / (1024**3):.1f} GB"
        elif size >= 1024 * 1024:
            size_str = f"{size / (1024**2):.0f} MB"
        else:
            size_str = f"{size / 1024:.0f} KB"
        file_labels[f] = f"{f}  ({size_str})"

    # default_pattern: determine default index by filename match
    _default_idx = None
    if default_pattern and matched:
        for i, f in enumerate(matched):
            fl = f.lower()
            if any(pat.lower() in fl for pat in default_pattern):
                _default_idx = i
                break

    if multiple:
        _default_sel = []
        if _default_idx is not None:
            _sel_key = f'{base_key}_files'
            if _sel_key not in st.session_state:
                _default_sel = [matched[_default_idx]]
        selected = st.multiselect(
            "Files", matched,
            default=_default_sel,
            format_func=lambda f: file_labels[f],
            key=f'{base_key}_files',
        )
        return [os.path.join(cur_path, f) for f in selected]
    else:
        sel = st.selectbox(
            "File", matched,
            index=_default_idx if _default_idx is not None else 0,
            format_func=lambda f: file_labels[f],
            key=f'{base_key}_file',
        )
        return os.path.join(cur_path, sel) if sel else None


def server_folder_saver(
    files_to_save,
    root_dir=NGS_ROOT_DIR,
    key_prefix="saver",
):
    """Save result files to a folder.

    Args:
        files_to_save: list of (filename, source_path) tuples
        root_dir: Root directory
        key_prefix: session_state key prefix
    """
    import streamlit as st

    base_key = f'{key_prefix}_sv'

    if not os.path.isdir(root_dir):
        st.warning(f"Directory not found: {root_dir}")
        return

    # --- Folder selection ---
    cur_key = f'{base_key}_cur'
    if cur_key not in st.session_state or \
       not st.session_state[cur_key].startswith(root_dir):
        st.session_state[cur_key] = root_dir
    cur_path = st.session_state[cur_key]

    if not os.path.isdir(cur_path):
        st.session_state[cur_key] = root_dir
        cur_path = root_dir

    try:
        subdirs = sorted([d for d in os.listdir(cur_path)
                          if os.path.isdir(os.path.join(cur_path, d))
                          and not d.startswith('.')])
    except PermissionError:
        st.warning("Permission denied.")
        return

    choices = ["(Current folder)"]
    if cur_path != root_dir:
        choices.append("Parent folder")
    choices.extend(subdirs)

    # Breadcrumb
    rel = os.path.relpath(cur_path, root_dir)
    if rel == ".":
        rel = "/"
    else:
        rel = "/" + rel
    root_label = os.path.basename(root_dir)
    st.caption(f"{root_label}{rel}")

    # Subfolder tree
    if subdirs:
        cur_name = os.path.basename(cur_path) or root_label
        tree = f"{cur_name}/\n" + "\n".join([f"  {d}/" for d in subdirs[:-1]] +
                                             [f"  {subdirs[-1]}/"])
        st.code(tree, language="text")

    nav = st.selectbox("Save to", choices, key=f'{base_key}_nav')
    if nav == "Parent folder" and cur_path != root_dir:
        st.session_state[cur_key] = os.path.dirname(cur_path)
        st.rerun()
    elif nav not in ("(Current folder)", "Parent folder"):
        st.session_state[cur_key] = os.path.join(cur_path, nav)
        st.rerun()

    # New subfolder
    new_folder = st.text_input("New subfolder (optional)", key=f'{base_key}_new')

    dest_dir = cur_path
    if new_folder:
        dest_dir = os.path.join(cur_path, new_folder.strip())

    # Overwrite warning
    existing = [fn for fn, _ in files_to_save
                if os.path.exists(os.path.join(dest_dir, fn))]
    if existing:
        st.warning(f"Files to be overwritten: {', '.join(existing[:5])}")

    if st.button("Save to folder", key=f'{base_key}_btn', type="primary"):
        os.makedirs(dest_dir, exist_ok=True)
        saved = 0
        for fname, src_path in files_to_save:
            dst = os.path.join(dest_dir, fname)
            shutil.copy2(src_path, dst)
            saved += 1
        st.success(f"{saved} files saved to `{dest_dir}`")


def load_h5ad_hybrid(prefix=""):
    """Unified h5ad loader: upload / server / shared session.

    Returns:
        (adata, source_name) or (None, None)
    """
    sources = ["Upload", "Load from server"]
    shared = st.session_state.get('shared_adata')
    shared_info = st.session_state.get('shared_adata_info', {})
    if shared is not None:
        label = "Use result from previous app"
        if shared_info:
            label += (f" ({shared_info.get('source', '')}"
                      f" - {shared_info.get('app', '')},"
                      f" {shared_info.get('n_obs', '?')} cells)")
        sources.append(label)

    source = st.radio("File source", sources, horizontal=True,
                      key=f'{prefix}_source')

    if source == "Upload":
        uploaded = st.file_uploader("h5ad file", type=['h5ad'],
                                    key=f'{prefix}_upload')
        if uploaded is None:
            return None, None
        file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()
        with st.spinner("Loading..."):
            adata = _load_h5ad_upload(uploaded, file_hash)
        return adata, uploaded.name

    elif source == "Load from server":
        path = server_h5ad_selector(prefix)
        if path is None:
            return None, None
        mtime = os.path.getmtime(path)
        with st.spinner("Loading..."):
            adata = _load_h5ad_server(path, mtime)
        return adata, os.path.basename(path)

    else:  # Use result from previous app
        return shared, shared_info.get('source', 'shared')


def share_adata(adata, source_name, app_name):
    """Share adata result to session_state for use in other apps."""
    st.session_state['shared_adata'] = adata
    st.session_state['shared_adata_info'] = {
        'source': source_name,
        'app': app_name,
        'n_obs': adata.n_obs,
        'n_vars': adata.n_vars,
    }


def break_ties_with_lfc(score, key=None, cap=1e-6):
    """Deterministically separate tied scores in a GSEA rank file using a
    secondary key (signed LFC x inv) [Layer 2]. Shared by GSEApy / rnkgene / decoupler.

    - Final order = (score descending, key descending, gene name ascending)
    - Each tie group is spread by a tiny amount that stays inside the local gap to
      the neighbouring distinct scores, so the relative order of genes whose
      original scores differed can never change
    - GSEA/fgsea re-sorts by value, so the values themselves (not the row order)
      have to be made distinct
    - The p=0 group is already separated by a wide margin (+-324 + LFC) by the
      caller (Layer 1) and is therefore not tied; this function leaves it alone.
      Only genuine ties in the middle or ties caused by rounding are nudged apart.

    Parameters
    ----------
    score : pd.Series  index=gene
    key   : pd.Series or None  secondary key (signed LFC x inv_parameter). With None,
            determinism comes from the gene name alone (e.g. single stat/effect column mode).
    cap   : float  maximum separation width per tie group (small enough to
            essentially preserve the |score|^p weighting)

    Returns
    -------
    new_score : pd.Series  perturbed scores (index=gene)
    detail    : pd.DataFrame or None  the genes separated out of ties, with
                [orig_score, tiebreak_key, new_score] (index=gene). None if there were no ties.
    """
    import numpy as np
    import pandas as pd

    if score.is_unique:                       # all score values distinct = no ties
        return score, None
    sc = score.to_numpy(dtype=float)
    n = len(sc)
    if key is not None:
        kk = np.asarray(key, dtype=float)      # comes from the same df as score, so already aligned
        kk = np.where(np.isnan(kk), 0.0, kk)
    else:
        kk = np.zeros(n)
    gstr = np.asarray(score.index).astype(str)
    # Order: score desc -> key desc -> gene name asc (handled positionally, without reindex)
    order = np.lexsort((gstr, -kk, -sc))
    s = sc[order]
    ks = kk[order]                     # key after reordering (aligned with score)
    new = s.copy()
    affected = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        r = j - i + 1
        if r > 1:
            S = s[i]
            up = (s[i - 1] - S) if i > 0 else np.inf
            dn = (S - s[j + 1]) if j + 1 < n else np.inf
            local = min(up, dn)
            if not np.isfinite(local):
                local = 1.0
            band = min(0.49 * local, cap)
            # Offset by the RANK of the key -> identical keys get an identical offset
            # (= the tie is kept). Only genuinely different keys are separated; ties are
            # never broken by fabricating an order from the gene name.
            # Floating-point noise (1 ULP ~ 1e-15) can make two FCs differ by a hair, so
            # distinctness is judged after rounding to a meaningful number of digits.
            grp_keys = np.round(ks[i:j + 1], 10)
            uniq_keys = np.unique(grp_keys)[::-1]      # distinct keys, descending
            d = len(uniq_keys)
            if d > 1:                                  # only break the tie when the key can tell them apart
                half_d = max((d - 1) / 2.0, 1)
                rank_map = {kv: u for u, kv in enumerate(uniq_keys)}
                for m in range(r):
                    u = rank_map[grp_keys[m]]
                    new[i + m] = S + band * ((d - 1) / 2.0 - u) / half_d
                    affected[i + m] = (new[i + m] != s[i + m])
            # d == 1: score and key are both equal (after rounding) = indistinguishable
            # -> leave the tie in place (and keep it out of the detail table)
        i = j + 1
    new_full = np.empty(n)
    new_full[order] = new
    aff_full = np.zeros(n, dtype=bool)
    aff_full[order] = affected
    new_score = pd.Series(new_full, index=score.index)
    detail = pd.DataFrame({
        'orig_score': sc[aff_full],
        'tiebreak_key': kk[aff_full],
        'new_score': new_full[aff_full],
    }, index=score.index[aff_full])
    return new_score, detail


def show_tie_break_info(st, detail, key_name="LFC"):
    """Shared helper that renders the detail returned by break_ties_with_lfc in Streamlit."""
    if detail is None or len(detail) == 0:
        return
    n = len(detail)
    n_groups = detail['orig_score'].nunique()
    st.info(
        f"🔗 Tie-break: separated tied scores for {n} genes in {n_groups} group(s) "
        f"using {key_name} (surrounding order preserved, fully reproducible)."
    )
    with st.expander("Tie-break details (before → after)", expanded=False):
        st.dataframe(detail.sort_values('new_score', ascending=False),
                     use_container_width=True)


def _fmt_file_size(size):
    if size >= 1024 ** 3:
        return f"{size / 1024**3:.1f} GB"
    if size >= 1024 ** 2:
        return f"{size / 1024**2:.0f} MB"
    return f"{size / 1024:.0f} KB"


def _scan_files_by_ext(root_dir, file_extensions):
    """Walk root_dir and return files with matching extensions as {path: size}."""
    exts = tuple(e.lower() for e in file_extensions)
    files = {}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        for fn in filenames:
            if fn.lower().endswith(exts):
                fp = os.path.join(dirpath, fn)
                try:
                    files[fp] = os.path.getsize(fp)
                except OSError:
                    files[fp] = 0
    return files


def _build_file_tree_nodes(files, root_dir):
    """Build streamlit-tree-select nodes from {path: size}.

    Produces a condensed tree containing only folders (and their ancestors)
    that hold matching files. Folder node values are "D::<path>"; file nodes
    use the absolute path.

    Returns:
        (nodes, dir_values): node list and the values of all folder nodes
    """
    dir_files = {}
    for fp in files:
        dir_files.setdefault(os.path.dirname(fp), []).append(fp)

    dirs_needed = {root_dir}
    for d in dir_files:
        p = d
        while p.startswith(root_dir):
            dirs_needed.add(p)
            if p == root_dir:
                break
            p = os.path.dirname(p)

    children_map = {}
    for d in dirs_needed:
        if d != root_dir:
            children_map.setdefault(os.path.dirname(d), set()).add(d)

    dir_values = []

    def _node(d):
        # Collapse single-chain folders (one subfolder, no files) into one node
        chain_start = d
        while len(children_map.get(d, ())) == 1 and not dir_files.get(d):
            d = next(iter(children_map[d]))
        kids = [_node(sd) for sd in sorted(children_map.get(d, ()))]
        fps = sorted(dir_files.get(d, ()))
        kids.extend({
            "label": f"{os.path.basename(fp)}  ({_fmt_file_size(files[fp])})",
            "value": fp,
        } for fp in fps)
        if chain_start == root_dir:
            name = os.path.basename(root_dir) or root_dir
            if d != root_dir:
                name += "/" + os.path.relpath(d, root_dir)
        else:
            name = os.path.relpath(d, os.path.dirname(chain_start))
        label = f"{name}/" + (f"  ({len(fps)} files)" if fps else "")
        dir_values.append("D::" + d)
        return {"label": label, "value": "D::" + d, "children": kids}

    nodes = [_node(root_dir)]
    return nodes, dir_values


def _ensure_file_scan(root_dir, file_extensions, rescan_ttl):
    """Return a TTL-cached scan ({path: size}), shared per root + extensions."""
    import streamlit as st
    scan_key = f'_sftb_scan::{root_dir}::{",".join(sorted(file_extensions))}'
    cached = st.session_state.get(scan_key)
    if (cached is None or cached["root"] != root_dir
            or time.time() - cached["at"] > rescan_ttl):
        cached = {"at": time.time(), "root": root_dir,
                  "files": _scan_files_by_ext(root_dir, file_extensions)}
        st.session_state[scan_key] = cached
    return cached["files"]


def _apply_default_pattern(base_key, all_files, default_pattern):
    """If nothing is selected yet, pre-select the first matching file (once)."""
    import streamlit as st
    sel_key = f'{base_key}_sel'
    st.session_state.setdefault(sel_key, set())
    if default_pattern and not st.session_state[sel_key] \
            and not st.session_state.get(f'{base_key}_defapplied'):
        st.session_state[f'{base_key}_defapplied'] = True
        for fp in sorted(all_files):
            bn = os.path.basename(fp).lower()
            if any(p.lower() in bn for p in default_pattern):
                st.session_state[sel_key] = {fp}
                break


def server_file_tree_browser(
    label="Select files",
    root_dir=NGS_ROOT_DIR,
    file_extensions=('.bam',),
    key_prefix="ftb",
    rescan_ttl=300,
    multiple=True,
    default_pattern=None,
    compact=None,
):
    """Select files of the target extensions from a checkbox tree.

    Alternative to the folder navigation of server_file_browser. Scans
    everything under root_dir once and shows a condensed tree containing
    only folders that hold matching files. The view can be narrowed with a
    glob / substring filter; selections are kept when the filter changes,
    so files can be selected across multiple filter patterns.
    With multiple=True, checking a folder selects all files beneath it.

    Args:
        multiple: False for single selection (only the last checked file counts)
        default_pattern: pre-select the first file whose name contains one of
                         these patterns (list[str], e.g. ["igg", "input"]).
                         Not re-applied once the user clears it.
        compact: True wraps the widget in an expander for a compact view
                 (None = True only for single selection)

    Calling this inside an @st.fragment block confines the rerun triggered
    by each check/expand to that block.

    Requires: pip install streamlit-tree-select

    Returns:
        multiple=True: list[str] (sorted absolute paths)
        multiple=False: str | None
    """
    import streamlit as st

    if compact is None:
        compact = not multiple

    if compact:
        # Apply default_pattern first so the title reflects the initial selection
        if default_pattern and os.path.isdir(root_dir):
            _apply_default_pattern(f'{key_prefix}_ftb',
                                   _ensure_file_scan(root_dir, file_extensions,
                                                     rescan_ttl),
                                   default_pattern)
        _cur = st.session_state.get(f'{key_prefix}_ftb_sel') or set()
        if _cur:
            _names = [os.path.basename(p) for p in sorted(_cur)]
            _title = (f"📄 {label}: {_names[0]}" if len(_names) == 1
                      else f"📄 {label}: {_names[0]} + {len(_names) - 1} more")
        else:
            _title = f"📂 {label}: (none selected — click to choose)"
        with st.expander(_title, expanded=False):
            result = _file_tree_browser_body(
                label, root_dir, file_extensions, key_prefix, rescan_ttl,
                multiple, default_pattern, show_label=False)
        # Refresh the expander title immediately when the selection changes
        _new = st.session_state.get(f'{key_prefix}_ftb_sel') or set()
        if _new != _cur:
            st.rerun()
    else:
        result = _file_tree_browser_body(
            label, root_dir, file_extensions, key_prefix, rescan_ttl,
            multiple, default_pattern, show_label=True)

    if multiple:
        return result
    return result[0] if result else None


def _file_tree_browser_body(label, root_dir, file_extensions, key_prefix,
                            rescan_ttl, multiple, default_pattern, show_label):
    import fnmatch
    import streamlit as st
    try:
        from streamlit_tree_select import tree_select
    except ImportError:
        st.error("streamlit-tree-select is required: "
                 "`pip install streamlit-tree-select`")
        return []

    base_key = f'{key_prefix}_ftb'
    if show_label:
        st.markdown(f"##### {label}")

    if not os.path.isdir(root_dir):
        st.warning(f"Directory not found: {root_dir}")
        return []

    # --- Full scan (TTL cache in session_state, shared per root+extensions) ---
    all_files = _ensure_file_scan(root_dir, file_extensions, rescan_ttl)

    sel_key = f'{base_key}_sel'
    nonce_key = f'{base_key}_nonce'
    st.session_state.setdefault(sel_key, set())
    st.session_state.setdefault(nonce_key, 0)
    # Drop selected files that disappeared since the scan
    st.session_state[sel_key] &= set(all_files)
    _apply_default_pattern(base_key, all_files, default_pattern)

    if not all_files:
        ext_str = ", ".join(file_extensions)
        st.info(f"No matching files ({ext_str}) found.")
        return []

    # --- Filter ---
    col_pat, col_re = st.columns([4, 1], vertical_alignment="bottom")
    with col_pat:
        pattern = st.text_input(
            "Filter (glob or substring)", value="",
            key=f'{base_key}_pat',
            placeholder="e.g. *_L00?.bam / sample1 (empty = show all)",
        ).strip()
    with col_re:
        if st.button("Rescan", key=f'{base_key}_rescan',
                     help="Rescan the file list"):
            del st.session_state[scan_key]
            st.rerun()

    if pattern:
        pat = pattern.lower()
        if any(ch in pat for ch in '*?['):
            def _match(bn):
                return fnmatch.fnmatch(bn, pat)
        else:
            def _match(bn):
                return pat in bn
        shown = {fp: sz for fp, sz in all_files.items()
                 if _match(os.path.basename(fp).lower())}
    else:
        shown = all_files

    n_dirs = len({os.path.dirname(fp) for fp in shown})
    st.caption(f"{len(shown)} / {len(all_files)} files ({n_dirs} folders) — "
               "check a folder to select everything beneath it")

    # --- Tree ---
    selected = st.session_state[sel_key]
    if shown:
        nodes, dir_values = _build_file_tree_nodes(shown, root_dir)
        # Initially expand only the root (show just the folder list).
        # When the filter leaves few files, expand everything to show results.
        expanded = dir_values if len(shown) <= 60 else [nodes[0]["value"]]
        # Include filter + nonce in the key so the component's internal
        # checked state is rebuilt on filter changes / deselect buttons
        widget_key = (f'{base_key}_tree_{st.session_state[nonce_key]}_'
                      f'{abs(hash(pattern))}')
        ret = tree_select(
            nodes,
            checked=sorted(selected & set(shown)),
            expanded=expanded,
            key=widget_key,
        ) or {}
        checked = set(ret.get("checked") or []) & set(shown)
        if multiple:
            # Apply selection state only for visible files (keep hidden ones)
            st.session_state[sel_key] = (selected - set(shown)) | checked
        else:
            # Single selection: keep only the most recently checked file
            newly = checked - selected
            if len(checked) > 1 and newly:
                st.session_state[sel_key] = {sorted(newly)[0]}
                st.session_state[nonce_key] += 1
                st.rerun()
            elif checked:
                st.session_state[sel_key] = {sorted(checked)[0]}
            else:
                # Unchecked while visible: clear (keep filter-hidden ones)
                st.session_state[sel_key] = selected - set(shown)
    else:
        st.info("No files match the pattern.")

    # --- Selection summary ---
    sel = sorted(st.session_state[sel_key])
    if not multiple:
        if sel:
            st.caption(f"Selected: `{sel[0]}`")
        return sel
    if sel:
        total = sum(all_files.get(fp, 0) for fp in sel)
        n_hidden = sum(1 for fp in sel if fp not in shown)
        title = f"Selected: {len(sel)} files ({_fmt_file_size(total)})"
        if n_hidden:
            title += f" — {n_hidden} hidden by the filter"
        with st.expander(title, expanded=False):
            for i, fp in enumerate(sel):
                col_f, col_x = st.columns([9, 1])
                with col_f:
                    st.caption(fp)
                with col_x:
                    if st.button("✕", key=f'{base_key}_rm_{i}'):
                        st.session_state[sel_key].discard(fp)
                        st.session_state[nonce_key] += 1
                        st.rerun()
            if st.button("Clear all", key=f'{base_key}_clear'):
                st.session_state[sel_key] = set()
                st.session_state[nonce_key] += 1
                st.rerun()
    return sel


def _scan_dirs(root_dir):
    """List all directories under root_dir (hidden folders excluded)."""
    dirs = []
    for dirpath, dirnames, _ in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        dirs.extend(os.path.join(dirpath, d) for d in dirnames)
    return dirs


def _build_dir_tree_nodes(dirs, root_dir):
    """Build directory-only tree nodes (no collapsing; values are absolute paths)."""
    children_map = {}
    for d in dirs:
        children_map.setdefault(os.path.dirname(d), []).append(d)

    def _node(d):
        kids = [_node(sd) for sd in sorted(children_map.get(d, ()))]
        name = os.path.basename(d) or d
        return {"label": name + "/", "value": d, "children": kids}

    return [_node(root_dir)]


def server_folder_tree_saver(
    label="Save folder",
    root_dir=NGS_ROOT_DIR,
    key_prefix="fts",
    last_dir_key=None,
    require_subdir=True,
    rescan_ttl=300,
):
    """Pick one destination folder from a tree. A new subfolder name is allowed.

    Checkboxes are limited to a single selection (the last one checked wins).
    Typing into "New subfolder" makes <selected folder>/<name> the destination;
    the caller is expected to create the real folder with os.makedirs() when
    the job runs (the "Create now" button also creates it immediately).

    Args:
        last_dir_key: user_prefs memory key (e.g. "last_lab_ngs"). None = no memory.
        require_subdir: if True, root_dir itself cannot be the destination
                        (selecting or creating a subfolder is still possible).

    Returns:
        str | None: absolute destination path (may not exist yet when a
                    New subfolder name was given)
    """
    import fnmatch
    import streamlit as st
    try:
        from streamlit_tree_select import tree_select
    except ImportError:
        st.error("streamlit-tree-select is required: "
                 "`pip install streamlit-tree-select`")
        return None

    base_key = f'{key_prefix}_fts'
    st.markdown(f"##### {label}")

    if not os.path.isdir(root_dir):
        st.warning(f"Directory not found: {root_dir}")
        return None

    _load_last = _save_last = None
    if last_dir_key:
        try:
            from user_prefs import load_last_dir, save_last_dir
            _load_last, _save_last = load_last_dir, save_last_dir
        except ImportError:
            pass

    # --- Scan all directories (TTL cache, shared per root) ---
    scan_key = f'_ftsd_scan::{root_dir}'
    cached = st.session_state.get(scan_key)
    if (cached is None or cached["root"] != root_dir
            or time.time() - cached["at"] > rescan_ttl):
        cached = {"at": time.time(), "root": root_dir,
                  "dirs": _scan_dirs(root_dir)}
        st.session_state[scan_key] = cached
    all_dirs = cached["dirs"]
    dir_set = set(all_dirs) | {root_dir}

    sel_key = f'{base_key}_sel'
    nonce_key = f'{base_key}_nonce'
    exp_key = f'{base_key}_exp'
    if sel_key not in st.session_state:
        init = _load_last(last_dir_key, base=root_dir) if _load_last else None
        st.session_state[sel_key] = init if init in dir_set else None
    st.session_state.setdefault(nonce_key, 0)
    if st.session_state[sel_key] not in dir_set:
        st.session_state[sel_key] = None

    # --- Filter ---
    col_pat, col_re = st.columns([4, 1], vertical_alignment="bottom")
    with col_pat:
        pattern = st.text_input(
            "Folder filter (glob or substring)", value="",
            key=f'{base_key}_pat',
            placeholder="e.g. CUTnRUN / 2026* (empty = show all)",
        ).strip()
    with col_re:
        if st.button("Rescan", key=f'{base_key}_rescan',
                     help="Rescan the folder list"):
            del st.session_state[scan_key]
            st.rerun()

    if pattern:
        pat = pattern.lower()
        if any(ch in pat for ch in '*?['):
            def _match(bn):
                return fnmatch.fnmatch(bn, pat)
        else:
            def _match(bn):
                return pat in bn
        matched = [d for d in all_dirs
                   if _match(os.path.basename(d).lower())]
        shown = set()
        for d in matched:
            p = d
            while p.startswith(root_dir):
                shown.add(p)
                if p == root_dir:
                    break
                p = os.path.dirname(p)
        shown_dirs = [d for d in all_dirs if d in shown]
    else:
        shown_dirs = all_dirs

    st.caption(f"{len(shown_dirs)} / {len(all_dirs)} folders")

    sel = st.session_state[sel_key]

    # --- Tree (single selection) ---
    if shown_dirs or not pattern:
        nodes = _build_dir_tree_nodes(shown_dirs, root_dir)
        shown_set = set(shown_dirs) | {root_dir}
        if pattern and len(shown_dirs) <= 60:
            expanded = [root_dir] + shown_dirs
        elif st.session_state.get(exp_key):
            expanded = st.session_state[exp_key]
        else:
            expanded = [root_dir]
            if sel:
                p = os.path.dirname(sel)
                while p.startswith(root_dir):
                    expanded.append(p)
                    if p == root_dir:
                        break
                    p = os.path.dirname(p)
        widget_key = (f'{base_key}_tree_{st.session_state[nonce_key]}_'
                      f'{abs(hash(pattern))}')
        ret = tree_select(
            nodes,
            checked=[sel] if sel and sel in shown_set else [],
            expanded=expanded,
            no_cascade=True,
            key=widget_key,
        ) or {}
        checked = [c for c in (ret.get("checked") or []) if c in dir_set]
        if ret.get("expanded") is not None:
            st.session_state[exp_key] = ret["expanded"]

        if len(checked) > 1:
            # Enforce single selection: keep the newly checked one
            new = [c for c in checked if c != sel]
            st.session_state[sel_key] = new[-1] if new else sel
            st.session_state[nonce_key] += 1
            st.rerun()
        elif len(checked) == 1:
            st.session_state[sel_key] = checked[0]
        elif sel and sel in shown_set:
            # Visible but unchecked = the user deselected it
            st.session_state[sel_key] = None
    else:
        st.info("No folders match the pattern.")

    sel = st.session_state[sel_key]

    # --- New subfolder ---
    # Include a nonce in the key so the field is reliably cleared after
    # "Create now" (popping session_state alone lets the frontend resend
    # the old value)
    newnonce_key = f'{base_key}_newnonce'
    st.session_state.setdefault(newnonce_key, 0)
    new_name = st.text_input(
        "New subfolder (optional; created when the job runs)",
        key=f'{base_key}_new_{st.session_state[newnonce_key]}',
        placeholder="e.g. 2026-02_RNA-seq",
    ).strip().strip("/")

    base = sel
    if base is None and new_name:
        base = root_dir
    dest = None
    if base:
        dest = os.path.join(base, new_name) if new_name else base

    if dest and require_subdir and \
            os.path.realpath(dest) == os.path.realpath(root_dir):
        st.warning(f"Cannot save directly under {os.path.basename(root_dir)}. "
                   "Select a folder or enter a New subfolder name.")
        dest = None

    if dest:
        rel = os.path.relpath(dest, root_dir)
        note = "" if os.path.isdir(dest) else "  <- created at run time"
        st.success(f"Save to: `{os.path.basename(root_dir)}/{rel}/`{note}")
        if new_name and not os.path.isdir(dest):
            if st.button("📁 Create now", key=f'{base_key}_mkdir',
                         help="Create the folder now and refresh the tree"):
                os.makedirs(dest, exist_ok=True)
                st.session_state[sel_key] = dest
                st.session_state.pop(scan_key, None)
                st.session_state[newnonce_key] += 1
                exp = list(st.session_state.get(exp_key) or [root_dir])
                if base not in exp:
                    exp.append(base)
                st.session_state[exp_key] = exp
                st.session_state[nonce_key] += 1
                if _save_last:
                    _save_last(last_dir_key, dest)
                st.rerun()
    else:
        st.info("Select a destination folder.")

    # --- Delete empty folder (uses os.rmdir, so only empty ones can go) ---
    if sel and os.path.isdir(sel) and \
            os.path.realpath(sel) != os.path.realpath(root_dir):
        try:
            is_empty = not any(os.scandir(sel))
        except OSError:
            is_empty = False
        if is_empty:
            if st.button(f"🗑 Delete empty folder: {os.path.basename(sel)}/",
                         key=f'{base_key}_rmdir',
                         help="Only empty folders can be deleted "
                              "(fails if the folder has contents)"):
                try:
                    os.rmdir(sel)
                except OSError as e:
                    st.error(f"Could not delete: {e}")
                else:
                    parent = os.path.dirname(sel)
                    keep_parent = (
                        parent.startswith(root_dir)
                        and os.path.realpath(parent) != os.path.realpath(root_dir))
                    st.session_state[sel_key] = parent if keep_parent else None
                    if _save_last and keep_parent:
                        _save_last(last_dir_key, parent)
                    st.session_state.pop(scan_key, None)
                    st.session_state[nonce_key] += 1
                    st.rerun()

    if _save_last and sel:
        _save_last(last_dir_key, sel)
    return dest


SCALA_PF_ROOT = os.environ.get(
    "SCALA_PF_DIR", os.path.expanduser("~/scala_personal_folders"))


class ServerUploadedFile:
    """Wrap a server-side file so it behaves like st.file_uploader's UploadedFile.

    Lets a path chosen with server_file_tree_browser be passed straight into
    existing upload-oriented code (anything using .name / .size / .read() /
    .seek() / .getvalue() / .getbuffer()). It implements read/seek/tell/
    readinto, so file-like consumers such as sc.read_h5ad(file) also work.
    No OS file handle is held (the file is opened and closed on each read),
    so the object can be hashed (pickled) directly as an st.cache_data arg.
    """

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.size = os.path.getsize(path)
        self._mtime = os.path.getmtime(path)
        self._pos = 0

    def __reduce__(self):
        # For st.cache_data hashing/pickling. path + size + mtime identify
        # the file (streamlit's fallback hashes each element of __reduce__).
        return (ServerUploadedFile, (self.path,), dict(self.__dict__))

    def __setstate__(self, state):
        self.__dict__.update(state)

    def read(self, size=-1):
        with open(self.path, "rb") as f:
            f.seek(self._pos)
            data = f.read() if size is None or size < 0 else f.read(size)
            self._pos = f.tell()
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def seek(self, offset, whence=0):
        if whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self.size + offset
        else:
            self._pos = offset
        return self._pos

    def tell(self):
        return self._pos

    def getvalue(self):
        # Like BytesIO.getvalue: return the whole content regardless of position
        with open(self.path, "rb") as f:
            return f.read()

    def getbuffer(self):
        return memoryview(self.getvalue())


def server_save_file(default_name, key_prefix, write_fn,
                     label="💾 Save result to server",
                     root_dir=SCALA_PF_ROOT,
                     last_dir_key="last_result_save"):
    """UI widget that saves a result file to a folder on the server.

    Renders "destination folder tree + file name + save button" inside an
    expander. Intended to sit next to an existing download button.

    Args:
        default_name: initial file name (e.g. "sample_velocity.h5ad")
        key_prefix: session_state key prefix (unique within the page)
        write_fn: callback write_fn(dest_path) that writes the actual file.
                  e.g. lambda p: adata.write_h5ad(p)
                       lambda p: open(p, "wb").write(buf.getvalue())
        root_dir: destination root (default: SCALA Personal Folders)
        last_dir_key: user_prefs key remembering the last destination

    Returns:
        saved path | None
    """
    import streamlit as st
    saved = None
    with st.expander(label, expanded=False):
        folder = server_folder_tree_saver(
            label="Destination folder", root_dir=root_dir,
            key_prefix=f"{key_prefix}_dir", last_dir_key=last_dir_key)
        name = st.text_input("File name", value=default_name,
                             key=f"{key_prefix}_name").strip()
        if folder and name:
            dest = os.path.join(folder, name)
            if os.path.exists(dest):
                st.warning(f"A file with this name exists "
                           f"(saving will overwrite): `{dest}`")
            if st.button("💾 Save", key=f"{key_prefix}_btn", type="primary"):
                try:
                    write_fn(dest)
                except Exception as e:
                    st.error(f"Save error: {e}")
                else:
                    st.success(f"✓ Saved: `{dest}`")
                    saved = dest
        else:
            st.info("Specify a destination folder and a file name.")
    return saved


def guess_species_from_genes(gene_ids):
    """Guess species and ID type from gene IDs/symbols.

    Supported IDs:
      - ENSEMBL: ENSMUSG... -> mouse / ENSG... -> human (called at >=30%)
      - ENTREZ: all digits (>=90%) -> species cannot be determined
      - SYMBOL: ALL CAPS (TP53) -> human / Title case (Trp53) -> mouse
        (called when one is >=1.5x the other)

    Args:
        gene_ids: iterable of gene names (only the first 300 are inspected)

    Returns:
        (species, id_type, reason) — 3-tuple
        species: 'human' | 'mouse' | None (undetermined)
        id_type: 'SYMBOL' | 'ENTREZ' | 'ENSEMBL' | 'UNKNOWN'
        reason:  message describing the basis of the call
    """
    sample = [str(g) for g in list(gene_ids)[:300]
              if g is not None and str(g).strip() and str(g).lower() != 'nan']
    if not sample:
        return None, "UNKNOWN", "no genes"
    # Ensembl
    n_ensmusg = sum(1 for g in sample if g.upper().startswith("ENSMUSG"))
    n_ensg = sum(1 for g in sample if g.upper().startswith("ENSG"))
    if n_ensmusg >= 0.3 * len(sample):
        return "mouse", "ENSEMBL", f"ENSMUSG… IDs detected ({n_ensmusg}/{len(sample)})"
    if n_ensg >= 0.3 * len(sample):
        return "human", "ENSEMBL", f"ENSG… IDs detected ({n_ensg}/{len(sample)})"
    # Entrez (all digits)
    n_digit = sum(1 for g in sample if g.isdigit())
    if n_digit >= 0.9 * len(sample):
        return None, "ENTREZ", f"Entrez IDs (numeric {n_digit}/{len(sample)}) — species cannot be auto-detected, please select manually"
    # Symbol pattern matching
    # human: TP53, ABCA1, MIR21 (all caps, digit OK)
    # mouse: Trp53, Abca1, mt-Co1 (Title case)
    human_re = re.compile(r"^[A-Z][A-Z0-9.\-]+$")
    mouse_re = re.compile(r"^[A-Z][a-z][A-Za-z0-9.\-]*$")
    n_human = sum(1 for g in sample if human_re.match(g))
    n_mouse = sum(1 for g in sample if mouse_re.match(g))
    if n_mouse > n_human * 1.5:
        return "mouse", "SYMBOL", f"mouse symbol pattern ({n_mouse}/{len(sample)}, e.g. {sample[0]})"
    if n_human > n_mouse * 1.5:
        return "human", "SYMBOL", f"human symbol pattern ({n_human}/{len(sample)}, e.g. {sample[0]})"
    return None, "SYMBOL", f"undetermined (human={n_human}, mouse={n_mouse})"



def calc_rank(df, P_column, FC_column, rank_metric, Gene_column, inv_switch,
              stat_col=None, stat_dist='wald', stat_df=None):
    """Rank-score computation for GSEA/decoupleR (shared by rnkgene / GSEApy / decoupleR).

    When stat_col is given, -log10(P) of the standard metrics is computed **from that
    test statistic (z/t) on the log scale** (avoids double-precision underflow). This
    fixes p=0 saturating at the ceiling; the ±324 floor is not used. With stat_col=None the reported P is used as before.
      - stat_dist: 'wald' (normal, default) / 't' (limma t, stat_df required) / 'lrt'|'chi2' (chi-square, stat_df required)
      - stat_df  : degrees of freedom for t / LRT

    Supported rank_metric:
      - 'sign(LFC) x -log10(P)'        : sign(LFC) * -log10(P)
      - 'LFC x -log10(p)'              : LFC      * -log10(P)
      - 'DESeq2 stat' / 'DESeq2 stat/limma t' : single column (P_column = statistic column) used as-is
      - 'Effect size only (LFC/coef)'  : single column (P_column = effect-size column) used as-is

    Behavior (canonical, unified):
      - p=0 (FC!=0): pushed to the list ends via ±324 + LFC (basis for FC tie-breaking) [Layer 1]
      - FC=0 & P=0 (no signal / placeholder): **fixed at score=0 and kept** (not excluded)
      - duplicate gene symbols: deterministically deduplicated, keeping the row with largest |score|
      - ties (equal scores): left as plain ties (FC-based tie-breaking was removed)
      - inv_switch=True flips the sign (offset direction flips too)

    Returns
    -------
    pd.DataFrame  index=gene, columns=['score'], sorted by score descending
    """
    import numpy as np
    import pandas as pd

    orig_len = len(df)
    inv_parameter = -1 if inv_switch else 1

    # --- Single-column mode (statistic / effect size used directly as score) ---
    if str(rank_metric).startswith("DESeq2 stat") or rank_metric == "Effect size only (LFC/coef)":
        df = df[np.isfinite(df[P_column]) & pd.notnull(df[P_column])].copy()
        if len(df) < orig_len:
            st.warning("The selected column contains inf or NA (filtered out)")
        df['score'] = df[P_column].astype(float) * inv_parameter
        df['_tiebreak'] = np.nan          # no secondary key -> ties resolved deterministically by gene name
        return _postprocess_rnk(df)

    # --- Standard mode (P value and FC) ---
    df = df[np.isfinite(df[P_column]) & pd.notnull(df[P_column])]
    df = df[np.isfinite(df[FC_column]) & pd.notnull(df[FC_column])].copy()
    if len(df) < orig_len:
        st.warning("The P or FC columns contain inf or NA")

    # FC=0 & P=0 (no signal) is fixed at score=0 at the end
    null_mask = (df[FC_column] == 0) & (df[P_column] == 0)
    if null_mask.any():
        st.info(f"{int(null_mask.sum())} genes have FC=0 & P=0 (no signal) → "
                "rank score set to 0 (kept, centered).")

    p_0 = (df[P_column] == 0)
    fc_sign = np.sign(df[FC_column].to_numpy(dtype=float))
    fc_val = df[FC_column].to_numpy(dtype=float)
    p_arr = df[P_column].to_numpy(dtype=float)

    # --- Auto-detect the stat column (when not given explicitly) ---
    # Look for a *.stat column matching the contrast prefix of the P column.
    auto_detected = False
    if stat_col is None:
        _pref = P_column
        for suf in ('.adj.pvalue', '.pvalue', '.padj', '.adj.pval', '.adj',
                    '_pvalue', '_padj', '_pval'):
            if _pref.endswith(suf):
                _pref = _pref[:-len(suf)]
                break
        for cand in (_pref + '.stat', _pref + 'stat', 'stat'):
            if cand in df.columns and cand not in (P_column, FC_column):
                stat_col = cand
                auto_detected = True
                break

    use_stat = False
    neglog10p = None
    if stat_col is not None and stat_col in df.columns:
        sval = np.abs(df[stat_col].to_numpy(dtype=float))
        sd = str(stat_dist).lower()
        with np.errstate(divide='ignore', invalid='ignore'):
            if sd.startswith('t') and stat_df is not None:
                from scipy.stats import t as _t
                logp = np.log(2.0) + _t.logsf(sval, float(stat_df)); _lbl = f"t (df={stat_df})"
            elif (sd.startswith('l') or sd.startswith('c')) and stat_df is not None:
                from scipy.stats import chi2 as _chi2
                logp = _chi2.logsf(sval, float(stat_df)); _lbl = f"chi2 (df={stat_df})"
            else:
                from scipy.stats import norm as _norm
                logp = np.log(2.0) + _norm.logsf(sval); _lbl = "Wald/normal"
        _nlp = -logp / np.log(10.0)
        # For auto-detected columns, verify it is Wald by checking agreement with reported P (p>0) before use.
        if auto_detected:
            pos = p_arr > 0
            ok = False
            if pos.any():
                rep = -np.log10(p_arr[pos])
                sig = rep > 1                      # tiny central values have large relative error, so check on the significant side
                chk = sig if sig.any() else np.ones_like(rep, dtype=bool)
                ok = bool(np.nanmax(np.abs(_nlp[pos][chk] - rep[chk])) < 0.5)
            if ok:
                use_stat = True
                st.info(f"Auto-detected stat column '{stat_col}'. Computing -log10P from the stat as Wald, "
                        "resolving p=0 (agreement with reported P verified).")
            else:
                stat_col = None   # no Wald agreement = different test -> fall back to the conventional path
        else:
            use_stat = True
            st.info(f"-log10(P) computed from stat '{stat_col}' [{_lbl}] → underflow-proof.")
        if use_stat:
            neglog10p = _nlp

    _p0_method = None   # how p=0 was corrected (for display)
    if use_stat:
        # Separate ties of identical nlp (= identical stat) by |FC|: nlp += |FC|.
        # But never exceed "gap to the next distinct nlp above x 0.49" (prevents overtaking more significant genes).
        nlp_adj = neglog10p.copy()
        af = np.abs(fc_val)
        finite_nlp = neglog10p[np.isfinite(neglog10p)]
        uniq = np.unique(finite_nlp)
        for v in uniq:
            grp = (neglog10p == v)
            if grp.sum() > 1 and af[grp].max() > 0:
                larger = uniq[uniq > v]
                gap = (larger.min() - v) if larger.size else np.inf
                scale = min(1.0, (0.49 * gap) / af[grp].max()) if np.isfinite(gap) else 1.0
                nlp_adj[grp] = v + af[grp] * scale
        neglog10p = nlp_adj
        if rank_metric == 'sign(LFC) x -log10(P)':
            df['score'] = fc_sign * neglog10p * inv_parameter
        else:   # 'LFC x -log10(p)'
            df['score'] = fc_val * neglog10p * inv_parameter
        df.loc[null_mask, 'score'] = 0.0   # FC=0 & P=0 stays centered
        if p_0.any():
            _p0_method = (f"**stat method**: -log10P computed on the log scale from column '{stat_col}' "
                          "(Wald). Ties of identical stat separated slightly by |FC| (never overtaking more significant genes)")
    else:
        # --- Conventional: -log10(P) from reported P; p=0 floored at ±324 ---
        with np.errstate(divide='ignore', invalid='ignore'):
            if rank_metric == 'sign(LFC) x -log10(P)':
                score = -np.log10(df[P_column].astype(float)) * np.sign(df[FC_column]) * inv_parameter
            else:   # 'LFC x -log10(p)'
                score = -np.log10(df[P_column].astype(float)) * df[FC_column] * inv_parameter
        df['score'] = score

        # [Layer 1] p=0 and FC!=0: first floor -log10P at "max finite -log10P + |FC|",
        # then apply the metric to that value (do not add 324 to the score directly).
        #  - Placed above the max significance of p>0, separated by |FC| so the p=0 group is ordered by FC.
        #  - sign(LFC)x-log10P -> sign(FC)x(max+|FC|) (equivalent to the old ±324+FC).
        #  - LFCx-log10P       -> FCx(max+|FC|) (scale consistent with FCx-log10P for p>0, fixing
        #    the inversion where the most significant p=0 ranked below p>0).
        p0_nz = p_0 & (~null_mask)
        if p0_nz.any():
            finite = ~p_0
            max_nlp = (float(np.nanmax(-np.log10(df.loc[finite, P_column].astype(float))))
                       if finite.any() else 323.0)
            fc0 = df.loc[p0_nz, FC_column].astype(float)
            nlp_floor = max_nlp + fc0.abs()
            if rank_metric == 'sign(LFC) x -log10(P)':
                df.loc[p0_nz, 'score'] = np.sign(fc0) * nlp_floor * inv_parameter
            else:   # 'LFC x -log10(p)'
                df.loc[p0_nz, 'score'] = fc0 * nlp_floor * inv_parameter
            _p0_method = (f"**floor method** (no stat column / no Wald agreement): "
                          f"-log10P = max(finite)≈{max_nlp:.1f} + |FC|. "
                          "if a stat/z/t column is present, the stat method is used automatically for true significance ordering")

        # FC=0 & P=0 -> score 0 (centered, kept)
        df.loc[null_mask, 'score'] = 0.0

    # --- Show how p=0 was corrected (before -> after) ---
    if p_0.any() and _p0_method:
        _metric_desc = ("score = **sign(FC) × (-log10P)**" if rank_metric == 'sign(LFC) x -log10(P)'
                        else "score = **FC × (-log10P)**")
        st.markdown(f"###### Correction for P=0 ({int(p_0.sum())} genes): {_p0_method} -> {_metric_desc}")
        _cols = [c for c in (P_column, FC_column, stat_col) if c and c in df.columns]
        _disp = df.loc[p_0, _cols].copy()
        _disp['score (after)'] = df.loc[p_0, 'score']
        st.dataframe(_disp.sort_values('score (after)', ascending=False))

    # Secondary key for [Layer 2]: signed LFC aligned with the effective direction of the output list
    df['_tiebreak'] = df[FC_column] * inv_parameter
    return _postprocess_rnk(df)


def _postprocess_rnk(df):
    """Post-process the rank file (deduplicate genes -> sort by score descending).
    Returns: DataFrame with index=gene, columns=['score'] (sorted descending).

    Note: FC-based "tie-breaking" was removed (no literature support; it imposes an
    arbitrary order on equal scores). Equal scores are left as plain ties (fgsea/gseapy handle tied ranks).
    The FC-dependent ordering for p=0 comes from the score formula in calc_rank (±(max+|FC|) etc.)."""
    import numpy as np
    import pandas as pd

    # Deduplicate genes (index): keep largest |score| (deterministic)
    if df.index.duplicated().any():
        n_dup = int(df.index.duplicated().sum())
        st.warning(
            f"Found {n_dup} duplicate gene symbols in rank file. "
            "Keeping the entry with largest |score| for each gene "
            "(deterministic deduplication for reproducibility).")
        df = df.assign(_abs_score=df['score'].abs()).sort_values('_abs_score', ascending=False)
        df = df[~df.index.duplicated(keep='first')].drop(columns='_abs_score')

    out = df['score'].sort_values(ascending=False).to_frame('score')
    return out


def set_japanese_font(prefer=None):
    """Enable Japanese (CJK) text in matplotlib plots.

    Picks an available CJK font from a candidate list and sets it in rcParams.
    If no CJK font is installed, does nothing and returns None so the app
    still works (labels stay in English and do not turn into tofu).

    Returns: name of the configured font (str) or None.
    """
    import matplotlib
    import matplotlib.font_manager as fm

    candidates = prefer or [
        "Noto Sans CJK JP", "IPAexGothic", "IPAGothic",
        "TakaoPGothic", "TakaoGothic", "VL PGothic",
        "Source Han Sans JP", "Hiragino Sans", "Yu Gothic",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)
    if chosen is None:
        return None
    matplotlib.rcParams["font.family"] = "sans-serif"
    _ss = matplotlib.rcParams.get("font.sans-serif", [])
    matplotlib.rcParams["font.sans-serif"] = [chosen] + [f for f in _ss if f != chosen]
    matplotlib.rcParams["axes.unicode_minus"] = False   # render minus sign correctly
    return chosen


if __name__ == '__main__':
	print("original functions")
