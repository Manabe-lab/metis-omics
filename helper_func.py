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


def server_h5ad_selector(prefix=""):
    """Server-side h5ad file selector UI. Returns absolute path or None."""
    base_key = f'{prefix}_srv'

    # Base directory
    available_dirs = {k: v for k, v in H5AD_DIRECTORIES.items() if os.path.isdir(v)}
    if not available_dirs:
        st.warning("No available server directories found.")
        return None

    base_name = st.selectbox("Directory", list(available_dirs.keys()),
                             key=f'{base_key}_base')
    base_path = available_dirs[base_name]

    # Subdirectory navigation via session_state
    cur_key = f'{base_key}_cur'
    if cur_key not in st.session_state or \
       not st.session_state[cur_key].startswith(base_path):
        st.session_state[cur_key] = base_path
    cur_path = st.session_state[cur_key]

    # Ensure current path still exists
    if not os.path.isdir(cur_path):
        st.session_state[cur_key] = base_path
        cur_path = base_path

    # Subdirectory listing
    try:
        subdirs = sorted([d for d in os.listdir(cur_path)
                          if os.path.isdir(os.path.join(cur_path, d))
                          and not d.startswith('.')])
    except PermissionError:
        st.warning("Permission denied.")
        return None

    choices = ["(Current folder)"]
    if cur_path != base_path:
        choices.append("Parent folder")
    choices.extend(subdirs)

    nav = st.selectbox("Folder", choices, key=f'{base_key}_nav')
    if nav == "Parent folder" and cur_path != base_path:
        st.session_state[cur_key] = os.path.dirname(cur_path)
        st.rerun()
    elif nav not in ("(Current folder)", "Parent folder"):
        st.session_state[cur_key] = os.path.join(cur_path, nav)
        st.rerun()

    # Show relative path
    rel = cur_path.replace(base_path, "") or "/"
    st.caption(f"{base_name}{rel}")

    # h5ad file listing
    try:
        h5ad_files = sorted([f for f in os.listdir(cur_path)
                             if f.endswith('.h5ad')])
    except PermissionError:
        st.warning("Cannot list files.")
        return None

    if not h5ad_files:
        st.info("No h5ad files in this folder.")
        return None

    # File labels with size
    file_labels = []
    for f in h5ad_files:
        fp = os.path.join(cur_path, f)
        size_mb = os.path.getsize(fp) / (1024 * 1024)
        file_labels.append(f"{f}  ({size_mb:.0f} MB)")

    sel_idx = st.selectbox("h5ad file", range(len(h5ad_files)),
                           format_func=lambda i: file_labels[i],
                           key=f'{base_key}_file')
    return os.path.join(cur_path, h5ad_files[sel_idx])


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


if __name__ == '__main__':
	print("original functions")
