"""
Data File Browser
Server-side file management via a folder tree + file table.
Supports deleting / renaming / downloading / uploading files and folders.
Access permissions vary by directory.
"""

import streamlit as st
import os
import re
import time
import shutil
import zipfile
import fnmatch
from datetime import datetime

import pandas as pd
from streamlit_tree_select import tree_select
from helper_func import (
    _scan_dirs, _build_dir_tree_nodes, _scan_files_by_ext, _fmt_file_size,
    clear_old_files,
)

st.set_page_config(page_title="Data File Browser", page_icon="📁", layout="wide")

st.title("📁 Data File Browser")

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_TMP_DIR = os.path.join(_STREAMLIT_DIR, "temp", "dfb_zip")
ZIP_MAX_BYTES = 500 * 1024 * 1024  # cap for folder ZIP downloads
SCAN_TTL = 120  # cache lifetime (seconds) for folder/file scans

# =============================================================================
#  Root directory definitions (each with its own access permissions)
# =============================================================================

_DATA_BASE = os.environ.get("METIS_DATA_DIR", os.path.expanduser("~/metis_data"))

DIRECTORIES = {
    "cellxgene-data (Read Only)": {
        "path": os.environ.get(
            "METIS_CELLXGENE_DATA_DIR", os.path.join(_DATA_BASE, "cellxgene_data")),
        "description": "Data published via cellxgene. View and download only.",
        "can_download": True,
        "can_upload": False,
        "can_new_folder": False,
        "can_delete": False,
        "can_rename": False,
    },
    "cellxgene Upload": {
        "path": os.environ.get(
            "METIS_CELLXGENE_UPLOAD_DIR", os.path.join(_DATA_BASE, "cellxgene_upload")),
        "description": "Upload folder for data destined for cellxgene.",
        "can_download": True,
        "can_upload": True,
        "can_new_folder": True,
        "can_delete": True,
        "can_rename": True,
    },
    "SCALA Personal Folders": {
        # SCALA-upload/Personal_folders is a symlink to the download side (same underlying data)
        "path": os.environ.get(
            "METIS_SCALA_PF_DIR", os.path.join(_DATA_BASE, "SCALA_personal_folders")),
        "description": "Personal folders for SCALA (shared underlying storage for upload/download).",
        "can_download": True,
        "can_upload": True,
        "can_new_folder": True,
        "can_delete": True,
        "can_rename": True,
    },
    "NGS Data": {
        "path": os.environ.get("NGS_DATA_DIR", os.path.expanduser("~/ngs_data")),
        "description": "NGS analysis data.",
        "can_download": True,
        "can_upload": True,
        "can_new_folder": True,
        "can_delete": True,
        "can_rename": True,
    },
}

# For testing: override the root via an environment variable, to try things out
# without touching production data.
_test_root = os.environ.get("METIS_DFB_TEST_ROOT")
if _test_root:
    DIRECTORIES = {
        "TEST": {
            "path": _test_root, "description": "Test root",
            "can_download": True, "can_upload": True,
            "can_new_folder": True, "can_delete": True, "can_rename": True,
        },
    }

_default_root = "SCALA Personal Folders" if "SCALA Personal Folders" in DIRECTORIES \
    else list(DIRECTORIES.keys())[0]
selected_dir = st.selectbox(
    "Select a directory:",
    options=list(DIRECTORIES.keys()),
    index=list(DIRECTORIES.keys()).index(_default_root),
    key="selected_directory",
)
cfg = DIRECTORIES[selected_dir]
base_path = cfg["path"]

perm_badges = []
for flag, name in [("can_download", "Download"), ("can_upload", "Upload"),
                   ("can_new_folder", "New Folder"), ("can_rename", "Rename"),
                   ("can_delete", "Delete")]:
    perm_badges.append(("✓" if cfg[flag] else "✗") + " " + name)
st.info(f"📂 **{selected_dir}** — {cfg['description']}  \n" + " / ".join(perm_badges))

if not os.path.isdir(base_path):
    st.error(f"❌ Directory does not exist: {base_path}")
    st.stop()

ri = list(DIRECTORIES.keys()).index(selected_dir)
K = f"dfb{ri}"  # session_state key prefix specific to this root


# =============================================================================
#  Utilities
# =============================================================================

def _invalidate_scans():
    """Discard the scan cache after a file operation so the tree/table refresh."""
    st.session_state.pop(f"_dfb_dirscan::{base_path}", None)
    st.session_state.pop(f"_dfb_filescan::{base_path}", None)
    st.session_state[f"{K}_nonce"] = st.session_state.get(f"{K}_nonce", 0) + 1


def _valid_name(name):
    """Validity check for rename / new-folder names."""
    return bool(name) and "/" not in name and "\\" not in name \
        and name not in (".", "..") and not name.startswith(".")


def _dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
        if total > ZIP_MAX_BYTES:  # bail out once we know the limit is exceeded
            return total
    return total


# =============================================================================
#  Main (fragment: confines tree/table-operation reruns to this block)
# =============================================================================

@st.fragment
def _browser():
    nonce = st.session_state.get(f"{K}_nonce", 0)

    # --- Scan (TTL cache) ---
    dscan_key = f"_dfb_dirscan::{base_path}"
    cached = st.session_state.get(dscan_key)
    if cached is None or time.time() - cached["at"] > SCAN_TTL:
        cached = {"at": time.time(), "dirs": _scan_dirs(base_path)}
        st.session_state[dscan_key] = cached
    all_dirs = cached["dirs"]
    dir_set = set(all_dirs) | {base_path}

    sel_key = f"{K}_sel"
    if st.session_state.get(sel_key) not in dir_set:
        st.session_state[sel_key] = base_path

    col_tree, col_files = st.columns([2, 3])

    # ------------------------------------------------------------------
    #  Left pane: folder tree (single selection)
    # ------------------------------------------------------------------
    with col_tree:
        st.markdown(f"##### 📂 Folders ({len(all_dirs) + 1})")
        if st.button("🔄 Rescan", key=f"{K}_rescan"):
            _invalidate_scans()
            st.rerun()

        nodes = _build_dir_tree_nodes(all_dirs, base_path)
        sel = st.session_state[sel_key]
        expanded = [base_path, sel]  # also expand the selected folder itself so its contents show
        p = sel
        while p != base_path and p.startswith(base_path):
            p = os.path.dirname(p)
            expanded.append(p)
        ret = tree_select(
            nodes,
            checked=[sel],
            expanded=expanded,
            no_cascade=True,
            key=f"{K}_tree_{nonce}",
        ) or {}
        checked = [c for c in (ret.get("checked") or []) if c in dir_set]
        if len(checked) > 1:
            new = [c for c in checked if c != sel]
            st.session_state[sel_key] = new[-1] if new else sel
            st.session_state[f"{K}_nonce"] = nonce + 1
            st.rerun()
        elif len(checked) == 1:
            st.session_state[sel_key] = checked[0]
        # checked is empty: fall back to the root (never leave nothing selected)
        elif sel != base_path:
            st.session_state[sel_key] = base_path
            st.session_state[f"{K}_nonce"] = nonce + 1
            st.rerun()

    sel_folder = st.session_state[sel_key]
    rel_folder = os.path.relpath(sel_folder, base_path)
    rel_folder = "" if rel_folder == "." else rel_folder + "/"

    # ------------------------------------------------------------------
    #  Right pane: file listing (directly under the selected folder) / recursive search
    # ------------------------------------------------------------------
    target_file = None  # target file for operations (absolute path)

    with col_files:
        st.markdown(f"##### 📄 Files in `{os.path.basename(base_path)}/{rel_folder}`")

        search = st.text_input(
            "Search (searches every folder: glob pattern or substring match)",
            key=f"{K}_search", placeholder="e.g. *.h5ad / web_summary (leave blank to show the current folder)",
        ).strip()

        if search:
            # --- Recursive search mode ---
            fscan_key = f"_dfb_filescan::{base_path}"
            fcached = st.session_state.get(fscan_key)
            if fcached is None or time.time() - fcached["at"] > SCAN_TTL:
                with st.spinner("Scanning all files..."):
                    fcached = {"at": time.time(),
                               "files": _scan_files_by_ext(base_path, ("",))}
                st.session_state[fscan_key] = fcached
            all_files = fcached["files"]

            pat = search.lower()
            if any(ch in pat for ch in "*?["):
                match = lambda bn: fnmatch.fnmatch(bn, pat)
            else:
                match = lambda bn: pat in bn
            hits = sorted(fp for fp in all_files
                          if match(os.path.basename(fp).lower()))
            st.caption(f"{len(hits)} / {len(all_files)} files"
                       + (" — showing the first 500 only" if len(hits) > 500 else ""))
            hits = hits[:500]
            if hits:
                df = pd.DataFrame({
                    "File": [os.path.relpath(fp, base_path) for fp in hits],
                    "Size": [_fmt_file_size(all_files[fp]) for fp in hits],
                })
                ev = st.dataframe(
                    df, hide_index=True, use_container_width=True, height=340,
                    on_select="rerun", selection_mode="single-row",
                    key=f"{K}_searchtbl_{nonce}",
                )
                rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
                if rows:
                    target_file = hits[rows[0]]
            else:
                st.info("No matching files.")
        else:
            # --- Files directly under the selected folder ---
            try:
                with os.scandir(sel_folder) as it:
                    entries = [(e.name, e.stat().st_size, e.stat().st_mtime)
                               for e in it
                               if e.is_file() and not e.name.startswith(".")]
            except OSError as e:
                entries = []
                st.error(f"Read error: {e}")
            entries.sort()
            if entries:
                df = pd.DataFrame({
                    "File": [n for n, _, _ in entries],
                    "Size": [_fmt_file_size(s) for _, s, _ in entries],
                    "Modified": [datetime.fromtimestamp(m).strftime("%Y-%m-%d %H:%M")
                                 for _, _, m in entries],
                })
                ev = st.dataframe(
                    df, hide_index=True, use_container_width=True, height=340,
                    on_select="rerun", selection_mode="single-row",
                    key=f"{K}_tbl_{sel_folder}_{nonce}",
                )
                rows = ev.selection.rows if ev and hasattr(ev, "selection") else []
                if rows:
                    target_file = os.path.join(sel_folder, entries[rows[0]][0])
            else:
                st.info("There are no files directly in this folder.")

    st.divider()

    # ------------------------------------------------------------------
    #  Operation panel
    # ------------------------------------------------------------------
    is_file_target = target_file is not None
    target = target_file if is_file_target else sel_folder
    target_name = os.path.basename(target)
    is_root = os.path.realpath(target) == os.path.realpath(base_path)

    if is_file_target:
        tsize = os.path.getsize(target) if os.path.isfile(target) else 0
        st.success(f"Selected: 📄 **{target_name}** ({_fmt_file_size(tsize)}) — "
                   f"`{os.path.relpath(target, base_path)}`")
    else:
        st.success(f"Selected: 📁 **{os.path.basename(base_path)}/{rel_folder}**"
                   + (" (root)" if is_root else ""))

    col_dl, col_ren, col_mv, col_del = st.columns(4)

    # --- Download ---
    with col_dl:
        if cfg["can_download"]:
            st.markdown("**📥 Download**")
            if is_file_target:
                if st.button("Prepare download", key=f"{K}_dl_prep"):
                    st.session_state[f"{K}_dl_ready"] = target
                if st.session_state.get(f"{K}_dl_ready") == target \
                        and os.path.isfile(target):
                    if os.path.getsize(target) > ZIP_MAX_BYTES:
                        st.warning("⚠️ This is a large file; it may take a while.")
                    with open(target, "rb") as f:
                        st.download_button("📥 Download", data=f,
                                           file_name=target_name,
                                           key=f"{K}_dl_btn")
            elif not is_root:
                if st.button("📦 Prepare folder as ZIP", key=f"{K}_zip_prep",
                             help=f"Only folders up to {ZIP_MAX_BYTES // (1024**2)}MB total"):
                    size = _dir_size(target)
                    if size > ZIP_MAX_BYTES:
                        st.error(f"Folder is too large "
                                 f"({_fmt_file_size(size)} > "
                                 f"{ZIP_MAX_BYTES // (1024**2)}MB).")
                    else:
                        os.makedirs(ZIP_TMP_DIR, exist_ok=True)
                        clear_old_files(ZIP_TMP_DIR, 1)
                        zpath = os.path.join(
                            ZIP_TMP_DIR, f"{target_name}_{int(time.time())}.zip")
                        with st.spinner("Building ZIP..."):
                            with zipfile.ZipFile(zpath, "w",
                                                 zipfile.ZIP_DEFLATED) as zf:
                                for dp, _, fns in os.walk(target):
                                    for fn in fns:
                                        fp = os.path.join(dp, fn)
                                        zf.write(fp, os.path.relpath(
                                            fp, os.path.dirname(target)))
                        st.session_state[f"{K}_zip_ready"] = (target, zpath)
                zr = st.session_state.get(f"{K}_zip_ready")
                if zr and zr[0] == target and os.path.isfile(zr[1]):
                    with open(zr[1], "rb") as f:
                        st.download_button("📥 Download ZIP", data=f,
                                           file_name=f"{target_name}.zip",
                                           mime="application/zip",
                                           key=f"{K}_zip_btn")

    # --- Rename ---
    with col_ren:
        if cfg["can_rename"] and not is_root:
            st.markdown("**✏️ Rename**")
            new_name = st.text_input(
                "New name", value=target_name,
                key=f"{K}_ren_{target}", label_visibility="collapsed")
            if st.button("Rename", key=f"{K}_ren_btn"):
                new_name = new_name.strip()
                if not _valid_name(new_name):
                    st.error("Invalid name (`/` and a leading `.` are not allowed).")
                elif new_name == target_name:
                    st.info("The name hasn't changed.")
                else:
                    new_path = os.path.join(os.path.dirname(target), new_name)
                    if os.path.exists(new_path):
                        st.error(f"A file/folder with that name already exists: {new_name}")
                    else:
                        try:
                            os.rename(target, new_path)
                        except OSError as e:
                            st.error(f"Rename error: {e}")
                        else:
                            if not is_file_target:
                                st.session_state[sel_key] = new_path
                            _invalidate_scans()
                            st.rerun()

    # --- Move (cut) ---
    clip_key = f"{K}_clip"
    with col_mv:
        if cfg["can_rename"] and not is_root:
            st.markdown("**✂️ Move**")
            st.caption("Set the target, then pick a destination folder in the tree")
            if st.button("Set as move source", key=f"{K}_cut"):
                st.session_state[clip_key] = target
                st.rerun()

    # --- Delete ---
    with col_del:
        if cfg["can_delete"] and not is_root:
            st.markdown("**🗑️ Delete**")
            if st.button("Delete...", key=f"{K}_del_btn"):
                st.session_state[f"{K}_confirm_del"] = target
            if st.session_state.get(f"{K}_confirm_del") == target:
                kind = "file" if is_file_target else "folder (including its contents)"
                st.warning(f"Are you sure you want to delete this {kind}? **{target_name}**")
                c_yes, c_no = st.columns(2)
                with c_yes:
                    if st.button("Yes, delete it", key=f"{K}_del_yes",
                                 type="primary"):
                        try:
                            if is_file_target:
                                os.remove(target)
                            else:
                                shutil.rmtree(target)
                        except OSError as e:
                            st.error(f"Delete error: {e}")
                        else:
                            st.session_state[f"{K}_confirm_del"] = None
                            if not is_file_target:
                                st.session_state[sel_key] = \
                                    os.path.dirname(target)
                            _invalidate_scans()
                            st.rerun()
                with c_no:
                    if st.button("Cancel", key=f"{K}_del_no"):
                        st.session_state[f"{K}_confirm_del"] = None
                        st.rerun()

    # --- Move (paste) bar ---
    clip = st.session_state.get(clip_key)
    if clip and not os.path.exists(clip):
        st.session_state[clip_key] = None
        clip = None
    if clip:
        rel_clip = os.path.relpath(clip, base_path)
        icon = "📁" if os.path.isdir(clip) else "📄"
        c_info, c_go, c_cancel = st.columns([4, 2, 1])
        with c_info:
            st.info(f"✂️ Move source: {icon} `{rel_clip}` → destination: "
                    f"`{os.path.basename(base_path)}/{rel_folder}`")
        with c_go:
            same_parent = os.path.dirname(clip) == sel_folder
            into_self = os.path.isdir(clip) and (
                sel_folder == clip
                or sel_folder.startswith(clip + os.sep))
            dest = os.path.join(sel_folder, os.path.basename(clip))
            if same_parent:
                st.caption("(Already in this folder — pick a different destination in the tree)")
            elif into_self:
                st.error("A folder cannot be moved into itself.")
            elif os.path.exists(dest):
                st.error("A file/folder with that name already exists at the destination.")
            else:
                if st.button("📋 Move here", key=f"{K}_paste", type="primary"):
                    try:
                        shutil.move(clip, dest)
                    except OSError as e:
                        st.error(f"Move error: {e}")
                    else:
                        st.session_state[clip_key] = None
                        _invalidate_scans()
                        st.rerun()
        with c_cancel:
            if st.button("Cancel", key=f"{K}_clip_cancel"):
                st.session_state[clip_key] = None
                st.rerun()

    # ------------------------------------------------------------------
    #  Upload / New Folder (into the currently selected folder)
    # ------------------------------------------------------------------
    if cfg["can_upload"] or cfg["can_new_folder"]:
        st.divider()
        col_up, col_nf = st.columns(2)

        with col_up:
            if cfg["can_upload"] and not rel_folder:
                # Uploading directly to the root is disabled: create/select a subfolder first.
                st.markdown("**📤 Upload**")
                st.caption(
                    "You can't upload files directly to the root. "
                    "Create a folder, select it in the tree, and then "
                    "upload into it."
                )
            elif cfg["can_upload"]:
                st.markdown(f"**📤 Upload → `{os.path.basename(base_path)}/{rel_folder}`**")
                uploads = st.file_uploader(
                    "Choose files (multiple allowed)", accept_multiple_files=True,
                    key=f"{K}_up_{nonce}")
                if uploads:
                    dups = [u.name for u in uploads
                            if os.path.exists(os.path.join(sel_folder, u.name))]
                    overwrite = True
                    if dups:
                        st.warning("⚠️ Files with the same name already exist: " + ", ".join(dups[:5]))
                        overwrite = st.checkbox("Overwrite", key=f"{K}_up_ow")
                    if st.button("📤 Upload", key=f"{K}_up_btn",
                                 type="primary"):
                        if dups and not overwrite:
                            st.error("Please allow overwriting.")
                        else:
                            try:
                                for u in uploads:
                                    with open(os.path.join(sel_folder, u.name),
                                              "wb") as f:
                                        f.write(u.getbuffer())
                            except OSError as e:
                                st.error(f"Upload error: {e}")
                            else:
                                st.success(f"✓ Uploaded {len(uploads)} file(s)")
                                _invalidate_scans()
                                st.rerun()

        with col_nf:
            if cfg["can_new_folder"]:
                st.markdown(f"**📁 New Folder → `{os.path.basename(base_path)}/{rel_folder}`**")
                nf = st.text_input("Folder name", key=f"{K}_nf_{nonce}",
                                   label_visibility="collapsed",
                                   placeholder="new_folder_name")
                if st.button("📁 Create folder", key=f"{K}_nf_btn"):
                    nf = nf.strip()
                    if not _valid_name(nf):
                        st.error("Invalid folder name.")
                    elif os.path.exists(os.path.join(sel_folder, nf)):
                        st.error(f"A folder with that name already exists: {nf}")
                    else:
                        try:
                            os.makedirs(os.path.join(sel_folder, nf))
                        except OSError as e:
                            st.error(f"Creation error: {e}")
                        else:
                            st.session_state[sel_key] = \
                                os.path.join(sel_folder, nf)
                            _invalidate_scans()
                            st.rerun()


_browser()
