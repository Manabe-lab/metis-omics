"""
Jupyter Notebook Viewer
Shows a .ipynb file (uploaded, or picked from a folder on the server) without
running it. Conversion uses nbconvert (HTMLExporter, lab template). The result
is shown inside a sandboxed iframe: JavaScript outputs such as plotly still
work, but they cannot reach the metis app itself.
"""

import html as _html
import json
import os
import re

import streamlit as st

from helper_func import (
    NGS_ROOT_DIR, SCALA_PF_ROOT, server_file_tree_browser, _fmt_file_size,
)

st.set_page_config(page_title="Notebook Viewer", page_icon="📓", layout="wide")


st.title("📓 Jupyter Notebook Viewer")
st.caption("Shows a notebook with its saved outputs, without running it.")

# =============================================================================
#  Input
# =============================================================================

SERVER_ROOTS = {
    "NGS data folder": NGS_ROOT_DIR,          # env NGS_DATA_DIR
    "SCALA personal folders": SCALA_PF_ROOT,  # env SCALA_PF_DIR
}
SERVER_ROOTS = {k: v for k, v in SERVER_ROOTS.items() if os.path.isdir(v)}

src_opts = ["Upload"] + (["File on server"] if SERVER_ROOTS else [])
source = st.radio("Source", src_opts,
                  horizontal=True, key="nbv_source")

nb_bytes, nb_name = None, None
if source == "Upload":
    up = st.file_uploader(".ipynb file", type=["ipynb"], key="nbv_upload")
    if up is not None:
        nb_bytes, nb_name = up.getvalue(), up.name
else:
    root_label = st.selectbox("Folder", list(SERVER_ROOTS), key="nbv_root")
    path = server_file_tree_browser(
        label=root_label, root_dir=SERVER_ROOTS[root_label],
        file_extensions=(".ipynb",), key_prefix=f"nbv_{root_label}",
        multiple=False,
    )
    if path:
        try:
            with open(path, "rb") as f:
                nb_bytes = f.read()
            nb_name = os.path.basename(path)
        except OSError as e:
            st.error(f"Could not read the notebook: {e}")

if nb_bytes is None:
    st.stop()

# =============================================================================
#  Conversion (cached: same notebook + same settings are not converted again)
# =============================================================================


@st.cache_data(show_spinner=False, max_entries=8)
def _read_nb(data: bytes):
    import nbformat
    nb = nbformat.reads(data.decode("utf-8-sig"), as_version=4)
    return nbformat.writes(nb)


@st.cache_data(show_spinner=False, max_entries=8)
def _to_html(nb_json: str, show_code: bool, show_output: bool,
             show_prompt: bool, theme: str) -> str:
    import nbformat
    from nbconvert import HTMLExporter
    nb = nbformat.reads(nb_json, as_version=4)
    exp = HTMLExporter(template_name="lab", theme=theme)
    exp.exclude_input = not show_code
    exp.exclude_output = not show_output
    exp.exclude_input_prompt = not show_prompt
    exp.exclude_output_prompt = not show_prompt
    body, _ = exp.from_notebook_node(nb)
    return body


@st.cache_data(show_spinner=False, max_entries=8)
def _to_script(nb_json: str):
    import nbformat
    from nbconvert import ScriptExporter
    nb = nbformat.reads(nb_json, as_version=4)
    try:
        body, res = ScriptExporter().from_notebook_node(nb)
        return body, res.get("output_extension") or ".txt"
    except Exception:
        # ScriptExporter fails when a cell cannot go through IPython's %magic
        # transform (e.g. content that is not valid Python). Join code cells as-is.
        ext = (nb.metadata.get("language_info", {}).get("file_extension")
               or ".txt")
        parts = [f"# In[{c.get('execution_count') or ' '}]:\n{c.source}\n"
                 for c in nb.cells if c.cell_type == "code"]
        return "\n\n".join(parts), ext


_HEADING_RE = re.compile(
    r'<h([1-3])[^>]*\bid="([^"]+)"[^>]*>(.*?)</h\1>', re.S | re.I)


def _toc(html_body: str):
    items = []
    for level, hid, inner in _HEADING_RE.findall(html_body):
        text = re.sub(r"<[^>]+>", "", inner).replace("¶", "").strip()
        if text:
            items.append((int(level), hid, _html.unescape(text)))
    return items


def _inject_toc(html_body: str, items, dark: bool) -> str:
    """Insert a collapsible table of contents at the top of the notebook."""
    if not items:
        return html_body
    fg, bg, bd = (("#ddd", "#1e1e1e", "#444") if dark
                  else ("#222", "#f6f8fa", "#d0d7de"))
    links = "\n".join(
        f'<li style="margin-left:{(lv - 1) * 1.2}em">'
        f'<a href="#{_html.escape(hid)}">{_html.escape(txt)}</a></li>'
        for lv, hid, txt in items)
    box = (
        f'<details open style="margin:12px 16px;padding:8px 14px;'
        f'border:1px solid {bd};border-radius:6px;background:{bg};color:{fg};'
        f'font-family:sans-serif;font-size:14px">'
        f'<summary style="cursor:pointer;font-weight:600">Contents</summary>'
        f'<ul style="list-style:none;padding-left:4px;margin:6px 0">{links}</ul>'
        f'</details>')
    return re.sub(r"<body[^>]*>", lambda m: m.group(0) + box,
                  html_body, count=1)


def _sandboxed(html_body: str, allow_js: bool) -> str:
    """Put the notebook HTML into an iframe isolated from the metis app.

    The sandbox has no allow-same-origin, so scripts in the notebook run in an
    opaque origin and cannot touch the metis page or its cookies.
    """
    sandbox = "allow-scripts allow-popups" if allow_js else "allow-popups"
    return (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        'html,body{margin:0;padding:0;height:100%}'
        'iframe{border:0;width:100%;height:100%}</style></head><body>'
        f'<iframe sandbox="{sandbox}" srcdoc="{_html.escape(html_body, quote=True)}">'
        '</iframe></body></html>'
    )


try:
    nb_json = _read_nb(nb_bytes)
    nb = json.loads(nb_json)
except Exception as e:
    st.error(f"Could not read the notebook: {e}")
    st.stop()

# =============================================================================
#  Summary
# =============================================================================

cells = nb.get("cells", [])
n_code = sum(c.get("cell_type") == "code" for c in cells)
n_md = sum(c.get("cell_type") == "markdown" for c in cells)
n_out = sum(bool(c.get("outputs")) for c in cells if c.get("cell_type") == "code")
meta = nb.get("metadata", {})
kernel = (meta.get("kernelspec") or {}).get("display_name") or "—"

st.markdown(f"#### {nb_name}")
c = st.columns(6)
c[0].metric("Cells", len(cells))
c[1].metric("Code", n_code)
c[2].metric("Markdown", n_md)
c[3].metric("Cells with output", n_out)
c[4].metric("Kernel", kernel)
c[5].metric("Size", _fmt_file_size(len(nb_bytes)))

# =============================================================================
#  Display options
# =============================================================================

with st.expander("Display options", expanded=False):
    o = st.columns(3)
    show_code = o[0].checkbox("Show code", True, key="nbv_code")
    show_output = o[0].checkbox("Show outputs", True, key="nbv_out")
    show_prompt = o[1].checkbox("Show In [ ] / Out [ ] prompts", True, key="nbv_prompt")
    show_toc = o[1].checkbox("Show table of contents", True, key="nbv_toc")
    theme = o[2].radio("Theme", ["light", "dark"], horizontal=True,
                       format_func=lambda v: "Light" if v == "light" else "Dark",
                       key="nbv_theme")
    allow_js = o[2].checkbox("Run JavaScript outputs (plotly etc.)", True,
                             key="nbv_js")
    height = st.slider("Viewer height (px)", 400, 3000, 1000, 100, key="nbv_h")

with st.spinner("Rendering..."):
    try:
        body = _to_html(nb_json, show_code, show_output, show_prompt, theme)
    except Exception as e:
        st.error(f"Conversion to HTML failed: {e}")
        st.stop()

if show_toc:
    body = _inject_toc(body, _toc(body), theme == "dark")

st.iframe(_sandboxed(body, allow_js), height=height)

# =============================================================================
#  Download
# =============================================================================

st.markdown("##### Download")
stem = os.path.splitext(nb_name)[0]
d = st.columns(3)
d[0].download_button("HTML (current settings)", body.encode("utf-8"),
                     file_name=f"{stem}.html", mime="text/html",
                     on_click="ignore", key="nbv_dl_html")
try:
    script, ext = _to_script(nb_json)
    d[1].download_button(f"Script ({ext})", script.encode("utf-8"),
                         file_name=f"{stem}{ext}", mime="text/plain",
                         on_click="ignore", key="nbv_dl_script")
except Exception as e:
    d[1].warning(f"Conversion to a script failed: {e}")
d[2].download_button("Original .ipynb", nb_bytes, file_name=nb_name,
                     mime="application/x-ipynb+json",
                     on_click="ignore", key="nbv_dl_ipynb")
