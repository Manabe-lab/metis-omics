"""
Genome Browser — self-hosted IGV Web App (equivalent to igv.org/app, full UI)

- The IGV Web App itself is self-hosted in static/igvwebapp (full UI including the
  genome selection dropdown).
- Gene name search fix: the webapp's genomes are pointed to a modified
  `genomes3_local.json` (each genome's tracks set to searchable:false, and
  CORS-incapable hubs removed). This makes the built-in search use the locus.php
  fallback (= main chromosomes) and avoids the crash from picking up alt scaffolds
  (verified: Tnf -> chr17).
- Tracks are served zero-copy via same-origin byte-range requests from the
  bind-mounted server track directory (static/ngs_tracks).
- "Open full screen" opens the webapp in a separate tab (whole window).
"""

import streamlit as st
import os
import re
import json
import urllib.parse
import urllib.request


def _patch_static_file_limits():
    import importlib
    big = 1024 ** 4
    for modname in (
        "streamlit.web.server.starlette.starlette_routes",
        "streamlit.web.server.starlette.starlette_server_config",
        "streamlit.web.server.app_static_file_handler",
    ):
        try:
            mod = importlib.import_module(modname)
            mod.MAX_APP_STATIC_FILE_SIZE = big
        except Exception:
            pass


_patch_static_file_limits()

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATIC_DIR = os.path.join(_STREAMLIT_DIR, "static")
_WEBAPP_DIR = os.path.join(_STATIC_DIR, "igvwebapp")
# Cache busting: force both the embedded and full-screen views to fetch the latest
# index.html (and the config/genomes it references). Bump this value whenever the
# webapp/config is updated.
_WEBAPP_CB = "cb5"
_WEBAPP_URL_PATH = "/app/static/igvwebapp/index.html"

_TRACK_MOUNTS = {"ngs_tracks": os.path.join(_STATIC_DIR, "ngs_tracks")}
_TRACK_EXTS = (".bw", ".bigwig", ".bedgraph", ".bdg", ".bg",
               ".bedgraph.gz", ".bdg.gz", ".bg.gz",
               ".bed", ".bed.gz", ".narrowpeak", ".broadpeak",
               ".narrowpeak.gz", ".broadpeak.gz",
               ".gtf", ".gff", ".gff3", ".gtf.gz", ".gff.gz", ".gff3.gz",
               ".vcf", ".vcf.gz", ".bam", ".cram")
GENOME_IDS = ["mm10", "mm39", "hg38", "hg19", "rn7", "dm6", "danRer11", "ce11"]


def _track_url(abspath):
    rel = os.path.relpath(os.path.realpath(abspath), os.path.realpath(_STATIC_DIR))
    return "/app/static/" + rel.replace(os.sep, "/")


def _resolve_locus(genome, locus):
    """Resolve a gene name in the initial Locus field to coordinates (safety net).
    The webapp's built-in search now works with searchable=false, but resolving the
    initial view position to coordinates is more reliable."""
    locus = (locus or "").strip()
    if not locus:
        return ""
    if re.match(r"^[\w.]+:[\d,]+-[\d,]+$", locus) or re.match(r"^(chr)?[0-9XYMxym]+$", locus):
        return locus
    try:
        url = ("https://igv.org/genomes/locus.php?genome="
               + urllib.parse.quote(genome) + "&name=" + urllib.parse.quote(locus.upper()))
        with urllib.request.urlopen(url, timeout=8) as r:
            txt = r.read().decode("utf-8", "replace")
        for line in txt.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and ":" in parts[1] and "-" in parts[1]:
                return parts[1].strip()
    except Exception:
        pass
    return locus


st.title("🧬 Genome Browser (IGV Web App)")
st.markdown(
    "<style>.block-container{max-width:99% !important; padding-left:1rem; padding-right:1rem;}</style>",
    unsafe_allow_html=True)

if not os.path.isfile(os.path.join(_WEBAPP_DIR, "index.html")):
    st.error("IGV Web App (static/igvwebapp) is not installed.")
    st.stop()

c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    genome = st.selectbox("Genome", GENOME_IDS, index=0)
with c2:
    locus = st.text_input("Initial locus / gene name (optional)", value="",
                          placeholder="Tnf / chr17:35,199,000-35,202,000")
with c3:
    height = st.slider("Height (px)", 500, 2000, 1100, 50)

# ---- Server file browser (bind mount = zero-copy) ----
_avail = {n: p for n, p in _TRACK_MOUNTS.items() if os.path.isdir(p)}
if _avail:
    with st.expander("📂 Select server tracks", expanded=True):
        root_name = st.selectbox("Root", list(_avail.keys()), key="gb_root")
        root = _avail[root_name]
        root_real = os.path.realpath(root)
        cur = st.session_state.get("gb_dir")
        if not cur or not os.path.realpath(cur).startswith(root_real):
            cur = root_real
            st.session_state["gb_dir"] = cur
        _disp = os.path.join(root_name, os.path.relpath(cur, root_real)).rstrip("/.")
        st.markdown(f"<div style='font-size:1.05rem;color:#555;'>📍 {_disp}</div>",
                    unsafe_allow_html=True)
        try:
            entries = sorted(os.listdir(cur))
        except Exception as e:
            entries = []
            st.error(f"Cannot read: {e}")
        subdirs = [d for d in entries if os.path.isdir(os.path.join(cur, d))]
        nav = ["(Stay here)"]
        if os.path.realpath(cur) != root_real:
            nav.append("⬆ .. (Up)")
        nav += ["📁 " + d for d in subdirs]
        sel = st.selectbox("Navigate folders", nav, key="gb_nav")
        if sel.startswith("⬆"):
            st.session_state["gb_dir"] = os.path.dirname(cur)
            st.session_state.pop("gb_nav", None)
            st.rerun()
        elif sel.startswith("📁 "):
            st.session_state["gb_dir"] = os.path.join(cur, sel.replace("📁 ", "", 1))
            st.session_state.pop("gb_nav", None)
            st.rerun()
        files_here = [f for f in entries
                      if os.path.isfile(os.path.join(cur, f))
                      and f.lower().endswith(_TRACK_EXTS)]
        chosen = st.multiselect(f"Tracks in this folder ({len(files_here)})",
                                files_here, key="gb_pick")
        if st.button("➕ Add selection", key="gb_add", disabled=not chosen):
            store = st.session_state.setdefault("gb_tracks", [])
            for f in chosen:
                u = _track_url(os.path.join(cur, f))
                if u not in [x["url"] for x in store]:
                    store.append({"name": f, "url": u})
            st.success(f"Added {len(chosen)} track(s)")

    store = st.session_state.get("gb_tracks", [])
    if store:
        st.markdown(f"**Selected tracks ({len(store)})**")
        for t in store:
            st.caption(f"• {t['name']}")
        if st.button("🗑 Clear", key="gb_clear"):
            st.session_state["gb_tracks"] = []
            st.rerun()
else:
    store = []
    st.info("Server track root (bind mount at static/ngs_tracks) not found.")

# ---- Update the embed only when "Apply" is clicked ----
if st.button("▶ Apply to viewer", type="primary", width="stretch"):
    st.session_state["gb_loaded"] = {
        "genome": genome, "locus": _resolve_locus(genome, locus.strip()),
        "tracks": list(store),
    }
loaded = st.session_state.get("gb_loaded") or {"genome": genome, "locus": "", "tracks": []}


def _build_qs(d):
    p = [("genome", d["genome"])]
    if d.get("locus"):
        p.append(("locus", urllib.parse.quote(d["locus"], safe="")))
    if d.get("tracks"):
        p.append(("file", ",".join(urllib.parse.quote(t["url"], safe="") for t in d["tracks"])))
        p.append(("name", ",".join(urllib.parse.quote(t["name"], safe="") for t in d["tracks"])))
    return "&".join(f"{k}={v}" for k, v in p)


qs = "_cb=" + _WEBAPP_CB + "&" + _build_qs(loaded)
qs_link = "_cb=" + _WEBAPP_CB + "&" + _build_qs({
    "genome": genome,
    "locus": _resolve_locus(genome, locus.strip()) if locus.strip() else "",
    "tracks": store})

st.markdown(
    f'<a href="{_WEBAPP_URL_PATH}?{qs_link}" target="_blank" rel="noopener" '
    f'style="font-weight:600;">🔗 Open IGV full screen in a new tab (current genome/tracks)</a>',
    unsafe_allow_html=True)

html = f"""
<style>html,body{{margin:0;padding:0;overflow:hidden;}}</style>
<iframe id="igvweb" style="display:block;width:100%;height:{height}px;border:0;"
        allow="clipboard-read; clipboard-write"></iframe>
<script>
  (function() {{
    var origin = location.origin;
    try {{
      if (window.parent && window.parent.location && window.parent.location.origin) {{
        origin = window.parent.location.origin;
      }}
    }} catch (e) {{}}
    document.getElementById("igvweb").src = origin + "{_WEBAPP_URL_PATH}?{qs}";
  }})();
</script>
"""

_viewer = st.empty()
with _viewer:
    try:
        st.iframe(html.strip(), height=height)
    except Exception:
        import streamlit.components.v1 as _components
        _components.html(html, height=height, scrolling=False)

st.caption(f"genome={loaded['genome']} | search: main chromosomes (searchable=false→locus.php) "
           f"| tracks: same-origin byte-range (zero-copy via bind mount)")
