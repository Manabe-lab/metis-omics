import ctypes

# rpy2 workaround: R's XML package is built against the system libxml2 (2.9.x),
# but in a conda env Python resolves the conda libxml2 (2.13.x, ABI-incompatible)
# via RUNPATH, and library(XML) segfaults in RSXML_setErrorHandlers.
# Preloading the system libxml2 before rpy2 embeds R binds subsequent XML.so
# loads to the already-loaded (system) library with the same soname.
try:
    ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libxml2.so.2", mode=ctypes.RTLD_GLOBAL)
except OSError:
    pass

import streamlit as st

st.set_page_config(
    page_title="METIS",
    page_icon="Metis_favicon.png",
    layout="wide"
)

# Collapse sidebar sections while staying in sync with Streamlit internals,
# plus section divider lines.
# st.html: injects directly into the main DOM without an iframe
# (components.v1.html was removed as of 2026-06-01). Going iframe-free removes
# the cross-origin hop through window.parent, which also fixes Safari's
# parent-DOM access blocking for good.
st.html("""
<script>
// Initial sidebar collapse + "Collapse all" button + section dividers.
// st.html(unsafe_allow_javascript=True) runs in the main DOM (no iframe
// = Safari's parent-DOM cross-origin blocking cannot occur by construction).
// Previous weaknesses are also gone:
//  - no load gate / fixed setTimeout replaced by retry + MutationObserver
//  - flags kept in window memory (avoids Safari ITP storage partitioning)
//  - DOM access wrapped in try/catch with logging (no silent failures)
(function () {
    // st.html re-injects this script on every rerun (no iframe).
    // Initialize only once to avoid accumulating observers/retries.
    try {
        if (window.__metisNavInit) return;
        window.__metisNavInit = true;
    } catch (e) {}
    const PARENT = window.parent;   // with no iframe this is window itself
    let doc;
    try {
        doc = PARENT.document;
    } catch (e) {
        console.error('[metis nav] parent document access blocked '
                       + '(Safari cross-origin?):', e);
        return;
    }

    const DIVIDERS = ['Data Normalization', 'scRNA-seq Manipulation',
                      'IGV'];

    function addSectionDividers() {
        try {
            doc.querySelectorAll('[data-testid="stNavSectionHeader"]')
               .forEach((h) => {
                const t = h.textContent.trim();
                if (DIVIDERS.some((s) => t.startsWith(s))) {
                    h.style.borderTop = '2px solid rgba(128, 128, 128, 0.4)';
                    h.style.paddingTop = '0.6rem';
                    h.style.marginTop = '0.5rem';
                }
            });
        } catch (e) { console.error('[metis nav] divider error:', e); }
    }

    // -1: nav not rendered yet (retry) / 0: rendered but all closed
    // / >0: number of sections closed
    function closeAllSections() {
        let headers;
        try {
            headers = doc.querySelectorAll('[data-testid="stNavSectionHeader"]');
        } catch (e) {
            console.error('[metis nav] querySelector failed:', e);
            return -1;
        }
        if (!headers.length) return -1;
        let closed = 0;
        headers.forEach((h) => {
            const sib = h.nextElementSibling;
            const expanded = sib && sib.style.display !== 'none'
                             && sib.offsetHeight > 0;
            if (expanded) { h.click(); closed++; }
        });
        return closed;
    }

    // "Collapse all" button (single instance, idempotent insertion)
    function injectToggleButton() {
        try {
            if (doc.getElementById('metis-nav-toggle')) return;
            const headers =
                doc.querySelectorAll('[data-testid="stNavSectionHeader"]');
            if (!headers.length) return;
            const container = headers[0].parentElement;
            if (!container) return;
            const btn = doc.createElement('button');
            btn.id = 'metis-nav-toggle';
            btn.type = 'button';
            btn.textContent = 'Collapse all';
            btn.style.cssText =
                'width:calc(100% - 0.5rem);margin:0.25rem;'
                + 'padding:0.3rem 0.5rem;font-size:0.8rem;cursor:pointer;'
                + 'border:1px solid rgba(128,128,128,0.4);'
                + 'border-radius:0.4rem;background:transparent;color:inherit;';
            btn.addEventListener('click', () => {
                closeAllSections();
                markDone();   // suppress auto-collapse after manual collapse
            });
            container.insertBefore(btn, container.firstChild);
        } catch (e) {
            console.error('[metis nav] toggle button error:', e);
        }
    }

    function alreadyDone() {
        try { return PARENT.__metisNavCollapsed === true; }
        catch (e) { return false; }
    }
    function markDone() {
        try { PARENT.__metisNavCollapsed = true; } catch (e) {}
    }

    let tries = 0;
    const MAX_TRIES = 60;          // ~18s @ 300ms
    function attempt() {
        addSectionDividers();
        injectToggleButton();
        if (alreadyDone()) return;
        const n = closeAllSections();
        if (n > 0) { markDone(); addSectionDividers(); return; }
        if (n === 0) { markDone(); return; }   // rendered, nothing to close
        if (++tries < MAX_TRIES) setTimeout(attempt, 300);
    }

    // run immediately, without waiting for load
    attempt();

    // Also follow Streamlit's sidebar re-renders (initial collapse happens
    // only once thanks to alreadyDone → the user's manual expansion is kept)
    try {
        const mo = new PARENT.MutationObserver(() => {
            injectToggleButton();
            if (!alreadyDone()) attempt();
            else addSectionDividers();
        });
        mo.observe(doc.body, { childList: true, subtree: true });
        // The once-init guard keeps a single observer. It must keep following
        // nav re-renders across page navigation, so it is never disconnected
        // (after alreadyDone the callback only does cheap idempotent work).
    } catch (e) {
        console.error('[metis nav] observer setup failed:', e);
    }
})();
</script>
""", unsafe_allow_javascript=True)

# Tighten the top margin (shrink Streamlit's large default padding-top)
st.markdown("""
<style>
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] .main .block-container {
    padding-top: 2rem !important;
}
[data-testid="stSidebarUserContent"] { padding-top: 1rem !important; }
[data-testid="stSidebarNav"] { padding-top: 0 !important; }
</style>
""", unsafe_allow_html=True)


# Home page functions
@st.cache_data(show_spinner=False)
def _load_metis_catalog() -> str:
    """Load data/metis_apps.yaml and format it as compact text for the LLM.
    If it is missing or fails to load, fall back to _HOME_MD in this file (the
    description of each app). @st.cache_data runs this once per session (avoids re-reading
    on every rerun).
    """
    import os, re, textwrap
    here = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(here, "data", "metis_apps.yaml")
    if os.path.exists(yaml_path):
        try:
            import yaml as _yaml
            with open(yaml_path, encoding="utf-8") as f:
                data = _yaml.safe_load(f)
            apps = data.get("apps", [])
            lines, last_cat = [], None
            for app in apps:
                cat = app.get("category", "")
                if cat and cat != last_cat:
                    lines.append(f"\n## {cat}")
                    last_cat = cat
                name = app.get("name", "")
                path = app.get("path", "")
                purpose = app.get("purpose", "") or "(no description registered)"
                lines.append(f"- **{name}** (`{path}`): {purpose}")
                for field in ("use_cases", "methods", "limitations"):
                    vals = app.get(field) or []
                    if vals:
                        lines.append(f"  - {field}: {', '.join(map(str, vals))}")
                for field in ("inputs", "outputs"):
                    v = app.get(field) or ""
                    if v:
                        lines.append(f"  - {field}: {v}")
            return "\n".join(lines)
        except Exception:
            pass
    # fallback: _HOME_MD in this file (the description of each app)
    return textwrap.dedent(_HOME_MD)


@st.cache_data(show_spinner=False)
def _build_app_doc_index() -> list[dict]:
    """Cross-reference data/app_docs/*.md with metis_apps.yaml and return
    (title, path, doc_path, search_terms) for each app.

    search_terms is a list of strings used for app detection:
      - title (e.g. "DESeq2 etc")
      - path stem (e.g. "6_Calc_DESeq2", "DESeq2")
      - path (e.g. "pages/6_Calc_DESeq2.py")
      - tags / category (low priority)
    """
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    docs_dir = os.path.join(here, "data", "app_docs")
    yaml_path = os.path.join(here, "data", "metis_apps.yaml")
    if not os.path.isdir(docs_dir):
        return []

    # Get (title, path) of apps from the YAML
    apps_meta: list[dict] = []
    if os.path.exists(yaml_path):
        try:
            import yaml as _yaml
            with open(yaml_path, encoding="utf-8") as f:
                apps_meta = _yaml.safe_load(f).get("apps", [])
        except Exception:
            apps_meta = []

    import re as _re
    index: list[dict] = []
    # Exclusion list of generic words (tokens that do not identify an app)
    _STOPWORDS = {
        "etc", "the", "and", "for", "with", "data", "table", "file", "files",
        "plot", "analysis", "test", "method", "tool", "tools", "package",
        "filter", "merge", "split", "convert", "conversion", "sort", "browser",
        "explorer", "uploader", "viewer", "editor",
        "to", "of", "in", "or", "from", "by", "via",  # short prepositions
    }
    for app in apps_meta:
        name = app.get("name", "").strip()
        path = app.get("path", "").strip()
        if not (name and path):
            continue
        from pathlib import Path as _P
        page_stem = _P(path).stem
        doc_stem = page_stem.replace(" ", "_")
        doc_path = os.path.join(docs_dir, f"{doc_stem}.md")
        if not os.path.exists(doc_path):
            continue
        # Search terms: exact-match strings + token-level fuzzy-match strings
        terms = {name, page_stem, path, doc_stem,
                 name.replace("/", "_"), name.replace("_", "/")}
        # Tokenize name and stem (delimiters: whitespace, _, -, /, .)
        # Add tokens of >= 4 chars that are not stopwords
        tokens = _re.split(r"[\s_\-/\.]+", f"{name} {page_stem}")
        for tok in tokens:
            if len(tok) >= 4 and tok.lower() not in _STOPWORDS:
                terms.add(tok)
        index.append({
            "name": name,
            "path": path,
            "doc_path": doc_path,
            "terms": sorted([t for t in terms if t and len(t) >= 3], key=len, reverse=True),
        })
    return index


def _detect_relevant_apps(text: str, index: list[dict], max_apps: int = 3) -> list[dict]:
    """Detect apps whose search_terms appear in text.
    Pick max_apps apps, preferring longer matches, then earlier positions.
    """
    if not text or not index:
        return []
    text_lc = text.lower()
    # tiebreaker: index order (i) for a stable sort, avoiding dict comparison
    scored: list[tuple[int, int, int, dict]] = []
    for i, entry in enumerate(index):
        best_pos = None
        best_len = 0
        for term in entry["terms"]:
            t_lc = term.lower()
            pos = text_lc.find(t_lc)
            if pos >= 0:
                if len(t_lc) > best_len or (len(t_lc) == best_len and (best_pos is None or pos < best_pos)):
                    best_pos = pos
                    best_len = len(t_lc)
        if best_pos is not None:
            scored.append((-best_len, best_pos, i, entry))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    seen_paths = set()
    chosen: list[dict] = []
    for _, _, _, entry in scored:
        if entry["path"] in seen_paths:
            continue
        seen_paths.add(entry["path"])
        chosen.append(entry)
        if len(chosen) >= max_apps:
            break
    return chosen


def _load_relevant_manuals(question: str, recent_history: list[dict],
                            max_apps: int = 3) -> tuple[str, list[str]]:
    """Load the .md docs of apps matched in question + recent history and
    return the concatenated text and the list of app paths.
    """
    index = _build_app_doc_index()
    # Detection text: question + the most recent assistant message
    # (so context is preserved when the user says something like
    # "tell me more about the app above")
    haystack = question + "\n"
    for msg in reversed(recent_history[-2:]):
        if msg.get("role") == "assistant":
            haystack += msg.get("content", "")
            break
    chosen = _detect_relevant_apps(haystack, index, max_apps=max_apps)
    if not chosen:
        return "", []
    parts = []
    paths = []
    for entry in chosen:
        try:
            with open(entry["doc_path"], encoding="utf-8") as f:
                parts.append(f.read())
            paths.append(entry["path"])
        except Exception:
            continue
    return "\n\n---\n\n".join(parts), paths


# ── Typical workflows (so the LLM can suggest cross-section chains) ─────
# Note: GSEApy / decoupleR can take DEG results directly, without a rank file.
#       "Make ranking file for GSEA" is only needed when an external GSEA tool
#       requires a separate .rnk file.
_TYPICAL_WORKFLOWS = """
## bulk RNA-seq pathway analysis (standard route)
1. **DEG calculation**: DESeq2 etc / edgeR / limma
2. **Pathway testing**: GSEApy / decoupleR (works directly on DEG results, no rank file needed)
   - Use Make ranking file for GSEA only when a separate .rnk file is required
3. **Visualization**: aPEAR Enrichment Network / Volcano plot

## scRNA-seq pathway analysis (standard route)
1. **DEG calculation**: Pseudobulk DEA (RUV) / memento DE analysis / Marker gene analysis
2. **Pathway testing**: GSEApy / decoupleR (accept DEG results directly)
3. **Visualization**: aPEAR Enrichment Network

## scRNA-seq pathway analysis (cell-level / specialized)
- decoupleR (TF activity / pathway scores at the cell level)
- Spectra gene programs (program extraction from cell type info + gene sets)
- COMPASS / scFEA (dedicated to metabolic pathways)

## scRNA-seq cluster proportion comparison
Compare ratios (= analyze_freq) or scCODA compositional analysis

## scRNA-seq cell communication
LIANA LR analysis or CellChat → for comparisons, LIANA comparison / CellChat comparison

## scRNA-seq trajectory / RNA velocity
Dimension reduction → Clustering → scVelo analysis / Palantir trajectory / PyVIA

## ChIP-seq / ATAC-seq differential binding
Peak Caller Suite → IDR Analysis → Differential binding (with replicates) → Homer Motif Analysis

## bulk RNA-seq DEG → visualization
DESeq2 etc → Volcano plot / Heatmap / Box_Violin plot
"""


def _process_ai_question(q: str, api_key: str, current_page_title: str | None = None) -> None:
    """Send question q to the Claude API (Anthropic) and stream the response
    into a chat_message. The conversation history is appended to
    st.session_state._home_ai_history (shared between home and dialog).

    If current_page_title is given, that page's app_docs/*.md is added to the
    context with top priority (tells the LLM which app the user is using).
    """
    import anthropic

    catalog = _load_metis_catalog()

    # Load relevant .md docs on demand:
    # 1. Always add the .md of the current page (if any)
    # 2. Add up to 2 more from app names found in question + recent history
    recent_history = st.session_state._home_ai_history[-6:] if "_home_ai_history" in st.session_state else []
    manuals_text, manual_paths = _load_relevant_manuals(q, recent_history, max_apps=3)

    current_page_manual = ""
    current_page_marker = ""
    if current_page_title:
        # Find the current page in the index and load its .md
        index = _build_app_doc_index()
        for entry in index:
            if entry["name"].lower() == current_page_title.lower():
                try:
                    with open(entry["doc_path"], encoding="utf-8") as f:
                        current_page_manual = f.read()
                    current_page_marker = (
                        f"\n# App the user currently has open (the question is likely in this app's context)\n"
                        f"- {entry['name']} (`{entry['path']}`)\n"
                    )
                    # We deliberately do not deduplicate against manuals_text;
                    # the same app may be emphasized twice, but there is ample
                    # room in the context window
                except Exception:
                    pass
                break

    manual_section = ""
    if current_page_manual or manuals_text:
        manual_section = "\n# Detailed manuals of relevant apps (parameters, inputs/outputs, constraints)\n\n"
        if current_page_manual:
            manual_section += current_page_manual + "\n\n---\n\n"
        if manuals_text:
            manual_section += manuals_text

    SYSTEM = f"""You are the app navigator + parameter advisor for **METIS**.
Listen to the user's research question and, based on the app catalog / typical
workflows / detailed manuals below, recommend the best apps and advise on
parameter settings.

# METIS app catalog

{catalog}

# Typical workflows (actively suggest cross-section chains)

{_TYPICAL_WORKFLOWS}
{current_page_marker}{manual_section}

# Answering policy
- If the question is ambiguous, **ask follow-up questions** to clarify data format, experimental design, and analysis goal
- Limit recommendations to **1-3 apps**, each with 1-2 sentences on why it was chosen
- Show each app with its path (e.g. `pages/foo.py`)
- Do not recommend apps or parameters absent from the catalog / manuals (prevents hallucination)
- Answer parameter questions **based on the detailed manuals** (do not assert values from guesswork)
- Besides a single app, also mention upstream/downstream apps along the typical workflows
- **Be concise**, answer in the user's language, markdown is fine
"""

    st.session_state._home_ai_history.append({"role": "user", "content": q})

    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        # If relevant manuals were loaded, notify via caption (debug & transparency)
        loaded_paths = ([entry["path"] for entry in [
            e for e in _build_app_doc_index() if e["name"].lower() == (current_page_title or "").lower()
        ]] if current_page_title and current_page_manual else []) + manual_paths
        if loaded_paths:
            st.caption(f"📖 References: {', '.join(f'`{p}`' for p in loaded_paths[:5])}")

        try:
            client = anthropic.Anthropic(api_key=api_key)
            # Default: claude-sonnet-5 (balanced cost/quality)
            _model = st.session_state.get("_home_ai_model", "claude-sonnet-5")

            # recent_history was captured before q was appended, so add q
            # explicitly for the API call
            _messages = list(recent_history) + [{"role": "user", "content": q}]

            def _gen():
                with client.messages.stream(
                    model=_model,
                    max_tokens=2000,
                    system=SYSTEM,
                    messages=_messages,
                ) as stream:
                    for text in stream.text_stream:
                        yield text

            response = st.write_stream(_gen())
            if response:
                st.session_state._home_ai_history.append(
                    {"role": "assistant", "content": response}
                )
            else:
                err_msg = (
                    f"⚠️ Empty response (model={_model}). The model name may be"
                    " invalid or the API returned no content."
                )
                st.warning(err_msg)
                st.session_state._home_ai_history.append(
                    {"role": "assistant", "content": err_msg}
                )
        except anthropic.AuthenticationError as e:
            err_msg = f"⚠️ API key authentication error: {e}"
            st.error(err_msg)
            st.session_state._home_ai_history.append(
                {"role": "assistant", "content": err_msg}
            )
            st.session_state.pop("_home_ai_key", None)
        except anthropic.NotFoundError as e:
            err_msg = f"⚠️ Model `{_model}` not found: {e}"
            st.error(err_msg)
            st.session_state._home_ai_history.append(
                {"role": "assistant", "content": err_msg}
            )
        except Exception as e:
            err_msg = f"⚠️ LLM error ({type(e).__name__}): {e}"
            st.error(err_msg)
            st.session_state._home_ai_history.append(
                {"role": "assistant", "content": err_msg}
            )


def _render_ai_question_box():
    """Unobtrusive question box at the top of the home main panel.
    Anthropic API key lookup order:
      1. ANTHROPIC_API_KEY in the app directory's .env (via python-dotenv)
      2. an already-exported ANTHROPIC_API_KEY environment variable
      3. a key the user typed into session_state
    """
    import os

    try:
        import anthropic  # noqa: F401
    except ImportError:
        return  # show nothing if anthropic is not installed

    # Load .env (same pattern as aPEAR.py)
    # streamlit is launched from the directory containing metis.py,
    # so a CWD-based lookup is fine
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # without python-dotenv, plain env vars still work

    api_key = os.getenv("ANTHROPIC_API_KEY") or st.session_state.get("_home_ai_key", "")

    # Question input (one line + model select + Ask button, unlabeled and discreet)
    with st.form("_home_ai_form", clear_on_submit=True, border=False):
        c1, c2, c3 = st.columns([8, 2, 1])
        with c1:
            q = st.text_input(
                "ai_q",
                placeholder="🤖 Not sure which app to use? Ask here (e.g. compare scRNA-seq cluster proportions between groups)",
                label_visibility="collapsed",
                key="_home_ai_q_input",
            )
        with c2:
            # accuracy (opus) ↔ balanced (sonnet, default) ↔ speed (haiku)
            model_choice = st.selectbox(
                "model",
                [
                    "claude-opus-5",
                    "claude-sonnet-5",
                    "claude-haiku-4-5-20251001",
                ],
                index=1,  # default sonnet
                label_visibility="collapsed",
                key="_home_ai_model",
                help="sonnet is the balanced default. Use opus for accuracy, haiku for speed.",
            )
        with c3:
            submitted = st.form_submit_button("Ask", use_container_width=True)

    # History
    if "_home_ai_history" not in st.session_state:
        st.session_state._home_ai_history = []

    # API key unset + question present → show key input
    if submitted and q and not api_key:
        with st.container(border=True):
            st.caption("⚠️ Please set an Anthropic API key (the ANTHROPIC_API_KEY environment variable is recommended)")
            key_in = st.text_input("Anthropic API Key", type="password", key="_home_ai_key_input")
            if key_in:
                st.session_state._home_ai_key = key_in
                api_key = key_in

    # Process the question
    if submitted and q and api_key:
        _process_ai_question(q, api_key, current_page_title=None)

    # Past history (collapsed; shown from >= 2 messages)
    if len(st.session_state._home_ai_history) >= 2:
        with st.expander(
            f"💬 Conversation history ({len(st.session_state._home_ai_history) // 2} turns)",
            expanded=False,
        ):
            for msg in st.session_state._home_ai_history[:-2 if submitted and q else None]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            if st.button("🗑️ Clear history", key="_home_ai_clear"):
                st.session_state._home_ai_history = []
                st.rerun()


# The AI assistant's fallback catalog reads this text.
# Format: "#### section", "- __app name:__", "description (next line)". App names must equal the sidebar titles.
# Regenerate to match the sidebar: python scripts/regen_home_md.py
_HOME_MD = """
    #### ***M***olecular ***E***xploration and ***T***ranscriptomic ***I***nvestigation ***S***uite


    #### Workflow Guides
    - __Getting Started:__
    A guide for first-time users. Walks through one analysis with screenshots: preparing a count table → DESeq2 etc → Volcano plot → GSEApy. Also covers input file formats, downloading results, and where to look when something goes wrong
    - __Bulk RNA-seq Workflow Guide:__
    Guide to bulk RNA-seq analysis with an overall flow chart, question-based quick reference, and example scenarios that jump to the right app
    - __scRNA-seq Workflow Guide:__
    Guide that navigates the many scRNA-seq apps with a pipeline diagram, question-based quick reference, and example scenarios
    - __ChIP/CUT&RUN/ATAC Workflow Guide:__
    Guide to the peak-related apps, from FASTQ → peak calling → differential binding → motif analysis

    #### NGS Pipeline 🧪
    - __FASTQ → RNA-seq count table:__
    Bulk RNA-seq count-table pipeline (fastp → STAR+featureCounts/Homer or Salmon+tximport). Data sources: SFTP / Azenta OSS / Upload / GEO·SRA (public data fetched automatically by accession)
    - __FASTQ → ChIP/CUT&RUN/ATAC BAM:__
    BAM/bigWig generation pipeline for ChIP-seq/CUT&RUN/ATAC-seq (fastp → STAR EndToEnd → dedup). Data sources: SFTP / Azenta OSS / Upload / GEO·SRA
    - __FASTQ → scRNA (Cell Ranger):__
    scRNA-seq pipeline with Cell Ranger count/multi (GEM-X v4 supported). Supports mkfastq from BCL runs, hashtag demultiplexing (multi), and LLM-assisted sample sheet parsing. Data sources: local sequencer / Azenta OSS / SFTP / Upload / Dropbox / Google Drive / GEO·SRA. In GEO mode, the sample list is fetched from an accession, the LLM proposes an analysis plan (sample selection, whether processed data can be reused), and samples are downloaded → analyzed → deleted one at a time to save disk space
    - __Rhapsody FASTQ → scRNA (BD pipeline):__
    Analyze BD Rhapsody FASTQ with the official CWL pipeline (cwltool + docker)
    - __Bulk RNA-seq QC (STAR/featureCounts/fastp, gene-category, outlier):__
    Aggregates STAR/featureCounts/fastp QC logs, runs gene-category QC and PCA-Mahalanobis outlier detection, and exports a covariate TSV for DE

    #### File operation 🗄
    - __Data file browser:__
    Unified data-file management page (merges the former File explorer / File uploader / SCALA file browser). Tree-based folder navigation, creation, renaming, deletion and moving; file upload (into folders only, not the root) and download (folders as zip)
    - __Download public data for SCALA and cellxgene:__
    Download files from GEO/ArrayExpress etc. that can be analyzed in SCALA/cellxgene
    - __Jupyter notebook viewer:__
    Display a Jupyter notebook (.ipynb) with its saved outputs, without running it (upload, or choose from a folder on the server). Can be downloaded as HTML or as a script (.py/.r). In edit mode, cell text can be rewritten and cells added, deleted or reordered, then saved as .ipynb (nothing is executed)

    #### Data Normalization/Manipulation 📝
    - __Count Data Normalization:__
    Normalization of RNA-seq count data; preprocessing with QC PCA, heatmap, box plot, etc.
    - __Count to TPM:__
    Convert raw count data to TPM
    - __Homer or DESeq2 to Data:__
    Convert Homer output files to data-only files. Extract rlog data from DESeq2
    - __Manipulate Data Table:__
    Delete/extract rows and columns of a data table. Reorder columns, rename rows/columns
    - __Merge Data Files:__
    Merge data files
    - __Filter and Transform Data:__
    Data filtering. XY transposition of data
    - __Spread Sheet:__
    Spreadsheet
    - __Batch removal by Combat-seq:__
    Batch-effect removal with Combat-seq
    - __Filter X/Y Chromosome Genes:__
    Filter genes on the X/Y chromosomes (remove/extract/classify)

    #### Gene name conversion 🔁
    - __Update Gene Symbol:__
    Update gene symbols
    - __Gene Symbol to Ensembl ID:__
    Convert gene symbols to Ensembl IDs
    - __Ensembl ID to Gene Symbol:__
    Can also handle duplicated genes
    - __Mouse Human Symbol Conversion:__
    Convert gene symbols between mouse and human using the MGI ortholog table (supports both gene lists and expression matrices)
    - __GMT Mouse Human Conversion:__
    Convert gene symbols in gmt files. Format checking available
    - __Microarray Gene Name Filter:__
    Extract and filter gene information from microarray data. Also supports aggregation of duplicated genes

    #### Data Analysis 🧮
    - __DESeq2 etc:__
    DE analysis of RNA-seq raw counts unified on one page (DESeq2 / edgeR / limma-voom). voom variants (voomWithQualityWeights / voomLmFit) and TREAT selectable
    - __DE method comparison (DESeq2/edgeR/limma):__
    Run DESeq2 / edgeR / limma-voom simultaneously on the same data and compare the significant genes of the 3 methods in a 3-way Venn diagram
    - __Compare DEA results (Venn / UpSet):__
    Compare multiple separately computed DE result tables as gene sets (configurable significance and FC thresholds)
    - __DESeq2-LRT etc:__
    ANOVA-like, time-series analysis. LRT; supports continuous/categorical covariates and polynomial terms
    - __impulseDE2:__
    Parametric time-course analysis with impulseDE2
    - __Mfuzz clustering (time-course):__
    Soft clustering with Mfuzz; classification of temporal expression patterns
    - __DE (proportion / non-count):__
    DE analysis of non-count data (proportions, continuous values, AUC, log-TPM, methylation β, qPCR, etc.). limma eBayes / Beta regression / GLM
    - __Ratio/composition comparison:__
    Between-group comparison of proportions for scRNA-seq clusters / FACS gated subsets / other compositional counts. 7 methods including Beta-binomial / Dirichlet / Propeller
    - __Permutation test:__
    Freedman-Lane test with batch / simple permutation test (adjustable cap on the number of genes)
    - __Distribution comparison (KS / AD):__
    Two-group distribution comparison with the Kolmogorov-Smirnov test + Anderson-Darling k-sample test
    - __GSEA ranking file (.rnk):__
    Generate a GSEA ranking file (.rnk) from DE results
    - __Bulk deconvolution (cell-type proportion):__
    Estimate cell-type proportions from bulk RNA-seq expression matrices (MCPcounter / BisqueRNA / MuSiC / DWLS / BayesPrism / ImmuCellAI / BRETIGEA). Covers all cell types, e.g. immune + fibroblast/cardiomyocyte
    - __Immune deconvolution comparison (immunedeconv):__
    Run and compare multiple immune deconvolution methods from immunedeconv in one batch (quanTIseq / EPIC / MCPcounter / xCell / CIBERSORT / TIMER / ConsensusTME / ABIS / ESTIMATE; mMCPcounter etc. for mouse)

    #### Data Visualization 🌋
    - __PCA:__
    PCA, UMAP, tSNE, MDS
    - __PCA statistics:__
    Statistical analysis of PCA component scores against covariates. OLS, LMM, Freedman-Lane permutation test. Also supports estimated marginal means (EMM)
    - __Volcano plot:__
    Create volcano plots from DEG results (customizable gene labels, point attributes, legend)
    - __Heatmap:__
    Create heatmaps with hierarchical clustering from expression matrices (z-score transformation, p-value overlay supported)
    - __Box_Violin plot:__
    Draw per-gene expression box/violin plots and run between-group statistical tests (with multiple-testing correction)
    - __Venn_Upset Plot:__
    Venn diagrams and UpSet plots

    #### Pathway Analysis 🔀
    - __decoupleR:__
    Signaling pathway and TF activity. GSEA with mSigDB also available. Publication-quality enrichment plots
    - __GSEApy:__
    GSEA
    - __GSEA comparison (bubble/heatmap):__
    Compare multiple GSEApy/GSEA results (per condition) as a Term × condition bubble plot (color=NES, size=-log10 FDR) or heatmap. Automatic column detection, FDR filtering, sorting, term-name formatting (prefix removal / abbreviation-preserving Title Case), PNG/PDF export
    - __aPEAR Enrichment Network:__
    Network visualization of pathway enrichment results. Clustering and labeling based on gene overlap
    - __PADOG:__
    Pathway Analysis with Down-weighting of Overlapping Genes
    - __PPI analysis:__
    Protein-protein interaction analysis with STRING-db
    - __Network Topology Analysis (NTA):__
    Neighborhood gene prioritization with Random Walk with Restart in WebGestaltR (supports 49 networks: PPI/FunMap/TF/miRNA etc.)
    - __Gene set DB Manager:__
    Check diffs between local DBs of mSigDB / Enrichr (automatic Human/Mouse conversion) / OmniPath and remote sources, and batch-update

    #### WGCNA 🥅
    - __WGCNA:__
    WGCNA analysis with WGCNApy or R WGCNA
    - __WGCNA network plot:__
    Network display of WGCNA modules
    - __WGCNA hub UMAP:__
    UMAP display of WGCNA module genes
    - __WGCNA objects comparison:__
    Display relationships between WGCNA modules
    - __Generate gmt from cluster info:__
    Create gmt files from cluster results or WGCNA module genes

    #### scRNA-seq Manipulation 📋
    - __Seurat → h5ad conversion:__
    Convert Seurat objects to AnnData (h5ad)
    - __Dimension reduction:__
    Dimensionality reduction of scRNA-seq data (h5ad): UMAP, t-SNE, Diffusion Map, PHATE, PaCMAP, TriMap, etc.
    - __Clustering:__
    Leiden/Louvain clustering
    - __Batch integration:__
    Batch integration with Harmony, scVI, scANVI, BBKNN, etc.
    - __Subset / Merge h5ad:__
    Subset h5ad files and merge multiple files
    - __Cell cycle scoring:__
    S/G2M-phase scoring and regression of the cell cycle effect
    - __Edit metadata:__
    Edit and add metadata of h5ad files
    - __CellTypist annotation:__
    Machine-learning based automatic cell type annotation. 60 pretrained models available
    - __SingleR annotation:__
    Automatic cell type annotation by correlation with celldex reference profiles (SingleR; with UMAP display and CellTypist comparison)

    #### scRNA-seq Cell Aggregation 🧩
    - __Pseudobulk:__
    Create pseudobulk data from AnnData (h5ad)
    - __Metacells by SEACells:__
    Create metacells with SEACells
    - __Random pseudo-replicates:__
    Create pseudo-replicates by random cell splitting

    #### scRNA-seq Analysis 🎡
    - __Feature & Expression plots:__
    Visualize gene expression and metadata on UMAP/tSNE
    - __Marker gene analysis:__
    Marker gene analysis between clusters
    - __Marker identification (NS-Forest/COSG/scGeneFit):__
    Identify cell-type marker genes with multiple methods (COSG / NS-Forest v4 / scGeneFit) and compare the selected gene sets by overlap (UpSet/Venn)
    - __Pseudobulk DEA (RUV):__
    h5ad → pseudobulk → RUV correction → differential expression analysis with edgeR/DESeq2
    - __memento DE analysis:__
    Differential expression analysis with memento
    - __memento 2D analysis:__
    memento two-dimensional analysis
    - __scCODA compositional analysis:__
    Differential cell-type composition analysis with scCODA. Hierarchical Bayesian model
    - __Milo differential abundance:__
    Neighborhood-level differential abundance analysis (pertpy)
    - __CINEMA-OT perturbation analysis:__
    Causal treatment-effect estimation at single-cell level with ICA + Optimal Transport (pertpy)
    - __Geneformer perturbation:__
    In silico perturbation analysis with a Transformer foundation model
    - __CellOracle perturbation:__
    Build cluster-specific GRNs and predict the effects of TF KO/overexpression in silico as vector fields
    - __Palantir trajectory:__
    Diffusion-map based trajectory analysis with Palantir. Computes pseudotime, differentiation potential (entropy), and fate probabilities. Works with any representation: PCA/Harmony/scVI/MNN, etc.
    - __Spectra gene programs:__
    Supervised gene-program analysis. Discovers interpretable gene programs by combining gene sets and cell type information. Built-in immune gene sets (Human/Mouse)

    #### scRNA-seq Pathway 🧬
    - __COMPASS metabolic analysis:__
    Single-cell metabolic flux analysis. Estimates metabolic reaction activity from gene expression via FBA
    - __COMPASS postprocess:__
    Differential analysis of COMPASS results (Wilcoxon test, Cohen's d, volcano plot, subsystem aggregation)
    - __scFEA metabolic analysis:__
    Fast metabolic flux estimation with a Graph Neural Network
    - __scFEA postprocess:__
    Differential analysis of scFEA results. Supports both Flux and Balance modes

    #### SCENIC 🎭
    - __SCENIC heatmap:__
    Heatmap display of the SCENIC gene regulatory network
    - __Prepare regulon data for heatmap:__
    Preprocess SCENIC regulon data for heatmaps
    - __SCENIC CSI:__
    Compute the connection specificity index (CSI) of SCENIC regulons
    - __SCENIC network analysis:__
    Network display of SCENIC regulons centered on a transcription factor or its targets. Includes community detection, feed-forward loop detection, AUCell differential analysis, feedback loop detection, and TF family annotation
    - __SCENIC multinetwork analysis:__
    Network display of SCENIC regulons centered on multiple transcription factors/targets
    - __Differential regulon activity:__
    Wilcoxon test of SCENIC AUC between two conditions (cell-level + pseudobulk), extraction of differential regulons per cell type

    #### RNA velocity 🚀
    - __Velocyto (BAM → loom):__
    Create the loom for RNA velocity (spliced/unspliced counts) with velocyto run from Cell Ranger BAM files (CB/UB tags required). Runs as a background job and continues after the browser is closed
    - __Data filtering:__
    Filter and merge velocyto-generated loom files based on the cells of an h5ad file
    - __scVelo analysis:__
    RNA velocity analysis with scVelo
    - __scVelo visualization:__
    Visualization of scVelo results (velocity stream, grid, phase portraits, etc.)
    - __CellRank analysis:__
    Cell fate and lineage analysis with CellRank
    - __CellRank visualization:__
    Visualization of CellRank results (terminal states, fate probabilities, gene trends, etc.)
    - __DeepVelo analysis:__
    Deep-learning based RNA velocity estimation
    - __PyVIA analysis:__
    Trajectory inference and pseudotime analysis with VIA (Vertex-level Information-theoretic Accelerated)
    - __UniTVelo analysis:__
    Unified-time RNA velocity analysis
    - __noSpliceVelo analysis:__
    RNA velocity analysis without spliced/unspliced separation
    - __RegVelo analysis:__
    RNA velocity constrained by a prior GRN, estimated with RegVelo (input: scVelo-processed h5ad + GRN)
    - __RegVelo perturbation:__
    Run in silico TF knockouts with a trained RegVelo model and screen effects on cell fate
    - __Pseudotime gene expression:__
    Visualization of gene-expression trends and cluster density along pseudotime
    - __Dynamo analysis:__
    Advanced RNA velocity analysis and vector-field reconstruction with Dynamo
    - __Dynamo visualization:__
    Visualization of Dynamo results (streamline, vector field, topography, etc.)
    - __Dynamo perturbation:__
    Gene perturbation simulation analysis
    - __Dynamo LAP:__
    Least Action Path (optimal transition path) analysis
    - __TFvelo analysis:__
    Transcription factor velocity analysis
    - __TFvelo to Dynamo:__
    Convert TFvelo results to Dynamo format
    - __VeloViz:__
    2D embedding that takes RNA velocity information into account

    #### Cell communication 💬
    - __LIANA LR analysis:__
    Ligand-receptor analysis with LIANA+
    - __LIANA comparison:__
    Between-condition comparison with LIANA
    - __CellChat:__
    CellChat analysis. Faithful Python implementation of the R version, from h5ad files
    - __CellChat spatial (Visium HD):__
    Spatial CellChat for Visium HD (port of the R CellChat 2.2.0 spatial analysis; distance-weighted, exact nearest neighbours)
    - __COMMOT (spatial signaling direction):__
    Location and direction of signaling in spatial data (Visium HD), inferred with COMMOT (optimal transport) for a selected region and LR pairs
    - __CellChat comparison:__
    Two-condition comparison, from an h5ad file containing both conditions
    - __CellChat permutation test:__
    Permutation test for the two-condition comparison
    - __CellChat R qs to python:__
    Convert SCALA CellChat result qs files for use in metis

    #### IGV 🧬
    - __Genome Browser (IGV):__
    Browse server-side BAM/bigWig/BED files in a self-hosted IGV Web App

    #### BAM / BED operation 🔧
    - __Sort BAM file:__
    Sort BAM files
    - __Merge BAM files:__
    Merge BAM files. Duplicate marking supported
    - __BAM to bigWig/bedgraph:__
    Convert BAM to bigWig/bedGraph
    - __Bed to fasta:__
    Can also handle MACS peak files

    #### Peak Calling 🧬
    - __Peak Caller Suite:__
    Integrated peak calling. Run MACS3/SEACR/GoPeaks/Homer/Omnipeak together and compare the results
    - __SEACR peak caller:__
    Peak calling for CUT&RUN with SEACR v1.4, run in the background
    - __GoPeaks / Summit:__
    Peak callers for CUT&TAG/CUT&RUN (ATAC-seq also supported). Summit is the fast, low-memory variant
    - __LanceOtron peak caller:__
    Deep learning peak caller (bigWig input)
    - __Macs3 peak caller:__
    Peak calling with MACS3 callpeak / HMMRATAC (ATAC-seq), run in the background
    - __Homer peak caller:__
    Peak detection with findPeaks from a Homer tag directory, run in the background
    - __Omnipeak peak caller:__
    Omnipeak, an HMM-based general-purpose peak caller (narrow/mixed/broad marks supported)

    #### Peak QC / Filtering 🔍
    - __deepTools Heatmap/Profile:__
    Visualize ChIP signal from BAM/bigWig and peak BED via computeMatrix → plotHeatmap/plotProfile
    - __BAM QC Dashboard:__
    Quality-control dashboard for BAM files
    - __IDR Analysis:__
    Peak reproducibility assessment with the Irreproducible Discovery Rate
    - __Blacklist filter:__
    Filter peaks overlapping a blacklist
    - __Annotate_Filter peaks:__
    Annotation of peak/bed files and annotation-based filtering
    - __Bed length/score filter:__
    Filter peaks by length or score. Also shows the peak-length distribution
    - __Bed peak merger:__
    Merge multiple peak files
    - __Peak comparison:__
    Compare peak files

    #### Downstream Analysis 📊
    - __Peak counter for histogram/heatmap:__
    Generate data for histograms/heatmaps with Homer annotatePeaks
    - __Heatmap for genome occupancy:__
    Heatmap display of genome occupancy
    - __Peak counter for differential analysis:__
    Peak counting for differential analysis
    - __Differential binding (no replicate):__
    Differential binding detection between two conditions without replicates. 4 methods: MACS3 bdgdiff, Homer getDifferentialPeaks, MAnorm, union peak + log2FC
    - __Differential binding (with replicates):__
    Differential binding analysis with replicates. csaw (sliding window + edgeR QL), MAnorm2 (ChIP-seq oriented normalization)
    - __Homer Motif Analysis:__
    Motif analysis with Homer findMotifsGenome.pl
    - __STREME Motif Analysis:__
    Motif analysis with STREME from the MEME Suite
    - __Motif Re-annotation (Tomtom):__
    Match de novo motifs from HOMER/STREME against JASPAR 2026 / HOCOMOCO v14 / CisBP 3.1 (Codebook 2026) with Tomtom, producing a q-value-ranked list of candidate TFs
    - __ChIP-Atlas Enrichment (TF occupancy):__
    Overlap input peaks with public TF ChIP-seq experiments from ChIP-Atlas and rank actually-bound TFs by Fisher's exact test + BH correction. Occupancy evidence independent of motifs
    - __Motif → TF Inference Pipeline:__
    Run HOMER → Tomtom re-identification → ChIP-Atlas occupancy → (optional) TOBIAS footprint → (optional) TF expression → integrated TF × evidence table in one go
    - __ChromHMM Chromatin State:__
    Infer chromatin states from histone modification ChIP-seq (BinarizeBam → LearnModel)
    - __TOBIAS Footprinting:__
    TF footprint analysis with TOBIAS. Estimates TF binding activity from ATAC-seq data
    - __chromVAR TF motif accessibility:__
    Compute TF deviation z-scores for JASPAR motifs from an ATAC-seq peak × sample count matrix. Per-sample TF activity assessment complementary to TOBIAS
    - __Super-Enhancer (ROSE2):__
    Identify super-enhancers with ROSE2 from H3K27ac / BRD4 etc. peaks + BAM. Inflection-point method on the ranked enhancer plot
    - __GREAT (BED → enrichment):__
    cis-regulatory enrichment analysis for peak BED regions (rGREAT). Supports GO / MSigDB collections, 4 genomes (hg19/hg38/mm10/mm39), fully local implementation
    """


def _home_descriptions() -> dict:
    """Extract {app name: description} from _HOME_MD."""
    import re
    out, name = {}, None
    for raw in _HOME_MD.splitlines():
        line = raw.strip()
        m = re.match(r"-\s+__\s*(.+?)\s*:?__\s*$", line)
        if m:
            name = m.group(1).rstrip(":").strip()
            out[name] = ""
        elif name and line and not line.startswith("####"):
            out[name] = (out[name] + " " + line).strip()
        else:
            name = None
    return out


def home():
    # Show the logo image
    import os
    logo_path = os.path.join(os.path.dirname(__file__), "Metis_logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, width=150)

    # Discreet AI question box (top of the main panel)
    _render_ai_question_box()
    st.divider()

    st.markdown(
        "#### ***M***olecular ***E***xploration and ***T***ranscriptomic "
        "***I***nvestigation ***S***uite"
    )
    _render_home_body()


def _render_home_body():
    """Home body: four entry cards and the list of all apps, collapsed by section.

    The list is built from _ALL_PAGES (the sidebar), so it never drifts from the sidebar.
    Descriptions come from _HOME_MD (only the app name is shown when there is none).
    """
    descs = _home_descriptions()

    # ── Entry points: Getting Started + the three workflow guides ──
    st.markdown("#### Start here")
    entry_text = {
        "Getting Started": "For first-time users. Walks through one analysis with screenshots: count table, DEG, volcano plot, GSEA.",
        "Bulk RNA-seq Workflow Guide": "Which app to use for bulk RNA-seq: flow chart, lookup by question, example scenarios.",
        "scRNA-seq Workflow Guide": "Which app to use for scRNA-seq: pipeline chart, lookup by question, example scenarios.",
        "ChIP/CUT&RUN/ATAC Workflow Guide": "Which app to use from FASTQ to peak calling, differential binding and motif analysis.",
    }
    # Short card headings that fit on one line
    entry_label = {
        "Bulk RNA-seq Workflow Guide": "Bulk RNA-seq Guide",
        "scRNA-seq Workflow Guide": "scRNA-seq Guide",
        "ChIP/CUT&RUN/ATAC Workflow Guide": "ChIP / ATAC Guide",
    }
    entry_pages = [p for p in _ALL_PAGES.get("Home", []) if p.title in entry_text]
    if entry_pages:
        for col, p in zip(st.columns(len(entry_pages), border=True), entry_pages):
            with col:
                st.page_link(p, label=f"**{entry_label.get(p.title, p.title)}**", icon=p.icon or None)
                st.caption(entry_text[p.title])
    st.caption(
        "Not sure which app to use? Ask in the box above or in **🤖 Ask AI Assistant** in the sidebar. "
        "If you know the app name, **🔍 Search apps** in the sidebar is the fastest way.")

    # ── All apps (collapsed by section) ──
    n_all = sum(len(v) for k, v in _ALL_PAGES.items() if k != "Home")
    st.markdown(f"#### All apps ({n_all})")
    flt = st.text_input(
        "Filter", key="_home_app_filter",
        placeholder="Filter by app name or description (e.g. DESeq2, GSEA, peak, velocity)",
        label_visibility="collapsed").strip().lower()
    n_hit = 0
    for sec, pages in _ALL_PAGES.items():
        if sec == "Home":
            continue
        if flt:
            pages = [p for p in pages
                     if flt in p.title.lower() or flt in descs.get(p.title, "").lower()]
            if not pages:
                continue
        n_hit += len(pages)
        with st.expander(f"**{sec}** ({len(pages)})", expanded=bool(flt)):
            for p in pages:
                st.page_link(p, label=f"**{p.title}**", icon=":material/chevron_right:")
                d = descs.get(p.title, "")
                if d:
                    st.caption(d)
    if flt and not n_hit:
        st.info("No app matches.")

# Page definitions (kept as a dict for search)
_ALL_PAGES = {
    "Home": [
        st.Page(home, title="Home", icon="🏛"),
        st.Page("pages/getting_started.py", title="Getting Started", icon="🔰"),
        st.Page("pages/bulk_rnaseq_guide.py", title="Bulk RNA-seq Workflow Guide", icon="🗺️"),
        st.Page("pages/scrnaseq_guide.py", title="scRNA-seq Workflow Guide", icon="🗺️"),
        st.Page("pages/chip_atac_guide.py", title="ChIP/CUT&RUN/ATAC Workflow Guide", icon="🗺️"),
    ],
    "NGS Pipeline 🧪": [
        st.Page("pages/fastq2rna.py", title="FASTQ → RNA-seq count table"),
        st.Page("pages/fastq2chip.py", title="FASTQ → ChIP/CUT&RUN/ATAC BAM"),
        st.Page("pages/fastq2scrna.py", title="FASTQ → scRNA (Cell Ranger)"),
        st.Page("pages/rhapsody2scRNA.py", title="Rhapsody FASTQ → scRNA (BD pipeline)"),
        st.Page("pages/bulk_qc.py", title="Bulk RNA-seq QC (STAR/featureCounts/fastp, gene-category, outlier)"),
    ],
    "File operation 🗄": [
        st.Page("pages/data_file_browser.py", title="Data file browser"),
        st.Page("pages/download.py", title="Download public data for SCALA and cellxgene"),
        st.Page("pages/notebook_viewer.py", title="Jupyter notebook viewer"),
    ],
    "Data Normalization/Manipulation 📝": [
        st.Page("pages/normalization.py", title="Count Data Normalization"),
        st.Page("pages/count2tpm.py", title="Count to TPM"),
        st.Page("pages/1_Homer to Data.py", title="Homer or DESeq2 to Data"),
        st.Page("pages/4_Manipulate Data Table.py", title="Manipulate Data Table"),
        st.Page("pages/merge_data.py", title="Merge Data Files"),
        st.Page("pages/5_Filter Log Z-score.py", title="Filter and Transform Data"),
        st.Page("pages/SpreadSheet.py", title="Spread Sheet"),
        st.Page("pages/combat-seq.py", title="Batch removal by Combat-seq"),
        st.Page("pages/filter_xy_genes.py", title="Filter X/Y Chromosome Genes"),
    ],
    "Gene name conversion 🔁": [
        st.Page("pages/2_Update Gene Symbol.py", title="Update Gene Symbol"),
        st.Page("pages/3_Homer to Ensembl.py", title="Gene Symbol to Ensembl ID"),
        st.Page("pages/Ensembl2Symbol.py", title="Ensembl ID to Gene Symbol"),
        st.Page("pages/mouse-human.py", title="Mouse Human Symbol Conversion"),
        st.Page("pages/gmt-mouse-human.py", title="GMT Mouse Human Conversion"),
        st.Page("pages/microarray_gene_filter.py", title="Microarray Gene Name Filter"),
    ],
    "Data Analysis 🧮": [
        # === RNA-seq raw count DE ===
        st.Page("pages/DE_count.py", title="DESeq2 etc"),
        st.Page("pages/DE_rpy2.py", title="DE method comparison (DESeq2/edgeR/limma)"),
        st.Page("pages/CompareDE.py", title="Compare DEA results (Venn / UpSet)"),

        # === Time-course / temporal analysis ===
        st.Page("pages/Calc_DESeq2_LRT.py", title="DESeq2-LRT etc"),
        st.Page("pages/impulsede2-streamlit-app.py", title="impulseDE2"),
        st.Page("pages/rnaseq-mfuzz-streamlit-app.py", title="Mfuzz clustering (time-course)"),

        # === Proportion / non-count / compositional ===
        st.Page("pages/DE_proportion.py", title="DE (proportion / non-count)"),
        st.Page("pages/analyze_freq.py", title="Ratio/composition comparison"),

        # === Specialized statistical tests ===
        st.Page("pages/permutation_test.py", title="Permutation test"),
        st.Page("pages/KStest.py", title="Distribution comparison (KS / AD)"),

        # === Downstream / specialized ===
        st.Page("pages/8_rnkgene.py", title="GSEA ranking file (.rnk)"),
        st.Page("pages/bulk_deconvolution.py", title="Bulk deconvolution (cell-type proportion)"),
        st.Page("pages/immunedeconv_compare.py", title="Immune deconvolution comparison (immunedeconv)"),

        # === LEGACY — merged into DE_count / DE_proportion (hidden by
        # commenting out during the migration period; the files themselves
        # remain in pages/)
        # st.Page("pages/6_Calc_DESeq2.py", title="DESeq2 etc"),   # → DE_count + DE_proportion
        # st.Page("pages/edgeR.py", title="edgeR"),                # → DE_count (edgeR option)
        # st.Page("pages/limma.py", title="limma"),                # → DE_count (limma-voom option)
    ],
    "Data Visualization 🌋": [
        st.Page("pages/pca.py", title="PCA"),
        st.Page("pages/pca_statistics.py", title="PCA statistics"),
        st.Page("pages/7_Volcano Plot.py", title="Volcano plot"),
        st.Page("pages/Heatmap.py", title="Heatmap"),
        st.Page("pages/Boxplot.py", title="Box_Violin plot"),
        st.Page("pages/venn_upset.py", title="Venn_Upset Plot"),
    ],
    "Pathway Analysis 🔀": [
        st.Page("pages/decoupler_app.py", title="decoupleR"),
        st.Page("pages/GSEApy.py", title="GSEApy"),
        st.Page("pages/GSEA_compare.py", title="GSEA comparison (bubble/heatmap)"),
        st.Page("pages/aPEAR.py", title="aPEAR Enrichment Network"),
        st.Page("pages/PADOG.py", title="PADOG"),
        st.Page("pages/StringDB.py", title="PPI analysis"),
        st.Page("pages/network_topology_analysis.py", title="Network Topology Analysis (NTA)"),
        st.Page("pages/database_manager.py", title="Gene set DB Manager"),
    ],
    "WGCNA 🥅": [
        st.Page("pages/PyWGCNA.py", title="WGCNA"),
        st.Page("pages/WGCNA_plot.py", title="WGCNA network plot"),
        st.Page("pages/WGCNAumap.py", title="WGCNA hub UMAP"),
        st.Page("pages/PyWGCNA_comparison.py", title="WGCNA objects comparison"),
        st.Page("pages/cluster2gmt.py", title="Generate gmt from cluster info"),
    ],
    "scRNA-seq Manipulation 📋": [
        st.Page("pages/sc_convert.py", title="Seurat → h5ad conversion"),
        st.Page("pages/dimension_reduction.py", title="Dimension reduction"),
        st.Page("pages/sc_clustering.py", title="Clustering"),
        st.Page("pages/sc_integration.py", title="Batch integration"),
        st.Page("pages/sc_subset_merge.py", title="Subset / Merge h5ad"),
        st.Page("pages/sc_cell_cycle.py", title="Cell cycle scoring"),
        st.Page("pages/edit_metadata.py", title="Edit metadata"),
        st.Page("pages/celltypist.py", title="CellTypist annotation"),
        st.Page("pages/singleR.py", title="SingleR annotation"),
    ],
    "scRNA-seq Cell Aggregation 🧩": [
        st.Page("pages/pseudobulk.py", title="Pseudobulk"),
        st.Page("pages/SEAcells.py", title="Metacells by SEACells"),
        st.Page("pages/pseudoreplicates.py", title="Random pseudo-replicates"),
    ],
    "scRNA-seq Analysis 🎡": [
        st.Page("pages/sc_visualization.py", title="Feature & Expression plots"),
        st.Page("pages/sc_markers.py", title="Marker gene analysis"),
        st.Page("pages/marker_gene_identification.py", title="Marker identification (NS-Forest/COSG/scGeneFit)"),
        st.Page("pages/pseudobulk_DEA.py", title="Pseudobulk DEA (RUV)"),
        st.Page("pages/Memento.py", title="memento DE analysis"),
        st.Page("pages/Memento2D.py", title="memento 2D analysis"),
        st.Page("pages/sccoda_analysis.py", title="scCODA compositional analysis"),
        st.Page("pages/sc_milo.py", title="Milo differential abundance"),
        st.Page("pages/sc_cinemaot.py", title="CINEMA-OT perturbation analysis"),
        st.Page("pages/geneformer_analysis.py", title="Geneformer perturbation"),
        st.Page("pages/celloracle_perturbation.py", title="CellOracle perturbation"),
        st.Page("pages/palantir.py", title="Palantir trajectory"),
        st.Page("pages/spectra.py", title="Spectra gene programs"),
    ],
    "scRNA-seq Pathway 🧬": [
        st.Page("pages/compass_analysis.py", title="COMPASS metabolic analysis"),
        st.Page("pages/compass_postprocess.py", title="COMPASS postprocess"),
        st.Page("pages/scFEA_analysis.py", title="scFEA metabolic analysis"),
        st.Page("pages/scFEA_postprocess.py", title="scFEA postprocess"),
    ],
    "SCENIC 🎭": [
        st.Page("pages/SCENICviewer.py", title="SCENIC heatmap"),
        st.Page("pages/prepare_scenic_data.py", title="Prepare regulon data for heatmap"),
        st.Page("pages/SCENICcsi.py", title="SCENIC CSI"),
        st.Page("pages/SCENIC_network2.py", title="SCENIC network analysis"),
        st.Page("pages/SCENIC_multinetwork.py", title="SCENIC multinetwork analysis"),
        st.Page("pages/differential_regulon.py", title="Differential regulon activity"),
    ],
    "RNA velocity 🚀": [
        st.Page("pages/velocyto.py", title="Velocyto (BAM → loom)"),
        st.Page("pages/velocity_filter.py", title="Data filtering"),
        st.Page("pages/velocity_analysis.py", title="scVelo analysis"),
        st.Page("pages/velocity_visualization.py", title="scVelo visualization"),
        st.Page("pages/cellrank_analysis.py", title="CellRank analysis"),
        st.Page("pages/cellrank_visualization.py", title="CellRank visualization"),
        st.Page("pages/deepvelo_analysis.py", title="DeepVelo analysis"),
        st.Page("pages/pyvia_analysis.py", title="PyVIA analysis"),
        st.Page("pages/unitvelo_analysis.py", title="UniTVelo analysis"),
        st.Page("pages/nosplicevelo_analysis.py", title="noSpliceVelo analysis"),
        st.Page("pages/regvelo_analysis.py", title="RegVelo analysis"),
        st.Page("pages/regvelo_perturbation.py", title="RegVelo perturbation"),
        st.Page("pages/pseudotime_gene_expression.py", title="Pseudotime gene expression"),
        st.Page("pages/dynamo_analysis.py", title="Dynamo analysis"),
        st.Page("pages/dynamo_visualization.py", title="Dynamo visualization"),
        st.Page("pages/dynamo_perturbation_v2.py", title="Dynamo perturbation"),
        st.Page("pages/dynamo_lap_correct.py", title="Dynamo LAP"),
        st.Page("pages/TFvelo.py", title="TFvelo analysis"),
        st.Page("pages/tfvelo_to_dynamo.py", title="TFvelo to Dynamo"),
        st.Page("pages/veloviz.py", title="VeloViz"),
    ],
    "Cell communication 💬": [
        st.Page("pages/liana_steady.py", title="LIANA LR analysis"),
        st.Page("pages/liana_comparison.py", title="LIANA comparison"),
        st.Page("pages/cellchat.py", title="CellChat"),
        st.Page("pages/cellchat_spatial_rust.py", title="CellChat spatial (Visium HD)"),
        st.Page("pages/commot_spatial_page.py", title="COMMOT (spatial signaling direction)"),
        st.Page("pages/cellchat_comparison.py", title="CellChat comparison"),
        st.Page("pages/cellchat_permutation.py", title="CellChat permutation test"),
        st.Page("pages/cellchatR2py.py", title="CellChat R qs to python"),
    ],
    "IGV 🧬": [
        st.Page("pages/genome_browser.py", title="Genome Browser (IGV)"),
    ],
    "BAM / BED operation 🔧": [
        st.Page("pages/bam-sorter.py", title="Sort BAM file"),
        st.Page("pages/bam-merge.py", title="Merge BAM files"),
        st.Page("pages/bam2bedgraph.py", title="BAM to bigWig/bedgraph"),
        st.Page("pages/bed2fa.py", title="Bed to fasta"),
    ],
    "Peak Calling 🧬": [
        st.Page("pages/peak-caller-suite.py", title="Peak Caller Suite"),
        st.Page("pages/seacr-streamlit-app.py", title="SEACR peak caller"),
        st.Page("pages/gopeaks-peak-calling-app.py", title="GoPeaks / Summit"),
        st.Page("pages/lanceotron.py", title="LanceOtron peak caller"),
        st.Page("pages/macs3-peak-calling-app.py", title="Macs3 peak caller"),
        st.Page("pages/homer-peaks.py", title="Homer peak caller"),
        st.Page("pages/omnipeak.py", title="Omnipeak peak caller"),
    ],
    "Peak QC / Filtering 🔍": [
        st.Page("pages/deeptools-heatmap.py", title="deepTools Heatmap/Profile"),
        st.Page("pages/bam-qc-dashboard.py", title="BAM QC Dashboard"),
        st.Page("pages/idr-analysis.py", title="IDR Analysis"),
        st.Page("pages/filter_blacklist.py", title="Blacklist filter"),
        st.Page("pages/bed-peak-filter.py", title="Annotate_Filter peaks"),
        st.Page("pages/peak-filter.py", title="Bed length/score filter"),
        st.Page("pages/peak_merge.py", title="Bed peak merger"),
        st.Page("pages/peak_compare.py", title="Peak comparison"),
    ],
    "Downstream Analysis 📊": [
        st.Page("pages/homer-quantification.py", title="Peak counter for histogram/heatmap"),
        st.Page("pages/genome_occupancy_heatmap.py", title="Heatmap for genome occupancy"),
        st.Page("pages/peak-counts.py", title="Peak counter for differential analysis"),
        st.Page("pages/diff_peaks.py", title="Differential binding (no replicate)"),
        st.Page("pages/diff_peaks_replicated.py", title="Differential binding (with replicates)"),
        st.Page("pages/homer-motif.py", title="Homer Motif Analysis"),
        st.Page("pages/streme.py", title="STREME Motif Analysis"),
        st.Page("pages/motif-reannotation.py", title="Motif Re-annotation (Tomtom)"),
        st.Page("pages/chipatlas-enrichment.py", title="ChIP-Atlas Enrichment (TF occupancy)"),
        st.Page("pages/motif-tf-pipeline.py", title="Motif → TF Inference Pipeline"),
        st.Page("pages/chromhmm.py", title="ChromHMM Chromatin State"),
        st.Page("pages/tobias-footprinting.py", title="TOBIAS Footprinting"),
        st.Page("pages/chromvar_analysis.py", title="chromVAR TF motif accessibility"),
        st.Page("pages/super_enhancer.py", title="Super-Enhancer (ROSE2)"),
        st.Page("pages/great_enrichment.py", title="GREAT (BED → enrichment)"),
    ],
}

# ── Important apps shown in bold in the sidebar ─────────────────────────
# Adjust simply by adding/removing paths relative to pages/
_IMPORTANT_PAGES = {
    "pages/normalization.py",
    "pages/4_Manipulate Data Table.py",
    "pages/DE_count.py",
    "pages/GSEApy.py",
    "pages/decoupler_app.py",
    "pages/pca.py",
    "pages/Heatmap.py",
    "pages/7_Volcano Plot.py",
    "pages/peak-caller-suite.py",
    "pages/diff_peaks_replicated.py",
    "pages/homer-motif.py",
    "pages/motif-tf-pipeline.py",
}

# Configure navigation
pg = st.navigation(_ALL_PAGES)

# Bold the important apps in the sidebar (target the nav link hrefs via CSS)
from urllib.parse import quote as _urlquote
_important_basenames = {p.rsplit("/", 1)[-1] for p in _IMPORTANT_PAGES}
_bold_selectors = []
for _sec_pages in _ALL_PAGES.values():
    for _p in _sec_pages:
        _ppath = str(getattr(_p, "_page", "") or "")
        _base = _ppath.replace("\\", "/").rsplit("/", 1)[-1]
        if _base in _important_basenames and _p.url_path:
            _bold_selectors.append(
                f'[data-testid="stSidebarNav"] '
                f'a[href$="/{_urlquote(_p.url_path)}"] span')
if _bold_selectors:
    st.markdown(
        "<style>" + ", ".join(_bold_selectors) +
        " { font-weight: 700 !important; }</style>",
        unsafe_allow_html=True)

# Record the current page in session_state + detect page switches
_new_page = pg.title
_prev_page = st.session_state.get("_current_page_title", _new_page)
if _new_page != _prev_page:
    # The user navigated to another app → close the AI panel automatically
    # (the sidebar width also returns to its default)
    st.session_state._ai_panel_open = False
st.session_state["_current_page_title"] = _new_page

# AI panel open/close flag (managed with a button toggle instead of an
# expander so the sidebar-width CSS can be switched based on the state)
if "_ai_panel_open" not in st.session_state:
    st.session_state._ai_panel_open = False

# Widen the sidebar only while the AI panel is open
if st.session_state._ai_panel_open:
    st.markdown("""
    <style>
    [data-testid="stSidebar"] {
        min-width: 380px !important;
        max-width: 520px !important;
    }
    </style>
    """, unsafe_allow_html=True)


# Sidebar: AI Assistant (toggle button + inline panel) + search
with st.sidebar:
    # ── AI Assistant toggle ─────────────────────────────────
    _btn_label = "🤖 Close AI Assistant" if st.session_state._ai_panel_open else "🤖 Ask AI Assistant"
    if st.button(_btn_label, key="_toggle_ai_panel", use_container_width=True,
                  help="Click to open / close the AI Assistant in the sidebar"):
        st.session_state._ai_panel_open = not st.session_state._ai_panel_open
        st.rerun()

    if st.session_state._ai_panel_open:
        import os as _os
        try:
            import anthropic as _anthropic  # noqa: F401
            _anthropic_ok = True
        except ImportError:
            _anthropic_ok = False

        if not _anthropic_ok:
            st.caption("⚠ `anthropic` package is not installed")
        else:
            try:
                from dotenv import load_dotenv as _load_dotenv
                _load_dotenv()
            except ImportError:
                pass

            _api_key = _os.getenv("ANTHROPIC_API_KEY") or st.session_state.get("_home_ai_key", "")
            _current_page = st.session_state.get("_current_page_title", "")

            if _current_page and _current_page != "Home":
                st.caption(f"📍 Current app: **{_current_page}**")

            if "_home_ai_history" not in st.session_state:
                st.session_state._home_ai_history = []

            # Show the last 4 messages (= 2 turns) inline
            for _msg in st.session_state._home_ai_history[-4:]:
                with st.chat_message(_msg["role"]):
                    st.markdown(_msg["content"])

            # Question form
            with st.form("_sidebar_ai_form", clear_on_submit=True, border=False):
                _sb_q = st.text_input(
                    "Question",
                    placeholder="e.g. How should I set this parameter?",
                    label_visibility="collapsed",
                    key="_sidebar_ai_q_input",
                )
                _sb_submit = st.form_submit_button("Ask", use_container_width=True)

            # API key unset → input field
            if _sb_submit and _sb_q and not _api_key:
                _key_in = st.text_input("Anthropic API Key", type="password", key="_sidebar_ai_key")
                if _key_in:
                    st.session_state._home_ai_key = _key_in
                    _api_key = _key_in

            # Process the question
            if _sb_submit and _sb_q and _api_key:
                _process_ai_question(_sb_q, _api_key,
                                      current_page_title=_current_page or None)

            # Clear history
            if st.session_state._home_ai_history:
                if st.button("🗑️ Clear", key="_sidebar_ai_clear", use_container_width=True):
                    st.session_state._home_ai_history = []
                    st.rerun()

    # ── App search ─────────────────────────────────────────
    _q = st.text_input("🔍 Search apps", key="_app_search",
                        placeholder="e.g. DESeq2, GSEA, peak...")
    if _q:
        _q_lower = _q.lower()
        for _sec, _pages in _ALL_PAGES.items():
            for _p in _pages:
                if _q_lower in _p.title.lower():
                    st.page_link(_p, label=f"{_p.title}", icon=":material/chevron_right:")

# Run navigation
pg.run()
