"""Immune deconvolution — batch comparison of multiple algorithms (immunedeconv).

Runs the multiple bulk RNA-seq immune deconvolution methods bundled by
immunedeconv (Sturm 2019, *Bioinformatics* / omnideconv) **all at once and
compares the results**.

Supported (human): MCPcounter / EPIC / quanTIseq / xCell / CIBERSORT(abs) /
              TIMER / ConsensusTME / ABIS / ESTIMATE
Supported (mouse): mMCPcounter / seqImmuCC / DCQ / BASE

⚠️ This is a set of **immune-centric** methods. Fibroblasts and endothelial
cells come out of some methods (xCell/MCPcounter/EPIC), but **cardiomyocytes
cannot be resolved** → if you need all cell types including cardiomyocytes,
use the scRNA-reference methods (BisqueRNA/MuSiC/DWLS/BayesPrism in
bulk_deconvolution.py) instead.

⚠️ The **output unit differs by method**:
  - **Absolute fraction** (0-1, comparable across samples and cell types):
    quanTIseq / EPIC / CIBERSORT-abs
  - **Relative fraction** (sums to 1 within a sample): CIBERSORT
  - **Score** (arbitrary units, only comparable across samples, NOT across
    cell types): MCPcounter / xCell / TIMER / ConsensusTME / ABIS / ESTIMATE /
    mMCPcounter / DCQ / BASE
"""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helper_func import set_japanese_font
set_japanese_font()   # Enable CJK text in figures (no-op if a CJK font is unavailable)

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

st.set_page_config(page_title="Immune deconvolution batch comparison (immunedeconv)", page_icon="🛡️", layout="wide")
st.title("🛡️ Immune deconvolution batch comparison (immunedeconv)")
st.caption(
    "Run several immune deconvolution methods bundled by immunedeconv in one batch and compare them."
    " human: MCPcounter / EPIC / quanTIseq / xCell / CIBERSORT / TIMER / ConsensusTME / ABIS / ESTIMATE."
    " mouse: mMCPcounter / seqImmuCC / DCQ / BASE."
)

# ─── Method metadata (species / output type / label) ─────────────────
# output_type: "fraction" = fraction (stacked bar possible), "score" = arbitrary-unit score
_METHODS = {
    "human": [
        ("quantiseq",     "quanTIseq",       "fraction", "Absolute fractions of 10 immune cell types (includes uncharacterized). Requires TPM."),
        ("epic",          "EPIC",            "fraction", "Absolute fractions + uncharacterized. Also estimates CAF/endothelial. TPM recommended."),
        ("cibersort_abs", "CIBERSORT-abs",   "fraction", "LM22-based absolute score (requires CIBERSORT.R + LM22.txt)."),
        ("cibersort",     "CIBERSORT",       "fraction", "LM22-based relative fractions (sum=1; requires CIBERSORT.R + LM22.txt)."),
        ("mcp_counter",   "MCPcounter",      "score",    "Marker-based abundance score. T/CD8/NK/B/mono/DC/neut/endo/fibro."),
        ("xcell",         "xCell",           "score",    "Enrichment score for 64 cell types (immune + stromal)."),
        ("timer",         "TIMER",           "score",    "Immune score that requires a cancer-type specification (6 cell types)."),
        ("consensus_tme", "ConsensusTME",    "score",    "Consensus immune score that uses a cancer-type specification."),
        ("abis",          "ABIS",            "fraction", "Absolute fractions from an RNA-seq immune signature."),
        ("estimate",      "ESTIMATE",        "score",    "ImmuneScore / StromalScore / tumor purity."),
    ],
    "mouse": [
        ("mmcp_counter",  "mMCPcounter",     "score",    "Mouse marker-based abundance score."),
        ("seqimmucc",     "seqImmuCC",       "fraction", "Mouse SVR-based fractions."),
        ("dcq",           "DCQ",             "score",    "Mouse Digital Cell Quantifier score."),
        ("base",          "BASE",            "score",    "Mouse BASE score."),
    ],
}
# Methods that require a cancer-type indication (TCGA cancer type abbreviation)
_NEEDS_INDICATION = ("timer", "consensus_tme")
# CIBERSORT (requires user-supplied files)
_NEEDS_CIBERSORT_FILES = ("cibersort", "cibersort_abs")


with st.expander("ℹ️ How this app relates to bulk_deconvolution.py / notes on output types", expanded=False):
    st.markdown("""
### What this app (immunedeconv batch comparison) is for
- An app for viewing the **immune microenvironment** as a **consensus across multiple
  methods**. Use it when you want to cross-validate immune cell estimates with
  several algorithms.
- **No reference needed** (each method uses its own built-in signature). The only
  input is the expression matrix.

### ⚠️ Cardiomyocytes cannot be resolved
- immunedeconv's methods are **immune-centric**. Fibroblasts and endothelial cells
  come out of some methods (xCell / MCPcounter / EPIC), but **parenchymal cell
  types such as cardiomyocytes or epithelial cells cannot be estimated**.
- If you need **all cell types — immune + cardiomyocyte + fibroblast, etc.** →
  use the **scRNA-reference methods** in `bulk_deconvolution.py`
  (BisqueRNA / MuSiC / DWLS / BayesPrism). This app is not meant to
  **replace** that workflow, but to **complement it by hardening the immune side
  with multiple methods**.

### ⚠️ Output units differ by method (read this before comparing)
| Output type | Methods | Interpretation |
|---|---|---|
| **Absolute fraction** (0-1) | quanTIseq / EPIC / CIBERSORT-abs / ABIS | Comparable **both** across samples **and** across cell types. The total may be less than 1 (uncharacterized) |
| **Relative fraction** (sum=1) | CIBERSORT | Composition within a sample. Not comparable in absolute terms across samples |
| **Score** (arbitrary units) | MCPcounter / xCell / TIMER / ConsensusTME / ESTIMATE / mMCPcounter / DCQ / BASE | Only comparable **across samples for the same cell type**. **Not comparable across cell types** |

→ The basic way to compare methods is to check whether "**the same cell type moves
  in the same direction across samples**." Do not expect absolute values to
  agree (units differ). Use correlation (Spearman) to assess directional
  agreement.

### Licensing
- quanTIseq / EPIC / MCPcounter / xCell / ABIS / ConsensusTME / ESTIMATE / TIMER,
  as well as the mouse methods, are **open**.
- **CIBERSORT / CIBERSORT-abs** are Stanford-licensed and **cannot be bundled** →
  obtain `CIBERSORT.R` and `LM22.txt` yourself; they are only enabled once you
  specify their paths in the fields below.
""")


# ─── 1. Input ─────────────────────────────────────────────────
st.markdown("### 1. Input expression matrix")

with st.expander("📄 Input file format (please read)", expanded=False):
    st.markdown("""
### Format
- **File**: TSV / CSV / Excel (.xlsx/.xls). The first sheet is used.
- **Rows = genes, columns = samples**. The top-left cell (row-name header) may
  be left blank.
- **Row names = gene symbol**:
  - human → **HGNC symbol** (e.g. `CD8A`, `MS4A1`, `NKG7`)
  - mouse → **MGI symbol** (e.g. `Cd8a`, `Ms4a1`, `Nkg7`)
  - ❌ **Ensembl ID / Entrez ID are not supported** — the signature genes
    won't match and the run will fail. Convert to symbols first (use metis's
    *Update Gene Symbol* / *Ensembl2Symbol* tools).
- **Values = linear TPM (not log-transformed)** is recommended:
  - ✅ **TPM** (transcripts per million, gene-length-normalized linear values).
    quanTIseq / EPIC / CIBERSORT calibrate absolute fractions **assuming TPM**.
  - ❌ **raw counts are not supported** — gene-length bias distorts the
    fractions (if you only have counts, convert to TPM first).
  - ❌ **log-transformed values (log2(TPM+1) / VST / rlog) are not supported** —
    convert back to non-log (e.g. `2^x - 1`).
  - ⚠️ This is the **opposite** of `Bulk deconvolution`'s BisqueRNA/MuSiC/DWLS/
    BayesPrism (which **require raw counts**). immunedeconv requires **TPM**.

### Example layout (TSV, tab-separated)
```
gene    Sample_A    Sample_B    Sample_C
CD8A    12.3        4.1         30.7
MS4A1   0.0         55.2        1.4
NKG7    8.9         2.0         41.1
...
```
- Column names = sample names (used as-is for the result column headers).
- Missing values can be left blank (rows that can't be numeric are excluded
  automatically).
- After upload, **species / gene ID type are auto-detected**, and the value
  range is used to **automatically flag possible log/counts data** (check the
  diagnostic message below).
""")

expr_file = st.file_uploader(
    "Expression matrix (gene symbol × sample, TSV/CSV/Excel)",
    type=["tsv", "csv", "txt", "xlsx", "xls"],
    help=(
        "Rows = gene **symbol** (HGNC / mouse symbol), columns = sample."
        " immunedeconv recommends **linear TPM** (quanTIseq / EPIC assume TPM)."
        " Ensembl IDs will fail to match common genes, so convert to symbols first."
    ),
)
if expr_file is None:
    st.info("Please upload an expression matrix.")
    st.stop()


@st.cache_data
def _read_expr(fname: str, raw: bytes) -> pd.DataFrame:
    bio = io.BytesIO(raw)
    if fname.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(bio, index_col=0)
    else:
        try:
            df = pd.read_csv(bio, sep="\t", index_col=0)
            if df.shape[1] == 0:
                raise ValueError
        except Exception:
            bio.seek(0)
            df = pd.read_csv(bio, index_col=0)
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")


try:
    expr_df = _read_expr(expr_file.name, expr_file.getvalue())
except Exception as e:
    st.error(f"Failed to load file: {e}")
    st.stop()

st.success(f"✅ {expr_df.shape[0]:,} genes × {expr_df.shape[1]} samples")
with st.expander("preview", expanded=False):
    st.dataframe(expr_df.head(10), width='stretch')

# Scale diagnostic (TPM is recommended, so warn about log/counts data)
_vals = expr_df.values
_pos = _vals[_vals > 0]
if _pos.size:
    _max = float(_vals.max())
    _is_int = bool(np.all(np.equal(np.mod(_pos[:5000], 1), 0)))
    if _max < 30 and not _is_int:
        st.warning(
            "⚠️ The value range is small, suggesting **log scale** data. immunedeconv expects"
            " **linear (TPM)** values. If this is log-transformed, convert back to linear"
            " (e.g. `2^x - 1`)."
        )
    elif _is_int:
        st.warning(
            "⚠️ Values are integers, suggesting **raw counts**. quanTIseq / EPIC assume"
            " **TPM**. Using counts as-is will distort fractions due to gene-length bias."
            " TPM is recommended."
        )


# ─── Auto species detection ────────────────────────────────────────
from helper_func import guess_species_from_genes as _guess_species_from_genes
_gsp, _gid, _reason = _guess_species_from_genes(expr_df.index.tolist())
st.info(f"🔍 Auto-detected: **species = {_gsp or 'unknown'}**, **ID type = {_gid}** ({_reason})")
if _gid == "ENSEMBL":
    st.warning("⚠️ Ensembl IDs detected. immunedeconv requires **gene symbols** — please convert.")


# ─── 2. Species + method selection ───────────────────────────────────
st.markdown("### 2. Species + method selection")
species = st.selectbox(
    "Species", ["human", "mouse"],
    index=0 if (_gsp or "human") == "human" else 1,
    help="Defaults to the auto-detected result.",
)
_ms = _METHODS[species]
_label_by_key = {k: lbl for k, lbl, _t, _h in _ms}
_type_by_key = {k: t for k, _l, t, _h in _ms}

# default = open methods only (CIBERSORT excluded; TIMER excluded since it needs an indication)
_default_keys = [k for k, _l, _t, _h in _ms if k not in _NEEDS_CIBERSORT_FILES and k not in _NEEDS_INDICATION]
_options = [k for k, *_ in _ms]
selected = st.multiselect(
    "Methods to run (multiple selection)",
    _options,
    default=_default_keys,
    format_func=lambda k: f"{_label_by_key[k]}  ·  {_type_by_key[k]}",
    help="Select several to run them all at once and compare results side by side."
         " CIBERSORT/TIMER need the additional settings below.",
)
with st.expander("Description of each method", expanded=False):
    for k, lbl, t, h in _ms:
        st.markdown(f"- **{lbl}** ({t}): {h}")

# ── TIMER / ConsensusTME: cancer-type indication ──
indication = None
if any(k in _NEEDS_INDICATION for k in selected):
    st.markdown("##### For TIMER / ConsensusTME: cancer type (TCGA abbreviation)")
    indication = st.text_input(
        "Cancer type (shared across all samples, e.g. LUAD / BRCA / SKCM / COAD)",
        value="LUAD",
        help=(
            "TIMER / ConsensusTME correct per tumor type, so a TCGA cancer-type"
            " abbreviation is required. This value is applied assuming all samples"
            " are the same type. Not appropriate for non-tumor samples."
        ),
    ).strip().upper()

# ── CIBERSORT: user-supplied files ──
cibersort_bin = None
cibersort_mat = None
if any(k in _NEEDS_CIBERSORT_FILES for k in selected):
    st.markdown("##### For CIBERSORT: user-supplied files (Stanford license, not bundled)")
    st.caption(
        "Specify the **server-side paths** to `CIBERSORT.R` and `LM22.txt` obtained by"
        " registering at https://cibersort.stanford.edu/. If left unspecified, CIBERSORT"
        " methods will be skipped."
    )
    _c1, _c2 = st.columns(2)
    with _c1:
        cibersort_bin = st.text_input("Path to CIBERSORT.R", value="", placeholder="/path/to/CIBERSORT.R").strip()
    with _c2:
        cibersort_mat = st.text_input("Path to LM22.txt", value="", placeholder="/path/to/LM22.txt").strip()


# ─── 3. Run ──────────────────────────────────────────────────
run = st.button("🚀 Run all methods", width='stretch', type="primary")

if run:
    if not selected:
        st.error("Please select at least one method.")
        st.stop()

    tmp_expr = f"/tmp/_immdeconv_expr_{os.getpid()}.tsv"
    expr_df.to_csv(tmp_expr, sep="\t")

    # Prepare R session (load matrix + configure CIBERSORT)
    ro.r.assign("expr_file", tmp_expr)
    ro.r('''
    suppressMessages(library(immunedeconv))
    expr_mat <- as.matrix(read.table(expr_file, sep="\t", header=TRUE, row.names=1,
                                     check.names=FALSE, quote="", comment.char=""))
    ''')
    cibersort_ready = False
    if any(k in _NEEDS_CIBERSORT_FILES for k in selected):
        if cibersort_bin and cibersort_mat and os.path.isfile(cibersort_bin) and os.path.isfile(cibersort_mat):
            ro.r.assign("cs_bin", cibersort_bin)
            ro.r.assign("cs_mat", cibersort_mat)
            try:
                ro.r('set_cibersort_binary(cs_bin); set_cibersort_mat(cs_mat)')
                cibersort_ready = True
            except Exception as e:
                st.warning(f"Failed to configure CIBERSORT ({e}) — CIBERSORT methods will be skipped.")
        else:
            st.warning("CIBERSORT.R / LM22.txt paths are unspecified or do not exist — CIBERSORT methods will be skipped.")

    results = {}   # key -> cell_type × sample DataFrame
    errors = {}
    prog = st.progress(0.0, text="Running…")
    _run_list = [k for k in selected
                 if not (k in _NEEDS_CIBERSORT_FILES and not cibersort_ready)]
    for i, k in enumerate(_run_list):
        lbl = _label_by_key[k]
        prog.progress((i) / max(1, len(_run_list)), text=f"Running {lbl}…")
        try:
            ro.r.assign("mth", k)
            if species == "mouse":
                ro.r('res_tb <- deconvolute_mouse(expr_mat, mth)')
            elif k in _NEEDS_INDICATION:
                ro.r.assign("indic", indication or "LUAD")
                ro.r('res_tb <- deconvolute(expr_mat, mth, indications=rep(indic, ncol(expr_mat)))')
            else:
                ro.r('res_tb <- deconvolute(expr_mat, mth)')
            # tibble (cell_type + samples) → data.frame, set cell_type as index
            with localconverter(ro.default_converter + pandas2ri.converter):
                df = ro.conversion.rpy2py(ro.r('as.data.frame(res_tb)'))
            df = df.set_index(df.columns[0])
            df.index.name = "cell_type"
            df = df.apply(pd.to_numeric, errors="coerce")
            results[k] = df
        except Exception as e:
            errors[k] = f"{type(e).__name__}: {e}"
    prog.progress(1.0, text="Done")

    st.session_state["immdeconv"] = {
        "results": results, "errors": errors, "species": species,
        "type_by_key": _type_by_key, "label_by_key": _label_by_key,
        "samples": list(expr_df.columns),
    }

# ─── Restore results ─────────────────────────────────────────────────
if "immdeconv" not in st.session_state:
    st.stop()
_R = st.session_state["immdeconv"]
results = _R["results"]
errors = _R["errors"]
_type_by_key = _R["type_by_key"]
_label_by_key = _R["label_by_key"]
_samples = _R["samples"]

if errors:
    with st.expander(f"⚠️ Methods that failed ({len(errors)})", expanded=False):
        for k, msg in errors.items():
            st.markdown(f"- **{_label_by_key.get(k,k)}**: `{msg}`")

if not results:
    st.error("No methods succeeded. Please check the errors above.")
    st.stop()

st.markdown(f"### 3. Results — {len(results)} method(s) succeeded")

# ─── 3a. Table + heatmap per method ─────────────────────────────
tabs = st.tabs([f"{_label_by_key.get(k,k)}" for k in results])
for tab, (k, df) in zip(tabs, results.items()):
    with tab:
        t = _type_by_key.get(k, "score")
        st.caption(f"Output type: **{t}** ({'fraction 0-1' if t=='fraction' else 'arbitrary-unit score'})")
        st.dataframe(df.round(4), width='stretch', height=min(460, 40 + 28 * len(df)))
        # heatmap
        fig, ax = plt.subplots(figsize=(max(5, 0.5 * df.shape[1]), max(3, 0.35 * df.shape[0])))
        import seaborn as sns
        sns.heatmap(df, cmap="viridis", ax=ax, cbar_kws={"label": t})
        ax.set_title(f"{_label_by_key.get(k,k)}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        # Also show a stacked bar for fraction-type methods
        if t == "fraction":
            fig2, ax2 = plt.subplots(figsize=(max(6, 0.5 * df.shape[1]), 5))
            df.T.plot(kind="bar", stacked=True, ax=ax2, colormap="tab20", width=0.85)
            ax2.set_ylabel("fraction"); ax2.set_xlabel("sample")
            ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)


# ─── 4. Cross-method comparison ───────────────────────────────────────────
st.markdown("---")
st.markdown("### 4. Cross-method comparison")
st.caption(
    "Compares methods side by side for cell types that share the same name. Since **units differ**,"
    " look at whether values **move in the same direction across samples (Spearman correlation)**"
    " rather than expecting absolute agreement."
)

sel_sample = st.selectbox("Sample to compare", _samples, index=0)

# Table of cell_type (shared name) × method (for the selected sample)
_cmp = {}
for k, df in results.items():
    if sel_sample in df.columns:
        _cmp[_label_by_key.get(k, k)] = df[sel_sample]
cmp_df = pd.DataFrame(_cmp).sort_index()
cmp_df.index.name = "cell_type"

_shared = [ct for ct in cmp_df.index if cmp_df.loc[ct].notna().sum() >= 2]
st.markdown(f"#### 4a. cell type × method (sample: `{sel_sample}`)")
st.caption(
    f"Blank = that method does not output a cell type with that name (naming and granularity"
    f" differ by method). Cell type names shared by 2+ methods: **{len(_shared)}**."
    " xCell/ESTIMATE etc. often use their own naming, which frequently does not match other"
    " methods directly."
)
st.dataframe(cmp_df.round(4), width='stretch', height=min(600, 40 + 26 * len(cmp_df)))

# ── Cross-sample Spearman correlation (per method pair, over shared cell types) ──
st.markdown("#### 4b. Agreement between methods (mean Spearman across all samples, shared cell types)")
st.caption(
    "For each method pair, Spearman correlation is computed over the value vector of shared"
    " cell type × all samples, to assess how well the estimated pattern across samples agrees."
)
_keys = list(results.keys())
_labels = [_label_by_key.get(k, k) for k in _keys]
corr_mat = pd.DataFrame(np.nan, index=_labels, columns=_labels)
for a in range(len(_keys)):
    for b in range(len(_keys)):
        da, db = results[_keys[a]], results[_keys[b]]
        common_ct = da.index.intersection(db.index)
        common_s = da.columns.intersection(db.columns)
        if len(common_ct) >= 2 and len(common_s) >= 1:
            va = da.loc[common_ct, common_s].values.ravel()
            vb = db.loc[common_ct, common_s].values.ravel()
            m = np.isfinite(va) & np.isfinite(vb)
            if m.sum() >= 3 and np.std(va[m]) > 0 and np.std(vb[m]) > 0:
                from scipy.stats import spearmanr
                corr_mat.iloc[a, b] = spearmanr(va[m], vb[m]).correlation
if corr_mat.notna().sum().sum() > len(_labels):   # off-diagonal values exist
    fig3, ax3 = plt.subplots(figsize=(max(4, 0.6 * len(_labels)), max(3, 0.6 * len(_labels))))
    import seaborn as sns
    sns.heatmap(corr_mat.astype(float), annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=-1, vmax=1, ax=ax3, cbar_kws={"label": "Spearman r"})
    ax3.set_title("Spearman correlation between methods (shared cell types)")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)
else:
    st.info("Too few method pairs share cell type names — could not compute correlation.")


# ─── 5. Download ─────────────────────────────────────────────────
st.markdown("### 5. Download")


@st.cache_data
def _make_zip(_results_tsv: dict, cmp_tsv: bytes, params: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, tsv in _results_tsv.items():
            z.writestr(f"{k}.tsv", tsv)
        z.writestr("method_comparison_selected_sample.tsv", cmp_tsv)
        z.writestr("parameters.txt", params)
    return buf.getvalue()


_results_tsv = {k: df.to_csv(sep="\t").encode("utf-8") for k, df in results.items()}
params = "\n".join([
    f"tool: immunedeconv",
    f"species: {_R['species']}",
    f"methods run: {', '.join(_label_by_key.get(k,k) for k in results)}",
    f"methods failed: {', '.join(_label_by_key.get(k,k) for k in errors) or 'none'}",
    f"n genes: {expr_df.shape[0]}",
    f"n samples: {expr_df.shape[1]}",
])
st.download_button(
    "📦 ZIP of all-method TSVs + comparison table",
    data=_make_zip(_results_tsv, cmp_df.to_csv(sep="\t").encode("utf-8"), params),
    file_name="immunedeconv_all_methods.zip",
    mime="application/zip",
    width='stretch',
)
