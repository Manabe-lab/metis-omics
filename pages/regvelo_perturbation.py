"""
RegVelo in silico Perturbation
TF knock-out (KO) analysis on a trained RegVelo model (theislab/regvelo).

Workflow:
  1. Upload a model bundle (.zip with model.pt + adata.h5ad) produced by the
     **RegVelo analysis** app (with "Save trained model" enabled).
  2. Discover CellRank macrostates -> valid terminal states + regulator TFs.
  3. Run either:
       - TF screening (rank TFs by KO effect on fate probabilities), or
       - Single-TF KO effect (per-cell change in fate probability).

Runs RegVelo in a separate conda environment via subprocess.
"""

import streamlit as st
import scanpy as sc
import os
import json
import zipfile
import subprocess
import tempfile
from pathlib import Path
from helper_func import (server_file_tree_browser, ServerUploadedFile,
                         SCALA_PF_ROOT)

st.set_page_config(page_title="RegVelo Perturbation", page_icon="🧪", layout="wide")
st.title("🧪 RegVelo in silico Perturbation")

st.warning("""
**⚠️ Important: this app uses a model bundle (.zip: model.pt + adata.h5ad)
obtained by enabling "Save trained model" in the RegVelo analysis app.**
""")

st.markdown("""
In silico transcription-factor **knock-out (KO)** analysis with a trained RegVelo
model: by editing the gene regulatory network in the model and re-simulating the
vector field, RegVelo predicts how each TF's loss changes **cell-fate
probabilities** (via CellRank) — revealing putative lineage driver TFs.

**Reference**: [Wang et al. (2024) RegVelo, bioRxiv](https://doi.org/10.1101/2024.12.11.627935)

### Workflow
```
RegVelo analysis (save model) → this app: discover macrostates → TF screening / single-TF KO
```
""")

with st.sidebar:
    st.header("Environment Settings")
    default_regvelo_python = str(Path.home() / "anaconda3" / "envs" / "regvelo_env" / "bin" / "python")
    regvelo_python = st.text_input("RegVelo Python path", value=default_regvelo_python)
    if os.path.exists(regvelo_python):
        st.success("Python path exists")
    else:
        st.warning("Python path not found (see RegVelo analysis app for setup)")

    st.markdown("---")
    st.header("About")
    st.markdown("""
    Uses `regvelo.tl.TFScanning_func` (screening) and
    `in_silico_block_simulation` + `perturbation_effect` (per-cell),
    with CellRank fate probabilities before vs after KO.
    """)

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pert_script = os.path.join(script_dir, "scripts", "run_regvelo_perturbation.py")
if not os.path.exists(pert_script):
    st.error(f"Perturbation script not found: {pert_script}")
    st.stop()


def run_subprocess(cmd, log_title="Log"):
    """Run a subprocess, stream output to an expander, return returncode."""
    log_lines = []
    with st.expander(log_title, expanded=True):
        ph = st.empty()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in iter(proc.stdout.readline, ""):
            s = line.rstrip()
            # skip noisy progress-bar lines
            if "it/s]" in s or "cell/s]" in s or s.strip() == "":
                continue
            log_lines.append(s)
            ph.code("\n".join(log_lines[-40:]))
        proc.wait()
    return proc.returncode


# ---------------------------------------------------------------------------
# Step 1: Upload model bundle
# ---------------------------------------------------------------------------
st.header("Step 1: Upload Model Bundle")
bundle = st.file_uploader("Model bundle (.zip: model.pt + adata.h5ad)", type=["zip"])

if bundle is None:
    _server_zip = server_file_tree_browser(
        label="Or select a model bundle (.zip) from the server (SCALA Personal Folders)",
        root_dir=SCALA_PF_ROOT, file_extensions=(".zip",),
        key_prefix="rgvp_zip", multiple=False)
    if _server_zip:
        bundle = ServerUploadedFile(_server_zip)
        # UploadedFile-compatible file_id (used for the downstream cache key)
        bundle.file_id = f"server:{_server_zip}:{os.path.getmtime(_server_zip)}"

if bundle is None:
    st.info("Please upload the .zip obtained from \"Download model bundle\" in the RegVelo analysis app.")
    st.stop()

# Persist the bundle to a stable temp dir across reruns (keyed by file id)
if ("pert_bundle_id" not in st.session_state or
        st.session_state.pert_bundle_id != bundle.file_id):
    work = tempfile.mkdtemp(prefix="regvelo_pert_")
    zpath = os.path.join(work, "bundle.zip")
    with open(zpath, "wb") as f:
        f.write(bundle.getvalue())
    model_dir = os.path.join(work, "model")
    os.makedirs(model_dir, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(model_dir)
    st.session_state.pert_bundle_id = bundle.file_id
    st.session_state.pert_work = work
    st.session_state.pert_model_dir = model_dir
    st.session_state.pop("pert_discovery", None)

work = st.session_state.pert_work
model_dir = st.session_state.pert_model_dir
adata_path = os.path.join(model_dir, "adata.h5ad")

if not (os.path.exists(os.path.join(model_dir, "model.pt")) and os.path.exists(adata_path)):
    st.error("Bundle must contain model.pt and adata.h5ad.")
    st.stop()

adata = sc.read_h5ad(adata_path)
st.success(f"Loaded model adata: {adata.n_obs} cells × {adata.n_vars} genes")

cat_cols = [c for c in adata.obs.columns
            if adata.obs[c].dtype.name == "category" or adata.obs[c].dtype == object]
if not cat_cols:
    st.error("No categorical obs columns found for cluster labels.")
    st.stop()

# ---------------------------------------------------------------------------
# Step 2: Discover macrostates
# ---------------------------------------------------------------------------
st.header("Step 2: Discover Macrostates")
col1, col2 = st.columns(2)
with col1:
    priority = ["clusters", "celltype", "cell_type", "leiden", "louvain"]
    default_idx = next((cat_cols.index(p) for p in priority if p in cat_cols), 0)
    cluster_label = st.selectbox("Cluster / cell-type column", cat_cols, index=default_idx)
with col2:
    n_states = st.number_input("Number of macrostates (n_states)", value=8,
                               min_value=2, max_value=30)

if st.button("Discover macrostates"):
    if not os.path.exists(regvelo_python):
        st.error("RegVelo Python not found. Set the path in the sidebar.")
        st.stop()
    disc_out = os.path.join(work, "discover.json")
    cmd = [regvelo_python, pert_script, "discover",
           "--adata", adata_path, "--cluster-label", cluster_label,
           "--n-states", str(n_states), "--out", disc_out]
    rc = run_subprocess(cmd, "Discovery log")
    if rc != 0 or not os.path.exists(disc_out):
        st.error("Discovery failed — check the log.")
    else:
        with open(disc_out) as f:
            st.session_state.pert_discovery = json.load(f)
        st.session_state.pert_cluster_label = cluster_label
        st.session_state.pert_n_states = int(n_states)

disc = st.session_state.get("pert_discovery")
if not disc:
    st.info("Please run \"Discover macrostates\".")
    st.stop()

st.success(f"Macrostates: {disc['macrostates']}")
st.caption(f"{len(disc['regulators'])} regulator TFs available for knock-out.")

# ---------------------------------------------------------------------------
# Step 3: Perturbation
# ---------------------------------------------------------------------------
st.header("Step 3: Perturbation")
mode = st.radio("Mode", ["TF screening (rank drivers)", "Single-TF KO effect (per-cell)"],
                help="Screening ranks many TFs by KO effect on fate probabilities. "
                     "Single-TF KO maps the per-cell change in fate probability.")

terminal_states = st.multiselect(
    "Terminal states (from macrostates)", disc["macrostates"],
    default=[m for m in disc["macrostates"] if "_" not in m][:4] or disc["macrostates"][:2],
    help="Lineage endpoints to evaluate. Must be macrostate names from Step 2."
)
method = st.selectbox("KO scoring method", ["likelihood", "t-statistics"], index=0)

cluster_label = st.session_state.pert_cluster_label
n_states = st.session_state.pert_n_states
regulators = disc["regulators"]

if mode.startswith("TF screening"):
    ko_default = regulators[:min(20, len(regulators))]
    use_all = st.checkbox(f"Screen ALL {len(regulators)} regulators "
                          "(slow)", value=False)
    ko_list = regulators if use_all else st.multiselect(
        "TFs to knock out", regulators, default=ko_default)
    run_label = "Run TF screening"
else:
    ko_list = [st.selectbox("TF to knock out", regulators)]
    run_label = "Run single-TF KO effect"

if st.button(run_label, type="primary"):
    if not terminal_states:
        st.error("Select at least one terminal state.")
        st.stop()
    if not ko_list:
        st.error("Select at least one TF.")
        st.stop()

    if mode.startswith("TF screening"):
        out = os.path.join(work, "screen.csv")
        cmd = [regvelo_python, pert_script, "screen",
               "--model-dir", model_dir, "--adata", adata_path,
               "--cluster-label", cluster_label, "--n-states", str(n_states),
               "--terminal-states", *terminal_states,
               "--ko-list", *ko_list, "--method", method, "--out", out]
        rc = run_subprocess(cmd, "Screening log")
        if rc == 0 and os.path.exists(out):
            import pandas as pd
            df = pd.read_csv(out)
            st.success("Screening complete!")
            st.subheader("Driver ranking (KO effect on fate probability)")
            st.caption("Negative coefficient = KO depletes that lineage "
                       "→ candidate driver. Positive = KO enriches it.")
            for state in terminal_states:
                sub = df[df["terminal_state"] == state].sort_values("coefficient")
                if sub.empty:
                    continue
                st.markdown(f"**{state}**")
                st.dataframe(sub[["TF", "coefficient", "FDR_pvalue"]]
                             .reset_index(drop=True), use_container_width=True)
            st.download_button("Download screening CSV", df.to_csv(index=False),
                               "regvelo_tf_screening.csv", "text/csv")
        else:
            st.error("Screening failed — check the log. (Screening needs a "
                     "well-trained model; CellRank may fail to find macrostates "
                     "after KO on under-trained models.)")
    else:
        out = os.path.join(work, "effect.h5ad")
        cmd = [regvelo_python, pert_script, "effect",
               "--model-dir", model_dir, "--adata", adata_path,
               "--cluster-label", cluster_label, "--n-states", str(n_states),
               "--terminal-states", *terminal_states,
               "--ko-list", *ko_list, "--out", out]
        rc = run_subprocess(cmd, "KO effect log")
        if rc == 0 and os.path.exists(out):
            res = sc.read_h5ad(out)
            eff_cols = [c for c in res.obs.columns if c.startswith("perturbation effect on")]
            st.success(f"KO of {ko_list[0]} complete!")
            st.subheader("Per-cell perturbation effect (summary)")
            import pandas as pd
            summ = pd.DataFrame({
                "terminal_state": [c.replace("perturbation effect on ", "") for c in eff_cols],
                "mean_effect": [float(res.obs[c].mean()) for c in eff_cols],
                "cells_decreased": [int((res.obs[c] < 0).sum()) for c in eff_cols],
                "cells_increased": [int((res.obs[c] > 0).sum()) for c in eff_cols],
            })
            st.dataframe(summ, use_container_width=True)
            st.caption("Negative mean = KO globally decreases fate probability "
                       "toward that lineage.")
            with open(out, "rb") as f:
                st.download_button("Download adata with per-cell effects (.h5ad)",
                                   f.read(), "regvelo_perturbation_effect.h5ad",
                                   "application/octet-stream")
            st.info("Visualize `obs['perturbation effect on <state>']` on your "
                    "embedding in the scVelo visualization app.")
        else:
            st.error("KO effect failed — check the log.")

st.markdown("---")
st.caption("RegVelo perturbation runs in a separate conda environment via subprocess.")
