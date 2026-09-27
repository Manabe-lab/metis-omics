"""
Motif Re-annotation (Tomtom) — re-identifying de novo motifs

Matches HOMER/STREME de novo motifs against JASPAR 2026 / HOCOMOCO v14 /
CisBP 3.1 (Codebook 2026 release) and returns a q-value-ranked list of
candidate TFs instead of a single "best match".
"""

import os
import sys
import io
import time
import zipfile

import pandas as pd
import streamlit as st

_STREAMLIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _STREAMLIT_DIR)

from helper_func import server_file_tree_browser
from motif_lib.tomtom import available_target_dbs, reannotate

TEMP_DIR = os.path.join(_STREAMLIT_DIR, "temp", "motif_reannotation")
os.makedirs(TEMP_DIR, exist_ok=True)

st.title("Motif Re-annotation (Tomtom)")
st.markdown(
    "Matches **de novo motifs** from HOMER / STREME against up-to-date motif "
    "databases (JASPAR 2026 / HOCOMOCO v14 / CisBP 3.1 = Codebook 2026 "
    "release) via Tomtom and returns a q-value-ranked list of candidate "
    "TFs.\n\n"
    "TFs in the same family have very similar PWMs, so **sequence alone can "
    "never uniquely determine the bound TF**. The output here is a "
    "\"candidate list of TFs/families that could recognize this motif\". "
    "Interpret it together with actual binding evidence from ChIP-Atlas "
    "Enrichment / TOBIAS footprinting."
)

# --- Input ---
st.markdown("#### Input: de novo motifs")
input_source = None
input_label = ""

uploaded = st.file_uploader(
    "Upload HOMER results ZIP / .motif file / STREME .txt (MEME format)",
    type=["zip", "motif", "txt", "meme"], key="mr_upload")

if uploaded:
    updir = os.path.join(TEMP_DIR, f"upload_{int(time.time())}")
    os.makedirs(updir, exist_ok=True)
    if uploaded.name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(uploaded.getvalue())) as zf:
            zf.extractall(updir)
        # Look for homerResults/
        cand = None
        for root, dirs, files in os.walk(updir):
            if os.path.basename(root) == "homerResults":
                cand = root
                break
            if "homerResults" in dirs:
                cand = os.path.join(root, "homerResults")
                break
        if cand:
            input_source = cand
            input_label = f"{uploaded.name} → homerResults/"
        else:
            st.error("homerResults/ not found in the ZIP.")
    else:
        fp = os.path.join(updir, uploaded.name)
        with open(fp, "wb") as f:
            f.write(uploaded.getvalue())
        input_source = fp
        input_label = uploaded.name
else:
    server_path = server_file_tree_browser(
        label="Or select from server (.motif / streme.txt / homer_motif ZIP)",
        file_extensions=(".motif", ".txt", ".meme", ".zip"),
        key_prefix="mr_server", multiple=False)
    if server_path:
        if server_path.endswith(".zip"):
            updir = os.path.join(TEMP_DIR, f"unzip_{int(time.time())}")
            os.makedirs(updir, exist_ok=True)
            with zipfile.ZipFile(server_path) as zf:
                zf.extractall(updir)
            for root, dirs, files in os.walk(updir):
                if os.path.basename(root) == "homerResults":
                    input_source = root
                    break
                if "homerResults" in dirs:
                    input_source = os.path.join(root, "homerResults")
                    break
            input_label = os.path.basename(server_path)
            if not input_source:
                st.error("homerResults/ not found in the ZIP.")
        else:
            input_source = server_path
            input_label = os.path.basename(server_path)

manual_dir = st.text_input(
    "Or path to a homerResults/ directory on server",
    value="", key="mr_dir",
    help="Absolute path to the homerResults directory produced by HOMER")
if manual_dir and os.path.isdir(manual_dir):
    input_source = manual_dir
    input_label = manual_dir

if input_source:
    st.success(f"Input: {input_label}")

st.markdown("---")

# --- Options ---
col1, col2 = st.columns(2)
with col1:
    species = st.selectbox("Species", ["mouse", "human"], key="mr_species")
with col2:
    thresh = st.number_input("Tomtom q-value threshold", min_value=0.01,
                             max_value=1.0, value=0.5, step=0.05,
                             key="mr_thresh",
                             help="Only matches at or below this threshold "
                                  "are reported (you can filter further at "
                                  "display time)")

all_dbs = available_target_dbs(species)
if not all_dbs:
    st.error("No MEME motif databases found. Run "
             "`python3 -m motif_lib.build_meme_dbs`.")
sel_dbs = st.multiselect("Target databases", list(all_dbs.keys()),
                         default=list(all_dbs.keys()), key="mr_dbs")

if species == "mouse":
    st.caption("Note: the CisBP 3.1 Codebook 2026 motifs are derived from "
               "human TFs. They should transfer to mouse for TFs with a "
               "highly conserved DNA-binding domain, but this is not "
               "guaranteed for every TF.")

# --- Run ---
if st.button("Run Tomtom", type="primary", key="mr_run",
             disabled=not (input_source and sel_dbs)):
    out_dir = os.path.join(TEMP_DIR, f"run_{int(time.time())}")
    with st.spinner("Running Tomtom against selected databases..."):
        try:
            df, motifs = reannotate(input_source, out_dir, species=species,
                                    thresh=thresh, dbs=sel_dbs)
            st.session_state["mr_results"] = df
            st.session_state["mr_motifs"] = motifs
        except Exception as e:
            st.error(f"Tomtom failed: {e}")

# --- Display results ---
if "mr_results" in st.session_state:
    df = st.session_state["mr_results"]
    motifs = st.session_state.get("mr_motifs", [])
    st.markdown("---")
    st.markdown(f"### Results — {len(motifs)} query motifs, "
                f"{len(df)} matches")

    if df.empty:
        st.warning("No matches found. Try raising the q-value threshold, "
                   "or check the quality of the de novo motifs.")
    else:
        disp_q = st.slider("Display q-value cutoff", 0.001, 1.0, 0.1,
                           key="mr_disp_q")
        show_df = df[df["q"] <= disp_q]

        for qid in show_df["query_id"].unique():
            sub = show_df[show_df["query_id"] == qid]
            qname = next((m.get("name", qid) for m in motifs
                          if m.get("query_id") == qid), qid)
            consensus = next((m.get("consensus", "") for m in motifs
                              if m.get("query_id") == qid), "")
            top_syms = ", ".join(
                dict.fromkeys(s for ss in sub["tf_symbols"].head(5)
                              for s in str(ss).split(";") if s))
            with st.expander(
                    f"**{qid}** ({consensus})  → {top_syms or 'no match'}",
                    expanded=True):
                st.caption(f"HOMER name: {qname}")
                st.dataframe(
                    sub[["db", "target_name", "tf_symbols", "family",
                         "source", "q", "p", "E", "orientation"]]
                    .reset_index(drop=True),
                    use_container_width=True)

        csv = df.to_csv(sep="\t", index=False).encode()
        st.download_button("Download full results (TSV)", data=csv,
                           file_name="tomtom_reannotation.tsv",
                           mime="text/tab-separated-values", key="mr_dl")
