"""CellChat for spatial transcriptomics (Visium HD). The computation is in cellchat_spatial.py."""
import io
import os
import pickle
import zipfile

import matplotlib
matplotlib.use("cairo")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse
import streamlit as st

import cellchat_spatial as cs
import pages.cellchat_rust as cc
from helper_func import SCALA_PF_ROOT, ServerUploadedFile, server_file_tree_browser
from pages.cellchat_vis import (netAnalysis_signalingRole_network, netVisual_bubble,
                                netVisual_circle, netVisual_heatmap)

NONE = "(none: a single section)"
BARCODE = "Bin barcodes (s_016um_row_col)"


def pdf_button(fig, name, key):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight")
    st.download_button("Download PDF", buf.getvalue(), file_name=name,
                       mime="application/pdf", on_click="ignore", key=key)


def show(fig, name, key):
    st.pyplot(fig)
    pdf_button(fig, name, key)
    plt.close(fig)


def tissue_axes(samples, width=6.0):
    """One axes per section (true aspect ratio)."""
    fig, axes = plt.subplots(1, len(samples), figsize=(width * len(samples), width), squeeze=False)
    for ax, s in zip(axes[0], samples):
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(str(s))
        ax.set_xlabel("µm")
    return fig, axes[0]


@st.cache_resource(show_spinner="Reading h5ad...", max_entries=2)
def load(_file, name, size):
    return cc.read_h5ad(_file)


def choose_coordinates(adata):
    """Determine coordinates (µm), bin size and sections; st.stop() if they cannot be determined."""
    obs = adata.obs
    parsed = cs.parse_visium_hd_barcodes(adata.obs_names)
    sources = ([BARCODE] if parsed else []) + [f"obsm: {k}" for k in adata.obsm.keys()
                                              if "spatial" in k.lower()]
    numeric = [c for c in obs.columns if pd.api.types.is_numeric_dtype(obs[c])]
    if len(numeric) >= 2:
        sources.append("Two obs columns")
    if not sources:
        st.error("No coordinates found. Visium HD bin barcodes, a spatial entry in obsm, "
                 "or coordinate columns in obs are required.")
        st.stop()
    c1, c2 = st.columns(2)
    cats = [c for c in obs.columns if obs[c].nunique() <= 100 and c not in numeric]
    guess = cc.find_first_index_or_zero([NONE] + cats, ["sample", "samples", "orig.ident", "donor"])
    with c1:
        source = st.selectbox("Coordinates:", sources,
                              help="For Visium HD bins, the row/column numbers in the barcode and the bin size "
                                   "directly give coordinates in µm. No pixel conversion is needed, so this is the default.")
        sample_col = st.selectbox("Section (sample) column:", [NONE] + cats, index=guess,
                                  help="Choose this when one file contains several sections. "
                                       "Distances are computed only within a section.")
    samples = np.zeros(adata.n_obs, int) if sample_col == NONE else obs[sample_col].astype(str).to_numpy()
    if sample_col == NONE and parsed and cs.n_barcode_sources(adata.obs_names) > 1:
        st.warning("The barcodes have two or more different prefixes/suffixes. If the file contains several sections, "
                   "choose the section (sample) column. Otherwise distances between bins of different sections are computed too.")
    if source == BARCODE:
        coords, bin_um = parsed
        with c2:
            st.metric("Bin size", f"{bin_um:g} µm")
    else:
        with c2:
            if source.startswith("obsm"):
                raw = np.asarray(adata.obsm[source[6:]])[:, :2].astype(float)
            else:
                x = st.selectbox("x column:", numeric, index=0)
                y = st.selectbox("y column:", numeric, index=1)
                raw = obs[[x, y]].to_numpy(float)
            bin_um = st.number_input("Bin size / cell diameter (µm):", 1.0, 200.0,
                                     parsed[1] if parsed else 8.0, 1.0)
            ratio = st.number_input(
                "µm / pixel:", 0.0, 1000.0, cs.microns_per_pixel_from_uns(adata) or 0.0,
                format="%.5f",
                help="Space Ranger coordinates are pixels of the original image. Enter "
                     "microns_per_pixel from scalefactors_json.json, or 1 if the coordinates are already in µm.")
        if ratio <= 0:
            st.warning("Enter 'µm / pixel' (1 if the coordinates are already in µm).")
            st.stop()
        coords = raw * ratio
    try:
        spacing = cs.nearest_spacing(coords, samples)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    st.write(f"Distance to the nearest bin (median): **{spacing:.1f} µm** / sections: {len(pd.unique(samples))}")
    if not 0.5 <= spacing / bin_um <= 2:
        st.warning(f"The nearest-bin distance {spacing:.1f} µm does not agree with the bin size {bin_um:g} µm. "
                   "Check the µm / pixel value.")
    return coords, bin_um, samples


def settings_form(adata, bin_um):
    """Analysis settings. Returns (whether submitted, settings)."""
    with st.form("spatial_settings"):
        c1, c2 = st.columns(2)
        with c1:
            species = st.radio("Species:", ("mouse", "human"),
                               index=cc.check_species_index(adata.var_names.to_list()[:50]))
            layer = st.selectbox("Expression data (normalized):", ["X (default)"] + list(adata.layers.keys()))
            types = st.multiselect("Signaling types:", ["Secreted Signaling", "ECM-Receptor",
                                                "Cell-Cell Contact", "Non-protein Signaling"],
                                   default=["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact"])
            fun_type = st.radio("Averaging within cell groups:", ["truncatedMean", "triMean"],
                                help="Visium HD detects few genes per bin, and with triMean genes expressed in fewer than "
                                     "25% of the bins become 0. The default is therefore truncatedMean, "
                                     "as in the CellChat spatial tutorial.")
            trim = st.number_input("trim (truncatedMean):", 0.0, 0.25, 0.10, 0.01,
                                   help="With 0.10, genes expressed in 10% of the bins or fewer become 0. "
                                        "If known signaling is missing, lower it, e.g. to 0.05.")
            nboot = st.slider("Number of permutations:", 20, 500, 100, 20)
            min_cells = st.number_input("Minimum bins per cell group:", 0, 1000, 10,
                                        help="Communication of cell groups with this many bins or fewer is removed.")
        with c2:
            st.markdown("**Spatial settings**")
            interaction_range = st.number_input("interaction.range (µm):", 10.0, 2000.0, 250.0, 10.0,
                                                help="Maximum distance reached by secreted signaling. The R default is 250.")
            contact_on = st.checkbox("Restrict Cell-Cell Contact to cell groups in contact", value=True)
            contact_range = st.number_input(
                "contact.range (µm):", 1.0, 500.0, max(10.0, bin_um), 1.0,
                help="Center-to-center distance regarded as contact. The default is the larger of the bin size and a cell diameter (10 µm).")
            tol = st.number_input("tol (µm):", 0.0, 100.0, max(10.0, bin_um) / 2, 0.5,
                                  help="Tolerance of the distance criterion. Half the bin size is a reasonable choice.")
            k_min = st.number_input("k.min:", 1, 1000, 10,
                                    help="Number of bins required to regard two groups as near (in contact). The R default is 10.")
            distance_use = st.checkbox("Higher probability at shorter distance (distance.use)", value=True)
            scale = st.number_input(
                "scale.distance (0 = automatic):", 0.0, 10.0, 0.0, 0.001, format="%.4f",
                help="Automatic: chosen so that the distance between the closest cell groups is slightly above 1 after scaling. "
                     "It only changes all probabilities by the same factor, but to compare probabilities between analyses, "
                     "enter the same value for each.")
            st.markdown("**Test and gene selection**")
            thr = st.number_input("P-value threshold:", 0.01, 0.20, 0.05, 0.01)
            do_de = st.checkbox("Use only differentially expressed genes", value=True,
                                help="Limits the analysis to genes overexpressed in at least one cell group (Wilcoxon, as in R).")
            de_p = st.number_input("thresh.p (P-value for differential expression):", 0.0, 0.9, 0.05, 0.01)
            population = st.checkbox("population.size", value=False)
            r_perm = st.checkbox("Use the same random sequence as R", value=False)
        go = st.form_submit_button("Run analysis", type="primary")
    return go, dict(species=species, layer=layer, types=types, trim_threshold=thr,
                    calc=dict(fun_type=fun_type, trim=trim, nboot=nboot, min_cells=int(min_cells),
                              do_de=do_de, de_thresh_p=de_p, population_size=population,
                              use_r_perm=r_perm),
                    spatial=dict(interaction_range=interaction_range,
                                 contact_range=contact_range if contact_on else None, tol=tol,
                                 k_min=int(k_min), distance_use=distance_use,
                                 scale_distance=scale or None))


def run(adata, groupby, coords, samples, cfg, uploaded):
    db = cc.debug_cellchatdb(cc.get_cellchatdb_from_r(species=cfg["species"]))
    db["interaction"] = db["interaction"][db["interaction"]["annotation"].isin(cfg["types"])]
    gene_use, resource, complex_input, cofactor_input, _ = cc.extractGene(db)
    # The original adata is not modified. Cell group names are converted to strings
    X = adata.X if cfg["layer"] == "X (default)" else adata.layers[cfg["layer"]]
    signaling = [g for g in gene_use if g in adata.var_names]
    if not signaling:
        raise ValueError("No signaling genes in the data. Check the species and the gene names (symbols).")
    work = cc.sc.AnnData(X[:, adata.var_names.get_indexer(signaling)],
                         obs=pd.DataFrame({groupby: pd.Categorical(adata.obs[groupby].astype(str))},
                                          index=adata.obs_names),
                         var=pd.DataFrame(index=signaling))
    rec = cc.cc_start_record("CellChat spatial", __file__, globals(),
                             dict(groupby=groupby, species=cfg["species"], layer=cfg["layer"],
                                  selected_types=cfg["types"], trim_threshold=cfg["trim_threshold"],
                                  n_sections=int(len(pd.unique(samples))), seed=1,
                                  **cfg["calc"], **cfg["spatial"]),
                             uploaded, adata,
                             note="Spatial CellChat (port of R CellChat 2.2.0 computeCommunProb, "
                                  "exact nearest neighbours).")
    res = cs.spatial_cellchat(work, groupby, coords, samples, resource, cfg["spatial"],
                              trim_threshold=cfg["trim_threshold"], gene_use=gene_use,
                              complex_input=complex_input, cofactor_input=cofactor_input, seed=1,
                              n_jobs=max(1, min(32, (os.cpu_count() or 2) - 2)), **cfg["calc"])
    if "error" not in res:
        res["run_record"] = cc.cc_finish_record(rec, scale_distance=res["spatial"]["scale_distance"])
        res["lr_info"] = resource
        res["complex"] = complex_input
    return res


def genes_of(result, name):
    """Ligand / receptor name -> its component genes."""
    cx = result["complex"]
    if name in cx.index:
        return [g for g in cx.loc[name].dropna().astype(str) if g in result["adata"].var_names]
    return [name] if name in result["adata"].var_names else []


def expression(result, name):
    """Expression of a name (complexes: geometric mean of the subunits, as CellChat does)."""
    genes = genes_of(result, name)
    if not genes:
        return None
    X = result["adata"][:, genes].X
    X = X.toarray() if scipy.sparse.issparse(X) else np.asarray(X)
    if len(genes) == 1:
        return X[:, 0]
    out = np.zeros(len(X))
    ok = (X > 0).all(1)
    out[ok] = np.exp(np.log(X[ok]).mean(1))
    return out


def tab_tissue(result, colors):
    sp, labels = result["spatial"], result["adata"].obs[result["groupby"]].to_numpy()
    size = st.slider("Point size:", 0.1, 10.0, 1.0, 0.1)
    if st.button("Show on tissue"):
        fig, axes = tissue_axes(pd.unique(sp["samples"]))
        for ax, s in zip(axes, pd.unique(sp["samples"])):
            for c in sorted(set(labels), key=lambda c: -(labels == c).sum()):
                m = (labels == c) & (sp["samples"] == s)
                ax.scatter(*sp["coords_um"][m].T, s=size, color=colors.get(c), lw=0, rasterized=True)
        axes[-1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=colors.get(c), label=c)
                                 for c in sorted(set(labels))], bbox_to_anchor=(1.02, 1),
                        loc="upper left", frameon=False)
        show(fig, "tissue_cell_types.pdf", "pdf_tissue")


def tab_lr(result):
    res = result["results"]
    st.caption("Shows ligand and receptor expression on the tissue (complexes: geometric mean of the subunits).")
    top = res.groupby("interaction_name")["prob"].sum().sort_values(ascending=False).index
    pair = st.selectbox("LR pair (ordered by total probability):", top)
    size = st.slider("Point size:", 0.1, 10.0, 1.5, 0.1, key="lr_size")
    st.dataframe(res[res["interaction_name"] == pair].sort_values("prob", ascending=False), hide_index=True)
    if st.button("Show expression"):
        row, sp = result["lr_info"].loc[pair], result["spatial"]
        for role in ("ligand", "receptor"):
            v = expression(result, row[role])
            if v is None:
                st.warning(f"No expression of {row[role]} in the data.")
                continue
            fig, axes = tissue_axes(pd.unique(sp["samples"]))
            pos = v[v > 0]
            vmax = np.quantile(pos, .99) if len(pos) else 1
            for ax, s in zip(axes, pd.unique(sp["samples"])):
                # Passing a color per point is slow, so draw 32 levels from low to high
                level = np.minimum(np.ceil(v / vmax * 31), 31).astype(int)
                for lv in range(32):
                    m = (level == lv) & (sp["samples"] == s)
                    ax.scatter(*sp["coords_um"][m].T, color=plt.cm.viridis(lv / 31), s=size, lw=0,
                               rasterized=True)
            fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), "viridis"), ax=list(axes),
                         shrink=.6)
            fig.suptitle(f"{role}: {row[role]}")
            show(fig, f"{pair}_{role}.pdf", f"pdf_{role}")


def tab_distance(result):
    sp = result["spatial"]
    st.write(f"interaction.range {sp['interaction_range']:g} µm / contact.range {sp['contact_range']} µm / "
             f"tol {sp['tol']:g} µm / scale.distance {sp['scale_distance']}")
    st.markdown("**Distance between cell groups (µm)** — blank: pairs without enough bins within range, treated as no communication")
    st.caption("10% trimmed mean of the distance from each bin to the nearest bin of the other cell group (averaged over both directions). "
               "Cell groups with few bins tend to appear farther away.")
    st.dataframe(sp["distance"].round(1))
    st.markdown("**Contact** (1 = pairs for which Cell-Cell Contact signaling is allowed)")
    st.dataframe(sp["contact"].astype(int))


def results_zip(result):
    files = {"cellchat_results.tsv": result["results"].to_csv(index=False, sep="\t"),
             "strength_matrix.tsv": result["network"]["strength_matrix"].to_csv(sep="\t"),
             "count_matrix.tsv": result["network"]["count_matrix"].to_csv(sep="\t"),
             "distance_um.tsv": result["spatial"]["distance"].to_csv(sep="\t"),
             "contact.tsv": result["spatial"]["contact"].to_csv(sep="\t")}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
        if result.get("run_record"):
            z.writestr("run_record.json", cc.cc_record_bytes(result["run_record"], files))
    return buf.getvalue()


def display(result):
    res = result["results"]
    st.subheader("Results")
    if res.empty:
        st.warning("No significant interactions. Try lowering trim, using truncatedMean, "
                   "or adding signaling types.")
        tab_distance(result)
        return
    st.write(f"Significant interactions: {len(res)} / pathways: {len(result['netP']['pathways'])}")
    st.dataframe(res.sort_values("prob", ascending=False).head(50), hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download results (ZIP)", results_zip(result), "cellchat_spatial_results.zip",
                       "application/zip", on_click="ignore")
    if c2.button("Prepare the result (pkl)",
                 help="Open it on the CellChat page to draw other plots such as Chord and Hierarchy."):
        c2.download_button("Download pkl", pickle.dumps(result), "cellchat_spatial.pkl",
                           on_click="ignore")

    cells = list(result["net"]["dimnames"][0])
    cmap = st.sidebar.selectbox("Colors:", ["tab20", "tab10", "Set1", "Set2", "Set3", "Paired"])
    colors = cc.create_cell_color_mapping(cells, cmap)
    paths = list(result["netP"]["pathways"])
    tabs = st.tabs(["Cell groups on tissue", "LR expression", "Distance and contact", "Heatmap", "Circle", "Bubble", "Signaling role"])
    with tabs[0]:
        tab_tissue(result, colors)
    with tabs[1]:
        tab_lr(result)
    with tabs[2]:
        tab_distance(result)
    with tabs[3]:
        measure = st.radio("Value:", ["weight", "count"], horizontal=True, key="hm")
        if st.button("Draw heatmap"):
            show(netVisual_heatmap(result, measure=measure, color_heatmap="YlOrRd",
                                   title=f"Interaction {measure}", color_use=colors),
                 f"heatmap_{measure}.pdf", "pdf_hm")
    with tabs[4]:
        path = st.selectbox("Pathway:", ["Aggregate"] + paths, key="ci")
        measure = st.radio("Value:", ["weight", "count"], horizontal=True, key="ci_m")
        if st.button("Draw circle plot"):
            show(netVisual_circle(result, measure=measure, title_name=path, color_use=colors,
                                  pathway_name=None if path == "Aggregate" else [path]),
                 f"circle_{path}.pdf", "pdf_ci")
    with tabs[5]:
        chosen = st.multiselect("Pathways (blank = all):", paths, key="bu")
        n = st.slider("Number of LR pairs to show:", 5, 100, 20, 5)
        if st.button("Draw bubble plot"):
            show(netVisual_bubble(result, signaling=chosen or None, top_n=n,
                                  figsize=(12, max(5, n * .3))), "bubble.pdf", "pdf_bu")
    with tabs[6]:
        path = st.selectbox("Pathway:", ["Aggregate"] + paths, key="ro")
        if st.button("Draw signaling role"):
            show(netAnalysis_signalingRole_network(result, signaling=path, color_use=colors),
                 f"role_{path}.pdf", "pdf_ro")


if __name__ == "__main__":
    st.set_page_config(page_title="CellChat spatial", page_icon="🗺️", layout="wide")
    st.markdown("### CellChat spatial (Visium HD)")
    st.caption("Same calculation as the spatial analysis of R CellChat 2.2.0. Communication probabilities are weighted by the distance between cell groups, "
               "and pairs of distant cell groups are removed.")
    uploaded = st.file_uploader("h5ad (normalized expression + a cell group column)", type=["h5ad"])
    if uploaded is None:
        path = server_file_tree_browser(label="Or select an h5ad on the server (SCALA Personal Folders)",
                                        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                                        key_prefix="ccsp_file", multiple=False)
        if path:
            uploaded = ServerUploadedFile(path)
    if uploaded is None:
        st.stop()
    source_id = (uploaded.name, getattr(uploaded, "path", None) or getattr(uploaded, "file_id", None))
    adata = load(uploaded, *source_id)
    st.write(f"{adata.n_obs:,} bins × {adata.n_vars:,} genes")

    groups = [c for c in adata.obs.columns if 2 <= adata.obs[c].nunique() <= 200]
    if not groups:
        st.error("No cell group column in obs.")
        st.stop()
    groupby = st.selectbox("Cell group column:", groups, index=cc.find_first_index_or_zero(
        groups, ["cell.ident", "cell_type", "celltype", "seurat_clusters"]))
    if adata.obs[groupby].isna().any():
        st.error(f"Some bins have no value in '{groupby}'. Remove them first.")
        st.stop()
    counts = adata.obs[groupby].astype(str).value_counts()
    st.write(", ".join(f"{k} ({v:,})" for k, v in counts.items()))
    coords, bin_um, samples = choose_coordinates(adata)
    if bin_um < 8:
        st.warning("Bins smaller than 8 µm have too few counts per bin for this analysis. 8 µm or larger is recommended.")

    go, cfg = settings_form(adata, bin_um)
    if go:
        st.session_state.pop("ccsp_result", None)
        with st.status("Computing...", expanded=False) as status:
            try:
                result = run(adata, groupby, coords, samples, cfg, uploaded)
            except ValueError as e:
                result = {"error": str(e)}
            status.update(label="Finished" if "error" not in result else "Could not compute",
                          state="complete" if "error" not in result else "error")
        if "error" in result:
            st.error(result["error"])
            if result.get("traceback"):
                st.code(result["traceback"])
            st.stop()
        st.session_state.ccsp_result = (source_id, groupby, result)
    saved = st.session_state.get("ccsp_result")
    if saved and saved[:2] == (source_id, groupby):
        display(saved[2])
