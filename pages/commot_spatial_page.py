"""COMMOT: infers where and in which direction signaling acts in spatial transcriptomics.
The computation runs in commot_spatial.py -> commot_worker.py (in its own environment)."""
import io
import os
import zipfile

import matplotlib
matplotlib.use("cairo")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cellchat_spatial as cs
import commot_spatial as cm
import pages.cellchat_rust as cc
from helper_func import SCALA_PF_ROOT, ServerUploadedFile, server_file_tree_browser
from pages.cellchat_spatial_rust import choose_coordinates, load, show, tissue_axes

TESTS = {"None": "none", "Label permutation (fast)": "label", "Position permutation (slow)": "position"}


def pick_box():
    """Copy the box drawn on the plot into the x / y ranges."""
    box = st.session_state.cmt_map.selection.box
    if box:
        for axis in "xy":
            lo, hi = sorted(box[0][axis])
            floor, ceil = st.session_state[f"cmt_lim_{axis}"]
            lo, hi = max(floor, int(lo)), min(ceil, int(np.ceil(hi)))
            if lo < hi:
                st.session_state[f"cmt_{axis}"] = (lo, hi)


def choose_region(coords, groups, samples, colors, source_id):
    """Section and region to compute. Returns True / False for the bins to use."""
    names = list(pd.unique(samples))
    sample = st.selectbox("Section:", names, help="COMMOT is computed for one section at a time.") \
        if len(names) > 1 else names[0]
    here = samples == sample
    xy = coords[here]
    lim = {a: (int(np.floor(xy[:, i].min())), int(np.ceil(xy[:, i].max()))) for i, a in enumerate("xy")}
    if st.session_state.get("cmt_region_of") != (source_id, str(sample), lim):
        st.session_state.cmt_region_of = (source_id, str(sample), lim)
        for a in "xy":
            st.session_state[f"cmt_{a}"] = lim[a]
    for a in "xy":
        st.session_state[f"cmt_lim_{a}"] = lim[a]
    if any(lo >= hi for lo, hi in lim.values()):
        st.error("The bins of this section lie on a single line.")
        st.stop()

    show_idx = np.flatnonzero(here)
    if len(show_idx) > 20000:
        show_idx = np.sort(np.random.default_rng(0).choice(show_idx, 20000, replace=False))
    c1, c2 = st.columns([3, 1])
    with c2:
        x = st.slider("x range (µm):", *lim["x"], key="cmt_x")
        y = st.slider("y range (µm):", *lim["y"], key="cmt_y")
        st.caption("You can also drag a box on the plot. Bins outside the region are not used, "
                   "so make the region wider than the area of interest by the distance the signaling can reach.")
    fig = go.Figure()
    for g in sorted(set(groups[show_idx])):
        i = show_idx[groups[show_idx] == g]
        fig.add_scattergl(x=coords[i, 0], y=coords[i, 1], mode="markers", name=str(g),
                          marker=dict(size=3, color=matplotlib.colors.to_hex(colors[g])),
                          hoverinfo="name")
    fig.add_shape(type="rect", x0=x[0], x1=x[1], y0=y[0], y1=y[1], line=dict(color="black", width=2))
    fig.update_yaxes(autorange="reversed", scaleanchor="x")
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), dragmode="select",
                      legend=dict(itemsizing="constant"))
    with c1:
        st.plotly_chart(fig, key="cmt_map", on_select=pick_box, selection_mode="box")
        if len(show_idx) < here.sum():
            st.caption("The plot shows a subsample of 20,000 bins (all bins are used in the computation).")
    inside = (coords[:, 0] >= x[0]) & (coords[:, 0] <= x[1]) & (coords[:, 1] >= y[0]) & (coords[:, 1] <= y[1])
    return here & inside, str(sample), (*x, *y)


@st.cache_data(show_spinner="Loading CellChatDB...")
def database(species):
    db = cc.debug_cellchatdb(cc.get_cellchatdb_from_r(species=species))
    _, resource, complexes, _, _ = cc.extractGene(db)
    return resource, complexes


def choose_pairs(adata, X, keep):
    """LR pairs to use. If a CellChat spatial result exists, its pathways are the initial selection."""
    c1, c2, c3 = st.columns(3)
    species = c1.radio("Species:", ("mouse", "human"), horizontal=True,
                       index=cc.check_species_index(adata.var_names.to_list()[:50]))
    types = c2.multiselect("Signaling types:", ["Secreted Signaling", "ECM-Receptor", cm.CONTACT,
                                       "Non-protein Signaling"],
                           default=["Secreted Signaling", "ECM-Receptor", cm.CONTACT])
    pct = c3.number_input("Minimum fraction of expressing bins (%):", 0.0, 100.0, 1.0, 0.5,
                          help="Only pairs whose ligand and receptor subunits are all detected in at least this fraction "
                               "of the bins in the region are used. The COMMOT default is 5%, but Visium HD bins have few counts "
                               "and almost no secreted signaling remains at 5%, so the default here is 1%.")
    resource, complexes = database(species)
    genes = set(adata.var_names)
    every = {g for c in ("ligand", "receptor") for n in resource[c] for g in cm.subunits(n, complexes)}
    cols = [g for g in sorted(every) if g in genes]
    if not cols:
        st.error("No LR genes in the data. Check the species and the gene names (symbols).")
        st.stop()
    sub = X[:, adata.var_names.get_indexer(cols)][keep]
    t = cm.lr_table(resource, complexes, cm.detection(sub, cols))
    t = t[t["annotation"].isin(types) & (t["pct"] > 0) & (t["pct"] * 100 >= pct)]
    if t.empty:
        st.warning("No LR pairs match the criteria. Lower the minimum fraction or enlarge the region.")
        st.stop()
    options = sorted(t["pathway"].unique())
    prior = st.session_state.get("ccsp_result")
    found = []
    if prior and prior[2]["results"] is not None and len(prior[2]["results"]):
        order = prior[2]["results"].groupby("interaction_name")["prob"].sum().sort_values(ascending=False)
        path = prior[2]["lr_info"]["pathway_name"].reindex(order.index)
        found = [p for p in dict.fromkeys(path) if p in options]
        if found:
            st.caption(f"Pathways significant in CellChat spatial (by probability): {', '.join(found[:15])}")
    paths = st.multiselect(f"Pathways ({len(options)} candidates, {len(t)} LR pairs):", options,
                           default=found[:2],
                           help="COMMOT models competition for ligands and receptors among the selected LR pairs. "
                                "Select pairs that share a receptor or ligand together; "
                                "the result depends on the selection.")
    if not paths:
        st.info("Select the pathways to analyze. The candidates are listed in the table below.")
        st.dataframe(t.assign(pct=(t["pct"] * 100).round(2)).drop(columns="interaction_name")
                     .sort_values("pct", ascending=False), hide_index=True)
        st.stop()
    t = t[t["pathway"].isin(paths)]
    names = {f"{r.ligand} → {r.receptor}": i for i, r in t.iterrows()}
    chosen = st.multiselect("Restrict LR pairs (blank = all):", list(names))
    return (t.loc[[names[c] for c in chosen]] if chosen else t), species


def settings(bin_um, n_bins, n_pairs):
    with st.form("cmt_settings"):
        c1, c2 = st.columns(2)
        reach = c1.number_input("Signaling range (µm):", 10.0, 2000.0, 250.0, 10.0,
                                help="The default is 250, the same as interaction.range in CellChat spatial.")
        contact = c1.number_input(
            "Cell-Cell Contact range (µm):", 1.0, 500.0, max(10.0, bin_um) * 1.5, 1.0,
            help="Limit used only for contact pairs. At 1.5 times the bin size (or 10 µm), "
                 "it includes adjacent bins, diagonals too.")
        test = c2.radio("Test of strength between cell groups:", list(TESTS), index=1,
                        help="The two tests answer different questions.\n\n"
                             "**Label permutation**: shuffles the cell group names and asks whether the strength is concentrated in that pair of cell groups. "
                             "The COMMOT authors note that it can overestimate communication between neighboring cell groups.\n\n"
                             "**Position permutation**: shuffles bin positions within each cell group and recomputes the transport each time. "
                             "It asks whether the actual arrangement gives stronger signaling than expected from the expression and layout of the cell groups alone. "
                             "Far fewer pairs become significant.")
        n_perm = c2.slider("Number of permutations:", 20, 1000, 100, 20)
        min_bins = c2.number_input("Minimum bins per cell group (to be listed):", 2, 1000, 10)
        st.caption(f"{n_bins:,} bins and {n_pairs} LR pairs will be computed. Rough guide (range 250 µm, 32 cores): under 1 minute for 4,000 bins, "
                   "1-2 minutes with 100 position permutations. More bins, LR pairs or a longer range take longer.")
        if n_bins > 10000:
            st.warning("More than 10,000 bins. This can take several minutes or more. "
                       "Choose a smaller region if you use the position permutation.")
        go_ = st.form_submit_button("Run COMMOT", type="primary")
    return go_, dict(reach=reach, contact=contact, test=TESTS[test], n_perm=n_perm, min_bins=int(min_bins))


def tab_map(r, colors):
    keys = r["keys"]
    names = [cm.label(*k) for k in keys.itertuples(index=False)]
    order = sorted(range(len(names)), key=lambda i: ({"total": 0, "pathway": 1, "pair": 2}[keys["kind"][i]],
                                                    -r["sender"][:, i].sum()))
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    i = c1.selectbox("Signaling:", order, format_func=lambda i: names[i])
    side = c2.radio("Color:", ["Receiver", "Sender", "Cell group"], horizontal=True,
                    help="Receiver = amount received, Sender = amount sent. In both cases the arrows point in the direction the signaling travels.")
    cell = c3.number_input("Arrow spacing (µm):", 5.0, 2000.0,
                           float(max(np.ptp(r["coords"], axis=0).max() // 20, r["spacing"])), 10.0)
    size = c4.slider("Point size:", 0.1, 30.0, float(np.clip(60000 / len(r["coords"]), 1, 20)), 0.1)
    arrows = c4.checkbox("Show arrows", True)
    if not st.button("Draw on tissue"):
        return
    value = r["receiver" if side == "Receiver" else "sender"][:, i]
    if value.max() <= 0:
        st.warning("This signaling was not inferred in this region.")
        return
    fig, (ax,) = tissue_axes([r["sample"]], 8.0)
    xy = r["coords"]
    if side == "Cell group":
        for g in sorted(set(r["groups_of_bins"])):
            m = r["groups_of_bins"] == g
            ax.scatter(*xy[m].T, s=size, color=colors[g], lw=0, rasterized=True, label=g)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, markerscale=3)
    else:
        o = np.argsort(value)
        vmax = np.quantile(value[value > 0], .99)
        cmap = plt.cm.YlOrRd.with_extremes(under="#dddddd")      # bins with 0 are gray
        s = ax.scatter(*xy[o].T, s=size, c=np.where(value[o] > 0, value[o], -1), cmap=cmap, vmin=0,
                       vmax=vmax, lw=0, rasterized=True)
        fig.colorbar(s, ax=ax, shrink=.6, label="received" if side == "Receiver" else "sent")
    if arrows:
        p, v = cm.grid_arrows(xy, r["sender_vf" if side == "Sender" else "receiver_vf"][i], cell)
        if len(p):
            q = np.quantile(np.hypot(*v.T), .95)
            ax.quiver(*p.T, *v.T, angles="xy", scale_units="xy", scale=q / (cell * .95), width=.003,
                      color="black")
    ax.set_title(names[i].replace("Total of selected LR pairs", "total").replace("Pathway: ", "pathway: "))
    show(fig, "commot_map.pdf", "pdf_cmt_map")
    st.caption("Arrows show the direction and strength of the summed vectors of the bins in each grid cell. Gray bins have zero strength. The direction of each bin "
               "is determined from its 5 strongest partners (COMMOT default).")


def tab_cluster(r):
    t = r["cluster"]
    signals = list(dict.fromkeys(t["signal"]))
    s = st.selectbox("Signaling:", signals, index=len(signals) - 1, key="cmt_cl")
    m = t[t["signal"] == s].pivot(index="source", columns="target", values="score")
    p = t[t["signal"] == s].pivot(index="source", columns="target", values="pval")
    tested = r["cfg"]["test"] != "none"
    st.caption("Mean strength per pair of bins, from the sender cell group (rows) to the receiver (columns)."
               + (" An asterisk marks p < 0.05 (permutation test, no multiple-testing correction). p = 0 means that no permutation reached the observed value." if tested else ""))
    if st.button("Draw heatmap", key="cmt_hm"):
        fig, ax = plt.subplots(figsize=(1.8 + .5 * len(m), 1.2 + .5 * len(m)))
        im = ax.imshow(m.to_numpy(), cmap="YlOrRd", vmin=0)
        ax.set_xticks(range(len(m)), m.columns, rotation=90)
        ax.set_yticks(range(len(m)), m.index)
        ax.set_xlabel("receiver")
        ax.set_ylabel("sender")
        if tested:
            for i, j in zip(*np.nonzero((p.to_numpy() < .05) & (m.to_numpy() > 0))):
                ax.text(j, i, "*", ha="center", va="center")
        fig.colorbar(im, ax=ax, shrink=.7, label="mean score")
        show(fig, "commot_clusters.pdf", "pdf_cmt_hm")
    st.dataframe(t[(t["signal"] == s) & (t["score"] > 0)].drop(columns=["signal", "kind"])
                 .sort_values("score", ascending=False), hide_index=True)


def results_zip(r):
    names = [cm.label(*k) for k in r["keys"].itertuples(index=False)]
    idx = pd.Index(r["bins"], name="bin")
    head = pd.DataFrame({"x_um": r["coords"][:, 0], "y_um": r["coords"][:, 1],
                         "group": r["groups_of_bins"]}, index=idx)
    files = {"cluster_communication.tsv": r["cluster"].drop(columns="kind").to_csv(sep="\t", index=False),
             "lr_pairs.tsv": r["lr"].to_csv(sep="\t", index=False)}
    for side in ("sender", "receiver"):
        files[f"{side}_per_bin.tsv"] = head.join(pd.DataFrame(r[side], idx, names)).to_csv(
            sep="\t", float_format="%.5g")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
        if r.get("run_record"):
            z.writestr("run_record.json", cc.cc_record_bytes(r["run_record"], files))
    return buf.getvalue()


def display(r, colors):
    st.subheader("Results")
    x0, x1, y0, y1 = r["box"]
    st.write(f"Section {r['sample']} / x {x0}–{x1} µm, y {y0}–{y1} µm / {len(r['bins']):,} bins / "
             f"{len(r['lr'])} LR pairs")
    order = r["sender"].sum(0)
    summary = r["keys"].assign(signal=[cm.label(*k) for k in r["keys"].itertuples(index=False)], total=order)
    if summary["total"].max() <= 0:
        st.warning("No signaling was inferred in this region. Increase the range or enlarge the region.")
        return
    tabs = st.tabs(["Strength and direction on tissue", "Between cell groups", "List of signaling"])
    with tabs[0]:
        tab_map(r, colors)
    with tabs[1]:
        tab_cluster(r)
    with tabs[2]:
        st.caption("total is the total amount sent within the region.")
        st.dataframe(summary[["signal", "total"]].sort_values("total", ascending=False), hide_index=True)
    if st.button("Prepare results (ZIP)"):
        st.download_button("Download ZIP", results_zip(r), "commot_results.zip", "application/zip",
                           on_click="ignore")


if __name__ == "__main__":
    st.set_page_config(page_title="COMMOT", page_icon="🧭", layout="wide")
    st.markdown("### COMMOT (location and direction of spatial signaling)")
    st.caption("Uses optimal transport to infer which bins signal to which bins, taking into account distance and competition for ligands and receptors "
               "(Cang et al., Nat Methods 2023). Suited to a closer look at signaling narrowed down with CellChat spatial.")
    if not os.path.isfile(cm.PYTHON):
        st.error("The COMMOT environment (commot_env) was not found. See the README for how to create it, or set COMMOT_PYTHON.")
        st.stop()
    uploaded = st.file_uploader("h5ad (normalized expression + a cell group column)", type=["h5ad"])
    if uploaded is None:
        path = server_file_tree_browser(label="Or select an h5ad on the server (SCALA Personal Folders)",
                                        root_dir=SCALA_PF_ROOT, file_extensions=(".h5ad",),
                                        key_prefix="cmt_file", multiple=False)
        if path:
            uploaded = ServerUploadedFile(path)
    if uploaded is None:
        st.stop()
    source_id = (uploaded.name, getattr(uploaded, "path", None) or getattr(uploaded, "file_id", None))
    adata = load(uploaded, *source_id)
    st.write(f"{adata.n_obs:,} bins × {adata.n_vars:,} genes")
    cats = [c for c in adata.obs.columns if 2 <= adata.obs[c].nunique() <= 200]
    if not cats:
        st.error("No cell group column in obs.")
        st.stop()
    c1, c2 = st.columns(2)
    groupby = c1.selectbox("Cell group column:", cats, index=cc.find_first_index_or_zero(
        cats, ["cell.ident", "cell_type", "celltype", "seurat_clusters"]))
    layer = c2.selectbox("Expression data (normalized):", ["X (default)"] + list(adata.layers.keys()))
    if adata.obs[groupby].isna().any():
        st.error(f"Some bins have no value in '{groupby}'. Remove them first.")
        st.stop()
    X = adata.X if layer == "X (default)" else adata.layers[layer]
    groups = adata.obs[groupby].astype(str).to_numpy()
    colors = cc.create_cell_color_mapping(sorted(set(groups)), "tab20")
    coords, bin_um, samples = choose_coordinates(adata)

    st.markdown("#### 1. Region")
    keep, sample, box = choose_region(coords, groups, samples, colors, source_id)
    if keep.sum() < 20:
        st.warning("Fewer than 20 bins in the region. Enlarge it.")
        st.stop()
    st.write(f"In the region: **{keep.sum():,} bins**")
    st.markdown("#### 2. Signaling")
    lr, species = choose_pairs(adata, X, keep)
    st.markdown("#### 3. Settings")
    go_, cfg = settings(bin_um, int(keep.sum()), len(lr))
    if go_:
        st.session_state.pop("cmt_result", None)
        lr = lr.assign(range_um=np.where(lr["annotation"] == cm.CONTACT, cfg["contact"], cfg["reach"]))
        rec = cc.cc_start_record("COMMOT", __file__, globals(),
                                 dict(groupby=groupby, layer=layer, species=species, sample=sample,
                                      box_um=list(box), n_bins=int(keep.sum()), seed=1, k_direction=5,
                                      lr_pairs=[f"{a}->{b}" for a, b in zip(lr["ligand"], lr["receptor"])],
                                      **cfg), uploaded, adata,
                                 note="COMMOT (github zcang/COMMOT d117445) run in commot_env.")
        with st.status("Computing...", expanded=True) as status:
            line = st.empty()
            try:
                r = cm.run(X[np.flatnonzero(keep)], list(adata.var_names), coords[keep], groups[keep], lr,
                           cs.nearest_spacing(coords[keep], samples[keep]), test=cfg["test"],
                           n_perm=cfg["n_perm"], n_jobs=max(1, min(32, (os.cpu_count() or 2) - 2)),
                           progress=line.write)
            except (ValueError, RuntimeError) as e:
                status.update(label="Could not compute", state="error")
                st.error(str(e))
                st.stop()
            status.update(label="Finished", state="complete", expanded=False)
        sizes = pd.Series(groups[keep]).value_counts()
        r.update(coords=coords[keep], groups_of_bins=groups[keep], bins=adata.obs_names[keep].to_numpy(),
                 sample=sample, box=box, lr=lr, cfg=cfg, spacing=bin_um,
                 cluster=cm.cluster_table(r, cfg["min_bins"], sizes), run_record=cc.cc_finish_record(rec))
        st.session_state.cmt_result = (source_id, groupby, r)
    saved = st.session_state.get("cmt_result")
    if saved and saved[:2] == (source_id, groupby):
        display(saved[2], colors)
