"""CellOracle GRN-based in-silico TF perturbation worker.

Runs in the dedicated `celloracle_env` conda environment; invoked as a
subprocess by pages/celloracle_perturbation.py (which runs in the `shiny` env).

Subcommands
-----------
build    : adata h5ad -> Oracle (PCA + kNN imputation) -> cluster-specific GRN
           (get_links + filter) -> fit_GRN_for_simulation. Saves an oracle
           bundle (.celloracle.oracle), a links bundle (.celloracle.links) and
           a build.json summary (clusters, available TFs, embedding, n cells).
perturb  : load oracle -> simulate a single-TF perturbation (KO=0 or a set
           expression value) -> transition prob -> embedding shift -> grid
           vector field. Saves flow PNGs and a perturb.json summary.

Base GRNs are CellOracle's built-in promoter / scATAC-atlas GRNs (no motif
scanning / genome download needed).
"""
import argparse
import json
import os
import sys
import traceback

# Pin inner BLAS/OpenMP threads to 1 BEFORE importing numpy, so joblib's n_jobs
# controls core usage 1:1 (avoids BLAS oversubscription where each of N worker
# processes also spawns many BLAS threads -> all cores thrash). Must precede numpy.
for _tvar in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_tvar, "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc


def _log(msg):
    print(msg, flush=True)


def load_base_GRN(species, kind):
    """Return a CellOracle built-in base GRN dataframe.

    species: mouse|human|zebrafish|... ; kind: 'scatac' (mouse only) or 'promoter'.
    """
    import celloracle as co
    if species == "mouse" and kind == "scatac":
        return co.data.load_mouse_scATAC_atlas_base_GRN()
    loaders = {
        "mouse": co.data.load_mouse_promoter_base_GRN,
        "human": co.data.load_human_promoter_base_GRN,
        "zebrafish": co.data.load_zebrafish_promoter_base_GRN,
        "rat": co.data.load_rat_promoter_base_GRN,
        "drosophila": co.data.load_drosophila_promoter_base_GRN,
        "chicken": co.data.load_chicken_promoter_base_GRN,
        "celegans": co.data.load_Celegans_promoter_base_GRN,
        "arabidopsis": co.data.load_arabidopsis_promoter_base_GRN,
        "yeast": co.data.load_Scerevisiae_promoter_base_GRN,
        "pig": co.data.load_Pig_promoter_base_GRN,
        "xenopus_tropicalis": co.data.load_xenopus_tropicalis_promoter_base_GRN,
        "xenopus_laevis": co.data.load_xenopus_laevis_promoter_base_GRN,
    }
    if species not in loaders:
        raise ValueError(f"No built-in base GRN for species '{species}'")
    return loaders[species]()


def cmd_build(args):
    import celloracle as co
    _log(f"[build] celloracle {co.__version__}")
    adata = sc.read_h5ad(args.adata)
    _log(f"[build] adata {adata.shape}")

    # Restore raw counts into .X (CellOracle preprocessing starts from raw counts)
    if args.raw_layer and args.raw_layer in adata.layers:
        adata.X = adata.layers[args.raw_layer].copy()
        _log(f"[build] using layer '{args.raw_layer}' as raw counts")
    elif args.raw_layer == "raw.X" and adata.raw is not None:
        adata = adata.copy(); adata.X = adata.raw.X.copy()
        _log("[build] using adata.raw.X as raw counts")
    xmin = float(adata.X.min())
    if xmin < 0:
        raise ValueError(f"adata.X has negative values (min={xmin}); select the raw-count layer.")

    # ---- Gene filtering, faithful to the CellOracle scanpy-preprocessing tutorial ----
    # (filter_genes -> normalize_per_cell -> gene selection -> normalize_per_cell)
    # CellOracle is designed for ~1000-3000 genes.
    sc.pp.filter_genes(adata, min_counts=1)
    sc.pp.normalize_per_cell(adata, key_n_counts="n_counts_all")

    # Resolve force-include genes case-insensitively against current var_names
    force_found, force_missing = [], []
    if args.force_genes:
        lower_map = {str(n).lower(): str(n) for n in adata.var_names}
        for fg in args.force_genes:
            fg = fg.strip()
            if not fg:
                continue
            actual = lower_map.get(fg.lower())
            (force_found.append(actual) if actual else force_missing.append(fg))
        if force_found:
            _log(f"[build] force-include genes matched: {force_found}")
        if force_missing:
            _log(f"[build] force-include genes NOT found (skipped): {force_missing}")

    # Boolean keep-mask over genes, per HVG mode
    if args.hvg_mode == "existing":
        if "highly_variable" not in adata.var.columns:
            raise ValueError("hvg-mode 'existing' requires adata.var['highly_variable']; "
                             "none found. Use 'dispersion' or 'all'.")
        keep = np.asarray(adata.var["highly_variable"].values, dtype=bool).copy()
        _log(f"[build] existing highly_variable genes: {int(keep.sum())}")
    elif args.hvg_mode == "dispersion" and adata.n_vars > args.n_top_genes:
        fr = sc.pp.filter_genes_dispersion(
            adata.X, flavor="cell_ranger", n_top_genes=args.n_top_genes, log=False)
        keep = np.asarray(fr.gene_subset, dtype=bool).copy()
        _log(f"[build] filter_genes_dispersion (cell_ranger) -> {int(keep.sum())} genes")
    else:  # 'all', or dispersion with fewer genes than n_top_genes
        keep = np.ones(adata.n_vars, dtype=bool)
        _log(f"[build] keeping all {adata.n_vars} genes (mode={args.hvg_mode})")

    # Force-include: always keep these genes regardless of HVG selection
    if force_found:
        force_set = set(force_found)
        added = 0
        for i, n in enumerate(adata.var_names):
            if str(n) in force_set and not keep[i]:
                keep[i] = True; added += 1
        _log(f"[build] force-added {added} genes not already selected")

    adata = adata[:, keep].copy()
    _log(f"[build] gene set after selection: {adata.n_vars}")

    # CellOracle's internal variable-gene QC indexes the top-1000 genes and
    # crashes when the gene count is at/below ~1000. Keep comfortably above it.
    if adata.n_vars <= 1001:
        raise ValueError(
            f"Gene set has {adata.n_vars} genes; CellOracle requires >1000 "
            "(recommended 2000-3000). Increase n_top_genes or relax filtering.")

    # Renormalize after gene selection (tutorial), then hand raw-count-like values
    # to CellOracle (import_anndata_as_raw_count normalizes/logs internally).
    sc.pp.normalize_per_cell(adata)

    oracle = co.Oracle()
    oracle.import_anndata_as_raw_count(adata=adata,
                                       cluster_column_name=args.cluster_col,
                                       embedding_name=args.embedding)
    base_GRN = load_base_GRN(args.species, args.base_grn)
    _log(f"[build] base GRN {base_GRN.shape} ({args.species}/{args.base_grn})")
    oracle.import_TF_data(TF_info_matrix=base_GRN)

    # PCA + auto n_comps (tutorial: first component whose cumulative EVR 2nd-diff
    # drops below 0.002), capped at args.n_pcs.
    oracle.perform_PCA()
    evr = oracle.pca.explained_variance_ratio_
    try:
        n_comps = int(np.where(np.diff(np.diff(np.cumsum(evr)) > 0.002))[0][0])
    except IndexError:
        n_comps = evr.shape[0]
    n_comps = int(min(max(n_comps, 10), args.n_pcs, evr.shape[0]))
    n_cell = oracle.adata.shape[0]
    k = int(args.knn_frac * n_cell)
    _log(f"[build] kNN imputation: n_comps={n_comps} k={k}")
    oracle.knn_imputation(n_pca_dims=n_comps, k=k, balanced=True,
                          b_sight=min(k * 8, n_cell - 1),
                          b_maxl=min(k * 4, n_cell - 1), n_jobs=args.n_jobs)

    _log("[build] GRN inference (get_links)...")
    links = oracle.get_links(cluster_name_for_GRN_unit=args.cluster_col,
                             alpha=args.alpha, verbose_level=0, n_jobs=args.n_jobs)
    links.filter_links(p=args.p, weight="coef_abs", threshold_number=args.top_edges)
    oracle.get_cluster_specific_TFdict_from_Links(links_object=links)
    oracle.fit_GRN_for_simulation(alpha=args.alpha, use_cluster_specific_TFdict=True)
    _log("[build] fit_GRN_for_simulation done")

    os.makedirs(args.outdir, exist_ok=True)
    oracle_path = os.path.join(args.outdir, "oracle.celloracle.oracle")
    links_path = os.path.join(args.outdir, "links.celloracle.links")
    oracle.to_hdf5(oracle_path)
    links.to_hdf5(links_path)

    # Available TFs = sources present in the fitted GRN
    tfs = set()
    for df in links.links_dict.values():
        tfs.update(df["source"].unique())
    tfs = sorted(t for t in tfs if t in oracle.adata.var_names)

    summary = {
        "n_cells": int(n_cell),
        "n_genes": int(oracle.adata.n_vars),
        "clusters": list(map(str, oracle.adata.obs[args.cluster_col].cat.categories))
        if hasattr(oracle.adata.obs[args.cluster_col], "cat")
        else sorted(map(str, oracle.adata.obs[args.cluster_col].unique())),
        "cluster_col": args.cluster_col,
        "embedding": args.embedding,
        "n_tfs": len(tfs),
        "tfs": tfs,
        "oracle_path": oracle_path,
        "links_path": links_path,
        "species": args.species,
        "base_grn": args.base_grn,
        "force_found": force_found,
        "force_missing": force_missing,
        "force_not_tf": sorted(g for g in force_found if g not in tfs),
    }
    with open(os.path.join(args.outdir, "build.json"), "w") as f:
        json.dump(summary, f)
    _log(f"[build] BUILD_OK tfs={len(tfs)} clusters={len(summary['clusters'])}")


def _apply_palette(oracle, palette):
    """Recolor clusters (oracle.colorandum) from a named matplotlib palette.

    Affects the reference cluster panel (plot_cluster_whole) and the per-cell
    quiver arrow colors (plot_quiver). No-op for 'default'.
    """
    if not palette or palette == "default":
        return
    import matplotlib.colors as mcolors
    col = oracle.cluster_column_name
    cats = oracle.adata.obs[col].astype("category")
    categories = list(cats.cat.categories)
    n = max(len(categories), 1)
    cmap = plt.get_cmap(palette, n)
    color_dict = {c: cmap(i) for i, c in enumerate(categories)}
    oracle.colorandum = np.array([color_dict[c] for c in cats])
    oracle.adata.uns[f"{col}_colors"] = [mcolors.to_hex(color_dict[c]) for c in categories]


def _plot_perturbation(oracle, goi, mode, grid_scale, scale, outdir,
                       palette="default", dpi=150):
    """Render the perturbation figures from a simulated oracle (cheap: no sim).

    grid_scale controls the two GRID figures (flow, flow_vs_random);
    scale controls the per-cell quiver; palette recolors clusters;
    dpi sets output resolution. Returns (flow, rand, quiver) paths.
    """
    _apply_palette(oracle, palette)
    os.makedirs(outdir, exist_ok=True)

    flow_png = os.path.join(outdir, "flow.png")
    fig, ax = plt.subplots(1, 2, figsize=[15, 7])
    oracle.plot_simulation_flow_on_grid(scale=grid_scale, ax=ax[0])
    ax[0].set_title(f"{mode.upper()} {goi}: simulated shift")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    oracle.plot_cluster_whole(ax=ax[1], s=6)
    ax[1].set_title(f"clusters ({oracle.cluster_column_name})")
    ax[1].set_xticks([]); ax[1].set_yticks([])
    fig.savefig(flow_png, dpi=dpi, bbox_inches="tight"); plt.close(fig)

    rand_png = os.path.join(outdir, "flow_vs_random.png")
    fig2, ax2 = plt.subplots(1, 2, figsize=[15, 7])
    oracle.plot_simulation_flow_on_grid(scale=grid_scale, ax=ax2[0])
    ax2[0].set_title("simulated"); ax2[0].set_xticks([]); ax2[0].set_yticks([])
    oracle.plot_simulation_flow_random_on_grid(scale=grid_scale, ax=ax2[1])
    ax2[1].set_title("randomized (background)"); ax2[1].set_xticks([]); ax2[1].set_yticks([])
    fig2.savefig(rand_png, dpi=dpi, bbox_inches="tight"); plt.close(fig2)

    quiver_png = os.path.join(outdir, "quiver.png")
    try:
        fig3, ax3 = plt.subplots(figsize=[9, 8])
        oracle.plot_quiver(scale=scale, ax=ax3)
        ax3.set_title(f"{mode.upper()} {goi}: per-cell shift")
        ax3.set_xticks([]); ax3.set_yticks([])
        fig3.savefig(quiver_png, dpi=dpi, bbox_inches="tight"); plt.close(fig3)
    except Exception as e:
        _log(f"[plot] quiver skipped: {e}")
        quiver_png = ""
    return flow_png, rand_png, quiver_png


def cmd_perturb(args):
    import celloracle as co
    _log(f"[perturb] celloracle {co.__version__}")
    oracle = co.load_hdf5(args.oracle)
    goi = args.tf
    if goi not in oracle.adata.var_names:
        # case-insensitive fallback
        lower_map = {str(n).lower(): str(n) for n in oracle.adata.var_names}
        actual = lower_map.get(goi.lower())
        if actual is None:
            raise ValueError(f"TF '{goi}' not in data genes.")
        _log(f"[perturb] resolved '{goi}' -> '{actual}' (case-insensitive)")
        goi = actual

    # Perturbation value: KO -> 0; overexpression -> quantile of expressed values
    if args.mode == "ko":
        value = 0.0
    else:
        vec = oracle.adata[:, goi].layers["imputed_count"] \
            if "imputed_count" in oracle.adata.layers else oracle.adata[:, goi].X
        vec = np.asarray(vec).ravel()
        value = float(np.quantile(vec[vec > 0], 0.99)) if (vec > 0).any() else float(vec.max())
    _log(f"[perturb] {args.mode} {goi} -> value {value:.3f}")

    # --- Expensive simulation (only re-run when TF/mode/sim-params change) ---
    oracle.simulate_shift(perturb_condition={goi: value}, n_propagation=args.n_propagation)
    oracle.estimate_transition_prob(n_neighbors=args.n_neighbors,
                                    knn_random=True, sampled_fraction=1)
    oracle.calculate_embedding_shift(sigma_corr=args.sigma_corr)

    os.makedirs(args.outdir, exist_ok=True)
    # Save the simulated oracle so re-plotting (scale changes) is cheap via 'replot'.
    sim_oracle_path = os.path.join(args.outdir, "oracle_sim.celloracle.oracle")
    oracle.to_hdf5(sim_oracle_path)

    # Grid vector field (tutorial: calculate_p_mass -> mass filter -> flow on grid)
    oracle.calculate_p_mass(smooth=0.8, n_grid=args.n_grid, n_neighbors=args.n_neighbors)
    oracle.calculate_mass_filter(min_mass=args.min_mass, plot=False)

    flow_png, rand_png, quiver_png = _plot_perturbation(
        oracle, goi, args.mode, args.grid_scale, args.scale, args.outdir, args.palette, args.dpi)

    summary = {
        "tf": goi, "mode": args.mode, "value": value,
        "flow_png": flow_png, "rand_png": rand_png, "quiver_png": quiver_png,
        "sim_oracle_path": sim_oracle_path,
        "n_grid": args.n_grid, "n_neighbors": args.n_neighbors,
        "n_cells": int(oracle.adata.n_obs),
    }
    with open(os.path.join(args.outdir, "perturb.json"), "w") as f:
        json.dump(summary, f)
    _log(f"[perturb] PERTURB_OK -> {flow_png}")


def cmd_replot(args):
    """Re-render figures from an already-simulated oracle (no simulation).

    Cheap: load sim oracle -> calculate_p_mass + mass_filter -> plot with new
    grid_scale / scale / min_mass. Used when only display params change.
    """
    import celloracle as co
    _log(f"[replot] celloracle {co.__version__}")
    oracle = co.load_hdf5(args.oracle)
    oracle.calculate_p_mass(smooth=0.8, n_grid=args.n_grid, n_neighbors=args.n_neighbors)
    oracle.calculate_mass_filter(min_mass=args.min_mass, plot=False)
    flow_png, rand_png, quiver_png = _plot_perturbation(
        oracle, args.tf, args.mode, args.grid_scale, args.scale, args.outdir, args.palette, args.dpi)
    summary = {
        "tf": args.tf, "mode": args.mode,
        "flow_png": flow_png, "rand_png": rand_png, "quiver_png": quiver_png,
        "sim_oracle_path": args.oracle,
        "n_grid": args.n_grid, "n_neighbors": args.n_neighbors,
        "n_cells": int(oracle.adata.n_obs),
    }
    with open(os.path.join(args.outdir, "perturb.json"), "w") as f:
        json.dump(summary, f)
    _log(f"[replot] REPLOT_OK -> {flow_png}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build")
    b.add_argument("--adata", required=True)
    b.add_argument("--cluster-col", dest="cluster_col", required=True)
    b.add_argument("--embedding", required=True)
    b.add_argument("--raw-layer", dest="raw_layer", default="")
    b.add_argument("--species", default="mouse")
    b.add_argument("--base-grn", dest="base_grn", default="scatac",
                   choices=["scatac", "promoter"])
    b.add_argument("--hvg-mode", dest="hvg_mode", default="dispersion",
                   choices=["dispersion", "existing", "all"])
    b.add_argument("--n-top-genes", dest="n_top_genes", type=int, default=2000)
    b.add_argument("--force-genes", dest="force_genes", nargs="*", default=[],
                   help="Genes to always keep (case-insensitive), added on top of HVG selection")
    b.add_argument("--n-pcs", dest="n_pcs", type=int, default=50)
    b.add_argument("--knn-frac", dest="knn_frac", type=float, default=0.025)
    b.add_argument("--alpha", type=float, default=10.0)
    b.add_argument("--p", type=float, default=0.001)
    b.add_argument("--top-edges", dest="top_edges", type=int, default=2000)
    b.add_argument("--n-jobs", dest="n_jobs", type=int, default=4)
    b.add_argument("--outdir", required=True)
    b.set_defaults(func=cmd_build)

    q = sub.add_parser("perturb")
    q.add_argument("--oracle", required=True)
    q.add_argument("--tf", required=True)
    q.add_argument("--mode", default="ko", choices=["ko", "oe"])
    q.add_argument("--n-propagation", dest="n_propagation", type=int, default=3)
    q.add_argument("--n-neighbors", dest="n_neighbors", type=int, default=200)
    q.add_argument("--sigma-corr", dest="sigma_corr", type=float, default=0.05)
    q.add_argument("--n-grid", dest="n_grid", type=int, default=40)
    q.add_argument("--min-mass", dest="min_mass", type=float, default=0.01)
    q.add_argument("--scale", type=float, default=3.0)          # per-cell quiver
    q.add_argument("--grid-scale", dest="grid_scale", type=float, default=0.5)  # tutorial
    q.add_argument("--palette", default="default")
    q.add_argument("--dpi", type=int, default=150)
    q.add_argument("--outdir", required=True)
    q.set_defaults(func=cmd_perturb)

    # replot: re-render from a simulated oracle (cheap; only display params change)
    r = sub.add_parser("replot")
    r.add_argument("--oracle", required=True, help="oracle_sim.celloracle.oracle from perturb")
    r.add_argument("--tf", required=True)
    r.add_argument("--mode", default="ko", choices=["ko", "oe"])
    r.add_argument("--n-grid", dest="n_grid", type=int, default=40)
    r.add_argument("--n-neighbors", dest="n_neighbors", type=int, default=200)
    r.add_argument("--min-mass", dest="min_mass", type=float, default=0.01)
    r.add_argument("--scale", type=float, default=3.0)
    r.add_argument("--grid-scale", dest="grid_scale", type=float, default=0.5)
    r.add_argument("--palette", default="default")
    r.add_argument("--dpi", type=int, default=150)
    r.add_argument("--outdir", required=True)
    r.set_defaults(func=cmd_replot)

    args = p.parse_args()
    try:
        args.func(args)
    except Exception as e:
        _log(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
