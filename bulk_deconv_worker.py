#!/usr/bin/env python3
"""
bulk_deconv_worker.py — background worker for the bulk deconvolution methods
that use an scRNA-seq reference (BisqueRNA / MuSiC / DWLS / BayesPrism). Launched by pages/bulk_deconvolution.py.

Usage: python3 bulk_deconv_worker.py /path/to/job_dir

config.json:
    method: "BisqueRNA" | "MuSiC" | "DWLS" | "BayesPrism"
    bulk_expr: raw-count TSV, genes × samples (inside job_dir)
    h5ad: path of the scRNA-seq reference (h5ad)
    layer: "X (default)" | "raw.X" | a key of layers
    celltype_col: cell type column in adata.obs
    BisqueRNA / MuSiC: subject_col (individual ID column in adata.obs)
    DWLS:       diff_cutoff, pval_cutoff
    BayesPrism: key (malignant cell type, "" if none), ncores

Status: queued → processing → done / error (the page writes "cancelled")
Output: result.tsv (cell_type × sample), status.json, pipeline.log,
        nohup.out (R console output)
        MuSiC also writes music_allgene.tsv (Est.prop.allgene) and music_r2.tsv (r.squared.full)

The R code is what used to run inline in the page, moved here unchanged.
"""

import sys
import os
import json
import logging
import traceback
from datetime import datetime

import numpy as np
import pandas as pd


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    # Do not overwrite a job the page has already cancelled
    if status.get("status") == "cancelled":
        return
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


def _get_layer_X(ad, layer_name):
    if layer_name == "X (default)":
        return ad.X
    if layer_name == "raw.X":
        return ad.raw.X
    return ad.layers[layer_name]


def build_sc_from_h5ad(ad, layer_name, celltype_col):
    """AnnData → (sc_expr: genes × cells DataFrame, celltype_labels).
    Same as _build_sc_from_h5ad in the page."""
    _X = _get_layer_X(ad, layer_name)
    _var_idx = ad.var_names if layer_name != "raw.X" else ad.raw.var_names
    arr = _X.toarray() if hasattr(_X, "toarray") else np.asarray(_X)
    sc_expr = pd.DataFrame(arr.T, index=_var_idx, columns=ad.obs_names)
    labels = ad.obs[celltype_col].astype(str).values
    return sc_expr, labels


R_READ_BULK = '''
expr_mat <- as.matrix(read.table(expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
'''

R_DWLS_SIGNATURE = '''
suppressMessages({ library(DWLS) })
dir.create(dwls_sig_dir, showWarnings=FALSE, recursive=TRUE)
sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
cell_ids <- read.table(labels_file, sep="\t", header=TRUE, stringsAsFactors=FALSE)$cellType
# cell-type signature via MAST DE — using the MAST builder, independent of Seurat v5
Sig <- buildSignatureMatrixMAST(scdata=sc_expr_mat, id=cell_ids,
                                path=dwls_sig_dir,
                                diff.cutoff=dwls_diff_cutoff,
                                pval.cutoff=dwls_pval_cutoff)
'''

R_DWLS_SOLVE = '''
# solve each bulk sample with dampened WLS
samples <- colnames(expr_mat)
prop_list <- lapply(samples, function(s){
    tr <- trimData(Sig, expr_mat[, s])
    solveDampenedWLS(tr$sig, tr$bulk)
})
# align cell-type names across samples
all_ct <- colnames(Sig)
res_mat <- sapply(prop_list, function(p){ p[all_ct] })
rownames(res_mat) <- all_ct
colnames(res_mat) <- samples
res_mat[is.na(res_mat)] <- 0
'''

R_BAYESPRISM = '''
suppressMessages({ library(BayesPrism) })
sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
cell_ids <- read.table(labels_file, sep="\t", header=TRUE, stringsAsFactors=FALSE)$cellType
ref_cg  <- t(sc_expr_mat)          # cells × genes
mix_sg  <- t(expr_mat)             # samples × genes
key_arg <- if (nchar(bp_key) > 0 && bp_key %in% unique(cell_ids)) bp_key else NULL
prism <- new.prism(
    reference = ref_cg, mixture = mix_sg,
    input.type = "count.matrix",
    cell.type.labels = cell_ids,
    cell.state.labels = cell_ids,
    key = key_arg
)
bp_res <- run.prism(prism = prism, n.cores = bp_ncores)
theta <- get.fraction(bp = bp_res, which.theta = "final", state.or.type = "type")
res_mat <- t(theta)                # cell_type × sample
'''


R_BISQUE = '''
suppressMessages({ library(BisqueRNA); library(Biobase) })
sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
sc_meta_df <- read.table(sc_meta_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, stringsAsFactors=FALSE, quote="", comment.char="")

# Build the ExpressionSets
bulk_eset <- ExpressionSet(assayData = expr_mat)

sc_pheno <- AnnotatedDataFrame(sc_meta_df)
sc_eset <- ExpressionSet(assayData = sc_expr_mat, phenoData = sc_pheno)

res <- ReferenceBasedDecomposition(
    bulk.eset = bulk_eset,
    sc.eset = sc_eset,
    markers = NULL,
    use.overlap = FALSE
)
res_mat <- res$bulk.props  # cell types x samples
'''

R_MUSIC = '''
suppressMessages({
    library(MuSiC); library(Biobase); library(SingleCellExperiment)
})
sc_expr_mat <- as.matrix(read.table(sc_expr_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, quote="", comment.char=""))
sc_meta_df <- read.table(sc_meta_file, sep="\t", header=TRUE, row.names=1, check.names=FALSE, stringsAsFactors=FALSE, quote="", comment.char="")
sce <- SingleCellExperiment(
    assays = list(counts = sc_expr_mat),
    colData = DataFrame(cellType=sc_meta_df$cellType,
                        SubjectName=sc_meta_df$SubjectName,
                        row.names = rownames(sc_meta_df))
)
bulk_eset <- ExpressionSet(assayData = expr_mat)
res <- music_prop(
    bulk.mtx = exprs(bulk_eset), sc.sce = sce,
    clusters = "cellType", samples = "SubjectName", verbose = FALSE
)
# both weighted (recommended) and allgene (simple NNLS without cross-subject variance)
res_w <- t(res$Est.prop.weighted)    # cell_type × sample
res_a <- t(res$Est.prop.allgene)
r2 <- res$r.squared.full              # model fit per sample
res_mat <- res_w
'''


def main(job_dir):
    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("bulk_deconv")
    logger.info("Worker started: %s", job_dir)
    tmp_files = []

    try:
        with open(os.path.join(job_dir, "config.json")) as f:
            c = json.load(f)
        method = c["method"]
        if method not in ("BisqueRNA", "MuSiC", "DWLS", "BayesPrism"):
            raise ValueError(f"unsupported method: {method}")

        update_status(job_dir, status="processing", pid=os.getpid(),
                      started_at=now_iso(), progress_pct=5,
                      step="Reading the scRNA-seq reference (h5ad)...")

        import anndata
        ad = anndata.read_h5ad(c["h5ad"])
        sc_expr, sc_labels = build_sc_from_h5ad(ad, c["layer"], c["celltype_col"])
        # BisqueRNA / MuSiC also use the subject (individual) column
        uses_subject = method in ("BisqueRNA", "MuSiC")
        sc_meta = None
        if uses_subject:
            sc_meta = pd.DataFrame({
                "cellType": sc_labels,
                "SubjectName": ad.obs[c["subject_col"]].astype(str).values,
            }, index=ad.obs_names)
        del ad

        bulk_genes = pd.read_csv(c["bulk_expr"], sep="\t", index_col=0, usecols=[0]).index
        _sc_max = float(sc_expr.values.max())
        _common_g = set(sc_expr.index) & set(bulk_genes)
        _ct_counts = pd.Series(sc_labels).value_counts()
        diag = (
            f"- scRNA scale: max={_sc_max:.2f} → "
            f"{'log scale (needs raw counts)' if _sc_max < 30 else 'linear/counts'}\n"
            f"- shared genes: {len(_common_g):,} / scRNA {len(sc_expr.index):,} / bulk {len(bulk_genes):,}\n"
            f"- cell types: {len(_ct_counts)} (cells min/median/max = "
            f"{_ct_counts.min()}/{int(_ct_counts.median())}/{_ct_counts.max()})"
        )
        if uses_subject:
            diag += (
                f"\n- subjects: {sc_meta['SubjectName'].nunique()}"
                f"\n- {int((_ct_counts < 10).sum())} cell types have < 10 cells (unstable variance estimate)"
            )
        _min_common = 500 if method == "MuSiC" else 200
        if len(_common_g) < _min_common:
            diag += f"\n- ⚠️ Only {len(_common_g)} genes are shared. Check the gene ID type / species."
        logger.info("Diagnostics:\n%s", diag)
        update_status(job_dir, diagnostics=diag, progress_pct=10,
                      step="Writing the reference for R...")

        tmp_sc_expr = os.path.join(job_dir, "sc_expr.tsv")   # genes × cells
        tmp_labels = os.path.join(job_dir, "sc_labels.tsv")
        tmp_files += [tmp_sc_expr, tmp_labels]
        sc_expr.to_csv(tmp_sc_expr, sep="\t")
        pd.Series(sc_labels, name="cellType").to_csv(tmp_labels, sep="\t", index=False)
        tmp_sc_meta = os.path.join(job_dir, "sc_meta.tsv")
        if uses_subject:
            tmp_files.append(tmp_sc_meta)
            sc_meta.to_csv(tmp_sc_meta, sep="\t")
        del sc_expr

        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        from rpy2.robjects.conversion import localconverter
        import rpy2.rinterface_lib.callbacks as _cb

        # Send R console output straight to stdout (= nohup.out)
        def _console(s):
            sys.stdout.write(s)
            sys.stdout.flush()
        _cb.consolewrite_print = _console
        _cb.consolewrite_warnerror = _console

        ro.r.assign("expr_file", c["bulk_expr"])
        ro.r.assign("sc_expr_file", tmp_sc_expr)
        ro.r.assign("labels_file", tmp_labels)
        ro.r.assign("sc_meta_file", tmp_sc_meta)
        ro.r(R_READ_BULK)

        if method == "DWLS":
            ro.r.assign("dwls_sig_dir", os.path.join(job_dir, "dwls_sig"))
            ro.r.assign("dwls_diff_cutoff", float(c["diff_cutoff"]))
            ro.r.assign("dwls_pval_cutoff", float(c["pval_cutoff"]))
            update_status(job_dir, progress_pct=20,
                          step="DWLS: building cell-type signatures with MAST...")
            ro.r(R_DWLS_SIGNATURE)
            update_status(job_dir, progress_pct=80,
                          step="DWLS: solving each sample with dampened WLS...")
            ro.r(R_DWLS_SOLVE)
            score_label = "DWLS proportion (dampened WLS, sum to 1)"
        elif method == "BisqueRNA":
            update_status(job_dir, progress_pct=20,
                          step="BisqueRNA: running the reference-based decomposition...")
            ro.r(R_BISQUE)
            score_label = "BisqueRNA proportion (sum to 1)"
        elif method == "MuSiC":
            update_status(job_dir, progress_pct=20,
                          step="MuSiC: running music_prop...")
            ro.r(R_MUSIC)
            score_label = "MuSiC weighted proportion (sum to 1)"
        else:
            _malignant = c.get("key") or ""
            ro.r.assign("bp_ncores", int(c["ncores"]))
            ro.r.assign("bp_key", str(_malignant))
            update_status(job_dir, progress_pct=20,
                          step=f"BayesPrism: running Gibbs sampling (n.cores={int(c['ncores'])})...")
            ro.r(R_BAYESPRISM)
            score_label = (
                "BayesPrism proportion (Bayesian, sum to 1"
                + (f"; malignant={_malignant}" if _malignant else "") + ")"
            )

        with localconverter(ro.default_converter + pandas2ri.converter):
            res_df = ro.conversion.rpy2py(ro.r("as.data.frame(res_mat)"))
            if method == "MuSiC":
                res_allgene = ro.conversion.rpy2py(ro.r("as.data.frame(res_a)"))
                r2_vec = ro.conversion.rpy2py(ro.r("as.data.frame(r2)"))
        if method == "MuSiC":
            res_allgene.to_csv(os.path.join(job_dir, "music_allgene.tsv"), sep="\t")
            r2_vec.to_csv(os.path.join(job_dir, "music_r2.tsv"), sep="\t")
        res_df.index.name = "cell_type"
        result_path = os.path.join(job_dir, "result.tsv")
        res_df.to_csv(result_path, sep="\t")

        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(), score_label=score_label,
                      result=result_path,
                      step=f"Complete: {res_df.shape[0]} cell types × {res_df.shape[1]} samples")
        logger.info("Done: %s", result_path)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=f"{type(e).__name__}: {e}")
    finally:
        # Do not keep the large intermediates (dense TSV, copy of an uploaded h5ad)
        try:
            if c.get("h5ad_is_copy"):
                tmp_files.append(c["h5ad"])
        except Exception:
            pass
        for p in tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 bulk_deconv_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
