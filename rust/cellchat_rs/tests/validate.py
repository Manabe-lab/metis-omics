"""Validate the cellchat_rs kernels against the original implementations.

Run from the streamlit root:
    python rust/cellchat_rs/tests/validate.py [path/to/test.h5ad] [groupby]

1. r_sample_perm     vs R  set.seed(); replicate(nboot, sample.int(n))   (must be identical)
2. wilcoxauc         vs R  presto::wilcoxauc (dense path = presto_f32_ranks=True, dgCMatrix path = exact ranks)
3. perm_group_means  vs numpy precompute_gene_expressions (pages/cellchat.py)
"""
import os, sys, time, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd, scanpy as sc
import cellchat_rs as rs
import rpy2.robjects as ro
from rpy2.robjects import numpy2ri

h5 = sys.argv[1] if len(sys.argv) > 1 else "FibMac.h5ad"
groupby = sys.argv[2] if len(sys.argv) > 2 else "cellident"
ok = True

# ---- 1. sample.int ---------------------------------------------------------
print("== 1. r_sample_perm vs R sample.int")
for n, nboot, seed in [(1, 3, 1), (2, 5, 1), (7, 4, 42), (700, 100, 1), (4097, 20, 123), (65536, 3, 7), (70001, 3, 2024), (300000, 2, 1)]:
    ro.r(f"set.seed({seed})")
    r = np.array(ro.r(f"replicate({nboot}, sample.int({n}, size = {n}))")).astype(np.int64).reshape(n, nboot, order="F") - 1
    p = rs.r_sample_perm(n, nboot, seed)
    same = np.array_equal(r, p)
    ok &= same
    print(f"   n={n:6d} nboot={nboot:3d} seed={seed:5d}: {'IDENTICAL' if same else 'MISMATCH'}")

# ---- data ------------------------------------------------------------------
a = sc.read_h5ad(h5)
X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
nz = np.where(np.asarray((X > 0).sum(0)).ravel() > 0)[0]
# 1500 expressed genes spread over the whole range (includes very sparse ones)
X = np.ascontiguousarray(X[:, nz[np.linspace(0, len(nz) - 1, min(1500, len(nz))).astype(int)]], dtype=np.float64)
lab = pd.Categorical(a.obs[groupby].astype(str))
codes = lab.codes.astype(np.int64)
print(f"data: {X.shape[0]} cells x {X.shape[1]} genes, {len(lab.categories)} groups")

# ---- 2. wilcoxauc ----------------------------------------------------------
print("== 2. wilcoxauc vs presto::wilcoxauc")
ro.r("suppressMessages(library(presto))")
from rpy2.robjects.conversion import localconverter
with localconverter(ro.default_converter + numpy2ri.converter):
    ro.globalenv["Xm"] = ro.conversion.py2rpy(np.asfortranarray(X.T))  # features x cells
ro.globalenv["yy"] = ro.StrVector(list(lab.astype(str)))
ro.r('rownames(Xm) <- paste0("f", seq_len(nrow(Xm))); colnames(Xm) <- paste0("c", seq_len(ncol(Xm)))')
grp = ",".join('"%s"' % c for c in lab.categories)
Xc = np.ascontiguousarray(X.T)
for label, rexpr, f32 in [("presto dense matrix path  vs rust presto_f32_ranks=True ", f"presto::wilcoxauc(Xm, yy, groups_use = c({grp}))", True),
                          ("presto dgCMatrix path     vs rust presto_f32_ranks=False", f'presto::wilcoxauc(as(Xm, "dgCMatrix"), yy, groups_use = c({grp}))', False)]:
    t0 = time.time(); ro.r(f"res <- {rexpr}"); t_r = time.time() - t0
    t0 = time.time(); w = rs.wilcoxauc(Xc, codes, len(lab.categories), presto_f32_ranks=f32); t_rs = time.time() - t0
    r_group = np.array(ro.r("as.character(res$group)")); r_feat = np.array(ro.r("as.character(res$feature)"))
    # R sorts factor levels by locale collation, pandas by code point: align rows by (group, feature)
    key_r = pd.MultiIndex.from_arrays([r_group, r_feat])
    key_m = pd.MultiIndex.from_arrays([np.asarray(lab.categories)[w["group_idx"]], np.array([f"f{i+1}" for i in w["feature_idx"]])])
    pos = pd.Series(np.arange(len(key_m)), index=key_m).reindex(key_r).values
    same_rows = not np.isnan(pos).any(); ok &= same_rows; pos = pos.astype(int)
    print(f"   -- {label}: same (group, feature) rows={same_rows}  (R {t_r:.2f}s, rust {t_rs:.3f}s)")
    for col in ["avgExpr", "logFC", "statistic", "auc", "pval", "padj", "pct_in", "pct_out"]:
        r = np.array(ro.r(f"res${col}"), dtype=float); m = w[col][pos]
        nan_same = np.array_equal(np.isnan(r), np.isnan(m))
        f = ~np.isnan(r)
        absd = np.max(np.abs(r[f] - m[f])) if f.any() else 0.0
        reld = np.max(np.abs(r[f] - m[f]) / np.maximum(np.abs(r[f]), 1e-300)) if f.any() else 0.0
        good = nan_same and (absd < 1e-9 or reld < 1e-9)
        ok &= good
        print(f"      {col:10s} max|abs diff|={absd:.3e} max rel={reld:.3e} NaN pattern same={nan_same} -> {'OK' if good else 'FAIL'}")
    for thr in (0.05, 0.01):
        rp = np.array(ro.r("res$pval")); same = np.array_equal(rp < thr, w["pval"][pos] < thr)
        ok &= same
        print(f"      pval < {thr}: identical calls = {same} ({int((rp < thr).sum())} significant)")

# ---- 3. perm_group_means ---------------------------------------------------
print("== 3. perm_group_means vs numpy precompute_gene_expressions")
import pages.cellchat as cc
cell_types = np.array(sorted(pd.Series(lab.astype(str)).unique()))
labels = pd.Series(np.asarray(lab.astype(str)))
code2 = pd.Categorical(labels, categories=cell_types).codes.astype(np.int64)
data = np.ascontiguousarray(X / X.max())
nboot = 20
perm = rs.r_sample_perm(X.shape[0], nboot, 1)
for fun in ["triMean", "truncatedMean", "mean"]:
    t0 = time.time(); ref = cc.precompute_gene_expressions(data, labels, perm, cell_types, None, nboot, fun_type=fun, trim=0.1); t_np = time.time() - t0
    t0 = time.time(); got = rs.perm_group_means(data, code2, perm, len(cell_types), fun, 0.1); t_rs = time.time() - t0
    d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    nbit = int((ref != got).sum())
    good = d.max() < 1e-6
    ok &= good
    print(f"   {fun:14s} shape={got.shape} bit-identical={nbit == 0} (n differing={nbit}/{ref.size}) max|diff|={d.max():.3e}  numpy {t_np:.2f}s rust {t_rs:.3f}s -> {'OK' if good else 'FAIL'}")

print("ALL OK" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
