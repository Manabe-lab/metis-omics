//! Rust-native kernels for the metis CellChat page (pages/cellchat.py).
//!
//! Every function here is a port of an existing, validated code path; none of
//! them introduces a new statistical method:
//!
//! * `perm_group_means`  – port of `precompute_gene_expressions` (numpy):
//!   per-permutation cluster summaries (triMean / truncatedMean / mean).
//! * `lr_perm_pvals`     – port of the per-LR-pair permutation loop of
//!   `cellchat_analysis` (R CellChat `computeCommunProb` bootstrap).
//! * `wilcoxauc`         – port of R `presto::wilcoxauc` (dense matrix path).
//! * `centrality`        – port of the igraph / sna centrality measures used by
//!   `netAnalysis_computeCentrality`.
//! * `r_sample_perm`     – port of R `set.seed(s); replicate(nboot, sample.int(n))`
//!   (Mersenne-Twister + rejection sampling, R >= 3.6 defaults).
//!
//! The Python side validates each of these against the original implementation
//! (see rust/cellchat_rs/tests/validate.py).

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, Axis};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

fn build_pool(n_threads: usize) -> PyResult<rayon::ThreadPool> {
    let mut b = rayon::ThreadPoolBuilder::new();
    if n_threads > 0 {
        b = b.num_threads(n_threads);
    }
    b.build().map_err(|e| PyValueError::new_err(format!("thread pool: {e}")))
}

// ---------------------------------------------------------------------------
// 1. Per-permutation cluster summaries
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum FunType {
    TriMean,
    TruncatedMean,
    Mean,
}

/// numpy `_lerp` used by np.quantile(method="linear") (== R quantile type 7).
#[inline]
fn np_lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// np.quantile(sorted, q, method="linear") on an already sorted slice.
#[inline]
fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    let n = s.len();
    let virt = q * (n as f64 - 1.0);
    let prev = virt.floor();
    let gamma = virt - prev;
    let i0 = (prev as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    np_lerp(s[i0], s[i1], gamma)
}

fn perm_group_means_impl(
    data: ArrayView2<f64>,   // cells x genes
    labels: ArrayView1<i64>, // cluster code per cell (0..K-1, <0 = none)
    perm: ArrayView2<i64>,   // cells x nboot
    n_clusters: usize,
    fun: FunType,
    trim: f64,
) -> Result<Array3<f32>, String> {
    let n_cells = data.nrows();
    let n_genes = data.ncols();
    let nboot = perm.ncols();
    if labels.len() != n_cells || perm.nrows() != n_cells {
        return Err("labels / permutation length does not match number of cells".into());
    }
    const NONE: u32 = u32::MAX;

    // Permuted label of every cell for every permutation:
    // group_boot = cell_labels.values[permutation[:, j]]
    let mut plab = vec![NONE; nboot * n_cells];
    for j in 0..nboot {
        for c in 0..n_cells {
            let src = perm[[c, j]];
            if src < 0 || src as usize >= n_cells {
                return Err(format!("permutation index out of range: {src}"));
            }
            let l = labels[src as usize];
            if l >= 0 {
                if l as usize >= n_clusters {
                    return Err(format!("label code out of range: {l}"));
                }
                plab[j * n_cells + c] = l as u32;
            }
        }
    }
    // Cluster sizes are invariant under permutation of the labels.
    let mut sizes = vec![0usize; n_clusters];
    for c in 0..n_cells {
        let l = plab[c];
        if l != NONE {
            sizes[l as usize] += 1;
        }
    }
    let mut offsets = vec![0usize; n_clusters + 1];
    for k in 0..n_clusters {
        offsets[k + 1] = offsets[k] + sizes[k];
    }

    // out[g, k, j]
    let mut out = Array3::<f32>::zeros((n_genes, n_clusters, nboot));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(g, mut out_g)| {
            let col: Vec<f64> = data.column(g).iter().copied().collect();
            let has_nan = col.iter().any(|v| v.is_nan());
            match fun {
                FunType::Mean => {
                    // np.mean(data_subset, axis=0): sequential accumulation in
                    // ascending cell order.
                    let mut sums = vec![0f64; n_clusters];
                    for j in 0..nboot {
                        sums.iter_mut().for_each(|s| *s = 0.0);
                        let pl = &plab[j * n_cells..(j + 1) * n_cells];
                        for c in 0..n_cells {
                            let l = pl[c];
                            if l != NONE {
                                sums[l as usize] += col[c];
                            }
                        }
                        for k in 0..n_clusters {
                            if sizes[k] > 0 {
                                out_g[[k, j]] = (sums[k] / sizes[k] as f64) as f32;
                            }
                        }
                    }
                }
                FunType::TriMean | FunType::TruncatedMean => {
                    // Sort the gene once; for each permutation distribute the
                    // sorted values into per-cluster buffers (each buffer is
                    // then already sorted).
                    let mut order: Vec<u32> = (0..n_cells as u32).collect();
                    order.sort_by(|&a, &b| col[a as usize].total_cmp(&col[b as usize]));
                    let sorted_vals: Vec<f64> = order.iter().map(|&c| col[c as usize]).collect();
                    let mut buf = vec![0f64; offsets[n_clusters]];
                    let mut cursor = vec![0usize; n_clusters];
                    for j in 0..nboot {
                        cursor.copy_from_slice(&offsets[..n_clusters]);
                        let pl = &plab[j * n_cells..(j + 1) * n_cells];
                        for (r, &c) in order.iter().enumerate() {
                            let l = pl[c as usize];
                            if l != NONE {
                                let p = &mut cursor[l as usize];
                                buf[*p] = sorted_vals[r];
                                *p += 1;
                            }
                        }
                        for k in 0..n_clusters {
                            let n = sizes[k];
                            if n == 0 {
                                continue;
                            }
                            let s = &buf[offsets[k]..offsets[k + 1]];
                            let v = if has_nan && s[n - 1].is_nan() {
                                f64::NAN
                            } else if fun == FunType::TriMean {
                                let q1 = quantile_sorted(s, 0.25);
                                let q2 = quantile_sorted(s, 0.5);
                                let q3 = quantile_sorted(s, 0.75);
                                (q1 + 2.0 * q2 + q3) / 4.0
                            } else {
                                // scipy.stats.trim_mean(x, proportiontocut=trim)
                                let lower = (trim * n as f64) as usize;
                                let upper = n - lower;
                                if lower >= upper {
                                    f64::NAN
                                } else {
                                    let sl = &s[lower..upper];
                                    sl.iter().sum::<f64>() / sl.len() as f64
                                }
                            };
                            out_g[[k, j]] = v as f32;
                        }
                    }
                }
            }
        });
    Ok(out)
}

/// perm_group_means(data, labels, perm, n_clusters, fun_type, trim=0.1, n_threads=0)
///
/// Port of `precompute_gene_expressions`. Returns float32 (genes, clusters, nboot).
/// `fun_type`: "triMean", "truncatedMean"; anything else -> arithmetic mean
/// (same dispatch as `apply_mean_function`).
#[pyfunction]
#[pyo3(signature = (data, labels, perm, n_clusters, fun_type, trim=0.1, n_threads=0))]
fn perm_group_means<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    labels: PyReadonlyArray1<'py, i64>,
    perm: PyReadonlyArray2<'py, i64>,
    n_clusters: usize,
    fun_type: &str,
    trim: f64,
    n_threads: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let fun = match fun_type {
        "triMean" => FunType::TriMean,
        "truncatedMean" => FunType::TruncatedMean,
        _ => FunType::Mean,
    };
    let (d, l, p) = (data.as_array(), labels.as_array(), perm.as_array());
    let pool = build_pool(n_threads)?;
    let res = py
        .allow_threads(|| pool.install(|| perm_group_means_impl(d, l, p, n_clusters, fun, trim)))
        .map_err(PyValueError::new_err)?;
    Ok(res.into_pyarray_bound(py))
}

// ---------------------------------------------------------------------------
// 2. LR-pair permutation p-values
// ---------------------------------------------------------------------------

/// Expression vector of a ligand/receptor (single gene or complex) in one
/// permutation. Complex = geometric mean with R `geometricMean` zero-masking
/// (any subunit <= 0 -> 0).
#[inline]
fn lr_vector(expr: &ArrayView3<f32>, idx: &[usize], is_complex: bool, j: usize, out: &mut [f64]) {
    let k = out.len();
    if !is_complex {
        match idx.first() {
            Some(&g) => {
                for c in 0..k {
                    out[c] = expr[[g, c, j]] as f64;
                }
            }
            None => out.iter_mut().for_each(|v| *v = 0.0),
        }
        return;
    }
    if idx.is_empty() {
        out.iter_mut().for_each(|v| *v = 0.0);
        return;
    }
    for c in 0..k {
        let mut ok = true;
        let mut s = 0f64;
        for &g in idx {
            let v = expr[[g, c, j]] as f64;
            if !(v > 0.0) {
                ok = false;
                break;
            }
            s += v.ln();
        }
        out[c] = if ok { (s / idx.len() as f64).exp() } else { 0.0 };
    }
}

#[allow(clippy::too_many_arguments)]
fn lr_perm_pvals_impl(
    expr: ArrayView3<f32>,  // genes x K x nboot
    pnull: ArrayView3<f64>, // K x K x nLR
    lig_idx: &[Vec<usize>],
    lig_kind: &[i8], // 0 single gene, 1 complex, -1 unknown
    rec_idx: &[Vec<usize>],
    rec_kind: &[i8],
    co_a: &[Vec<usize>],
    co_i: &[Vec<usize>],
    agonist: &[Vec<usize>],
    antagonist: &[Vec<usize>],
    p4l: Option<ArrayView2<f64>>, // nLR x K
    p4r: Option<ArrayView2<f64>>,
    kh: f64,
    n: f64,
    tol: f64,
) -> Array3<f64> {
    let k = pnull.shape()[0];
    let n_lr = pnull.shape()[2];
    let nboot = expr.shape()[2];
    let kn = kh.powf(n);

    // per-LR result: K*K p-values (row-major, sender x receiver)
    let per_lr: Vec<Vec<f64>> = (0..n_lr)
        .into_par_iter()
        .map(|i| {
            let mut pv = vec![1.0f64; k * k];
            let mut total = 0f64;
            for a in 0..k {
                for b in 0..k {
                    total += pnull[[a, b, i]];
                }
            }
            // np.sum(Pnull) == 0  or  ligand/receptor not resolvable -> p = 1
            if total == 0.0 || lig_kind[i] < 0 || rec_kind[i] < 0 {
                return pv;
            }
            let mut l = vec![0f64; k];
            let mut r = vec![0f64; k];
            let mut ago = vec![1f64; k];
            let mut ant = vec![1f64; k];
            let mut reject = vec![0u32; k * k];
            for j in 0..nboot {
                lr_vector(&expr, &lig_idx[i], lig_kind[i] == 1, j, &mut l);
                lr_vector(&expr, &rec_idx[i], rec_kind[i] == 1, j, &mut r);
                // co-receptors: R * prod(1 + coA) / prod(1 + coI)
                if !co_a[i].is_empty() {
                    for c in 0..k {
                        let mut p = 1f64;
                        for &g in &co_a[i] {
                            p *= 1.0 + expr[[g, c, j]] as f64;
                        }
                        r[c] *= p;
                    }
                }
                if !co_i[i].is_empty() {
                    for c in 0..k {
                        let mut p = 1f64;
                        for &g in &co_i[i] {
                            p *= 1.0 + expr[[g, c, j]] as f64;
                        }
                        r[c] /= if p > 0.0 { p } else { 1.0 };
                    }
                }
                let has_ago = !agonist[i].is_empty();
                if has_ago {
                    for c in 0..k {
                        let mut p = 1f64;
                        for &g in &agonist[i] {
                            let xn = (expr[[g, c, j]] as f64).powf(n);
                            p *= 1.0 + xn / (kn + xn);
                        }
                        ago[c] = p;
                    }
                }
                let has_ant = !antagonist[i].is_empty();
                if has_ant {
                    for c in 0..k {
                        let mut p = 1f64;
                        for &g in &antagonist[i] {
                            let xn = (expr[[g, c, j]] as f64).powf(n);
                            p *= kn / (kn + xn);
                        }
                        ant[c] = p;
                    }
                }
                for a in 0..k {
                    for b in 0..k {
                        // P1: Hill(outer(L, R))
                        let xn = (l[a] * r[b]).powf(n);
                        let mut p = xn / (kn + xn);
                        if has_ago {
                            p *= ago[a] * ago[b];
                        }
                        if has_ant {
                            p *= ant[a] * ant[b];
                        }
                        if let (Some(pl), Some(pr)) = (&p4l, &p4r) {
                            p *= pl[[i, a]] * pr[[i, b]];
                        }
                        if p - pnull[[a, b, i]] > tol {
                            reject[a * k + b] += 1;
                        }
                    }
                }
            }
            for (p, &rj) in pv.iter_mut().zip(reject.iter()) {
                *p = rj as f64 / nboot as f64;
            }
            pv
        })
        .collect();

    let mut out = Array3::<f64>::zeros((k, k, n_lr));
    for (i, pv) in per_lr.iter().enumerate() {
        for a in 0..k {
            for b in 0..k {
                out[[a, b, i]] = pv[a * k + b];
            }
        }
    }
    out
}

/// lr_perm_pvals(expr, pnull, lig_idx, lig_kind, rec_idx, rec_kind, co_a, co_i,
///               agonist, antagonist, p4l, p4r, k, n, tol=0.0, n_threads=0)
///
/// Port of the bootstrap part of the LR loop in `cellchat_analysis`:
/// p[a, b, i] = #{ j : Pboot_j[a, b] - Pnull[a, b, i] > tol } / nboot.
#[pyfunction]
#[pyo3(signature = (expr, pnull, lig_idx, lig_kind, rec_idx, rec_kind, co_a, co_i, agonist, antagonist, p4l, p4r, k, n, tol=0.0, n_threads=0))]
#[allow(clippy::too_many_arguments)]
fn lr_perm_pvals<'py>(
    py: Python<'py>,
    expr: PyReadonlyArray3<'py, f32>,
    pnull: PyReadonlyArray3<'py, f64>,
    lig_idx: Vec<Vec<usize>>,
    lig_kind: Vec<i8>,
    rec_idx: Vec<Vec<usize>>,
    rec_kind: Vec<i8>,
    co_a: Vec<Vec<usize>>,
    co_i: Vec<Vec<usize>>,
    agonist: Vec<Vec<usize>>,
    antagonist: Vec<Vec<usize>>,
    p4l: Option<PyReadonlyArray2<'py, f64>>,
    p4r: Option<PyReadonlyArray2<'py, f64>>,
    k: f64,
    n: f64,
    tol: f64,
    n_threads: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let e = expr.as_array();
    let pn = pnull.as_array();
    let n_lr = pn.shape()[2];
    let n_genes = e.shape()[0];
    if pn.shape()[0] != e.shape()[1] || pn.shape()[1] != e.shape()[1] {
        return Err(PyValueError::new_err("pnull must be (K, K, nLR) with K = expr.shape[1]"));
    }
    for (name, v) in [
        ("lig_idx", &lig_idx),
        ("rec_idx", &rec_idx),
        ("co_a", &co_a),
        ("co_i", &co_i),
        ("agonist", &agonist),
        ("antagonist", &antagonist),
    ] {
        if v.len() != n_lr {
            return Err(PyValueError::new_err(format!("{name} must have nLR entries")));
        }
        if v.iter().flatten().any(|&g| g >= n_genes) {
            return Err(PyValueError::new_err(format!("{name}: gene index out of range")));
        }
    }
    if lig_kind.len() != n_lr || rec_kind.len() != n_lr {
        return Err(PyValueError::new_err("lig_kind / rec_kind must have nLR entries"));
    }
    let p4l_a = p4l.as_ref().map(|a| a.as_array());
    let p4r_a = p4r.as_ref().map(|a| a.as_array());
    for a in [&p4l_a, &p4r_a].into_iter().flatten() {
        if a.nrows() != n_lr || a.ncols() != e.shape()[1] {
            return Err(PyValueError::new_err("p4l / p4r must be (nLR, K)"));
        }
    }
    let pool = build_pool(n_threads)?;
    let res = py.allow_threads(|| {
        pool.install(|| {
            lr_perm_pvals_impl(
                e, pn, &lig_idx, &lig_kind, &rec_idx, &rec_kind, &co_a, &co_i, &agonist, &antagonist,
                p4l_a, p4r_a, k, n, tol,
            )
        })
    });
    Ok(res.into_pyarray_bound(py))
}

// ---------------------------------------------------------------------------
// 3. presto::wilcoxauc (dense path)
// ---------------------------------------------------------------------------

struct FeatStat {
    ustat: Vec<f64>,
    tie_term: f64, // sum(t^3 - t)
    gsum: Vec<f64>,
    gnnz: Vec<f64>,
}

/// R p.adjust(p, "BH") — NaN entries are excluded from n and stay NaN.
fn p_adjust_bh(p: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..p.len()).filter(|&i| !p[i].is_nan()).collect();
    let n = idx.len() as f64;
    let mut out = vec![f64::NAN; p.len()];
    // order(p, decreasing = TRUE) (stable)
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let mut cummin = f64::INFINITY;
    for (rank_desc, &i) in idx.iter().enumerate() {
        let i_rank = n - rank_desc as f64; // n, n-1, ..., 1
        let v = n / i_rank * p[i];
        if v < cummin {
            cummin = v;
        }
        out[i] = cummin.min(1.0);
    }
    out
}

/// wilcoxauc(x, groups, n_groups, presto_f32_ranks=True, n_threads=0) -> dict of 1-D arrays
///
/// Port of `presto::wilcoxauc.default` for a dense features x cells matrix.
/// `presto_f32_ranks=true` (default) reproduces the single-precision rank
/// arithmetic of presto's dense-matrix path, i.e. the numbers R CellChat's
/// identifyOverExpressedGenes actually uses; `false` uses exact mid-ranks
/// (same as presto's dgCMatrix path and scipy.stats.mannwhitneyu).
/// `groups` holds the factor code (0..n_groups-1) of every cell. Rows are
/// ordered as presto's tidy output: group-major, feature-minor. Keys:
/// feature_idx, group_idx, avgExpr, logFC, statistic, auc, pval, padj,
/// pct_in, pct_out.
#[pyfunction]
#[pyo3(signature = (x, groups, n_groups, presto_f32_ranks=true, n_threads=0))]
fn wilcoxauc<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    groups: PyReadonlyArray1<'py, i64>,
    n_groups: usize,
    presto_f32_ranks: bool,
    n_threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xa = x.as_array();
    let ga = groups.as_array();
    let n_feat = xa.nrows();
    let n_cells = xa.ncols();
    if ga.len() != n_cells {
        return Err(PyValueError::new_err("groups length must equal number of columns of x"));
    }
    if ga.iter().any(|&g| g < 0 || g as usize >= n_groups) {
        return Err(PyValueError::new_err("group code out of range"));
    }
    let g: Vec<usize> = ga.iter().map(|&v| v as usize).collect();
    let mut gsize = vec![0f64; n_groups];
    for &gi in &g {
        gsize[gi] += 1.0;
    }
    if gsize.iter().filter(|&&s| s > 0.0).count() < 2 {
        return Err(PyValueError::new_err("Must have at least 2 groups defined."));
    }
    let nn = n_cells as f64;
    let pool = build_pool(n_threads)?;

    let stats: Vec<FeatStat> = py.allow_threads(|| {
        pool.install(|| {
            (0..n_feat)
                .into_par_iter()
                .map(|f| {
                    let row: Vec<f64> = xa.row(f).iter().copied().collect();
                    let mut order: Vec<u32> = (0..n_cells as u32).collect();
                    order.sort_unstable_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]));
                    let mut rsum = vec![0f64; n_groups];
                    let mut tie_term = 0f64;
                    let mut s = 0usize;
                    while s < n_cells {
                        let v = row[order[s] as usize];
                        let mut e = s + 1;
                        while e < n_cells && row[order[e] as usize] == v {
                            e += 1;
                        }
                        // average rank of the tie block [s, e) (1-based)
                        let avg = if presto_f32_ranks {
                            // presto's dense path (cpp_rank_matrix_dense) accumulates the
                            // 0-based positions of a tie block in single precision and
                            // divides in single precision. Once the running sum passes
                            // 2^24 (tie blocks of more than ~5,800 cells) the rank is
                            // slightly off; this reproduces presto bit for bit.
                            let mut acc = 0f32;
                            for q in s..e {
                                acc += q as f32;
                            }
                            (acc / (e - s) as f32 + 1f32) as f64
                        } else {
                            (s + 1 + e) as f64 / 2.0
                        };
                        let t = (e - s) as f64;
                        if e - s > 1 {
                            tie_term += t * t * t - t;
                        }
                        for &c in &order[s..e] {
                            rsum[g[c as usize]] += avg;
                        }
                        s = e;
                    }
                    let mut gsum = vec![0f64; n_groups];
                    let mut gnnz = vec![0f64; n_groups];
                    for c in 0..n_cells {
                        let v = row[c];
                        gsum[g[c]] += v;
                        if v != 0.0 {
                            gnnz[g[c]] += 1.0;
                        }
                    }
                    let ustat = (0..n_groups)
                        .map(|k| rsum[k] - gsize[k] * (gsize[k] + 1.0) / 2.0)
                        .collect();
                    FeatStat { ustat, tie_term, gsum, gnnz }
                })
                .collect()
        })
    });

    let n_out = n_feat * n_groups;
    let mut feature_idx = Array1::<i64>::zeros(n_out);
    let mut group_idx = Array1::<i64>::zeros(n_out);
    let mut avg_expr = Array1::<f64>::zeros(n_out);
    let mut logfc = Array1::<f64>::zeros(n_out);
    let mut statistic = Array1::<f64>::zeros(n_out);
    let mut auc = Array1::<f64>::zeros(n_out);
    let mut pval = Array1::<f64>::zeros(n_out);
    let mut padj = Array1::<f64>::zeros(n_out);
    let mut pct_in = Array1::<f64>::zeros(n_out);
    let mut pct_out = Array1::<f64>::zeros(n_out);

    let x1 = nn * nn * nn - nn;
    let x2 = 1.0 / (12.0 * (nn * nn - nn));
    for k in 0..n_groups {
        let n1n2 = gsize[k] * (nn - gsize[k]);
        let mut pcol = vec![0f64; n_feat];
        for f in 0..n_feat {
            let st = &stats[f];
            let o = k * n_feat + f;
            let u = st.ustat[k];
            // compute_pval(): continuity-corrected normal approximation
            let mut z = u - 0.5 * n1n2;
            let sgn = if z > 0.0 {
                1.0
            } else if z < 0.0 {
                -1.0
            } else {
                0.0
            };
            z -= sgn * 0.5;
            let rhs = (x1 - st.tie_term) * x2;
            let usigma = (n1n2 * rhs).sqrt();
            let zz = z / usigma;
            // 2 * pnorm(-|z|) = erfc(|z| / sqrt(2))
            let p = if zz.is_nan() {
                f64::NAN
            } else {
                libm::erfc(zz.abs() / std::f64::consts::SQRT_2)
            };
            pcol[f] = p;
            let total_sum: f64 = st.gsum.iter().sum();
            let total_nnz: f64 = st.gnnz.iter().sum();
            let mean_in = st.gsum[k] / gsize[k];
            feature_idx[o] = f as i64;
            group_idx[o] = k as i64;
            avg_expr[o] = mean_in;
            logfc[o] = mean_in - (total_sum - st.gsum[k]) / (nn - gsize[k]);
            statistic[o] = u;
            auc[o] = u / n1n2;
            pval[o] = p;
            pct_in[o] = 100.0 * st.gnnz[k] / gsize[k];
            pct_out[o] = 100.0 * (total_nnz - st.gnnz[k]) / (nn - gsize[k]);
        }
        let adj = p_adjust_bh(&pcol);
        for f in 0..n_feat {
            padj[k * n_feat + f] = adj[f];
        }
    }

    let d = PyDict::new_bound(py);
    d.set_item("feature_idx", feature_idx.into_pyarray_bound(py))?;
    d.set_item("group_idx", group_idx.into_pyarray_bound(py))?;
    d.set_item("avgExpr", avg_expr.into_pyarray_bound(py))?;
    d.set_item("logFC", logfc.into_pyarray_bound(py))?;
    d.set_item("statistic", statistic.into_pyarray_bound(py))?;
    d.set_item("auc", auc.into_pyarray_bound(py))?;
    d.set_item("pval", pval.into_pyarray_bound(py))?;
    d.set_item("padj", padj.into_pyarray_bound(py))?;
    d.set_item("pct_in", pct_in.into_pyarray_bound(py))?;
    d.set_item("pct_out", pct_out.into_pyarray_bound(py))?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// 4. R-compatible set.seed() + sample.int()
// ---------------------------------------------------------------------------

/// R's Mersenne-Twister (RNG.c), seeded like `set.seed(seed)`.
struct RMersenne {
    mt: [u32; 624],
    mti: usize,
}

impl RMersenne {
    fn new(seed: u32) -> Self {
        // RNG_Init: initial scrambling, then fill i_seed[0..625] with an LCG.
        let mut s = seed;
        for _ in 0..50 {
            s = s.wrapping_mul(69069).wrapping_add(1);
        }
        let mut i_seed = [0u32; 625];
        for v in i_seed.iter_mut() {
            s = s.wrapping_mul(69069).wrapping_add(1);
            *v = s;
        }
        // FixupSeeds: dummy[0] = mti = N (i_seed[0] is the position counter).
        let mut mt = [0u32; 624];
        mt.copy_from_slice(&i_seed[1..]);
        RMersenne { mt, mti: 624 }
    }

    fn genrand(&mut self) -> f64 {
        const N: usize = 624;
        const M: usize = 397;
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        if self.mti >= N {
            let mag = |y: u32| if y & 1 == 1 { MATRIX_A } else { 0 };
            for kk in 0..N - M {
                let y = (self.mt[kk] & UPPER) | (self.mt[kk + 1] & LOWER);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ mag(y);
            }
            for kk in N - M..N - 1 {
                let y = (self.mt[kk] & UPPER) | (self.mt[kk + 1] & LOWER);
                self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ mag(y);
            }
            let y = (self.mt[N - 1] & UPPER) | (self.mt[0] & LOWER);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ mag(y);
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y as f64 * 2.328_306_436_538_696_3e-10
    }

    /// unif_rand(): MT_genrand() passed through fixup() to stay in (0, 1).
    fn unif_rand(&mut self) -> f64 {
        const I2_32M1: f64 = 2.328_306_437_080_797e-10;
        let v = self.genrand();
        if v <= 0.0 {
            return 0.5 * I2_32M1;
        }
        if 1.0 - v <= 0.0 {
            return 1.0 - 0.5 * I2_32M1;
        }
        v
    }

    /// rbits() from R's RNG.c
    fn rbits(&mut self, bits: i32) -> f64 {
        let mut v: i64 = 0;
        let mut n = 0;
        while n <= bits {
            let v1 = (self.unif_rand() * 65536.0).floor() as i64;
            v = v.wrapping_mul(65536).wrapping_add(v1);
            n += 16;
        }
        if bits < 64 {
            v &= (1i64 << bits) - 1;
        }
        v as f64
    }

    /// R_unif_index() with sample.kind = "Rejection" (R >= 3.6 default)
    fn unif_index(&mut self, dn: f64) -> f64 {
        if dn <= 0.0 {
            return 0.0;
        }
        let bits = dn.log2().ceil() as i32;
        loop {
            let dv = self.rbits(bits);
            if dn > dv {
                return dv;
            }
        }
    }
}

/// r_sample_perm(n, nboot, seed) -> int64 (n, nboot), 0-based
///
/// Bit-for-bit equivalent of R
///   set.seed(seed); replicate(nboot, sample.int(n, size = n)) - 1
/// for the default RNG (Mersenne-Twister, Inversion, Rejection).
#[pyfunction]
fn r_sample_perm<'py>(py: Python<'py>, n: usize, nboot: usize, seed: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n == 0 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    let mut rng = RMersenne::new(seed as i32 as u32);
    let mut out = Array2::<i64>::zeros((n, nboot));
    let mut x: Vec<i64> = vec![0; n];
    for j in 0..nboot {
        // do_sample(): partial Fisher-Yates without replacement
        for (i, v) in x.iter_mut().enumerate() {
            *v = i as i64;
        }
        let mut m = n;
        for i in 0..n {
            let jj = rng.unif_index(m as f64) as usize;
            out[[i, j]] = x[jj];
            m -= 1;
            x[jj] = x[m];
        }
    }
    Ok(out.into_pyarray_bound(py))
}

// ---------------------------------------------------------------------------
// 5. Network centrality (port of the igraph / sna calls of
//    CellChat::netAnalysis_computeCentrality)
// ---------------------------------------------------------------------------
//
//   G <- igraph::graph_from_adjacency_matrix(net, mode = "directed", weighted = TRUE)
//   outdeg_unweighted = rowSums(net > 0);  indeg_unweighted = colSums(net > 0)
//   outdeg = strength(G, "out");           indeg = strength(G, "in")
//   hub = hub_score(G)$vector;             authority = authority_score(G)$vector
//   eigen = eigen_centrality(G)$vector     (R default directed = FALSE)
//   page_rank = page_rank(G)$vector        (PRPACK, damping 0.85)
//   betweenness = betweenness(G) with weight := 1 / weight
//   flowbet = sna::flowbet(net)            (error -> 0)
//   info = sna::infocent(net, diag = TRUE, rescale = TRUE, cmode = "lower")  (error -> 0)

use nalgebra::{DMatrix, DVector};

struct Centr {
    outdeg: Vec<f64>,
    indeg: Vec<f64>,
    outdeg_unweighted: Vec<f64>,
    indeg_unweighted: Vec<f64>,
    hub: Vec<f64>,
    authority: Vec<f64>,
    eigen: Vec<f64>,
    page_rank: Vec<f64>,
    betweenness: Vec<f64>,
    flowbet: Vec<f64>,
    info: Vec<f64>,
}

/// Dominant eigenvector of a symmetric non-negative matrix, as ARPACK returns
/// it when started from `start`: the projection of the start vector onto the
/// eigenspace of the largest eigenvalue.
fn dominant_sym_eigvec(m: &DMatrix<f64>, start: &[f64]) -> Vec<f64> {
    let n = m.nrows();
    let eig = nalgebra::SymmetricEigen::new(m.clone());
    let lmax = eig.eigenvalues.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-10 * lmax.abs().max(f64::MIN_POSITIVE);
    let s = DVector::from_column_slice(start);
    let mut v = DVector::<f64>::zeros(n);
    for (i, &l) in eig.eigenvalues.iter().enumerate() {
        if (lmax - l).abs() <= tol {
            let u = eig.eigenvectors.column(i);
            let c = u.dot(&s);
            v += u * c;
        }
    }
    v.iter().cloned().collect()
}

/// igraph_cmp_epsilon(a, b, eps)
#[inline]
fn cmp_eps(a: f64, b: f64, eps: f64) -> i32 {
    if a == b {
        return 0;
    }
    let diff = a - b;
    let abs_diff = diff.abs();
    let sum = a.abs() + b.abs();
    let sign = if diff < 0.0 { -1 } else { 1 };
    if a == 0.0 || b == 0.0 || sum < f64::MIN_POSITIVE {
        if abs_diff < eps * f64::MIN_POSITIVE { 0 } else { sign }
    } else if !sum.is_finite() {
        if abs_diff < eps * a.abs() + eps * b.abs() { 0 } else { sign }
    } else if abs_diff / sum < eps {
        0
    } else {
        sign
    }
}

/// Weighted directed betweenness (Brandes; igraph_betweenness, not normalized).
/// `w[i][j]` = edge length i -> j (f64::INFINITY-free: `None` = no edge).
fn betweenness(n: usize, len: &[Option<f64>]) -> Vec<f64> {
    const EPS: f64 = 1e-10; // IGRAPH_SHORTEST_PATH_EPSILON
    let mut res = vec![0f64; n];
    let mut dist = vec![0f64; n]; // stored as distance + 1.0, 0 = not reached
    let mut nrgeo = vec![0f64; n];
    let mut tmpscore = vec![0f64; n];
    let mut fathers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut done = vec![false; n];
    let mut stack: Vec<usize> = Vec::with_capacity(n);
    for source in 0..n {
        dist.iter_mut().for_each(|d| *d = 0.0);
        nrgeo.iter_mut().for_each(|d| *d = 0.0);
        tmpscore.iter_mut().for_each(|d| *d = 0.0);
        fathers.iter_mut().for_each(|f| f.clear());
        done.iter_mut().for_each(|d| *d = false);
        stack.clear();
        dist[source] = 1.0;
        nrgeo[source] = 1.0;
        loop {
            // pop the closest unfinished reached vertex (dense graph: O(n) scan)
            let mut minnode = usize::MAX;
            let mut mind = f64::INFINITY;
            for v in 0..n {
                if !done[v] && dist[v] != 0.0 && dist[v] < mind {
                    mind = dist[v];
                    minnode = v;
                }
            }
            if minnode == usize::MAX {
                break;
            }
            done[minnode] = true;
            stack.push(minnode);
            let mindist = mind - 1.0;
            for to in 0..n {
                let Some(wt) = len[minnode * n + to] else { continue };
                if to == minnode {
                    continue;
                }
                let altdist = mindist + wt;
                let curdist = dist[to];
                if curdist == 0.0 {
                    fathers[to].clear();
                    fathers[to].push(minnode);
                    nrgeo[to] = nrgeo[minnode];
                    dist[to] = altdist + 1.0;
                } else {
                    let c = cmp_eps(altdist, curdist - 1.0, EPS);
                    if c < 0 {
                        fathers[to].clear();
                        fathers[to].push(minnode);
                        nrgeo[to] = nrgeo[minnode];
                        dist[to] = altdist + 1.0;
                    } else if c == 0 {
                        fathers[to].push(minnode);
                        nrgeo[to] += nrgeo[minnode];
                    }
                }
            }
        }
        while let Some(w) = stack.pop() {
            let coeff = (1.0 + tmpscore[w]) / nrgeo[w];
            for &f in &fathers[w] {
                tmpscore[f] += nrgeo[f] * coeff;
            }
            if w != source {
                res[w] += tmpscore[w];
            }
        }
    }
    res
}

/// Edmonds-Karp max flow on a dense capacity matrix, skipping vertex `skip`.
fn maxflow_ek(n: usize, cap: &[f64], src: usize, snk: usize, skip: usize, resid: &mut [f64], prev: &mut [usize], queue: &mut Vec<usize>) -> f64 {
    resid.copy_from_slice(cap);
    let mut flow = 0f64;
    loop {
        prev.iter_mut().for_each(|p| *p = usize::MAX);
        queue.clear();
        queue.push(src);
        prev[src] = src;
        let mut head = 0;
        while head < queue.len() && prev[snk] == usize::MAX {
            let u = queue[head];
            head += 1;
            for v in 0..n {
                if v != skip && prev[v] == usize::MAX && resid[u * n + v] > 0.0 {
                    prev[v] = u;
                    queue.push(v);
                }
            }
        }
        if prev[snk] == usize::MAX {
            return flow;
        }
        let mut bottleneck = f64::INFINITY;
        let mut v = snk;
        while v != src {
            let u = prev[v];
            bottleneck = bottleneck.min(resid[u * n + v]);
            v = u;
        }
        let mut v = snk;
        while v != src {
            let u = prev[v];
            resid[u * n + v] -= bottleneck;
            resid[v * n + u] += bottleneck;
            v = u;
        }
        flow += bottleneck;
    }
}

/// sna::flowbet(net), gmode = "digraph", cmode = "rawflow".
fn flowbet(n: usize, a: &[f64]) -> Vec<f64> {
    let mut resid = vec![0f64; n * n];
    let mut prev = vec![0usize; n];
    let mut queue = Vec::with_capacity(n);
    let none = usize::MAX;
    let mut maxflo = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                maxflo[i * n + j] = maxflow_ek(n, a, i, j, none, &mut resid, &mut prev, &mut queue);
            }
        }
    }
    let mut flo = vec![0f64; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                if i != j && i != k && j != k && maxflo[j * n + k] > 0.0 {
                    let red = maxflow_ek(n, a, j, k, i, &mut resid, &mut prev, &mut queue);
                    flo[i] += maxflo[j * n + k] - red;
                }
            }
        }
    }
    flo
}

/// sna::infocent(net, diag = TRUE, rescale = TRUE, cmode = "lower"); any R
/// error (fewer than two non-isolates, singular system) -> zeros, as in the
/// tryCatch of the R wrapper.
fn infocent(n: usize, a: &[f64]) -> Vec<f64> {
    let zeros = vec![0f64; n];
    // symmetrize(rule = "lower") when not symmetric: upper triangle <- lower
    let mut m = a.to_vec();
    let mut asym = false;
    for i in 0..n {
        for j in 0..n {
            if a[i * n + j] != a[j * n + i] {
                asym = true;
            }
        }
    }
    if asym {
        for i in 0..n {
            for j in (i + 1)..n {
                m[i * n + j] = m[j * n + i];
            }
        }
    }
    // is.isolate(diag = TRUE): a vertex is non-isolate if it touches any nonzero entry
    let ix: Vec<usize> = (0..n)
        .filter(|&i| (0..n).any(|j| m[i * n + j] != 0.0 || m[j * n + i] != 0.0))
        .collect();
    let k = ix.len();
    if k < 2 {
        return zeros; // R: error on 0-dim / dropped-dim matrix
    }
    // The system A = J + L (L = weighted Laplacian + self-loop diagonal) is
    // singular exactly when two or more connected components carry no
    // self-loop. R then either stops ("system is exactly singular" -> the
    // tryCatch returns 0) or, depending on rounding, returns noise; here the
    // singular case always yields 0.
    {
        let mut comp: Vec<usize> = (0..k).collect();
        fn find(c: &mut [usize], mut x: usize) -> usize {
            while c[x] != x {
                c[x] = c[c[x]];
                x = c[x];
            }
            x
        }
        for r in 0..k {
            for c in (r + 1)..k {
                if m[ix[r] * n + ix[c]] != 0.0 {
                    let (a1, b1) = (find(&mut comp, r), find(&mut comp, c));
                    if a1 != b1 {
                        comp[a1] = b1;
                    }
                }
            }
        }
        let mut has_loop = vec![false; k];
        for r in 0..k {
            if m[ix[r] * n + ix[r]] != 0.0 {
                let root = find(&mut comp, r);
                has_loop[root] = true;
            }
        }
        let free = (0..k).filter(|&r| find(&mut comp, r) == r && !has_loop[r]).count();
        if free >= 2 {
            return zeros;
        }
    }
    let mut am = DMatrix::<f64>::zeros(k, k);
    for (r, &i) in ix.iter().enumerate() {
        let mut rs = 0f64;
        for (c, &j) in ix.iter().enumerate() {
            let v = m[i * n + j];
            rs += v;
            am[(r, c)] = if v == 0.0 { 1.0 } else { 1.0 - v };
        }
        am[(r, r)] = 1.0 + rs;
    }
    let Some(cn) = am.lu().try_inverse() else { return zeros };
    if cn.iter().any(|v| !v.is_finite()) {
        return zeros;
    }
    let tr: f64 = (0..k).map(|i| cn[(i, i)]).sum();
    let mut cent = vec![0f64; n];
    for (r, &i) in ix.iter().enumerate() {
        let rsum: f64 = (0..k).map(|c| cn[(r, c)]).sum();
        cent[i] = 1.0 / (cn[(r, r)] + (tr - 2.0 * rsum) / n as f64);
    }
    let total: f64 = cent.iter().sum();
    cent.iter().map(|v| v / total).collect()
}

fn centrality_one(n: usize, a: &[f64]) -> Centr {
    let at = |i: usize, j: usize| a[i * n + j];
    let mut outdeg = vec![0f64; n];
    let mut indeg = vec![0f64; n];
    let mut outdeg_u = vec![0f64; n];
    let mut indeg_u = vec![0f64; n];
    let mut n_edges = 0usize;
    for i in 0..n {
        for j in 0..n {
            let v = at(i, j);
            if v != 0.0 {
                n_edges += 1;
                outdeg[i] += v;
                indeg[j] += v;
            }
            if v > 0.0 {
                outdeg_u[i] += 1.0;
                indeg_u[j] += 1.0;
            }
        }
    }

    // ---- hub / authority (igraph_hub_and_authority_scores, scale = TRUE) ----
    let am = DMatrix::<f64>::from_fn(n, n, |i, j| at(i, j));
    let (hub, authority) = if n_edges == 0 {
        (vec![1f64; n], vec![1f64; n])
    } else {
        let aat = &am * am.transpose();
        let mut h = dominant_sym_eigvec(&aat, &vec![1f64; n]);
        let mx = h.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        h.iter_mut().for_each(|v| {
            *v /= mx;
            if *v < 0.0 {
                *v = 0.0;
            }
        });
        let hv = DVector::from_column_slice(&h);
        let mut au: Vec<f64> = (am.transpose() * hv).iter().cloned().collect();
        let mx = au.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        au.iter_mut().for_each(|v| *v /= mx);
        (h, au)
    };

    // ---- eigen_centrality (undirected: A + A^T, start = total strength) ----
    let eigen = if n_edges == 0 {
        vec![1f64; n]
    } else {
        let b = &am + am.transpose();
        let start: Vec<f64> = (0..n)
            .map(|i| {
                let s: f64 = (0..n).map(|j| b[(i, j)]).sum();
                if s != 0.0 { s } else { 1.0 }
            })
            .collect();
        let mut e = dominant_sym_eigvec(&b, &start);
        let mut which = 0;
        for i in 0..n {
            if e[i].abs() > e[which].abs() {
                which = i;
            }
        }
        let amax = e[which];
        e.iter_mut().for_each(|v| {
            *v /= amax;
            if *v < 0.0 {
                *v = 0.0;
            }
        });
        e
    };

    // ---- PageRank (PRPACK "ge": exact solve, damping 0.85, uniform teleport,
    //      dangling vertices jump uniformly) ----
    let page_rank = {
        const D: f64 = 0.85;
        let nf = n as f64;
        let mut sys = DMatrix::<f64>::identity(n, n);
        for i in 0..n {
            // column i of the transition matrix: where vertex i sends its rank
            if outdeg[i] > 0.0 {
                for j in 0..n {
                    let v = at(i, j);
                    if v > 0.0 {
                        sys[(j, i)] -= D * v / outdeg[i];
                    }
                }
            } else {
                for j in 0..n {
                    sys[(j, i)] -= D / nf;
                }
            }
        }
        let rhs = DVector::from_element(n, (1.0 - D) / nf);
        match sys.lu().solve(&rhs) {
            Some(x) => {
                let s: f64 = x.iter().sum();
                x.iter().map(|v| v / s).collect()
            }
            None => vec![f64::NAN; n],
        }
    };

    // ---- betweenness on edge length 1 / weight ----
    let len: Vec<Option<f64>> = a.iter().map(|&v| if v != 0.0 { Some(1.0 / v) } else { None }).collect();
    let betw = betweenness(n, &len);

    Centr {
        outdeg,
        indeg,
        outdeg_unweighted: outdeg_u,
        indeg_unweighted: indeg_u,
        hub,
        authority,
        eigen,
        page_rank,
        betweenness: betw,
        flowbet: flowbet(n, a),
        info: infocent(n, a),
    }
}

/// centrality(prob, n_threads=0) -> dict of (n_slices, K) float64 arrays
///
/// `prob` is (K, K, n_slices) (sender x receiver x pathway). Keys: outdeg, indeg,
/// outdeg_unweighted, indeg_unweighted, hub, authority, eigen, page_rank,
/// betweenness, flowbet, info.
#[pyfunction]
#[pyo3(signature = (prob, n_threads=0))]
fn centrality<'py>(py: Python<'py>, prob: PyReadonlyArray3<'py, f64>, n_threads: usize) -> PyResult<Bound<'py, PyDict>> {
    let p = prob.as_array();
    let (k, k2, ns) = (p.shape()[0], p.shape()[1], p.shape()[2]);
    if k != k2 {
        return Err(PyValueError::new_err("prob must be (K, K, n_slices)"));
    }
    if p.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("prob contains NaN / Inf"));
    }
    let pool = build_pool(n_threads)?;
    let res: Vec<Centr> = py.allow_threads(|| {
        pool.install(|| {
            (0..ns)
                .into_par_iter()
                .map(|s| {
                    let mut a = vec![0f64; k * k];
                    for i in 0..k {
                        for j in 0..k {
                            a[i * k + j] = p[[i, j, s]];
                        }
                    }
                    centrality_one(k, &a)
                })
                .collect()
        })
    });
    let d = PyDict::new_bound(py);
    let put = |name: &str, get: &dyn Fn(&Centr) -> &Vec<f64>| -> PyResult<()> {
        let mut arr = Array2::<f64>::zeros((ns, k));
        for (s, c) in res.iter().enumerate() {
            for (i, &v) in get(c).iter().enumerate() {
                arr[[s, i]] = v;
            }
        }
        d.set_item(name, arr.into_pyarray_bound(py))
    };
    put("outdeg", &|c| &c.outdeg)?;
    put("indeg", &|c| &c.indeg)?;
    put("outdeg_unweighted", &|c| &c.outdeg_unweighted)?;
    put("indeg_unweighted", &|c| &c.indeg_unweighted)?;
    put("hub", &|c| &c.hub)?;
    put("authority", &|c| &c.authority)?;
    put("eigen", &|c| &c.eigen)?;
    put("page_rank", &|c| &c.page_rank)?;
    put("betweenness", &|c| &c.betweenness)?;
    put("flowbet", &|c| &c.flowbet)?;
    put("info", &|c| &c.info)?;
    Ok(d)
}


#[pymodule]
fn cellchat_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(perm_group_means, m)?)?;
    m.add_function(wrap_pyfunction!(lr_perm_pvals, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxauc, m)?)?;
    m.add_function(wrap_pyfunction!(r_sample_perm, m)?)?;
    m.add_function(wrap_pyfunction!(centrality, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
