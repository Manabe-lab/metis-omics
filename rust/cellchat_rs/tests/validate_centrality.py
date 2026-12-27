"""Validate cellchat_rs.centrality against R igraph / sna (the calls used by
CellChat::netAnalysis_computeCentrality).

    python rust/cellchat_rs/tests/validate_centrality.py result.pkl [...]

Each pkl is a dict holding 'net.prob' (K,K,nLR) and 'netP.prob' (K,K,nPathway)
arrays (as saved by the benchmark harness). Random matrices are always added.
"""
import sys, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
import cellchat_rs as rs
import rpy2.robjects as ro
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter

ro.r('''
suppressMessages({library(igraph); library(sna)})
computeCentralityLocal <- function(net) {
  centr <- list()
  G <- igraph::graph_from_adjacency_matrix(net, mode = "directed", weighted = TRUE)
  centr$outdeg_unweighted <- rowSums(net > 0)
  centr$indeg_unweighted <- colSums(net > 0)
  centr$outdeg <- igraph::strength(G, mode="out")
  centr$indeg <- igraph::strength(G, mode="in")
  centr$hub <- igraph::hub_score(G)$vector
  centr$authority <- igraph::authority_score(G)$vector
  centr$eigen <- igraph::eigen_centrality(G)$vector
  centr$page_rank <- igraph::page_rank(G)$vector
  igraph::E(G)$weight <- 1/igraph::E(G)$weight
  centr$betweenness <- igraph::betweenness(G)
  centr$flowbet <- tryCatch(sna::flowbet(net), error = function(e) rep(0, nrow(net)))
  centr$info <- tryCatch(sna::infocent(net, diag = TRUE, rescale = TRUE, cmode = "lower"), error = function(e) rep(0, nrow(net)))
  centr
}
runAll <- function(P) {
  ns <- dim(P)[3]; K <- dim(P)[1]
  nm <- c("outdeg","indeg","outdeg_unweighted","indeg_unweighted","hub","authority","eigen","page_rank","betweenness","flowbet","info")
  out <- lapply(nm, function(x) matrix(0, ns, K)); names(out) <- nm
  for (s in seq_len(ns)) { ce <- suppressWarnings(computeCentralityLocal(matrix(P[,,s], K, K))); for (x in nm) out[[x]][s,] <- ce[[x]] }
  out
}
''')
def _info_singular(a):
    from scipy.sparse.csgraph import connected_components
    m = a.copy()
    if (m != m.T).any():
        iu = np.triu_indices_from(m, 1); m[iu] = m.T[iu]
    ix = np.where((m != 0).any(0) | (m != 0).any(1))[0]
    if len(ix) < 2: return False
    sub = m[np.ix_(ix, ix)]
    nc, lab = connected_components(sub != 0, directed=False)
    return sum(1 for c in range(nc) if not (np.diag(sub)[lab == c] != 0).any()) >= 2

METRICS = ["outdeg","indeg","outdeg_unweighted","indeg_unweighted","hub","authority","eigen","page_rank","betweenness","flowbet","info"]

def run_r(P):
    with localconverter(ro.default_converter + numpy2ri.converter):
        ro.globalenv["P"] = ro.conversion.py2rpy(np.asfortranarray(P))
    t = time.time(); ro.r("res <- suppressWarnings(runAll(P))"); t = time.time() - t
    return {m: np.array(ro.r(f"res${m}")).reshape(P.shape[2], P.shape[0], order="F") for m in METRICS}, t

sets = {}
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb"))
    tag = f.split("/")[-1].replace(".pkl", "")
    sets[f"{tag}:pathway"] = d["netP.prob"]
    sets[f"{tag}:LR-level"] = d["net.prob"]
    sets[f"{tag}:aggregate"] = d["net.prob"].sum(axis=2, keepdims=True)
rng = np.random.default_rng(0)
for K, dens in [(5, 0.2), (8, 0.5), (15, 0.1), (25, 0.3), (40, 0.05)]:
    P = rng.random((K, K, 200)) * (rng.random((K, K, 200)) < dens)
    sets[f"random K={K} density={dens}"] = P

ok = True
for name, P in sets.items():
    P = np.ascontiguousarray(P, dtype=np.float64)
    ref, t_r = run_r(P)
    t = time.time(); got = rs.centrality(P); t_rs = time.time() - t
    print(f"== {name}: {P.shape[2]} matrices, K={P.shape[0]}  (R {t_r:.2f}s, rust {t_rs:.4f}s)")
    for m in METRICS:
        r, g = ref[m], got[m]
        scale = np.maximum(np.abs(r).max(axis=1, keepdims=True), 1e-300)
        rel = np.abs(r - g) / scale            # error relative to the largest value in that network
        per_net = rel.max(axis=1)
        bad = per_net > 1e-8
        note = ""
        if m == "info" and bad.any():
            # infocent solves a system that is singular for disconnected networks; R then
            # returns either 0 (LAPACK error) or rounding noise. Those are not counted.
            sing = np.array([_info_singular(P[:, :, s]) for s in np.where(bad)[0]])
            note = f"   ({int(sing.sum())} excluded: singular system, R output is rounding noise)"
            bad[np.where(bad)[0][sing]] = False
        nbad = int(bad.sum())
        ok &= nbad == 0
        print(f"   {m:18s} max rel diff={per_net[~(per_net > 1e-8) | bad].max() if (~(per_net > 1e-8) | bad).any() else 0:.2e}  networks differing >1e-8: {nbad}/{P.shape[2]}" + note + ("" if nbad == 0 else "   <-- CHECK"))
print("ALL OK" if ok else "SOME NETWORKS DIFFER")
