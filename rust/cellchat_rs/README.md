# cellchat_rs

Rust kernels (PyO3) for `pages/cellchat_rust.py`. The page requires this module; there is no Python/R fallback.

| function | port of |
|---|---|
| `perm_group_means` | numpy `precompute_gene_expressions` in `pages/cellchat.py` (triMean / truncatedMean / mean per permuted cluster) |
| `lr_perm_pvals` | permutation loop of `cellchat_analysis` (R CellChat `computeCommunProb` bootstrap) |
| `wilcoxauc` | R `presto::wilcoxauc`. `presto_f32_ranks=True` (default) reproduces the single-precision rank arithmetic of presto's dense-matrix path bit for bit (what R CellChat uses); `False` gives exact mid-ranks (= presto's dgCMatrix path, scipy) |
| `r_sample_perm` | R `set.seed(seed); replicate(nboot, sample.int(n))` (Mersenne-Twister, rejection sampling) |
| `centrality` | igraph `strength` / `hub_score` / `authority_score` / `eigen_centrality` / `page_rank` / `betweenness`, sna `flowbet` / `infocent`, as called by CellChat `netAnalysis_computeCentrality` |

## Build

Needs a Rust toolchain and maturin (`pip install maturin`) in the target Python environment:

```bash
cd rust/cellchat_rs
maturin develop --release        # installs cellchat_rs into the active environment
```

With conda, unset `CC` / `LD` / `CFLAGS` / `LDFLAGS` if the conda compiler wrappers break linking.

## Validation (needs R with presto, igraph, sna; run from the streamlit root)

```bash
python rust/cellchat_rs/tests/validate.py [test.h5ad] [groupby]
python rust/cellchat_rs/tests/validate_centrality.py result.pkl
```
