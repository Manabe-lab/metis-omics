# pseudobulk_dea_func.R
# Pseudobulk DEA with RUV correction
# R functions called via rpy2

# Ensure conda R library path is available (when running inside a conda env)
conda_prefix <- Sys.getenv("CONDA_PREFIX", "")
if (nzchar(conda_prefix)) {
  conda_rlib <- file.path(conda_prefix, "lib", "R", "library")
  if (dir.exists(conda_rlib)) .libPaths(c(conda_rlib, .libPaths()))
}

# Headless environment (Streamlit): avoid X11 dependency
options(bitmapType = "cairo")

suppressMessages({
  library(edgeR)
  library(DESeq2)
  library(RUVSeq)
  library(ruv)
  library(sva)
})

# ============================================================
# edgeR pipeline
# ============================================================
run_edgeR <- function(counts, group, ruv_W = NULL,
                      use_filterByExpr = TRUE,
                      filter_min_count = 10,
                      filter_min_total_count = 15,
                      filter_min_prop = 0.7,
                      filter_large_n = 10,
                      use_glmtreat = FALSE,
                      treat_lfc = 0.585,
                      res_dir = ".") {

  group_factor <- factor(group)

  # Design matrix
  if (!is.null(ruv_W)) {
    ruv_df <- as.data.frame(ruv_W)
    colnames(ruv_df) <- paste0("W", seq_len(ncol(ruv_df)))
    design_data <- data.frame(group_factor = group_factor, ruv_df)
    formula_str <- paste("~0 + group_factor +",
                         paste(colnames(ruv_df), collapse = " + "))
    design <- model.matrix(as.formula(formula_str), data = design_data)
  } else {
    design <- model.matrix(~0 + group_factor)
  }
  colnames(design) <- gsub("group_factor", "", colnames(design))

  # DGEList
  y <- DGEList(counts = counts, group = group_factor)

  # filterByExpr
  if (use_filterByExpr) {
    keep <- filterByExpr(y, design = design,
                         min.count = filter_min_count,
                         min.total.count = filter_min_total_count,
                         min.prop = filter_min_prop,
                         large.n = filter_large_n)
    y <- y[keep, , keep.lib.sizes = FALSE]
    cat("filterByExpr:", sum(keep), "/", length(keep), "genes retained\n")
  }

  # Normalize and estimate dispersion
  y <- normLibSizes(y)
  y <- estimateDisp(y, design, robust = TRUE)
  fit <- glmQLFit(y, design)

  # BCV plot
  png(file.path(res_dir, "BCV_plot.png"), width = 800, height = 600, type = "cairo")
  plotBCV(y)
  dev.off()

  # All pairwise comparisons
  unique_groups <- levels(group_factor)
  pairs <- combn(unique_groups, 2, simplify = FALSE)

  all_results <- list()

  for (pair in pairs) {
    g1 <- pair[1]
    g2 <- pair[2]
    comp_name <- paste0(g2, "_vs_", g1)
    contrast_formula <- paste0("`", g2, "` - `", g1, "`")
    contrast_matrix <- makeContrasts(contrasts = contrast_formula, levels = design)

    if (use_glmtreat) {
      qlf <- glmTreat(fit, contrast = contrast_matrix, lfc = treat_lfc)
    } else {
      qlf <- glmQLFTest(fit, contrast = contrast_matrix)
    }

    # Add FDR
    tab <- qlf$table
    tab$FDR <- p.adjust(tab$PValue, method = "BH")
    tab$gene <- rownames(tab)

    all_results[[comp_name]] <- tab

    # MA plot
    png(file.path(res_dir, paste0("MA_", comp_name, ".png")),
        width = 800, height = 600, type = "cairo")
    plotMD(qlf, main = comp_name)
    dev.off()
  }

  return(all_results)
}


# ============================================================
# DESeq2 pipeline
# ============================================================
run_DESeq2 <- function(counts, group, ruv_W = NULL,
                       ref_group = NULL,
                       shrinkage_type = "ashr",
                       independentFiltering = TRUE,
                       alpha = 0.05,
                       res_dir = ".") {

  condition <- factor(group)
  if (!is.null(ref_group)) {
    condition <- relevel(condition, ref = ref_group)
  }

  coldata <- data.frame(condition = condition, row.names = colnames(counts))

  # Add RUV factors to coldata
  if (!is.null(ruv_W)) {
    for (i in seq_len(ncol(ruv_W))) {
      coldata[[paste0("W", i)]] <- ruv_W[, i]
    }
    w_names <- paste0("W", seq_len(ncol(ruv_W)))
    design_formula <- as.formula(paste("~",
                                       paste(w_names, collapse = " + "),
                                       "+ condition"))
  } else {
    design_formula <- ~ condition
  }

  dds <- DESeqDataSetFromMatrix(countData = round(counts),
                                colData = coldata,
                                design = design_formula)
  dds <- estimateSizeFactors(dds)
  dds <- DESeq(dds)

  # Dispersion plot
  png(file.path(res_dir, "DispersionEstimates.png"),
      width = 800, height = 600, type = "cairo")
  plotDispEsts(dds)
  dev.off()

  # All pairwise comparisons
  unique_groups <- levels(condition)
  pairs <- combn(unique_groups, 2, simplify = FALSE)

  all_results <- list()

  for (pair in pairs) {
    g1 <- pair[1]
    g2 <- pair[2]
    comp_name <- paste0(g2, "_vs_", g1)

    res <- results(dds, contrast = c("condition", g2, g1),
                   alpha = alpha,
                   independentFiltering = independentFiltering)

    # LFC shrinkage
    tryCatch({
      resLFC <- lfcShrink(dds,
                          contrast = c("condition", g2, g1),
                          res = res,
                          type = shrinkage_type)
      tab <- as.data.frame(resLFC)
    }, error = function(e) {
      cat("LFC shrinkage failed:", conditionMessage(e), "\n")
      tab <<- as.data.frame(res)
    })

    tab$gene <- rownames(tab)
    all_results[[comp_name]] <- tab

    # MA plot
    png(file.path(res_dir, paste0("MA_", comp_name, ".png")),
        width = 800, height = 600, type = "cairo")
    tryCatch({
      plotMA(res, main = comp_name, ylim = c(-5, 5))
    }, error = function(e) {
      plot.new()
      title(paste("MA plot error:", comp_name))
    })
    dev.off()
  }

  return(all_results)
}


# ============================================================
# RUV methods
# ============================================================

# RUVg (RUVSeq package) - empirical control genes
run_RUVg <- function(counts, group, k = 1, alpha = 0.1, res_dir = ".") {


  group_factor <- factor(group)

  # Initial edgeR to find non-significant genes
  design0 <- model.matrix(~0 + group_factor)
  colnames(design0) <- gsub("group_factor", "", colnames(design0))
  y0 <- DGEList(counts = counts, group = group_factor)
  keep <- filterByExpr(y0, design = design0)
  y0 <- y0[keep, , keep.lib.sizes = FALSE]
  y0 <- normLibSizes(y0)
  y0 <- estimateDisp(y0, design0, robust = TRUE)
  fit0 <- glmQLFit(y0, design0)

  # Find control genes (non-significant in any comparison)
  unique_groups <- levels(group_factor)
  pairs <- combn(unique_groups, 2, simplify = FALSE)
  not_sig <- rownames(y0)

  for (pair in pairs) {
    contrast_formula <- paste0("`", pair[2], "` - `", pair[1], "`")
    contrast_matrix <- makeContrasts(contrasts = contrast_formula, levels = design0)
    qlf <- glmQLFTest(fit0, contrast = contrast_matrix)
    ns_genes <- rownames(qlf$table)[qlf$table$PValue > alpha]
    not_sig <- intersect(not_sig, ns_genes)
  }

  cat("Control genes for RUVg:", length(not_sig), "\n")

  if (length(not_sig) < 10) {
    cat("WARNING: Too few control genes. Increasing alpha threshold.\n")
    # Retry with higher alpha
    not_sig <- rownames(y0)
    for (pair in pairs) {
      contrast_formula <- paste0("`", pair[2], "` - `", pair[1], "`")
      contrast_matrix <- makeContrasts(contrasts = contrast_formula, levels = design0)
      qlf <- glmQLFTest(fit0, contrast = contrast_matrix)
      ns_genes <- rownames(qlf$table)[qlf$table$PValue > 0.5]
      not_sig <- intersect(not_sig, ns_genes)
    }
    cat("Control genes (relaxed):", length(not_sig), "\n")
  }

  # Create SeqExpressionSet and run RUVg
  set <- newSeqExpressionSet(as.matrix(counts[rownames(y0$counts), ]))
  set <- betweenLaneNormalization(set, which = "upper")
  empirical <- rownames(set)[rownames(set) %in% not_sig]
  set <- RUVg(set, empirical, k = k)

  # Extract W matrix
  W <- pData(set)[, grep("^W_", colnames(pData(set))), drop = FALSE]
  colnames(W) <- paste0("W", seq_len(ncol(W)))

  # QC: W stripchart (same style as SVA)
  png(file.path(res_dir, paste0("W_stripchart_RUVg_k", k, ".png")),
      width = 800, height = 400 * k, type = "cairo")
  par(mfrow = c(k, 1), mar = c(3, 5, 3, 1))
  for (i in seq_len(ncol(W))) {
    stripchart(W[, i] ~ group_factor, vertical = TRUE,
               main = paste0("W", i, " (RUVg)"), method = "jitter", pch = 16,
               col = seq_along(levels(group_factor)))
    abline(h = 0, lty = 2)
  }
  par(mfrow = c(1, 1))
  dev.off()

  # RLE plot (after RUV)
  png(file.path(res_dir, paste0("RLE_after_RUVg_k", k, ".png")),
      width = 800, height = 600, type = "cairo")
  plotRLE(set, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor),
          main = paste0("RLE after RUVg (k=", k, ")"))
  dev.off()

  # PCA plot (after RUV)
  png(file.path(res_dir, paste0("PCA_after_RUVg_k", k, ".png")),
      width = 800, height = 600, type = "cairo")
  plotPCA(set, col = as.numeric(group_factor), cex = 1.2,
          main = paste0("PCA after RUVg (k=", k, ")"))
  dev.off()

  return(list(W = as.matrix(W),
              normalized_counts = normCounts(set),
              control_genes = empirical,
              filtered_counts = counts[rownames(y0$counts), ]))
}


# RUV2 (ruv package)
run_RUV2 <- function(counts, group, k = 1, alpha = 0.1, res_dir = ".") {
  group_factor <- factor(group)

  # Initial edgeR for control gene selection
  design0 <- model.matrix(~0 + group_factor)
  colnames(design0) <- gsub("group_factor", "", colnames(design0))
  y0 <- DGEList(counts = counts, group = group_factor)
  keep <- filterByExpr(y0, design = design0)
  y0 <- y0[keep, , keep.lib.sizes = FALSE]
  y0 <- normLibSizes(y0)
  y0 <- estimateDisp(y0, design0, robust = TRUE)
  fit0 <- glmQLFit(y0, design0)

  # Find control genes
  unique_groups <- levels(group_factor)
  pairs <- combn(unique_groups, 2, simplify = FALSE)
  not_sig <- rownames(y0)

  for (pair in pairs) {
    contrast_formula <- paste0("`", pair[2], "` - `", pair[1], "`")
    contrast_matrix <- makeContrasts(contrasts = contrast_formula, levels = design0)
    qlf <- glmQLFTest(fit0, contrast = contrast_matrix)
    ns_genes <- rownames(qlf$table)[qlf$table$PValue > alpha]
    not_sig <- intersect(not_sig, ns_genes)
  }
  cat("Control genes for RUV2:", length(not_sig), "\n")

  # Prepare data for RUV2
  # Y: log-CPM normalized matrix (samples x genes)
  norm_counts <- cpm(y0, log = TRUE, prior.count = 1)
  Y <- t(norm_counts)  # samples x genes

  # Control gene indicator
  ctl <- colnames(Y) %in% not_sig

  # Design matrix for group of interest
  # Try full group model first, fall back to intercept-only if singular
  X_full <- model.matrix(~group_factor)
  X_intercept <- matrix(1, nrow = nrow(Y), ncol = 1)

  ruv2_result <- tryCatch({
    cat("RUV2: Trying full design matrix (", ncol(X_full), "columns)\n")
    RUV2(Y = Y, X = X_full, ctl = ctl, k = k)
  }, error = function(e) {
    cat("RUV2: Full design failed (", conditionMessage(e), "). Using intercept-only.\n")
    tryCatch({
      RUV2(Y = Y, X = X_intercept, ctl = ctl, k = k)
    }, error = function(e2) {
      stop("RUV2 failed with both full and intercept-only design: ", conditionMessage(e2))
    })
  })

  W <- ruv2_result$W
  colnames(W) <- paste0("W", seq_len(ncol(W)))

  # QC: W stripchart
  png(file.path(res_dir, paste0("W_stripchart_RUV2_k", k, ".png")),
      width = 800, height = 400 * k, type = "cairo")
  par(mfrow = c(k, 1), mar = c(3, 5, 3, 1))
  for (i in seq_len(ncol(W))) {
    stripchart(W[, i] ~ group_factor, vertical = TRUE,
               main = paste0("W", i, " (RUV2)"), method = "jitter", pch = 16,
               col = seq_along(levels(group_factor)))
    abline(h = 0, lty = 2)
  }
  par(mfrow = c(1, 1))
  dev.off()

  # QC plots: before vs after RUV2
  # Corrected log-CPM: regress out W from log-CPM
  corrected_logcpm <- norm_counts
  for (g in seq_len(nrow(norm_counts))) {
    fit_w <- lm(norm_counts[g, ] ~ W)
    corrected_logcpm[g, ] <- fit_w$residuals + fit_w$coefficients[1]
  }
  # Convert corrected log-CPM to pseudo-counts for RLE/PCA
  corrected_pseudo <- round(2^corrected_logcpm)
  corrected_pseudo[corrected_pseudo < 0] <- 0


  filtered_counts <- counts[rownames(y0$counts), ]

  png(file.path(res_dir, paste0("RLE_after_RUV2_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  set_before <- newSeqExpressionSet(as.matrix(filtered_counts))
  plotRLE(set_before, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor), main = "RLE before RUV2")
  set_after <- newSeqExpressionSet(as.matrix(corrected_pseudo))
  plotRLE(set_after, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor),
          main = paste0("RLE after RUV2 (k=", k, ")"))
  par(mfrow = c(1, 1))
  dev.off()

  png(file.path(res_dir, paste0("PCA_after_RUV2_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  pca_before <- prcomp(t(norm_counts), scale. = TRUE)
  plot(pca_before$x[, 1], pca_before$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2", main = "PCA before RUV2")
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  pca_after <- prcomp(t(corrected_logcpm), scale. = TRUE)
  plot(pca_after$x[, 1], pca_after$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2",
       main = paste0("PCA after RUV2 (k=", k, ")"))
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  par(mfrow = c(1, 1))
  dev.off()

  return(list(W = W,
              filtered_counts = filtered_counts,
              control_genes = not_sig))
}


# RUVIII (ruv package)
run_RUVIII <- function(counts, group, k = 1, res_dir = ".") {
  group_factor <- factor(group)

  # Check replicate structure
  group_tab <- table(group_factor)
  n_with_reps <- sum(group_tab >= 2)
  cat("RUVIII: Groups with replicates (n>=2):", n_with_reps, "/", length(group_tab), "\n")
  if (n_with_reps == 0) {
    stop("RUVIII requires at least one group with n>=2 (replicates). ",
         "All groups have n=1. Consider using RUVIII PBPS instead, ",
         "which generates pseudosamples as artificial replicates.")
  }

  # Filter low expression genes
  design0 <- model.matrix(~0 + group_factor)
  colnames(design0) <- gsub("group_factor", "", colnames(design0))
  y0 <- DGEList(counts = counts, group = group_factor)
  keep <- filterByExpr(y0, design = design0)
  y0 <- y0[keep, , keep.lib.sizes = FALSE]
  y0 <- normLibSizes(y0)

  # log-CPM
  norm_counts <- cpm(y0, log = TRUE, prior.count = 1)
  Y <- t(norm_counts)  # samples x genes

  # Replicate matrix M: samples with same group are replicates
  M <- replicate.matrix(group_factor)

  # Control genes: use all genes (RUVIII is more robust)
  # Or use initial edgeR to find non-sig genes
  y0 <- estimateDisp(y0, design0, robust = TRUE)
  fit0 <- glmQLFit(y0, design0)
  unique_groups <- levels(group_factor)
  pairs <- combn(unique_groups, 2, simplify = FALSE)
  not_sig <- rownames(y0)
  for (pair in pairs) {
    contrast_formula <- paste0("`", pair[2], "` - `", pair[1], "`")
    contrast_matrix <- makeContrasts(contrasts = contrast_formula, levels = design0)
    qlf <- glmQLFTest(fit0, contrast = contrast_matrix)
    ns_genes <- rownames(qlf$table)[qlf$table$PValue > 0.5]
    not_sig <- intersect(not_sig, ns_genes)
  }

  ctl <- colnames(Y) %in% not_sig
  cat("Control genes for RUVIII:", sum(ctl), "\n")

  # Run RUVIII with return.info to get W
  W <- NULL
  tryCatch({
    ruv3_full <- RUVIII(Y = Y, M = M, ctl = ctl, k = k, return.info = TRUE)
    if (!is.null(ruv3_full$W) && is.matrix(ruv3_full$W)) {
      W <- ruv3_full$W
    } else if (!is.null(ruv3_full$fullW) && is.matrix(ruv3_full$fullW)) {
      W <- ruv3_full$fullW[, seq_len(min(k, ncol(ruv3_full$fullW))), drop = FALSE]
    }
  }, error = function(e) {
    cat("RUVIII return.info failed:", conditionMessage(e), "\n")
  })

  # Fallback: compute W from residuals
  if (is.null(W)) {
    cat("RUVIII W extraction fallback (SVD of residuals)\n")
    ruv3_result <- RUVIII(Y = Y, M = M, ctl = ctl, k = k)
    residuals <- Y - ruv3_result
    svd_res <- svd(residuals, nu = k, nv = 0)
    W <- svd_res$u[, seq_len(k), drop = FALSE]
  }

  colnames(W) <- paste0("W", seq_len(ncol(W)))

  # QC: W stripchart
  png(file.path(res_dir, paste0("W_stripchart_RUVIII_k", k, ".png")),
      width = 800, height = 400 * k, type = "cairo")
  par(mfrow = c(k, 1), mar = c(3, 5, 3, 1))
  for (i in seq_len(ncol(W))) {
    stripchart(W[, i] ~ group_factor, vertical = TRUE,
               main = paste0("W", i, " (RUVIII)"), method = "jitter", pch = 16,
               col = seq_along(levels(group_factor)))
    abline(h = 0, lty = 2)
  }
  par(mfrow = c(1, 1))
  dev.off()

  # QC plots: before vs after RUVIII
  # Corrected log-CPM: regress out W from log-CPM
  corrected_logcpm <- norm_counts
  for (g in seq_len(nrow(norm_counts))) {
    fit_w <- lm(norm_counts[g, ] ~ W)
    corrected_logcpm[g, ] <- fit_w$residuals + fit_w$coefficients[1]
  }
  corrected_pseudo <- round(2^corrected_logcpm)
  corrected_pseudo[corrected_pseudo < 0] <- 0


  filtered_counts <- counts[rownames(y0$counts), ]

  png(file.path(res_dir, paste0("RLE_after_RUVIII_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  set_before <- newSeqExpressionSet(as.matrix(filtered_counts))
  plotRLE(set_before, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor), main = "RLE before RUVIII")
  set_after <- newSeqExpressionSet(as.matrix(corrected_pseudo))
  plotRLE(set_after, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor),
          main = paste0("RLE after RUVIII (k=", k, ")"))
  par(mfrow = c(1, 1))
  dev.off()

  png(file.path(res_dir, paste0("PCA_after_RUVIII_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  pca_before <- prcomp(t(norm_counts), scale. = TRUE)
  plot(pca_before$x[, 1], pca_before$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2", main = "PCA before RUVIII")
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  pca_after <- prcomp(t(corrected_logcpm), scale. = TRUE)
  plot(pca_after$x[, 1], pca_after$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2",
       main = paste0("PCA after RUVIII (k=", k, ")"))
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  par(mfrow = c(1, 1))
  dev.off()

  return(list(W = W,
              filtered_counts = filtered_counts,
              control_genes = not_sig))
}


# RUVIII with PBPS (pseudobulk pseudosamples)
# Following ruvPBPS vignette workflow:
#   1. Combined counts (original + PBPS) -> DGEList
#   2. Filter + upper quartile normalization
#   3. log-CPM
#   4. RUVIII with replicate.matrix from subject_id, all genes as controls
#   5. Return W for original samples only (pbps==0)
run_RUVIII_PBPS <- function(counts, subject_id, pbps_indicator, k = 1, res_dir = ".",
                            orig_group = NULL) {
  # counts: genes x samples (original + PBPS combined)
  # subject_id: character vector, PBPS from same biological subgroup share subject_id
  # pbps_indicator: 0 = original, 1 = PBPS
  # orig_group: group labels for original samples only (for W stripchart)

  n_orig <- sum(pbps_indicator == 0)
  n_pbps <- sum(pbps_indicator == 1)
  cat("RUVIII PBPS: ", n_orig, "original +", n_pbps, "PBPS samples\n")

  # DGEList (no group design needed for RUVIII)
  y <- DGEList(counts = counts)

  # Filter: keep genes with counts >= 10 in >= 5 samples
  keep <- rowSums(y$counts >= 10) >= 5
  y <- y[keep, , keep.lib.sizes = FALSE]
  cat("Genes after filtering:", sum(keep), "/", length(keep), "\n")

  # Upper quartile normalization (as in ruvPBPS vignette)
  y <- calcNormFactors(y, method = "upperquartile")

  # log-CPM
  log_cpm <- edgeR::cpm(y, log = TRUE)

  # Replicate matrix from subject_id
  # PBPS from same biological subgroup share subject_id -> treated as replicates
  Mct <- replicate.matrix(subject_id)

  # All genes as negative controls (key feature of RUVIII PBPS)
  ctl <- rep(TRUE, nrow(log_cpm))
  cat("Using all", nrow(log_cpm), "genes as negative controls\n")

  # Run RUVIII
  ruv3 <- RUVIII(Y = t(log_cpm), M = Mct, ctl = ctl, k = k, return.info = TRUE)

  # Extract W matrix
  W <- NULL
  if (!is.null(ruv3$W)) {
    W <- ruv3$W
  } else if (!is.null(ruv3$fullW)) {
    W <- ruv3$fullW[, seq_len(k), drop = FALSE]
  } else {
    # Fallback: compute from residuals
    cat("RUVIII W extraction fallback (SVD of residuals)\n")
    corrected <- RUVIII(Y = t(log_cpm), M = Mct, ctl = ctl, k = k)
    residuals <- t(log_cpm) - corrected
    svd_res <- svd(residuals, nu = k, nv = 0)
    W <- svd_res$u[, seq_len(k), drop = FALSE]
  }

  colnames(W) <- paste0("W", seq_len(ncol(W)))
  rownames(W) <- colnames(counts)

  # Extract W for original samples only (pbps==0)
  orig_idx <- which(pbps_indicator == 0)
  W_orig <- W[orig_idx, , drop = FALSE]

  # Also extract filtered counts for original samples only
  filtered_counts_orig <- counts[rownames(y$counts), pbps_indicator == 0]

  # --- QC plots ---

  # 1. PCA: combined data (original + PBPS) before/after
  png(file.path(res_dir, paste0("PCA_RUVIII_PBPS_combined_k", k, ".png")),
      width = 1000, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  pca_before <- prcomp(t(log_cpm), scale. = TRUE)
  pbps_col <- ifelse(pbps_indicator == 0, "blue", "red")
  plot(pca_before$x[, 1], pca_before$x[, 2],
       col = pbps_col, pch = 16,
       xlab = "PC1", ylab = "PC2",
       main = "Before RUVIII (blue=orig, red=PBPS)")
  if (!is.null(ruv3$newY)) {
    corrected_Y <- ruv3$newY
  } else {
    corrected_Y <- RUVIII(Y = t(log_cpm), M = Mct, ctl = ctl, k = k)
  }
  pca_after <- prcomp(corrected_Y, scale. = TRUE)
  plot(pca_after$x[, 1], pca_after$x[, 2],
       col = pbps_col, pch = 16,
       xlab = "PC1", ylab = "PC2",
       main = paste0("After RUVIII PBPS (k=", k, ")"))
  par(mfrow = c(1, 1))
  dev.off()

  # 2. RLE + PCA: original samples only, before/after W regression
  orig_logcpm <- log_cpm[, orig_idx, drop = FALSE]
  corrected_logcpm <- orig_logcpm
  for (g in seq_len(nrow(orig_logcpm))) {
    fit_w <- lm(orig_logcpm[g, ] ~ W_orig)
    corrected_logcpm[g, ] <- fit_w$residuals + fit_w$coefficients[1]
  }
  corrected_pseudo <- round(2^corrected_logcpm)
  corrected_pseudo[corrected_pseudo < 0] <- 0

  # Sample labels for coloring (not the group variable)
  orig_sample_labels <- factor(colnames(filtered_counts_orig))

  png(file.path(res_dir, paste0("RLE_RUVIII_PBPS_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  set_before <- newSeqExpressionSet(as.matrix(filtered_counts_orig))
  plotRLE(set_before, outline = FALSE, ylim = c(-2, 2),
          main = "RLE before RUVIII PBPS")
  set_after <- newSeqExpressionSet(as.matrix(corrected_pseudo))
  plotRLE(set_after, outline = FALSE, ylim = c(-2, 2),
          main = paste0("RLE after RUVIII PBPS (k=", k, ")"))
  par(mfrow = c(1, 1))
  dev.off()

  png(file.path(res_dir, paste0("PCA_RUVIII_PBPS_orig_k", k, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  pca_orig_before <- prcomp(t(orig_logcpm), scale. = TRUE)
  plot(pca_orig_before$x[, 1], pca_orig_before$x[, 2],
       pch = 16, xlab = "PC1", ylab = "PC2",
       main = "PCA before RUVIII PBPS (orig only)")
  text(pca_orig_before$x[, 1], pca_orig_before$x[, 2],
       labels = colnames(orig_logcpm), cex = 0.6, pos = 3)
  pca_orig_after <- prcomp(t(corrected_logcpm), scale. = TRUE)
  plot(pca_orig_after$x[, 1], pca_orig_after$x[, 2],
       pch = 16, xlab = "PC1", ylab = "PC2",
       main = paste0("PCA after RUVIII PBPS (k=", k, ", orig only)"))
  text(pca_orig_after$x[, 1], pca_orig_after$x[, 2],
       labels = colnames(corrected_logcpm), cex = 0.6, pos = 3)
  par(mfrow = c(1, 1))
  dev.off()

  # QC: W stripchart for original samples
  if (!is.null(orig_group)) {
    orig_group_factor <- factor(orig_group)
    png(file.path(res_dir, paste0("W_stripchart_RUVIII_PBPS_k", k, ".png")),
        width = 800, height = 400 * k, type = "cairo")
    par(mfrow = c(k, 1), mar = c(3, 5, 3, 1))
    for (i in seq_len(ncol(W_orig))) {
      stripchart(W_orig[, i] ~ orig_group_factor, vertical = TRUE,
                 main = paste0("W", i, " (RUVIII PBPS, original samples)"),
                 method = "jitter", pch = 16,
                 col = seq_along(levels(orig_group_factor)))
      abline(h = 0, lty = 2)
    }
    par(mfrow = c(1, 1))
    dev.off()
  }

  return(list(
    W = as.matrix(W_orig),
    W_full = as.matrix(W),
    filtered_counts = filtered_counts_orig,
    n_genes = nrow(y$counts),
    n_orig = n_orig,
    n_pbps = n_pbps
  ))
}


# ============================================================
# SVA (Surrogate Variable Analysis)
# ============================================================

run_SVA <- function(counts, group, n_sv = NULL, res_dir = ".") {
  group_factor <- factor(group)

  # DESeq2 normalization for SVA input
  coldata <- data.frame(condition = group_factor, row.names = colnames(counts))
  dds <- DESeqDataSetFromMatrix(countData = round(counts),
                                colData = coldata,
                                design = ~ condition)
  dds <- estimateSizeFactors(dds)
  dat <- counts(dds, normalized = TRUE)

  # Filter low-expression genes
  idx <- rowMeans(dat) > 1
  dat <- dat[idx, ]

  mod <- model.matrix(~ condition, colData(dds))
  mod0 <- model.matrix(~ 1, colData(dds))

  # Estimate number of SVs
  n_sv_be <- NA
  n_sv_leek <- NA

  tryCatch({
    svobj <- svaseq(dat, mod, mod0)
    n_sv_be <- svobj$n.sv
  }, error = function(e) {
    cat("SVA BE method failed:", conditionMessage(e), "\n")
  })

  tryCatch({
    n_sv_leek <- num.sv(dat, mod, method = "leek")
  }, error = function(e) {
    cat("SVA Leek method failed:", conditionMessage(e), "\n")
  })

  cat("SVA estimated n.sv (BE):", n_sv_be, "\n")
  cat("SVA estimated n.sv (Leek):", n_sv_leek, "\n")

  # Determine number of SVs to use
  if (is.null(n_sv)) {
    n_sv <- n_sv_be
    if (is.na(n_sv)) n_sv <- 2
  }
  if (n_sv < 1) n_sv <- 1
  cat("Using n_sv =", n_sv, "\n")

  # Run svaseq with specified n_sv
  svseq <- tryCatch({
    svaseq(dat, mod, mod0, n.sv = n_sv)
  }, error = function(e) {
    cat("svaseq failed:", conditionMessage(e), "\n")
    NULL
  })

  if (is.null(svseq)) {
    stop("SVA failed. Try reducing n_sv or use a different batch correction method.")
  }

  # Build SV matrix
  SV <- svseq$sv
  if (is.null(dim(SV))) SV <- matrix(SV, ncol = 1)
  colnames(SV) <- paste0("SV", seq_len(ncol(SV)))

  # QC: SV strip charts
  png(file.path(res_dir, paste0("SVA_stripchart_n", n_sv, ".png")),
      width = 800, height = 400 * n_sv, type = "cairo")
  par(mfrow = c(n_sv, 1), mar = c(3, 5, 3, 1))
  for (i in seq_len(n_sv)) {
    stripchart(SV[, i] ~ group_factor, vertical = TRUE,
               main = paste0("SV", i), method = "jitter", pch = 16,
               col = seq_along(levels(group_factor)))
    abline(h = 0, lty = 2)
  }
  par(mfrow = c(1, 1))
  dev.off()

  # QC: PCA before/after
  norm_logcpm <- log2(dat + 1)
  corrected_logcpm <- norm_logcpm
  for (g in seq_len(nrow(norm_logcpm))) {
    fit_sv <- lm(norm_logcpm[g, ] ~ SV)
    corrected_logcpm[g, ] <- fit_sv$residuals + fit_sv$coefficients[1]
  }

  png(file.path(res_dir, paste0("PCA_SVA_n", n_sv, ".png")),
      width = 1200, height = 500, type = "cairo")
  par(mfrow = c(1, 2))
  pca_before <- prcomp(t(norm_logcpm), scale. = TRUE)
  plot(pca_before$x[, 1], pca_before$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2", main = "PCA before SVA")
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  pca_after <- prcomp(t(corrected_logcpm), scale. = TRUE)
  plot(pca_after$x[, 1], pca_after$x[, 2],
       col = as.numeric(group_factor), pch = 16,
       xlab = "PC1", ylab = "PC2",
       main = paste0("PCA after SVA (n=", n_sv, ")"))
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.7)
  par(mfrow = c(1, 1))
  dev.off()

  return(list(
    SV = SV,
    n_sv = n_sv,
    n_sv_be = n_sv_be,
    n_sv_leek = n_sv_leek,
    filtered_counts = counts[rownames(dat), ]
  ))
}


# ============================================================
# QC Plots
# ============================================================

plot_RLE <- function(counts, group, title = "RLE Plot", res_dir = ".", filename = "RLE_plot.png") {


  set <- newSeqExpressionSet(as.matrix(counts))
  group_factor <- factor(group)

  png(file.path(res_dir, filename), width = 800, height = 600, type = "cairo")
  plotRLE(set, outline = FALSE, ylim = c(-2, 2),
          col = as.numeric(group_factor),
          main = title)
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.8)
  dev.off()
}


plot_PCA_comparison <- function(counts, group, title = "PCA", res_dir = ".", filename = "PCA_plot.png") {


  set <- newSeqExpressionSet(as.matrix(counts))
  group_factor <- factor(group)

  png(file.path(res_dir, filename), width = 800, height = 600, type = "cairo")
  plotPCA(set, col = as.numeric(group_factor), cex = 1.2, main = title)
  legend("topright", legend = levels(group_factor),
         fill = seq_along(levels(group_factor)), cex = 0.8)
  dev.off()
}
