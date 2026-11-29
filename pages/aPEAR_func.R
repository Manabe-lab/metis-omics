# aPEAR wrapper functions for Streamlit integration
# Called from aPEAR.py via rpy2

library(aPEAR)
library(igraph)

run_apear <- function(enrichment_df,
                      sim_method = "jaccard",
                      clust_method = "markov",
                      clust_name_method = "pagerank",
                      inner_cutoff = 0.1,
                      outer_cutoff = 0.5,
                      min_cluster_size = 2,
                      # Affinity Propagation only (clust_method == "affinity_propagation"):
                      ap_damping = 0.9,         # smoothing factor (0.5-1.0)
                      ap_preference = "median", # "median" / "min" / "max" / numeric
                      ap_max_iter = 200,
                      ap_conv_iter = 15,
                      color_by = NULL,
                      node_size = NULL,
                      repulsion = 1.0,
                      seed = 1234,
                      verbose = FALSE) {

  # Random seed: makes layout_nicely (Fruchterman-Reingold) and spectral k-means reproducible
  if (!is.null(seed) && !is.na(seed)) set.seed(as.integer(seed))

  # Validate input
  enrichment_df <- as.data.frame(enrichment_df)

  # Ensure gene column is character (may become factor when reading CSV)
  if ("pathwayGenes" %in% colnames(enrichment_df)) {
    enrichment_df$pathwayGenes <- as.character(enrichment_df$pathwayGenes)
  }

  # Validate enrichment format and get parameters
  params <- validateEnrichment(enrichment_df,
                               colorBy = color_by,
                               nodeSize = node_size,
                               verbose = verbose)

  # Calculate similarity matrix
  sim <- pathwaySimilarity(enrichment_df,
                           geneCol = params$genesCol,
                           method = sim_method)

  # Find clusters — AP goes through the apcluster R package, others via aPEAR::findClusters
  if (clust_method == "affinity_propagation") {
    if (!requireNamespace("apcluster", quietly = TRUE)) {
      stop("Affinity Propagation requires the 'apcluster' R package. ",
           "Install with: install.packages('apcluster')")
    }
    library(apcluster)

    # Determine the self-similarity (preference)
    sim_off <- sim[lower.tri(sim)]
    pref <- if (is.numeric(ap_preference)) {
              as.numeric(ap_preference)
            } else if (ap_preference == "median") {
              median(sim_off, na.rm = TRUE)
            } else if (ap_preference == "min") {
              min(sim_off, na.rm = TRUE)
            } else if (ap_preference == "max") {
              max(sim_off, na.rm = TRUE)
            } else {
              median(sim_off, na.rm = TRUE)  # fallback
            }

    if (verbose) {
      message(sprintf("AP: preference=%.4f, damping=%.2f, maxits=%d",
                      pref, ap_damping, ap_max_iter))
    }

    ap <- apcluster::apcluster(s = sim, p = pref,
                                lam = ap_damping,
                                maxits = ap_max_iter,
                                convits = ap_conv_iter,
                                details = FALSE,
                                includeSim = FALSE)

    # Build a clusters named vector in the same format as aPEAR:
    # names(clusters) = pathway name, values = exemplar pathway name (= cluster name)
    pathways_all <- rownames(sim)
    clusters <- rep(NA_character_, length(pathways_all))
    names(clusters) <- pathways_all
    exemplar_names <- pathways_all[ap@exemplars]
    for (k in seq_along(ap@clusters)) {
      member_idx <- ap@clusters[[k]]
      member_names <- pathways_all[member_idx]
      clusters[member_names] <- exemplar_names[k]
    }

    # Drop very small clusters (mark as NA so they appear unassigned)
    cluster_sizes <- table(clusters[!is.na(clusters)])
    small_exemplars <- names(cluster_sizes[cluster_sizes < min_cluster_size])
    clusters[!is.na(clusters) & clusters %in% small_exemplars] <- NA_character_

    if (verbose) {
      n_clust <- length(unique(clusters[!is.na(clusters)]))
      message(sprintf("AP found %d clusters (min_size=%d filter applied)",
                      n_clust, min_cluster_size))
    }
  } else {
    clusters <- findClusters(sim,
                             method = clust_method,
                             nameMethod = clust_name_method,
                             minClusterSize = min_cluster_size,
                             verbose = verbose)
  }

  # Build network for layout computation
  # Reproduce the edge logic from aPEAR internals
  n <- nrow(sim)
  pathways <- rownames(sim)
  edges <- data.frame(from = character(0), to = character(0),
                      similarity = numeric(0), stringsAsFactors = FALSE)

  for (i in seq_len(n - 1)) {
    for (j in (i + 1):n) {
      s <- sim[i, j]
      if (is.na(s)) next

      same_cluster <- (!is.na(clusters[pathways[i]]) &
                       !is.na(clusters[pathways[j]]) &
                       clusters[pathways[i]] == clusters[pathways[j]])

      if ((same_cluster && s >= inner_cutoff) || s >= outer_cutoff) {
        edges <- rbind(edges, data.frame(
          from = pathways[i],
          to = pathways[j],
          similarity = s,
          stringsAsFactors = FALSE
        ))
      }
    }
  }

  # For AP: add exemplar-spoke edges (so weakly-similar members are pulled
  # together in the layout).
  # AP assigns weakly-similar members below inner_cutoff to the same cluster,
  # which causes them to scatter in the layout.
  # Adding an auxiliary edge from each member -> exemplar pulls the cluster together.
  if (clust_method == "affinity_propagation") {
    valid_clusters <- clusters[!is.na(clusters)]
    cluster_levels <- unique(valid_clusters)
    spoke_rows <- list()
    # Normalize existing edges for fast lookup
    existing_keys <- if (nrow(edges) > 0) {
      paste(pmin(edges$from, edges$to), pmax(edges$from, edges$to), sep = "\x1f")
    } else character(0)
    for (clev in cluster_levels) {
      members <- names(valid_clusters)[valid_clusters == clev]
      exemplar <- clev  # AP: cluster name == exemplar pathway name
      if (!(exemplar %in% pathways)) next
      others <- setdiff(members, exemplar)
      for (m in others) {
        key <- paste(min(exemplar, m), max(exemplar, m), sep = "\x1f")
        if (key %in% existing_keys) next
        s <- sim[exemplar, m]
        if (is.na(s)) s <- 0
        spoke_rows[[length(spoke_rows) + 1]] <- data.frame(
          from = exemplar, to = m, similarity = s,
          stringsAsFactors = FALSE
        )
        existing_keys <- c(existing_keys, key)
      }
    }
    if (length(spoke_rows) > 0) {
      edges <- rbind(edges, do.call(rbind, spoke_rows))
      if (verbose) {
        message(sprintf("AP: added %d exemplar-spoke edges for layout cohesion",
                        length(spoke_rows)))
      }
    }
  }

  # Create igraph and compute layout
  if (nrow(edges) > 0) {
    g <- graph_from_data_frame(edges, directed = FALSE, vertices = pathways)
  } else {
    g <- make_empty_graph(n = length(pathways), directed = FALSE)
    V(g)$name <- pathways
  }

  # Layout computation + repulsion-based scaling
  # repulsion controls post-hoc scaling: >1 = spread apart, <1 = pack tighter
  layout_coords <- layout_nicely(g)
  # Scale coordinates from centroid
  center <- colMeans(layout_coords)
  layout_coords <- sweep(layout_coords, 2, center) * repulsion + rep(center, each = nrow(layout_coords))
  rownames(layout_coords) <- V(g)$name
  colnames(layout_coords) <- c("x", "y")

  # Build node info dataframe
  node_info <- data.frame(
    Description = pathways,
    x = layout_coords[pathways, "x"],
    y = layout_coords[pathways, "y"],
    cluster = as.character(clusters[pathways]),
    stringsAsFactors = FALSE
  )

  # Add color and size columns
  if (!is.null(params$colorBy) && params$colorBy %in% colnames(enrichment_df)) {
    node_info$color_value <- enrichment_df[[params$colorBy]]
  }
  if (!is.null(params$nodeSize) && params$nodeSize %in% colnames(enrichment_df)) {
    node_info$node_size <- enrichment_df[[params$nodeSize]]
  }

  # Store params info
  node_info$colorBy <- params$colorBy
  node_info$nodeSize_col <- params$nodeSize

  # Convert similarity matrix to long format for edges
  edge_df <- edges

  # Return results
  list(
    nodes = node_info,
    edges = edge_df,
    clusters = data.frame(
      Description = names(clusters),
      Cluster = as.character(clusters),
      stringsAsFactors = FALSE
    ),
    params = list(
      colorBy = params$colorBy,
      nodeSize = params$nodeSize,
      genesCol = params$genesCol
    )
  )
}
