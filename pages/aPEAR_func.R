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
                      color_by = NULL,
                      node_size = NULL,
                      repulsion = 1.0,
                      verbose = FALSE) {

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

  # Find clusters
  clusters <- findClusters(sim,
                           method = clust_method,
                           nameMethod = clust_name_method,
                           minClusterSize = min_cluster_size,
                           verbose = verbose)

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
