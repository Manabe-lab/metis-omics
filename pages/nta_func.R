# NTA wrapper functions for Streamlit integration
# Called from network_topology_analysis.py via rpy2

suppressMessages({
  library(WebGestaltR)
})

run_nta <- function(seed_genes,
                    organism = "hsapiens",
                    network_name = "network_PPI_BIOGRID",
                    method = "Network_Retrieval_Prioritization",
                    gene_id_type = "genesymbol",
                    # Follows the official WebGestalt tutorial (neighborNum=10)
                    neighbor_num = 10,
                    highlight_seed_num = 10,
                    per_num = 1000,
                    fdr_thr = 0.05,
                    n_threads = 4,
                    output_dir = NULL,
                    project_name = "metis_nta",
                    cache_dir = NULL) {

  # WebGestaltR calls setwd() internally without resetting it, so restore
  # the original cwd when the function exits
  .orig_wd <- getwd()
  on.exit(setwd(.orig_wd), add = TRUE)

  if (is.null(output_dir)) {
    output_dir <- tempfile(pattern = "nta_")
    dir.create(output_dir, recursive = TRUE)
  }
  # Local cache (offline reuse, fewer API calls)
  # Normally passed in explicitly from the Python side (CACHE_DIR).
  # When called directly from R, look for db/WebGestalt_cache following the metis layout
  if (is.null(cache_dir)) {
    if (file.exists(file.path(getwd(), "db"))) {
      # running from the metis root
      cache_dir <- file.path(getwd(), "db", "WebGestalt_cache")
    } else if (file.exists(file.path(getwd(), "..", "db"))) {
      # running from the pages/ directory
      cache_dir <- normalizePath(file.path(getwd(), "..", "db", "WebGestalt_cache"),
                                 mustWork = FALSE)
    } else {
      # fallback: the user's home directory
      cache_dir <- file.path("~", ".cache", "WebGestaltR_metis")
    }
  }
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

  # WebGestaltR writes a set of files as a side effect; it returns the enrichment data.frame
  # Some networks (FunMap, CPTAC, ...) have no GO association and throw an error at
  # the enrichment step. The RWR/Expansion output files are already written by then,
  # so catch the error, return an empty enrichment, and still read the files.
  # For some networks (FunMap, Kinase, TF, miRNA, PTMsigDB, CORUM) the WebGestalt
  # server does not distribute a GO mapping file, and WebGestaltR's NTA implementation
  # throws before writing any output file. Report this explicitly to the user.
  no_go_msg <- paste(
    "This network has no GO mapping provided by the WebGestalt server,",
    "so NTA cannot be run. NTA with GO BP enrichment is supported for",
    "networks with numeric features such as PPI (BIOGRID), CPTAC Proteomics and TCGA RNASeq.",
    sep = "\n"
  )
  # Known error categories:
  # - NTA-NO-GO   : "Gene set file is not found"   -> network not supported
  # - NTA-SPARSE  : "incorrect number of dimensions" -> too few seeds
  # - NTA-ZIP     : R zip() failed -> recover from the files already written
  # - NTA-RETRY   : "Can't extract rows past the end" / "goId2Term"
  #                -> API/cache mismatch; recovered by clearing the GO cache and retrying once
  .run_wgr <- function() {
    WebGestaltR(
      enrichMethod = "NTA",
      organism = organism,
      enrichDatabase = network_name,
      interestGene = as.character(seed_genes),
      interestGeneType = gene_id_type,
      networkConstructionMethod = method,
      neighborNum = as.integer(neighbor_num),
      highlightSeedNum = as.integer(highlight_seed_num),
      perNum = as.integer(per_num),
      fdrThr = as.numeric(fdr_thr),
      isOutput = TRUE,
      outputDirectory = output_dir,
      projectName = project_name,
      cache = cache_dir,
      nThreads = as.integer(n_threads)
    )
  }

  .classify_and_handle <- function(err) {
    msg <- conditionMessage(err)
    if (grepl("Gene set file", msg, fixed = TRUE)) {
      stop("[NTA-NO-GO] ", no_go_msg, call. = FALSE)
    }
    if (grepl("incorrect number of dimensions", msg, fixed = TRUE)) {
      stop(paste0("[NTA-SPARSE] ",
        "For this network the subnetwork of the given seed set is too small ",
        "for RWR. Add more seeds, or try a different network ",
        "(e.g. PPI_BIOGRID)."), call. = FALSE)
    }
    if (grepl("'zip'.*non-empty character string", msg) ||
        grepl("zip command.*not.*found", msg, ignore.case = TRUE) ||
        grepl("system call to .zip. failed", msg)) {
      message("[NTA] R zip step failed — output files already written, continuing.")
      return(NULL)  # recovered later from enrichedResult.txt
    }
    stop(err)  # re-throw unexpected errors
  }

  enrich_df <- tryCatch({
    .run_wgr()
  }, error = function(e1) {
    msg1 <- conditionMessage(e1)
    # empty goId2Term error: e.g. a cache race -> clear the GO cache and retry once
    if (grepl("Can't extract rows past the end", msg1, fixed = TRUE) ||
        grepl("goId2Term", msg1, fixed = TRUE)) {
      message("[NTA] Empty goId2Term detected. Clearing GO-related cache and retrying.")
      go_cache <- list.files(cache_dir,
                             pattern = "geneontology.*\\.rds$",
                             full.names = TRUE)
      if (length(go_cache) > 0) file.remove(go_cache)
      message("[NTA] Removed ", length(go_cache), " GO cache file(s). Re-running...")
      unlink(output_dir, recursive = TRUE)
      dir.create(output_dir, recursive = TRUE)
      tryCatch(.run_wgr(), error = .classify_and_handle)
    } else {
      .classify_and_handle(e1)
    }
  })

  # when a zip error left enrich_df=NULL, recover from enrichedResult.txt
  if (is.null(enrich_df)) {
    proj_dir_check <- file.path(output_dir, paste0("Project_", project_name))
    enr_file <- file.path(proj_dir_check,
                          paste0(project_name, ".", network_name, ".",
                                 method, "_enrichedResult.txt"))
    if (file.exists(enr_file)) {
      enrich_df <- tryCatch(read.table(enr_file, header = TRUE, sep = "\t",
                                       stringsAsFactors = FALSE,
                                       quote = "", comment.char = ""),
                            error = function(e) data.frame())
    } else {
      enrich_df <- data.frame()
    }
  }

  # Locate the output files (the network/method name is embedded in the filename)
  proj_dir <- file.path(output_dir, paste0("Project_", project_name))
  prefix <- paste(project_name, network_name, method, sep = ".")

  read_safe <- function(fname, ...) {
    fp <- file.path(proj_dir, paste0(prefix, "_", fname))
    if (!file.exists(fp)) return(NULL)
    tryCatch(read.table(fp, header = FALSE, sep = "\t",
                        stringsAsFactors = FALSE, ...),
             error = function(e) NULL)
  }

  # network edges
  edges_df <- read_safe("randomWalkNetwork.txt")
  if (!is.null(edges_df) && ncol(edges_df) >= 2) {
    colnames(edges_df)[1:2] <- c("from", "to")
  } else {
    edges_df <- data.frame(from = character(0), to = character(0))
  }

  # candidate genes (RWR score + seed flag)
  cand_df <- read_safe("candidate.txt")
  if (!is.null(cand_df) && ncol(cand_df) >= 3) {
    colnames(cand_df)[1:3] <- c("gene", "score", "is_seed")
    cand_df$is_seed <- as.integer(cand_df$is_seed)
  } else {
    cand_df <- data.frame(gene = character(0), score = numeric(0),
                          is_seed = integer(0))
  }

  # highlighted seeds
  hl_df <- read_safe("highlightedSeeds.txt")
  highlighted <- if (!is.null(hl_df)) as.character(hl_df[[1]]) else character(0)

  # seeds included in the subnetwork
  seeds_in_sub_df <- read_safe("seedsInSubnetwork.txt")
  seeds_in_sub <- if (!is.null(seeds_in_sub_df)) as.character(seeds_in_sub_df[[1]]) else character(0)

  # seeds present in the whole network (i.e. successfully mapped)
  seeds_in_net_df <- read_safe("seedsInNetwork.txt")
  seeds_in_net <- if (!is.null(seeds_in_net_df)) as.character(seeds_in_net_df[[1]]) else character(0)

  # summary
  summary_path <- file.path(proj_dir, paste0(prefix, "_resultSummary.txt"))
  summary_text <- if (file.exists(summary_path)) {
    paste(readLines(summary_path), collapse = "\n")
  } else ""

  list(
    edges = edges_df,
    candidates = cand_df,
    highlighted = highlighted,
    seeds_in_subnetwork = seeds_in_sub,
    seeds_in_network = seeds_in_net,
    enrichment = if (is.null(enrich_df)) data.frame() else as.data.frame(enrich_df),
    summary_text = summary_text,
    output_dir = proj_dir
  )
}

# List of available networks (for the UI dropdown)
list_nta_networks <- function(organism = "hsapiens") {
  df <- listGeneSet(organism = organism)
  nta <- df[grepl("^network", df$name), ]
  # Networks where NTA + GO enrichment works (limited by the WebGestalt server)
  # Not supported: FunMap, Kinase_*, *_target (TF/miRNA), PTMsigDB, CORUM*
  not_supported <- c("CORUM", "CORUMA", "FunMap_DenseModules",
                     "FunMap_HierarchalModules", "Kinase_phosphosite",
                     "Kinase_target", "PTMsigDB",
                     "Transcription_Factor_target", "miRNA_target")
  short_names <- gsub("^network_", "", nta$name)
  nta$nta_supported <- !short_names %in% not_supported
  nta
}

# Expand cached _gmt.rds files into GMT text files
# WebGestaltR's cache stores httr::response objects whose body is
# already plain text in GMT format
# Format: <term_id>\t<description_url>\t<gene1>\t<gene2>...
extract_gmt_from_cache <- function(cache_dir, output_dir,
                                    organism = "hsapiens",
                                    databases = NULL,
                                    gene_id_type = "genesymbol") {
  suppressMessages(library(httr))
  if (!dir.exists(cache_dir)) stop("cache_dir does not exist: ", cache_dir)
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

  # find the _gmt.rds files in the cache
  pattern <- sprintf("_%s_.*_%s_gmt\\.rds$", organism, gene_id_type)
  rds_files <- list.files(cache_dir, pattern = pattern, full.names = TRUE)

  exported <- character(0)
  for (rf in rds_files) {
    # extract the database name from the filename
    bn <- basename(rf)
    db_name <- sub(paste0(".*_", organism, "_(.+)_", gene_id_type, "_gmt\\.rds$"),
                   "\\1", bn)
    if (!is.null(databases) && !(db_name %in% databases)) next

    response <- tryCatch(readRDS(rf), error = function(e) NULL)
    if (is.null(response) || !inherits(response, "response")) next
    text <- tryCatch(content(response, as = "text", encoding = "UTF-8"),
                     error = function(e) NULL)
    if (is.null(text) || nchar(text) < 10) next

    out_file <- file.path(output_dir,
                          sprintf("%s__%s__%s.gmt", organism, db_name, gene_id_type))
    writeLines(text, out_file)
    exported <- c(exported, out_file)
  }
  list(exported = exported, output_dir = output_dir)
}

# Pre-download the gene set databases (run a throwaway ORA so they land in the cache)
# GO BP/CC/MF, KEGG, Reactome, WikiPathways, ...
prefetch_genesets <- function(organism = "hsapiens",
                              databases = c("geneontology_Biological_Process",
                                            "pathway_KEGG",
                                            "pathway_Reactome",
                                            "pathway_WikiPathways"),
                              cache_dir = NULL,
                              gene_id_type = "genesymbol") {
  if (is.null(cache_dir)) {
    cache_dir <- file.path(dirname(dirname(getwd())), "db", "WebGestalt_cache")
  }
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  # ORA only needs a reference set plus a few genes of interest
  dummy_int <- c("TP53", "BRCA1", "BRCA2", "EGFR", "MYC")
  done <- character(0)
  failed <- character(0)
  for (db in databases) {
    out_dir <- tempfile(); dir.create(out_dir)
    status <- tryCatch({
      WebGestaltR(enrichMethod = "ORA", organism = organism,
                  enrichDatabase = db, interestGene = dummy_int,
                  interestGeneType = gene_id_type,
                  referenceSet = "genome",
                  isOutput = FALSE, outputDirectory = out_dir,
                  projectName = "prefetch_gs", cache = cache_dir,
                  nThreads = 2)
      "OK"
    }, error = function(e) conditionMessage(e))
    if (identical(status, "OK")) done <- c(done, db) else failed <- c(failed, db)
    unlink(out_dir, recursive = TRUE)
  }
  list(downloaded = done, failed = failed, cache_dir = cache_dir)
}

# Pre-download the main networks in one go (for offline use)
# pass `cache_dir` to store them locally
prefetch_networks <- function(organism = "hsapiens",
                              networks = c("network_PPI_BIOGRID"),
                              cache_dir = NULL,
                              gene_id_type = "genesymbol") {
  if (is.null(cache_dir)) {
    cache_dir <- file.path(dirname(dirname(getwd())), "db", "WebGestalt_cache")
  }
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  # a single call with dummy seeds is enough to cache the network and GO files
  # any single real gene will do (BRCA1 is present in almost every network)
  dummy_seeds <- c("TP53", "BRCA1", "BRCA2", "ATM", "EGFR")
  done <- character(0)
  failed <- character(0)
  for (n in networks) {
    out_dir <- tempfile(); dir.create(out_dir)
    status <- tryCatch({
      WebGestaltR(enrichMethod = "NTA", organism = organism,
                  enrichDatabase = n, interestGene = dummy_seeds,
                  interestGeneType = gene_id_type,
                  networkConstructionMethod = "Network_Retrieval_Prioritization",
                  neighborNum = 5, perNum = 50,
                  isOutput = TRUE, outputDirectory = out_dir,
                  projectName = "prefetch", cache = cache_dir, nThreads = 2)
      "OK"
    }, error = function(e) conditionMessage(e))
    if (identical(status, "OK")) done <- c(done, n) else failed <- c(failed, n)
    unlink(out_dir, recursive = TRUE)
  }
  list(downloaded = done, failed = failed, cache_dir = cache_dir)
}
