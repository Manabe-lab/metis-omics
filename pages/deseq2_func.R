suppressMessages(library(DESeq2, quietly=TRUE))
suppressMessages(library(stringr))
library(apeglm)
#suppressMessages(library("BiocParallel"))
suppressMessages(library("Hmisc"))
#register(MulticoreParam(16))

# Set graphics device to avoid X11 errors in non-interactive environments
options(bitmapType="cairo")


# Shared helper that coerces each coldata column to its intended type.
#   - Columns listed in continuous_vars are numericized via
#     as.numeric(as.character(x)) (preserving standard R literal syntax:
#     leading '-', exponent 'e'/'E', '+')
#   - All other columns become factor()
# On parse failure, fail loudly with stop() rather than silently falling
# back to factor.
coerce_coldata_types <- function(coldata, continuous_vars = character(0)) {
  if (is.null(continuous_vars)) continuous_vars <- character(0)
  cat("continuous_vars: ", paste(continuous_vars, collapse = ", "), "\n")
  for (i in seq_len(ncol(coldata))) {
    col_name <- colnames(coldata)[i]
    if (col_name %in% continuous_vars) {
      cat(paste0("Treating '", col_name, "' as continuous variable\n"))
      original_values <- coldata[[col_name]]
      if (is.factor(original_values)) {
        original_values <- as.character(original_values)
      }
      orig_char <- as.character(original_values)
      was_na_in <- is.na(original_values) | orig_char %in% c("", "NA")
      numeric_values <- suppressWarnings(as.numeric(orig_char))
      new_na <- is.na(numeric_values) & !was_na_in
      if (any(new_na)) {
        stop(paste0(
          "Continuous covariate '", col_name,
          "' contains non-numeric values: ",
          paste(unique(orig_char[new_na]), collapse = ", "),
          ". Fix the metadata or mark this variable as categorical."))
      }
      coldata[[col_name]] <- numeric_values
      cat(paste0("  range: [", min(numeric_values, na.rm = TRUE),
                 ", ", max(numeric_values, na.rm = TRUE),
                 "], mean: ", signif(mean(numeric_values, na.rm = TRUE), 4),
                 "\n"))
    } else {
      cat(paste0("Treating '", col_name, "' as categorical variable\n"))
      coldata[, i] <- factor(coldata[, i])
    }
  }
  coldata
}


calc_dds_nobatch <- function(){
  options(bitmapType="cairo")
  try(dev.off(), silent=TRUE)
  coldata$condition <- relevel(coldata$condition, ref = ref_group)
  dds <<- DESeqDataSetFromMatrix(countData = round(cts),
                                 colData = coldata,
                                 design= ~condition)
  
  if (use_custom_size_factors && !is.null(custom_size_factors)) {
  	print("use cutsom size factors")
    sizeFactors(dds) <<- custom_size_factors
  } else {
    dds <<- estimateSizeFactors(dds)
  }
  
  dds <<- suppressMessages(DESeq(dds))
  png(paste0(res_dir,'/DispersionEstimates.png'), type="cairo")
  plotDispEsts(dds)
  dev.off()
}

calc_dds_batch <- function() {
  options(bitmapType="cairo")
  try(dev.off(), silent=TRUE)
  coldata$condition <- relevel(coldata$condition, ref = ref_group)
  dds <<- DESeqDataSetFromMatrix(countData = round(cts),
                                 colData = coldata,
                                 design= ~batch + condition)
  
  if (use_custom_size_factors && !is.null(custom_size_factors)) {
  	print("use cutsom size factors")
    sizeFactors(dds) <<- custom_size_factors
  } else {
    dds <<- estimateSizeFactors(dds)
  }
  
  dds <<- suppressMessages(DESeq(dds))
  png(paste0(res_dir,'/DispersionEstimates.png'), type="cairo")
  plotDispEsts(dds)
  dev.off()
}


# Two-condition Wald test + arbitrary additional covariates (categorical /
# continuous). coldata is already built on the Python side (condition is
# required; batch + covariate columns are optional). continuous_vars lists
# which of those columns should be treated as continuous. The design is
#   ~ <columns in coldata other than condition> + condition
# (condition is placed last by DESeq2 vignette convention, so that the
#  default results(dds) comparison is on condition; the ordering has no
#  mathematical effect.)
calc_dds_covariates <- function() {
  options(bitmapType = "cairo")
  try(dev.off(), silent = TRUE)

  if (!exists("continuous_vars")) continuous_vars <- character(0)
  # write back to global so downstream calc_deseq() sees factor/numeric
  # types (otherwise condition stays as a character vector from readRDS
  # -> levels() is NULL -> calc_deseq's combn(levels, m=2) errors n<m)
  coldata <<- coerce_coldata_types(coldata, continuous_vars)

  coldata$condition <<- relevel(coldata$condition, ref = ref_group)

  other_cols <- setdiff(colnames(coldata), "condition")
  design_str <- if (length(other_cols) > 0) {
    paste0("~ ", paste(other_cols, collapse = " + "), " + condition")
  } else {
    "~ condition"
  }
  design_formula <- as.formula(design_str)
  cat("design: ", design_str, "\n")

  dds <<- DESeqDataSetFromMatrix(countData = round(cts),
                                 colData = coldata,
                                 design = design_formula)

  if (use_custom_size_factors && !is.null(custom_size_factors)) {
    print("use custom size factors")
    sizeFactors(dds) <<- custom_size_factors
  } else {
    dds <<- estimateSizeFactors(dds)
  }

  dds <<- suppressMessages(DESeq(dds))
  png(paste0(res_dir, '/DispersionEstimates.png'), type = "cairo")
  plotDispEsts(dds)
  dev.off()
}


calc_dds_LRT <- function() {
  sink()
  sink(paste0(res_dir, "/DESeq2_output.txt"))



  # Make sure full_model and reduced_model are formulas, not strings
  if (is.character(full_model)) {
    full_model <<- as.formula(full_model)
    cat("Converted full_model from string to formula\n")
  }
  
  if (is.character(reduced_model)) {
    reduced_model <<- as.formula(reduced_model)
    cat("Converted reduced_model from string to formula\n")
  }

  
  # Coerce coldata types via the shared helper (continuous_vars -> numeric, others -> factor)
  if (!exists("continuous_vars")) continuous_vars <- character(0)
  coldata <- coerce_coldata_types(coldata, continuous_vars)

  # Reorder the categorical time variable's factor levels into true
  # chronological order. The default factor() ordering is alphabetical
  # (e.g. 0,6,12,24 -> 0,12,24,6), which shifts the reference/final level
  # and breaks the log2FoldChange interpretation (the omnibus p-value is
  # unaffected).
  if (exists("time_var") && !is.null(time_var) && nzchar(time_var) &&
      time_var %in% colnames(coldata) && is.factor(coldata[[time_var]])) {
    lv  <- levels(coldata[[time_var]])
    num <- suppressWarnings(as.numeric(
      vapply(lv, function(z) {
        m <- regmatches(z, regexpr("-?[0-9]+\\.?[0-9]*", z))
        if (length(m) == 0) NA_character_ else m
      }, character(1))))
    if (!any(is.na(num))) {
      coldata[[time_var]] <- factor(coldata[[time_var]], levels = lv[order(num)])
      cat("Reordered '", time_var, "' factor levels by numeric value: ",
          paste(levels(coldata[[time_var]]), collapse = ", "), "\n", sep = "")
    }
  }

  cat('coldata\n')
  print(coldata)
  
  # Display polynomial settings info (display only — does not alter the formula)
  if (exists("add_polynomial") && add_polynomial && exists("polynomial_variable")) {
    if (exists("use_poly_function")) {
      use_poly_func <- use_poly_function
    } else {
      use_poly_func <- TRUE
    }
    
    if (use_poly_func) {
      cat("Polynomial analysis enabled using poly() function\n")
    } else {
      cat("Polynomial analysis enabled using I() function (explicit powers)\n")
    }
    
    cat("Time variable: ", polynomial_variable, "\n")
    cat("Polynomial degree: ", polynomial_degree, "\n")
    
    # Extra settings when using the poly() function
    raw_param <- ""
    if (use_poly_func && exists("use_raw") && use_raw) {
      cat("Using raw polynomials (raw=TRUE)\n")
      raw_param <- ", raw=TRUE"
    } else if (use_poly_func) {
      cat("Using orthogonal polynomials (raw=FALSE)\n")
    }
    
    # Convert the variable's type (does not alter the formula)
    if (polynomial_variable %in% colnames(coldata) && !is.numeric(coldata[[polynomial_variable]])) {
      original_values <- coldata[[polynomial_variable]]
      numeric_values <- as.numeric(gsub("[^0-9.]", "", as.character(original_values)))
      
      if (!any(is.na(numeric_values))) {
        coldata[[polynomial_variable]] <- numeric_values
        cat("Converted", polynomial_variable, "to numeric values\n")
      }
    }
    
    # Check the number of unique points when using the poly() function
    if (use_poly_func && polynomial_variable %in% colnames(coldata)) {
      unique_points <- length(unique(coldata[[polynomial_variable]]))
      cat("Number of unique time points:", unique_points, "\n")
      cat("Requested polynomial degree:", polynomial_degree, "\n")
      
      if (polynomial_degree >= unique_points) {
        cat("ERROR: Polynomial degree (", polynomial_degree, ") must be less than unique points (", unique_points, ")\n")
        cat("Maximum polynomial degree for your data: ", unique_points - 1, "\n")
        stop(paste0("Polynomial degree (", polynomial_degree, ") is too high. Maximum allowed: ", unique_points - 1))
      }
    }
  }
  
  # Display the final model formula
  cat("Full model: \n")
  print(full_model)
  cat('\nReduced model: \n')
  print(reduced_model)
  
  cat('cts\n')
  print(head(cts))
  cat('coldata\n')
  print(coldata)
  
  cat('coldata final\n')
  print(coldata)
  
  sink()
  
  # Run DESeq2
  dds <<- DESeqDataSetFromMatrix(countData = round(cts),
                               colData = coldata,
                               design = full_model)
  dds <<- DESeq(dds, test="LRT", reduced = reduced_model)
  png(paste0(res_dir,'/DispersionEstimates.png'), type="cairo")
  plotDispEsts(dds)
  dev.off()
  # alpha is the target FDR that independent filtering optimizes for;
  # DESeq2 defaults to 0.1 if unspecified. As in DE_count.py, use the
  # results_alpha value passed in from the UI.
  lrt_alpha <- if (exists("results_alpha")) results_alpha else 0.1
  res <- results(dds, alpha = lrt_alpha,
                 independentFiltering = independentFiltering)
  cat('FDR<0.05: \n')
  print(table(res$padj<0.05))
  cat('\nResults:')
  df <- DataFrame(res@listData, row.names = row.names(cts))
  write.table(df, paste0(res_dir, "/DESeq2_LRT_res.tsv"), quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
  # Also write out normalized counts (for the expression table). Used when
  # downloading the expression table filtered by the padj cutoff.
  norm_counts <- counts(dds, normalized = TRUE)
  write.table(norm_counts, paste0(res_dir, "/DESeq2_LRT_normalized_counts.tsv"),
              quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
  print(head(res))
  sink()
}


make_coldata <- function(){
coldata <<- data.frame(factor(condition) )# build the condition data frame into a global variable

#cts <<- cts # these are global variables
#condition <<- condition
#batch <<- r_batch
#ref_group <<- ref_group

rownames(coldata) <<- colnames(cts)
colnames(coldata) <<-'condition'
# add a cell column
coldata['cell'] <<- colnames(cts)
if (batch[1] != 'No batch') {
	coldata['batch'] <<- batch
	}
coldata$condition <<- relevel(coldata$condition, ref = ref_group)
#return(coldata)
}


make_coldata2 <- function(){ # for rlog calculation
coldata <<- data.frame(factor(condition) )# build the condition data frame into a global variable
rownames(coldata) <<- colnames(cts)
colnames(coldata) <<-'condition'
}


calc_deseq <- function() {
try(dev.off())
res <- results(dds, independentFiltering = independentFiltering)

if (rld_calc){
	rld <<- rlog(dds, blind=FALSE)
	res_table <<- data.frame(assay(rld)) # these are global variables
	unshrunk_table <<- data.frame(assay(rld))
} else {

	res_table <<- data.frame(row.names = rownames(cts)) # these are global variables
	unshrunk_table <<- data.frame(row.names = rownames(cts))
}
row_name <<-rownames(res_table)

# Compute the pairwise combinations
comb <<- combn(x=levels(coldata[["condition"]]),m=2) # global variable
ncomb <<-  dim(comb)[2]

sink(paste0(res_dir,"/DESeq2_output.txt"))
		#	cat('Filtering Threshold: ')
		#	cat(attr(res,"filterThreshold"))
cat('\n')
cat('independentFiltering: ')
cat(independentFiltering)
cat('\n')


if (independentFiltering)
{
	cat('% of genes filtered out\nFiltering threshold for mean count:\n')
	print( metadata(res)$filterThreshold)
	cat('\n')

}

# apeglm case
if (type == 'apeglm') {
	combinations <- resultsNames(dds)
	combinations <- combinations[str_detect(combinations, 'condition')]
		for ( i in combinations) {
			comp_name <- sub('condition_','', i)
				cat(comp_name )
				cat('\n')

			if (deseq2) { # deseq2's original notation
				} else { # reversed, Homer-style
				first <- sub('_vs_', '', str_extract(comp_name, '.*_vs_')) # before '_vs_'
				second <- sub('_vs_', '', str_extract(comp_name, '_vs_.*')) # after '_vs_'
				comp_name <- paste(second, first, sep="_vs_")
				}
			cat(comp_name)
			res <- results(dds, name=i, alpha = results_alpha,independentFiltering = independentFiltering)
			print(summary(res))
			resLFC <- suppressMessages(lfcShrink(dds,coef=i, type="apeglm"))
			res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
			unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
			res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
			res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
			res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
			# Bug fix: apeglm's lfcShrink output has no 'stat' column
			# (apeglm does not recompute the Wald statistic). The Wald stat
			# is taken from res (results()'s raw output) and stored only in
			# unshrunk_table (matching the behavior of the non-apeglm branch).
			unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
			unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
			unshrunk_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
			png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
			plotMA(resLFC, ylim=c(-2,2))
			dev.off()

		}

	} else {
	for (i in c(1: ncomb)) {

			cat('---------------------------------\n')
			var1 <- comb[,i][2]
			var2 <- comb[,i][1]

			if ( ref_in & !( ref_group %in% c(var1, var2)) ) { # a reference is specified but not present in this pair
					next
				}

				if (deseq2) { # deseq2's original notation
					comp_name <- paste(var1, var2, sep="_vs_")
					} else { # reversed, Homer-style
					comp_name <- paste(var2, var1, sep="_vs_")
					}
				cat(comp_name )
				cat('\n')
				res <- results(dds, contrast=c("condition", var1, var2), alpha=results_alpha)
				print(summary(res))
				res <- results(dds, contrast=c("condition", var1, var2), independentFiltering = independentFiltering)
				# Using contrast= disables apeglm.
				# For a workaround see http://bioconductor.org/packages/devel/bioc/vignettes/DESeq2/inst/doc/DESeq2.html#extended-section-on-shrinkage-estimators
				#write.table(res,'rest.csv')

				# type=='None' skips lfcShrink (use raw MLE LFC)
				if (type == 'None') {
					resLFC <- res
				} else {
					resLFC <- suppressMessages(lfcShrink(dds, contrast=c("condition", var1, var2), res=res, type = type))
				}
				res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
				unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
				res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
				res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
				res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
				unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
				unshrunk_table[paste(comp_name, 'stat', sep='.')] <<- res['stat'][[1]]
				png(paste0(res_dir,'/MA.', comp_name,'.png'))
				plotMA(res, ylim=c(-2,2))
				dev.off()
				try(dev.off())
				png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
				plotMA(resLFC, ylim=c(-2,2))
				dev.off()
			}
}
sink()

meta <- metadata(res)
return_res <- Hmisc::llist(res_table, unshrunk_table, meta)
saveRDS(res_table, paste0(temp_dir, '/res_table.RDS'))
write.table(res_table, paste0(res_dir,"/DESeq2_res_LFC-shrunk.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
write.table(unshrunk_table, paste0(res_dir, "/DESeq2_res.tsv"),  quote=FALSE,  row.names = TRUE, col.names = NA, sep = '\t')
#return(return_res)
}


calc_sva_n <- function() {
suppressMessages(library(sva))
dat  <<- counts(dds, normalized = TRUE) # all assigned to global variables
idx  <<- rowMeans(dat) > 1
dat  <<- dat[idx, ]
mod  <<- model.matrix(~ condition, colData(dds))
mod0 <<- model.matrix(~   1, colData(dds))

svseq <- try(svaseq(dat, mod, mod0))

if (class(svseq) == "try-error") {
	cat("!!!!svseq error. nSV is set as 2.\n")
	svn <<- 2
} else {
svn <<- svseq$n.sv # number of SVA variables)} # global variable
}
return(svseq$n.sv)
}

calc_sva_n_both <- function() {
  suppressMessages(library(sva))
  
  # Reuse the data already prepared by calc_sva_n
  if (!exists("dat") || !exists("mod")) {
    # Run calc_sva_n if it has not been run yet
    calc_sva_n()
  }

  # BE method (use the existing result)
  n.sv.be <- svn

  # Recompute with the Leek method
  n.sv.leek <- NA
  tryCatch({
    # Use the Leek method via svaseq
    svseq_leek <- svaseq(dat, mod, mod0, n.sv = NULL, numSVmethod = "leek")
    n.sv.leek <- svseq_leek$n.sv
  }, error = function(e) {
    # Fall back to the num.sv function on error
    tryCatch({
      n.sv.leek <- num.sv(dat, mod, method = "leek")
    }, error = function(e2) {
      cat("Leek method failed:", e2$message, "\n")
      n.sv.leek <- NA
    })
  })

  # Save to global variables (for retrieval on the Python side)
  svn_be <<- n.sv.be
  svn_leek <<- n.sv.leek

  # Display the results
  cat("\n=== SV Estimation Results ===\n")
  cat("BE method (default):", n.sv.be, "\n")
  cat("Leek method:", ifelse(is.na(n.sv.leek), "Failed", n.sv.leek), "\n")

  if (!is.na(n.sv.leek) && n.sv.be > n.sv.leek * 2) {
    cat("\nWARNING: BE estimate is much higher than Leek estimate.\n")
    cat("Consider using a more conservative approach.\n")
  }

  # Return as a list
  return(list(be = n.sv.be, leek = n.sv.leek))
}

calc_svseq <- function() {
try(dev.off())
tryCatch({

pdf(paste0(res_dir,"/SVA_graph.pdf"))
sva_res_table <<- res_table
sva_unshrunk_table <<- unshrunk_table
#	comb <- combn(x=levels(coldata[["condition"]]),m=2) # make a global variable
#	ncomb <-  dim(comb)[2]
sink(paste0(res_dir,"/SVA_output.txt"))
# ---- loop starts here ----

if (sva_calc) {
 svn <<-2
 cat("Calc only 2 surrogate vaiables.")
 } # default caps at 2
cat('\n\n')

for (x in c(1:svn)) {

	svseq <- suppressMessages(try(svaseq(dat, mod, mod0, x)))
	# Only process when there is no error
	if (class(svseq) == "try-error") {
		cat('SVA error. Skip this step.\n')
		cat('SVA_n :')
		cat(x)
		cat('\n')
		try( dev.off() )
	} else {

	# Center (column mean 0): makes the covariate orthogonal to the intercept,
	# stabilizing GLM convergence (kept consistent across all latent-factor methods)
	svseq$sv <- sweep(as.matrix(svseq$sv), 2, colMeans(as.matrix(svseq$sv)))

	par(mfrow = c(2, 1), mar = c(3,5,3,1))
	for (j in colnames(coldata)) {
		for (i in 1:x) {
	  stripchart(svseq$sv[, i] ~ coldata[[j]], vertical = TRUE, main = paste(j, paste0("SV", i)))
	  abline(h = 0)
	 }}

	ddssva <- dds

	factors = c()
	for (i in 1:x){
		print(paste0('SV',as.character(i)))
		factors <- c(factors, paste0('SV',as.character(i)))
		ddssva[[paste0('SV',as.character(i))]] <-  svseq$sv[,i]
	}

	# Write out the latent factors (SV) for sharing (round-trip)
	sv_out <- as.data.frame(svseq$sv[, 1:x, drop=FALSE])
	colnames(sv_out) <- factors; rownames(sv_out) <- colnames(cts)
	write.table(sv_out, paste0(res_dir, "/SVA", as.character(x), "_covariates.tsv"),
	            sep='\t', quote=FALSE, col.names=NA)
	write.table(sv_out, paste0(res_dir, "/latent_covariates.tsv"),
	            sep='\t', quote=FALSE, col.names=NA)

	design(ddssva) <- as.formula(paste(paste("~", paste(factors, collapse=" + ")), "+ condition", collapse = ''))
	cat("design = ")
	cat(paste(paste("~", paste(factors, collapse=" + ")), "+ condition", collapse = ''))
	cat('\n')
	ddssva <- suppressMessages(DESeq(ddssva))

	png(paste0(res_dir,'/SV', as.character(x), '_DispersionEstimates.png'))
	plotDispEsts(ddssva)
	try(dev.off())

	# apeglm case
	if (type == 'apeglm') {
		combinations <- resultsNames(ddssva)
		combinations <- combinations[str_detect(combinations, 'condition')]
			for ( i in combinations) {
				comp_name <- sub('condition_','', i)

				if (deseq2) { # deseq2's original notation
					} else { # reversed, Homer-style
					first <- sub('_vs_', '', str_extract(comp_name, '.*_vs_')) # before '_vs_'
					second <- sub('_vs_', '', str_extract(comp_name, '_vs_.*')) # after '_vs_'
					comp_name <- paste(second, first, sep="_vs_")
					}
				comp_name <- paste(paste0('SVA', as.character(x)), comp_name, sep = '_')
				cat(comp_name)
				res <- results(ddssva, name=i, alpha = results_alpha, independentFiltering = independentFiltering)
				print(summary(res))
				resLFC <- suppressMessages(lfcShrink(ddssva,coef=i, type="apeglm"))
				sva_res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
				sva_unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
				sva_res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
				sva_res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
				sva_res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				sva_unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
				sva_unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
				sva_unshrunk_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				png(paste0(res_dir,'/MA.', comp_name,'.png'))
				plotMA(res, ylim=c(-2,2))
				png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
				plotMA(resLFC, ylim=c(-2,2))
				try(dev.off())
			}

	} else {

	# Display results for every condition pair
	for (i in c(1: ncomb)) {
			cat('---------------------------------\n')
			var1 <- comb[,i][2]
			var2 <- comb[,i][1]

				if (deseq2) { # deseq2's original notation
					comp_name <- paste(var1, var2, sep="_vs_")
					} else { # reversed, Homer-style
					comp_name <- paste(var2, var1, sep="_vs_")
					}
				comp_name <- paste(paste0('SVA', as.character(x)), comp_name, sep = '_')

				cat(comp_name)
				res <- results(ddssva, contrast=c("condition", var1, var2), alpha=results_alpha)

				cat(summary(res))
				res <- results(ddssva, contrast=c("condition", var1, var2), independentFiltering = independentFiltering)
				# write.table(res,paste0(comp_name,'.csv'))
				# Using contrast= disables apeglm.
				# For a workaround see http://bioconductor.org/packages/devel/bioc/vignettes/DESeq2/inst/doc/DESeq2.html#extended-section-on-shrinkage-estimators
				# type=='None' skips lfcShrink (use raw MLE LFC)
				if (type == 'None') {
					resLFC <- res
				} else {
					resLFC <- suppressMessages(lfcShrink(ddssva, contrast=c("condition", var1, var2), res=res, type = type))
				}
				sva_res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
				sva_unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
				sva_res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
				sva_res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
				sva_res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				sva_unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
				sva_unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
				sva_unshrunk_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				tryCatch({
				png(paste0(res_dir,'/MA.', comp_name,'.png'))
				plotMA(res, ylim=c(-2,2))

				png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
				plotMA(resLFC, ylim=c(-2,2))
				try(dev.off())
			}, error = function(e) {
				  print(paste("SVA MA plot error :  ", e))
				})


			}
	}
		if (x < svn) {
			cat('===============================================\n')
		}
}	}# end of loop
sink()
#SVA_return_res <- Hmisc::llist(sva_res_table, sva_unshrunk_table)
write.table(sva_res_table, paste0(res_dir,"/SVA_res_LFC-shrunk.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
write.table(sva_unshrunk_table, paste0(res_dir,"/SVA_res.tsv"),  quote=FALSE,  row.names = TRUE, col.names = NA, sep = '\t')
try(dev.off())

}, error = function(e) {
  print(paste("SVA calc error :  ", e))
})


}


# iSVA dimension estimation: returns the recommended ncomp via isva::EstDimRMT.
# Uses Random Matrix Theory (Plerou et al 1999 / Patterson et al 2006 PLoS
# Genet) eigenvalue-distribution analysis to separate noise components from
# significant ones. This is the standard estimator that DoISVA() calls
# internally when ncomp=NULL (Teschendorff 2011 Bioinformatics).
calc_isva_n <- function() {
  suppressMessages({library(isva); library(DESeq2)})
  # vst (iSVA requires Gaussian-like log-scale input)
  vsd <- tryCatch(vst(dds, blind=FALSE), error=function(e) {
    varianceStabilizingTransformation(dds, blind=FALSE)
  })
  log_mat <- assay(vsd)

  rmt <- tryCatch(EstDimRMT(log_mat, plot=FALSE), error=function(e) NULL)
  isva_dim_rmt <<- if (!is.null(rmt) && !is.null(rmt$dim)) as.integer(rmt$dim) else NA

  cat("\n=== iSVA Dimension Estimation ===\n")
  cat("RMT method (Random Matrix Theory):",
      ifelse(is.na(isva_dim_rmt), "Failed", isva_dim_rmt), "\n")
  return(isva_dim_rmt)
}


# iSVA (Teschendorff 2011 Bioinformatics): ICA-based latent factor.
# Mathematically distinct from SVA (orthogonal vs independent components).
# Gives better separation than SVA when confounding is complex, e.g. cell
# type mixtures / heterogeneous tissue. Input: vst(dds) log-scale matrix
# (DoISVA requires Gaussian-like input). Output: ISVA_res.tsv (as with
# calc_svseq, contrasts are computed at each step 1..N, holding
# ISVA1_X / ISVA2_X / ... ISVAn_X columns for every contrast)
calc_isvaseq <- function() {
  tryCatch({
    suppressMessages({library(isva); library(DESeq2)})
    sink(paste0(res_dir, "/ISVA_output.txt"))
    cat('--- iSVA (DoISVA, ICA-based) ---\n')

    n_isv_max <- if (exists("isva_ncomp")) as.integer(isva_ncomp) else 2L
    cat('Computing iSVA results for ncomp = 1 .. ', n_isv_max, '\n')

    # iSVA needs log-scale Gaussian-like input, so run vst (only once)
    vsd <- tryCatch(vst(dds, blind=FALSE), error=function(e) {
      cat('vst failed, falling back to varianceStabilizingTransformation:',
          conditionMessage(e), '\n')
      varianceStabilizingTransformation(dds, blind=FALSE)
    })
    log_mat <- assay(vsd)
    cat('log matrix dim:', dim(log_mat), '\n')

    # Initialize result tables once (same pattern as calc_svseq)
    isva_res_table <<- res_table
    isva_unshrunk_table <<- unshrunk_table

    # Loop: ncomp = 1, 2, ..., n_isv_max (parallels calc_svseq's 1..svn)
    for (x in 1:n_isv_max) {
      cat('\n--- iSVA step', x, 'of', n_isv_max, '(ncomp =', x, ') ---\n')

      isva_obj <- tryCatch(
        DoISVA(data.m=log_mat,
               pheno.v=as.factor(coldata$condition),
               cf.m=NULL, factor.log=FALSE,
               ncomp=x, icamethod="JADE"),
        error=function(e) {
          cat('DoISVA ERROR at ncomp =', x, ':', conditionMessage(e), '\n'); NULL
        }
      )
      if (is.null(isva_obj) || is.null(isva_obj$isv)) {
        cat('iSVA failed at ncomp =', x, '. Skipping this step.\n')
        next
      }
      isv_mat <- if (is.vector(isva_obj$isv)) matrix(isva_obj$isv, ncol=1) else isva_obj$isv
      # Center (column mean 0): DoISVA can return ISVs with mean != 0
      # (especially at ncomp=1); adding those directly to the design would
      # collinearize with the intercept and hurt GLM convergence. Centering
      # stabilizes this.
      isv_mat <- sweep(isv_mat, 2, colMeans(isv_mat))
      cat('Produced', ncol(isv_mat), 'ISVs at step', x, '\n')

      # Add the ISVs to the design and refit DESeq
      ddsisva <- dds
      factors <- character()
      for (i in seq_len(ncol(isv_mat))) {
        col_nm <- paste0('ISV', i)
        ddsisva[[col_nm]] <- isv_mat[, i]
        factors <- c(factors, col_nm)
      }
      # Write out the latent factors (ISV) for sharing (round-trip)
      isv_out <- as.data.frame(isv_mat)
      colnames(isv_out) <- factors; rownames(isv_out) <- colnames(cts)
      write.table(isv_out, paste0(res_dir, "/ISVA", as.character(x), "_covariates.tsv"),
                  sep='\t', quote=FALSE, col.names=NA)
      write.table(isv_out, paste0(res_dir, "/latent_covariates.tsv"),
                  sep='\t', quote=FALSE, col.names=NA)
      design(ddsisva) <- as.formula(
        paste("~", paste(c(factors, "condition"), collapse=" + ")))
      cat('design =', deparse(design(ddsisva)), '\n')
      ddsisva <- suppressMessages(DESeq(ddsisva))

      # Compute the contrast over every group pair (same logic as
      # calc_deseq / calc_svseq). Display summary(res) for each comparison
      # (the same independent-filtering summary as non-iSVA). apeglm does
      # not accept contrast= -> handled separately via coef= (reference vs
      # each group).
      if (type == 'apeglm') {
        rn <- resultsNames(ddsisva)
        rn <- rn[str_detect(rn, 'condition')]
        for (i in rn) {
          comp_name <- sub('condition_', '', i)
          if (!deseq2) {   # reversed, Homer-style
            first  <- sub('_vs_', '', str_extract(comp_name, '.*_vs_'))
            second <- sub('_vs_', '', str_extract(comp_name, '_vs_.*'))
            comp_name <- paste(second, first, sep='_vs_')
          }
          comp_name <- paste0('ISVA', x, '_', comp_name)
          cat(comp_name, '\n')
          res <- results(ddsisva, name=i, alpha=results_alpha,
                         independentFiltering=independentFiltering)
          summary(res)
          resLFC <- suppressMessages(lfcShrink(ddsisva, coef=i, type='apeglm'))
          isva_res_table[paste(comp_name, 'log2FC', sep='.')]     <<- resLFC[['log2FoldChange']]
          isva_unshrunk_table[paste(comp_name, 'log2FC', sep='.')] <<- res[['log2FoldChange']]
          isva_res_table[paste(comp_name, 'pvalue', sep='.')]      <<- resLFC[['pvalue']]
          isva_res_table[paste(comp_name, 'adj.pvalue', sep='.')]  <<- resLFC[['padj']]
          isva_res_table[paste(comp_name, 'stat', sep='.')]        <<- res[['stat']]
          isva_unshrunk_table[paste(comp_name, 'pvalue', sep='.')] <<- res[['pvalue']]
          isva_unshrunk_table[paste(comp_name, 'adj.pvalue', sep='.')] <<- res[['padj']]
          isva_unshrunk_table[paste(comp_name, 'stat', sep='.')]   <<- res[['stat']]
        }
      } else {
        for (j in c(1:ncomb)) {
          var1 <- comb[, j][2]; var2 <- comb[, j][1]
          if (deseq2) {
            comp_name <- paste(var1, var2, sep='_vs_')
          } else {
            comp_name <- paste(var2, var1, sep='_vs_')
          }
          comp_name <- paste0('ISVA', x, '_', comp_name)
          cat(comp_name, '\n')
          res <- results(ddsisva, contrast=c("condition", var1, var2),
                         alpha=results_alpha,
                         independentFiltering=independentFiltering)
          summary(res)
          if (type == 'None') {
            resLFC <- res
          } else {
            resLFC <- suppressMessages(lfcShrink(
              ddsisva, contrast=c("condition", var1, var2),
              res=res, type=type))
          }
          isva_res_table[paste(comp_name, 'log2FC', sep='.')]     <<- resLFC[['log2FoldChange']]
          isva_unshrunk_table[paste(comp_name, 'log2FC', sep='.')] <<- res[['log2FoldChange']]
          isva_res_table[paste(comp_name, 'pvalue', sep='.')]      <<- resLFC[['pvalue']]
          isva_res_table[paste(comp_name, 'adj.pvalue', sep='.')]  <<- resLFC[['padj']]
          isva_res_table[paste(comp_name, 'stat', sep='.')]        <<- res[['stat']]
          isva_unshrunk_table[paste(comp_name, 'pvalue', sep='.')] <<- res[['pvalue']]
          isva_unshrunk_table[paste(comp_name, 'adj.pvalue', sep='.')] <<- res[['padj']]
          isva_unshrunk_table[paste(comp_name, 'stat', sep='.')]   <<- res[['stat']]
        }
      }
    }

    write.table(isva_res_table, paste0(res_dir, "/ISVA_res.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    write.table(isva_unshrunk_table, paste0(res_dir, "/ISVA_unshrunk.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    cat('\niSVA: wrote ISVA_res.tsv and ISVA_unshrunk.tsv\n')
    sink()
  }, error = function(e) {
    try(sink())
    print(paste("iSVA calc error: ", e$message))
  })
}


# === Helpers for RUV-family methods (RUVs / RUVg / RUV-III) ============================
# Shared routine that refits DESeq2 with a W-matrix-augmented design and
# computes every contrast. Takes W_mat (n_sample x n_W) and method_prefix
# ("RUVS"/"RUVG"/"RUVIII"), writes two result tables (with/without
# lfcShrink) to file, and returns them invisibly.
.run_deseq_with_W <- function(W_mat, method_prefix, out_basename) {
  W_mat <- sweep(as.matrix(W_mat), 2, colMeans(as.matrix(W_mat)))  # center (column mean 0)
  n_W <- ncol(W_mat)
  cat(method_prefix, ': built design with', n_W, 'W factor(s)\n')
  cat('W column variance:\n'); print(apply(W_mat, 2, var))

  ddsW <- dds
  factors <- character()
  for (i in seq_len(n_W)) {
    col_nm <- paste0('W', i)
    ddsW[[col_nm]] <- W_mat[, i]
    factors <- c(factors, col_nm)
  }
  design(ddsW) <- as.formula(paste("~", paste(c(factors, "condition"), collapse=" + ")))
  cat('design =', deparse(design(ddsW)), '\n')
  ddsW <- suppressMessages(DESeq(ddsW))

  res_tbl <- res_table
  unshrunk_tbl <- unshrunk_table
  for (j in 1:ncomb) {
    var1 <- comb[, j][2]; var2 <- comb[, j][1]
    if (deseq2) {
      comp_name <- paste(var1, var2, sep='_vs_')
    } else {
      comp_name <- paste(var2, var1, sep='_vs_')
    }
    comp_name <- paste0(method_prefix, n_W, '_', comp_name)
    cat(comp_name, '\n')
    res <- results(ddsW, contrast=c("condition", var1, var2),
                   alpha=results_alpha,
                   independentFiltering=independentFiltering)
    if (type == 'None') {
      resLFC <- res
    } else {
      resLFC <- suppressMessages(lfcShrink(
        ddsW, contrast=c("condition", var1, var2), res=res, type=type))
    }
    res_tbl[paste(comp_name, 'log2FC', sep='.')]     <- resLFC[['log2FoldChange']]
    unshrunk_tbl[paste(comp_name, 'log2FC', sep='.')] <- res[['log2FoldChange']]
    res_tbl[paste(comp_name, 'pvalue', sep='.')]      <- resLFC[['pvalue']]
    res_tbl[paste(comp_name, 'adj.pvalue', sep='.')]  <- resLFC[['padj']]
    unshrunk_tbl[paste(comp_name, 'pvalue', sep='.')] <- res[['pvalue']]
    unshrunk_tbl[paste(comp_name, 'adj.pvalue', sep='.')] <- res[['padj']]
  }
  write.table(res_tbl, paste0(res_dir, "/", out_basename, "_res.tsv"),
              quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
  write.table(unshrunk_tbl, paste0(res_dir, "/", out_basename, "_unshrunk.tsv"),
              quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
  # Write out the latent factor W for sharing (round-trip: reused by
  # normalization / DESeq2-LRT)
  W_out <- as.data.frame(W_mat)
  colnames(W_out) <- paste0(method_prefix, seq_len(n_W))
  rownames(W_out) <- if (!is.null(rownames(W_mat))) rownames(W_mat) else colnames(cts)
  write.table(W_out, paste0(res_dir, "/", method_prefix, n_W, "_covariates.tsv"),
              sep='\t', quote=FALSE, col.names=NA)
  write.table(W_out, paste0(res_dir, "/latent_covariates.tsv"),
              sep='\t', quote=FALSE, col.names=NA)
  cat(method_prefix, ': wrote ', out_basename, '_res.tsv and ', out_basename,
      '_unshrunk.tsv\n', sep='')
  invisible(list(res=res_tbl, unshrunk=unshrunk_tbl))
}


# Control gene selection helper (shared by RUVg / RUV-III).
# source = "empirical"   -> the bottom N genes from an initial edgeR fit
#        = "ribosomal"   -> Rp[sl]\d (mouse) / RP[SL]\d (human)
#        = "housekeeping"-> representative HKGs from Eisenberg & Levanon 2013 (curated subset)
#        = "custom"      -> supplied from the ruvg_custom_genes global
.select_control_genes <- function(cts_matrix, coldata, source = "empirical",
                                    n_emp = 5000, species = "mouse") {
  if (source == "empirical") {
    suppressMessages(library(edgeR))
    dge_init <- DGEList(counts = cts_matrix)
    dge_init <- calcNormFactors(dge_init)
    design_init <- model.matrix(~ coldata$condition)
    dge_init <- estimateDisp(dge_init, design_init)
    fit_init <- glmQLFit(dge_init, design_init)
    # first non-intercept coef vs intercept (= reference vs first non-ref level)
    qlf_init <- glmQLFTest(fit_init, coef = 2)
    init_p <- qlf_init$table$PValue
    n_take <- min(n_emp, sum(!is.na(init_p)))
    bot_idx <- order(init_p, decreasing = TRUE, na.last = TRUE)[seq_len(n_take)]
    rownames(cts_matrix)[bot_idx]
  } else if (source == "ribosomal") {
    pattern <- if (tolower(species) == "human") "^RP[SL][0-9]" else "^Rp[sl][0-9]"
    grep(pattern, rownames(cts_matrix), value = TRUE)
  } else if (source == "housekeeping") {
    # Eisenberg & Levanon 2013 BMC Genomics, full 3804 HKG list
    # Loaded from data/housekeeping_eisenberg2013_human.txt
    hkg_file <- "data/housekeeping_eisenberg2013_human.txt"
    if (file.exists(hkg_file)) {
      hkg_human <- readLines(hkg_file)
    } else {
      cat("HKG file not found at", hkg_file, "— falling back to curated subset\n")
      hkg_human <- c("ACTB","GAPDH","HPRT1","TBP","PGK1","PPIA","SDHA","RPL13A",
                      "HMBS","B2M","TFRC","YWHAZ","UBC","POLR2A","EIF4G2")
    }
    # mouse: Title case (the Eisenberg list is human; mouse symbols use sentence case)
    hkg <- if (tolower(species) == "human") hkg_human
           else paste0(substring(hkg_human, 1, 1),
                        tolower(substring(hkg_human, 2)))
    intersect(hkg, rownames(cts_matrix))
  } else if (source == "custom") {
    if (exists("ruvg_custom_genes")) {
      intersect(ruvg_custom_genes, rownames(cts_matrix))
    } else {
      character(0)
    }
  } else {
    character(0)
  }
}


# RUVs for DESeq2 (Risso 2014 Nat Biotech): removes replicate-based unwanted
# variation. Unlike RUVg (control-gene-based, see calc_ruvg_deseq), it
# estimates the W factor from the within-Group replicate structure (no
# control genes needed). Adds W to the DESeq2 design and refits.
#
# scIdx_mode:
#   "all_groups"   (default, Risso 2014): lists every group as one row, each
#                  row being the replicate set of the same biological state.
#                  Pooling gives a stable W estimate, but can over-correct if
#                  the within-group variance of any group contains biological
#                  signal.
#   "control_only": only ref_group's samples go into one row, so only the
#                  ctrl-internal variance feeds W -> the biological treatment
#                  effect is preserved; conservative. Mentioned as a special
#                  case in Risso 2014 section 3.3.
# Input: raw counts (cts); output: RUVS_res.tsv
calc_ruvs_deseq <- function() {
  tryCatch({
    suppressMessages({library(RUVSeq); library(DESeq2)})
    sink(paste0(res_dir, "/RUVS_output.txt"))
    cat('--- RUVs (Risso 2014, replicate-based) ---\n')

    k_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    mode  <- if (exists("ruvs_scidx_mode")) ruvs_scidx_mode else "all_groups"
    cat('k max:', k_max, ' scIdx mode:', mode, '\n')

    cts_matrix <- round(as.matrix(cts))
    cond_factor <- as.factor(coldata$condition)
    unique_cond <- levels(cond_factor)
    cat('Group sizes:', paste(names(table(cond_factor)), '=', table(cond_factor),
                              collapse=', '), '\n')

    # scIdx: computed once (independent of k)
    if (mode == "control_only") {
      ref_use <- if (exists("ref_group")) ref_group else unique_cond[1]
      members <- which(cond_factor == ref_use)
      if (length(members) < 2) {
        cat('RUVs control_only: ref group "', ref_use,
            '" has <2 samples — skipping\n', sep='')
        sink(); return(invisible(NULL))
      }
      scIdx <- matrix(members, nrow = 1)
      cat('control_only: ref =', ref_use, ', n =', length(members), '\n')
    } else {
      max_reps <- max(table(cond_factor))
      if (max_reps < 2) {
        cat('RUVs all_groups requires replicates (>=2 per Group), skipping\n')
        sink(); return(invisible(NULL))
      }
      scIdx <- matrix(-1, nrow=length(unique_cond), ncol=max_reps)
      for (i in seq_along(unique_cond)) {
        mm <- which(cond_factor == unique_cond[i]); scIdx[i, seq_along(mm)] <- mm
      }
    }

    # Loop k = 1..k_max (calc_svseq pattern: save all per-step results)
    ruvs_res_table      <<- res_table
    ruvs_unshrunk_table <<- unshrunk_table
    for (x in 1:k_max) {
      cat('\n--- RUVs step', x, 'of', k_max, '---\n')
      ruv_out <- tryCatch(
        RUVs(cts_matrix, cIdx=rownames(cts_matrix),
             k=x, scIdx=scIdx, isLog=FALSE),
        error=function(e) { cat('RUVs ERROR at k=',x,':',e$message,'\n'); NULL })
      if (is.null(ruv_out) || is.null(ruv_out$W)) {
        cat('RUVs k=',x,': no W produced, skipping this step\n'); next
      }
      .append_deseq_results_with_W(ruv_out$W, "RUVS", x,
                                    "ruvs_res_table", "ruvs_unshrunk_table")
    }

    write.table(ruvs_res_table, paste0(res_dir, "/RUVS_res.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    write.table(ruvs_unshrunk_table, paste0(res_dir, "/RUVS_unshrunk.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    cat('RUVs: wrote RUVS_res.tsv / RUVS_unshrunk.tsv (k =', k_max, 'steps)\n')
    sink()
  }, error = function(e) {
    try(sink())
    print(paste("RUVs calc error: ", e$message))
  })
}


# Helper for the LOOP version: DESeq refit with x W factors + contrast loop,
# appending per-step columns to existing tables (passed by name as global).
# Used by calc_ruvs_deseq, calc_ruvg_deseq, calc_ruv3_deseq (LOOP-mode).
# Displays per-contrast summary(res) (same pattern as calc_svseq).
.append_deseq_results_with_W <- function(W_mat, method_prefix, step_x,
                                          res_tbl_name, unshrunk_tbl_name) {
  W_mat <- as.matrix(W_mat)
  # Center the latent factor (column mean 0) to avoid collinearity with the
  # intercept and stabilize GLM convergence (RUV's W is already close to
  # mean 0, but this keeps behavior consistent across all latent-factor
  # methods).
  W_mat <- sweep(W_mat, 2, colMeans(W_mat))
  cat('Step', step_x, ': adding', ncol(W_mat), 'W factor(s) to design\n')

  ddsW <- dds
  factors <- character()
  for (i in seq_len(ncol(W_mat))) {
    col_nm <- paste0('W', i)
    ddsW[[col_nm]] <- W_mat[, i]
    factors <- c(factors, col_nm)
  }
  design(ddsW) <- as.formula(paste("~", paste(c(factors, "condition"),
                                                collapse=" + ")))
  cat('design =', deparse(design(ddsW)), '\n')
  ddsW <- suppressMessages(DESeq(ddsW))

  res_tbl <- get(res_tbl_name, envir=globalenv())
  unshrunk_tbl <- get(unshrunk_tbl_name, envir=globalenv())

  # apeglm cannot use contrast= -> coef= based (reference vs each group). Otherwise use contrast=.
  if (type == 'apeglm') {
    rn <- resultsNames(ddsW)
    rn <- rn[str_detect(rn, 'condition')]
    for (i in rn) {
      comp_name <- sub('condition_', '', i)
      if (!deseq2) {   # reversed, Homer-style
        first  <- sub('_vs_', '', str_extract(comp_name, '.*_vs_'))
        second <- sub('_vs_', '', str_extract(comp_name, '_vs_.*'))
        comp_name <- paste(second, first, sep='_vs_')
      }
      comp_name <- paste0(method_prefix, step_x, '_', comp_name)
      cat('\n---------------------------------\n')
      cat(comp_name, '\n')
      res <- results(ddsW, name=i, alpha=results_alpha,
                     independentFiltering=independentFiltering)
      print(summary(res))
      resLFC <- suppressMessages(lfcShrink(ddsW, coef=i, type='apeglm'))
      res_tbl[paste(comp_name, 'log2FC', sep='.')]     <- resLFC[['log2FoldChange']]
      unshrunk_tbl[paste(comp_name, 'log2FC', sep='.')] <- res[['log2FoldChange']]
      res_tbl[paste(comp_name, 'pvalue', sep='.')]      <- resLFC[['pvalue']]
      res_tbl[paste(comp_name, 'adj.pvalue', sep='.')]  <- resLFC[['padj']]
      res_tbl[paste(comp_name, 'stat', sep='.')]        <- res[['stat']]
      unshrunk_tbl[paste(comp_name, 'pvalue', sep='.')] <- res[['pvalue']]
      unshrunk_tbl[paste(comp_name, 'adj.pvalue', sep='.')] <- res[['padj']]
      unshrunk_tbl[paste(comp_name, 'stat', sep='.')]   <- res[['stat']]
    }
  } else {
  for (j in 1:ncomb) {
    var1 <- comb[, j][2]; var2 <- comb[, j][1]
    if (deseq2) {
      comp_name <- paste(var1, var2, sep='_vs_')
    } else {
      comp_name <- paste(var2, var1, sep='_vs_')
    }
    comp_name <- paste0(method_prefix, step_x, '_', comp_name)
    cat('\n---------------------------------\n')
    cat(comp_name, '\n')
    res <- results(ddsW, contrast=c("condition", var1, var2),
                   alpha=results_alpha,
                   independentFiltering=independentFiltering)
    # Display the per-contrast DEG summary, same as SVA (calc_svseq)
    print(summary(res))
    if (type == 'None') {
      resLFC <- res
    } else {
      resLFC <- suppressMessages(lfcShrink(
        ddsW, contrast=c("condition", var1, var2), res=res, type=type))
    }
    res_tbl[paste(comp_name, 'log2FC', sep='.')]     <- resLFC[['log2FoldChange']]
    unshrunk_tbl[paste(comp_name, 'log2FC', sep='.')] <- res[['log2FoldChange']]
    res_tbl[paste(comp_name, 'pvalue', sep='.')]      <- resLFC[['pvalue']]
    res_tbl[paste(comp_name, 'adj.pvalue', sep='.')]  <- resLFC[['padj']]
    res_tbl[paste(comp_name, 'stat', sep='.')]        <- res[['stat']]
    unshrunk_tbl[paste(comp_name, 'pvalue', sep='.')] <- res[['pvalue']]
    unshrunk_tbl[paste(comp_name, 'adj.pvalue', sep='.')] <- res[['padj']]
    # Wald test statistic (unshrunk only, same as calc_deseq / calc_svseq).
    # lfcShrink's output has no stat column (apeglm drops it; it is
    # meaningless for ashr/normal), so the raw res stat is saved on the
    # unshrunk side.
    unshrunk_tbl[paste(comp_name, 'stat', sep='.')]   <- res[['stat']]
  }
  }
  # write back
  assign(res_tbl_name, res_tbl, envir=globalenv())
  assign(unshrunk_tbl_name, unshrunk_tbl, envir=globalenv())
  # Write out the latent factor W (already centered) for sharing (round-trip:
  # allows the same factor to be reused as a covariate by normalization /
  # DESeq2-LRT).
  W_out <- as.data.frame(W_mat)
  colnames(W_out) <- paste0(method_prefix, seq_len(ncol(W_mat)))
  rownames(W_out) <- if (!is.null(rownames(W_mat))) rownames(W_mat) else colnames(cts)
  write.table(W_out, paste0(res_dir, "/", method_prefix, ncol(W_mat), "_covariates.tsv"),
              sep='\t', quote=FALSE, col.names=NA)
  write.table(W_out, paste0(res_dir, "/latent_covariates.tsv"),
              sep='\t', quote=FALSE, col.names=NA)
  invisible(NULL)
}


# === RUVg for DESeq2 (Risso 2014 Nat Biotech) =============================
# Removes control-GENE-based unwanted variation. The given gene set is
# assumed to have constant expression across condition -> the variance of
# these genes is pushed into W.
# Sources (ruvg_ctl_source): empirical / ribosomal / housekeeping / custom
calc_ruvg_deseq <- function() {
  tryCatch({
    suppressMessages({library(RUVSeq); library(DESeq2)})
    sink(paste0(res_dir, "/RUVG_output.txt"))
    cat('--- RUVg (Risso 2014, control gene-based) ---\n')

    k_max   <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "empirical"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    cat('k max:', k_max, ' control source:', src, ' species:', species, '\n')

    cts_matrix <- round(as.matrix(cts))
    ctl_genes <- .select_control_genes(cts_matrix, coldata, source=src,
                                         species=species)
    cat('# control genes selected:', length(ctl_genes), '\n')
    n_min <- max(50, k_max * 5)  # a larger k requires more control genes
    if (length(ctl_genes) < n_min) {
      cat('RUVg ERROR: too few control genes (', length(ctl_genes),
          ' < ', n_min, '). Try empirical / different source.\n', sep='')
      sink(); return(invisible(NULL))
    }
    cat('First 5 control genes:', paste(head(ctl_genes, 5), collapse=', '), '\n')

    # Loop k = 1..k_max
    ruvg_res_table      <<- res_table
    ruvg_unshrunk_table <<- unshrunk_table
    for (x in 1:k_max) {
      cat('\n--- RUVg step', x, 'of', k_max, '---\n')
      ruv_out <- tryCatch(
        RUVg(cts_matrix, cIdx=ctl_genes, k=x, isLog=FALSE),
        error=function(e) { cat('RUVg ERROR at k=',x,':',e$message,'\n'); NULL })
      if (is.null(ruv_out) || is.null(ruv_out$W)) {
        cat('RUVg k=',x,': no W produced, skipping\n'); next
      }
      .append_deseq_results_with_W(ruv_out$W, "RUVG", x,
                                    "ruvg_res_table", "ruvg_unshrunk_table")
    }

    write.table(ruvg_res_table, paste0(res_dir, "/RUVG_res.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    write.table(ruvg_unshrunk_table, paste0(res_dir, "/RUVG_unshrunk.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    cat('RUVg: wrote RUVG_res.tsv / RUVG_unshrunk.tsv (k =', k_max, 'steps)\n')
    sink()
  }, error = function(e) {
    try(sink())
    print(paste("RUVg calc error: ", e$message))
  })
}


# === RUV-III for DESeq2 (Molania et al 2019 NAR) ==========================
# Uses both the replicate matrix M and control genes to estimate W as
# robustly as possible. ruv::RUVIII returns the adjusted matrix newY, so W
# is extracted as the top-k singular vectors of the SVD of Y - newY (as
# recommended in Molania 2019 Supplementary).
# Input: cts (count) + coldata (for estimating replicate structure) + ctl genes
calc_ruv3_deseq <- function() {
  tryCatch({
    suppressMessages({library(ruv); library(DESeq2); library(RUVSeq)})
    sink(paste0(res_dir, "/RUVIII_output.txt"))
    cat('--- RUV-III (Molania 2019, replicate + control gene) ---\n')

    k_max   <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "ribosomal"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    cat('k max:', k_max, ' control source:', src, ' species:', species, '\n')

    cts_matrix <- round(as.matrix(cts))
    ctl_genes <- .select_control_genes(cts_matrix, coldata, source=src,
                                         species=species)
    cat('# control genes selected:', length(ctl_genes), '\n')
    n_min <- max(50, k_max * 5)
    if (length(ctl_genes) < n_min) {
      cat('RUV-III ERROR: too few control genes (', length(ctl_genes),
          ' < ', n_min, '). Try a different source.\n', sep='')
      sink(); return(invisible(NULL))
    }

    vsd <- tryCatch(vst(dds, blind=FALSE), error=function(e) {
      varianceStabilizingTransformation(dds, blind=FALSE)
    })
    Y <- t(assay(vsd))
    ctl_log <- colnames(Y) %in% ctl_genes
    M <- model.matrix(~ 0 + factor(coldata$condition))
    colnames(M) <- levels(factor(coldata$condition))
    cat('Y dim:', dim(Y), '  ctl genes in Y:', sum(ctl_log),
        '  M dim:', dim(M), '\n')

    # Loop k = 1..k_max — run RUV-III's RUVIII() with a different k each time
    ruv3_res_table      <<- res_table
    ruv3_unshrunk_table <<- unshrunk_table
    for (x in 1:k_max) {
      cat('\n--- RUV-III step', x, 'of', k_max, '---\n')
      ruv3_obj <- tryCatch(
        ruv::RUVIII(Y=Y, M=M, ctl=ctl_log, k=x, return.info=TRUE),
        error=function(e) {
          cat('RUV-III ERROR at k=',x,':',e$message,'\n'); NULL })
      if (is.null(ruv3_obj) || is.null(ruv3_obj$newY)) {
        cat('RUV-III k=',x,': no newY, skipping\n'); next
      }
      removed <- Y - ruv3_obj$newY
      svd_obj <- svd(removed, nu = x, nv = 0)
      W_mat <- svd_obj$u %*% diag(svd_obj$d[seq_len(x)], nrow = x)
      colnames(W_mat) <- paste0("W", seq_len(x))
      rownames(W_mat) <- rownames(Y)
      .append_deseq_results_with_W(W_mat, "RUVIII", x,
                                    "ruv3_res_table", "ruv3_unshrunk_table")
    }

    write.table(ruv3_res_table, paste0(res_dir, "/RUVIII_res.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    write.table(ruv3_unshrunk_table, paste0(res_dir, "/RUVIII_unshrunk.tsv"),
                quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
    cat('RUV-III: wrote RUVIII_res.tsv / RUVIII_unshrunk.tsv (k =', k_max,
        'steps)\n')
    sink()
  }, error = function(e) {
    try(sink())
    print(paste("RUV-III calc error: ", e$message))
  })
}


calc_ruvseq <- function()
{
suppressMessages(library("RUVSeq"))

ruv_res_table <<- res_table
ruv_unshrunk_table <<- unshrunk_table
#ruv_res_table = return_res$res_table
#ruv_unshrunk_table = return_res$unshrunk_table

# Determine the non-significant genes
not.sig <- c()
counter <- 1
for (i in resultsNames(dds) ) {
	if (counter ==1){
		counter <- 2 # skip the first one
	} else {
		if (str_count(i, ref_group) > 0) { # for combinations that include ref_group
			res <- results(dds, name=i)
			NS <- rownames(res)[which(res$pvalue > RUV.alpha)]
			if (length(not.sig) == 0) {
				not.sig <- NS
				} else {
				not.sig <- intersect(not.sig, NS)
				}
		}
	}
	}
cat('-------------\n')
cat('The number of control genes for RUVg: ')
cat(length(not.sig))
cat('\n-------------\n')

# for a small sample size (n=6), use k=1
if (length(colnames(cts)) < 7) {
	RUV_n <- 1
} else { RUV_n <- 3}
pdf(paste0(res_dir,"/RUV_graph.pdf"))
sink(paste0(res_dir,'/RUVseq.txt'))
#comb <- combn(x=levels(coldata[["condition"]]),m=2)
#ncomb <-  dim(comb)[2]

for (x in c(1:RUV_n)) {
		set <- newSeqExpressionSet(counts(dds))
	idx  <- rowSums(counts(set) > 5) >= 2
	set  <- set[idx, ]
	set <- betweenLaneNormalization(set, which="upper")
	#not.sig <- rownames(res)[which(res$pvalue > .1)]
	empirical <- rownames(set)[ rownames(set) %in% not.sig ]
	set <- try(RUVg(set, empirical, k=x))
	# Only process when there is no error
	if (class(set) == "try-error") {
		cat('RUV error. Skip this step.\n')
		cat('RUV_n :')
		cat(x)
		cat('\n')
		try(dev.off())
	} else {
	pData(set)

	par(mfrow = c(2, 1), mar = c(3,5,3,1))
	for (j in colnames(coldata)) {
		for (i in 1:x) {
	  stripchart(pData(set)[, i] ~ coldata[[j]], vertical = TRUE, main = paste(j, paste0("RUV", i)))
	  abline(h = 0)
	 }}


	ddsruv <- dds
	ddsruv$W1 <- set$W_1

	if (x>1) {
		ddsruv$W2 <- set$W_2
	}
	if (x>2) {
		ddsruv$W3 <- set$W_3
	}

	factors = c()
	for (i in 1:x){
		factors <- c(factors, paste0('W',as.character(i)))
	}

	design(ddsruv) <- as.formula(paste(paste("~", paste(factors, collapse=" + ")), "+ condition", collapse = ''))
	cat("design = ")
	cat(paste(paste("~", paste(factors, collapse=" + ")), "+ condition", collapse = ''))
	cat('\n')

	ddsruv <- DESeq(ddsruv)

	png(paste0(res_dir,'/RUV', as.character(x), '_DispersionEstimates.png'))
	plotDispEsts(ddsruv)
	dev.off()

	resruv <- results(ddsruv, independentFiltering = independentFiltering)

	# apeglm case
	if (type == 'apeglm') {
		combinations <- resultsNames(ddsruv)
		combinations <- combinations[str_detect(combinations, 'condition')]
			for ( i in combinations) {
				comp_name <- sub('condition_','', i)

				if (deseq2) { # deseq2's original notation
					} else { # reversed, Homer-style
					first <- sub('_vs_', '', str_extract(comp_name, '.*_vs_')) # before '_vs_'
					second <- sub('_vs_', '', str_extract(comp_name, '_vs_.*')) # after '_vs_'
					comp_name <- paste(second, first, sep="_vs_")
					}
				comp_name <- paste(paste0('RUV', as.character(x)), comp_name, sep = '_')

				cat(comp_name)
				res <- results(ddsruv, name=i, alpha = results_alpha,independentFiltering = independentFiltering)
				print(summary(res))
				resLFC <- suppressMessages(lfcShrink(ddsruv,coef=i, type="apeglm"))
				res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
				unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
				res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
				res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
				res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
				unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
				unshrunk_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
				plotMA(resLFC, ylim=c(-2,2))
				dev.off()
			}

	} else {

	# Display results for every condition pair

	for (i in c(1: ncomb)) {

			cat('---------------------------------\n')
			var1 <- comb[,i][2]
			var2 <- comb[,i][1]

				if (deseq2) { # deseq2's original notation
					comp_name <- paste(var1, var2, sep="_vs_")
					} else { # reversed, Homer-style
					comp_name <- paste(var2, var1, sep="_vs_")
					}

				comp_name <- paste(paste0('RUV', as.character(x)), comp_name, sep = '_')

				cat(comp_name)
				res <- results(ddsruv, contrast=c("condition", var1, var2), alpha=results_alpha)
				print(summary(res))
				res <- results(ddsruv, contrast=c("condition", var1, var2), independentFiltering = independentFiltering)
				# Using contrast= disables apeglm.
				# For a workaround see http://bioconductor.org/packages/devel/bioc/vignettes/DESeq2/inst/doc/DESeq2.html#extended-section-on-shrinkage-estimators
				# type=='None' skips lfcShrink (use raw MLE LFC)
				if (type == 'None') {
					resLFC <- res
				} else {
					resLFC <- suppressMessages(lfcShrink(ddsruv, contrast=c("condition", var1, var2), res=res, type = type))
				}
				res_table[paste(comp_name, 'log2FC',sep='.')] <<- resLFC['log2FoldChange'][[1]]
				unshrunk_table[paste(comp_name, 'log2FC',sep='.')] <<- res['log2FoldChange'][[1]]
				res_table[paste(comp_name, 'pvalue',sep='.')] <<- resLFC['pvalue'][[1]]
				res_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- resLFC['padj'][[1]]
				res_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				unshrunk_table[paste(comp_name, 'pvalue',sep='.')] <<- res['pvalue'][[1]]
				unshrunk_table[paste(comp_name, 'adj.pvalue',sep='.')] <<- res['padj'][[1]]
				unshrunk_table[paste(comp_name, 'stat',sep='.')] <<- res['stat'][[1]]
				png(paste0(res_dir,'/MA.', comp_name,'.shrunken.png'))
				plotMA(resLFC, ylim=c(-2,2))
				dev.off()
				}
	}
			if (x < RUV_n) {
			cat('===============================================\n')
	}	}
} # end of loop

#RUV_return_res <- Hmisc::llist(ruv_res_table, ruv_unshrunk_table)
write.table(res_table, paste0(res_dir,"/RUV_res_LFC-shrunk.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
write.table(unshrunk_table, paste0(res_dir,"/RUV_res.tsv"),  quote=FALSE,  row.names = TRUE, col.names = NA, sep = '\t')

dev.off()
sink()
}




calc_rlog_no_group <- function() {
dds <<- DESeqDataSetFromMatrix(countData = round(cts),
							  colData = coldata,
							  design= ~condition) # global variable
rld <<- rlog(dds, blind=TRUE)
write.table(data.frame(assay(rld)), paste0(temp_dir, "/rld.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
}


calc_rlog <- function() {
dds <<- DESeqDataSetFromMatrix(countData = round(cts),
							  colData = coldata,
							  design= ~condition) # global variable
rld <<- rlog(dds, blind=FALSE)
write.table(data.frame(assay(rld)), paste0(temp_dir, "/rld.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
}


calc_vst_no_group <- function() {
dds <<- DESeqDataSetFromMatrix(countData = round(cts),
							  colData = coldata,
							  design= ~condition) # global variable
# vst() is a parametric fit and needs at least nsub (default 1000) rows
# with mean normalized count > 5. When there are too few rows (e.g. ChIP-seq
# peaks), fall back to DESeq2's recommended varianceStabilizingTransformation().
rld <<- tryCatch(
  vst(dds, blind=TRUE),
  error = function(e) {
    msg <- conditionMessage(e)
    if (grepl("nsub", msg, ignore.case=TRUE)) {
      message("vst() failed (nsub): falling back to varianceStabilizingTransformation().")
      varianceStabilizingTransformation(dds, blind=TRUE)
    } else {
      stop(e)
    }
  }
)
write.table(data.frame(assay(rld)), paste0(temp_dir, "/rld.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
}


calc_vst <- function() {
dds <<- DESeqDataSetFromMatrix(countData = round(cts),
							  colData = coldata,
							  design= ~condition) # global variable
# vst() is a parametric fit and needs at least nsub (default 1000) rows
# with mean normalized count > 5. When there are too few rows (e.g. ChIP-seq
# peaks), fall back to DESeq2's recommended varianceStabilizingTransformation().
rld <<- tryCatch(
  vst(dds, blind=FALSE),
  error = function(e) {
    msg <- conditionMessage(e)
    if (grepl("nsub", msg, ignore.case=TRUE)) {
      message("vst() failed (nsub): falling back to varianceStabilizingTransformation().")
      varianceStabilizingTransformation(dds, blind=FALSE)
    } else {
      stop(e)
    }
  }
)
write.table(data.frame(assay(rld)), paste0(temp_dir, "/rld.tsv"),  quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
}



calc_svseq_LRT <- function() {
sink()

# Code added at the start of the function
if (!dir.exists(res_dir)) {
  dir.create(res_dir, recursive = TRUE)
  cat("Created results directory:", res_dir, "\n")
}

sink(paste0(res_dir,'/SVA_output.txt'))
# Previously: every column was forced to factor() uniformly, but this also
# turned continuous poly-target variables (e.g. time) into factors, which
# made poly(factor) rank-deficient and caused every SV step to fail.
# As in calc_dds_LRT, use coerce_coldata_types to make continuous variables
# numeric and everything else factor.
if (!exists("continuous_vars")) continuous_vars <- character(0)
coldata <- coerce_coldata_types(coldata, continuous_vars)



  # Check if polynomial terms are requested
  if (exists("add_polynomial") && add_polynomial && exists("polynomial_variable")) {
    # Check which implementation is requested
    use_poly_func <- TRUE
    if (exists("use_poly_function")) {
      use_poly_func <- use_poly_function
    }
    
    if (use_poly_func) {
      cat("Polynomial analysis enabled using poly() function\n")
    } else {
      cat("Polynomial analysis enabled using I() function (explicit powers)\n")
    }
    
    cat("Time variable: ", polynomial_variable, "\n")
    cat("Polynomial degree: ", polynomial_degree, "\n")
    
    # Extra settings when using the poly() function
    raw_param <- ""
    if (use_poly_func && exists("use_raw") && use_raw) {
      cat("Using raw polynomials (raw=TRUE)\n")
      raw_param <- ", raw=TRUE"
    } else if (use_poly_func) {
      cat("Using orthogonal polynomials (raw=FALSE)\n")
    }
    
    # Check if the time variable exists in coldata
    if (polynomial_variable %in% colnames(coldata)) {
      # Convert time variable to numeric if it's not already
      if (!is.numeric(coldata[[polynomial_variable]])) {
        original_values <- coldata[[polynomial_variable]]
        # Try to extract numeric part
        numeric_values <- as.numeric(gsub("[^0-9.]", "", as.character(original_values)))
        
        # Check if conversion was successful
        if (any(is.na(numeric_values))) {
          warning("Cannot convert time variable to numeric. Using original values.")
        } else {
          # Store original values and set numeric values
          coldata[[paste0(polynomial_variable, "_original")]] <- original_values
          coldata[[polynomial_variable]] <- numeric_values
          cat("Converted", polynomial_variable, "to numeric:\n")
          for (i in 1:length(original_values)) {
            cat(paste0(original_values[i], " -> ", numeric_values[i], "\n"))
          }
        }
      }
    }



     # ----- fix the formula processing method -----
formula_str <- deparse(full_model)
cat("Original formula string: ", formula_str, "\n")

if (use_poly_func) {
  # Implementation using the poly() function
  if (polynomial_degree >= 2) {
    # Simpler approach than searching for the time variable:
    # just append the term at the end
    if (raw_param == "") {
      poly_term <- paste0(" + poly(", polynomial_variable, ", degree=", polynomial_degree, ")")
    } else {
      poly_term <- paste0(" + poly(", polynomial_variable, ", degree=", polynomial_degree, ", raw=TRUE)")
    }
    
    formula_str <- paste0(formula_str, poly_term)
    cat("Modified formula string with poly(): ", formula_str, "\n")
  }
} else {
  # Implementation using the I() function (explicit powers)
  if (polynomial_degree >= 2) {
    # Check whether the linear term is already present
    linear_pattern <- paste0("([^a-zA-Z0-9_]|^)", polynomial_variable, "([^a-zA-Z0-9_]|$)")
    if (!grepl(linear_pattern, formula_str)) {
      # Add it if the linear term is missing
      formula_str <- paste0(formula_str, " + ", polynomial_variable)
    }

    # Add the quadratic term
    quadratic_term <- paste0(" + I(", polynomial_variable, "^2)")
    formula_str <- paste0(formula_str, quadratic_term)

    if (polynomial_degree >= 3) {
      # Add the cubic term
      cubic_term <- paste0(" + I(", polynomial_variable, "^3)")
      formula_str <- paste0(formula_str, cubic_term)
    }

    cat("Modified formula string with I(): ", formula_str, "\n")
  }
}


# Print the formula string for debugging
cat("Final formula string: ", formula_str, "\n")

# Convert the string back to a formula
tryCatch({
  full_model <- as.formula(formula_str)
  cat("Successfully converted to formula\n")
}, error = function(e) {
  cat("Error converting string to formula: ", e$message, "\n")
  cat("Using original formula\n")
})
} # end of the polynomial branch

full_model <- as.formula(full_model)
reduced_model <- as.formula(reduced_model)
         cat('full model: ')
         print(full_model)
         cat('\nreduced_model: ')
         print(reduced_model)

cat('coldata\n')
print(coldata)
try(while (dev.cur() > 1) dev.off(), silent = TRUE)  # clean up any device left over from a previous failure
pdf(paste0(res_dir,"/SVA_graph.pdf"))
pdf_dev <- dev.cur()  # keep this PDF device number (so we don't close it by mistake)


if (sva_calc) {
 svn <<-2
 cat("Calc only 2 surrogate vaiables.")
 } # default caps at 2
cat('\n\n')
# ---- loop starts here ----
for (x in c(1:svn)) {

cat(paste0('=============================================SVA',str(x),'\n'))
	svseq <- suppressMessages(try(svaseq(dat, mod, mod0, x)))
	# Only process when there is no error
	if (class(svseq) == "try-error") {
		cat('SVA error. Skip this step.\n')
		cat('SVA_n :')
		cat(x)
		cat('\n')
		# The PDF is closed all at once at the end of the loop (closing it here would leave the device state inconsistent)
	} else {

	par(mfrow = c(2, 1), mar = c(3,5,3,1))
	for (j in colnames(coldata)) {
		for (i in 1:x) {
	  stripchart(svseq$sv[, i] ~ coldata[[j]], vertical = TRUE, main = paste(j, paste0("SV", i)))
	  abline(h = 0)
	 }}

	sva_coldata <- coldata

	# Center (column mean 0): makes the covariate orthogonal to the intercept,
	# stabilizing LRT/GLM convergence (kept consistent across all latent-factor methods)
	svseq$sv <- sweep(as.matrix(svseq$sv), 2, colMeans(as.matrix(svseq$sv)))

	factors = c()
	for (i in 1:x){
		print(paste0('SV',as.character(i)))
		factors <- c(factors, paste0('SV',as.character(i)))
		sva_coldata[[paste0('SV',as.character(i))]] <-  svseq$sv[,i]
	}

	# Write out the SV matrix (rows = samples, columns = SV1..SVx). Reusing the
	# same SV as a covariate for normalization etc. keeps the visualization
	# and the DE correction consistent (shared both ways).
	sv_export <- as.data.frame(svseq$sv[, 1:x, drop=FALSE])
	colnames(sv_export) <- factors
	rownames(sv_export) <- rownames(sva_coldata)
	write.table(sv_export, paste0(res_dir, "/SVA", as.character(x), "_covariates.tsv"),
	            sep='\t', quote=FALSE, col.names=NA)
	# Also write the largest-SV-count version to the shared representative file
	write.table(sv_export, paste0(res_dir, "/latent_covariates.tsv"),
	            sep='\t', quote=FALSE, col.names=NA)

	library(formula.tools)


	# Note: as.character(formula) returns c("~", "rhs"), which would make
	# paste0 vectorize and produce "~ + SV1 + SV2" (dropping the design
	# terms). Collapse deparse() into a single string for the whole formula
	# before appending the SV terms.
	full_str    <- paste(deparse(full_model),    collapse = " ")
	reduced_str <- paste(deparse(reduced_model), collapse = " ")
	sva_full_model    <- as.formula(paste0(full_str,    ' + ', paste(factors, collapse=" + ")))
	sva_reduced_model <- as.formula(paste0(reduced_str, ' + ', paste(factors, collapse=" + ")))
	cat('sva_full_model: \n')
	print(sva_full_model)
	cat('\nsva_reduced_model: \n')
	print(sva_reduced_model)


# If adding the SVs makes the design rank-deficient (not full rank) — e.g.
# time and group are confounded, or interaction + SV pushes the parameter
# count past the sample size — guard with tryCatch so the whole app doesn't
# crash; skip this SV count and move on.
tryCatch({
  dds <<- DESeqDataSetFromMatrix(countData = round(cts), # round() added because this otherwise errors
                                colData = sva_coldata,
                                design= sva_full_model)
  dds <<- DESeq(dds, test="LRT", reduced = sva_reduced_model )
  png(paste0(res_dir,'/SVA',as.character(x), '_DispersionEstimates.png'))
  plotDispEsts(dds)
  dev.off()
  res <- results(dds, independentFiltering = independentFiltering)
  cat('FDR<0.05: \n')
  print(	table(res$padj<0.05) )
  cat('\nResults:')
  df <- DataFrame(res@listData, row.names = row.names(cts))
  write.table(df, paste0(res_dir,"/SVA", as.character(x), "_DESeq2_LRT_res.tsv"),  quote=FALSE,  row.names = TRUE, col.names = NA, sep = '\t')
  write.table(df, paste0(res_dir,"/SVA_LRT_res.tsv"), quote=FALSE, row.names = TRUE, col.names = NA, sep = '\t')
  print(head(res))
}, error = function(e) {
  # Close only the devices opened during this iteration (e.g. png), not the PDF or the null device
  try(while (dev.cur() != pdf_dev && dev.cur() > 1) dev.off(), silent = TRUE)
  cat(paste0("!!! Model fit failed for SVA (n.sv=", x, "); skipping: ",
             conditionMessage(e), "\n"))
})

		if (x < svn) {
			cat('===============================================\n')
		}

}
}	# end of loop
sink()
try(while (dev.cur() > 1) dev.off(), silent = TRUE)  # safely close every open device
}


# === Run iSVA / RUVs / RUVg / RUV-III natively via DESeq2-LRT (full vs reduced) ===
# SVA is handled by calc_svseq_LRT. This function estimates the latent factor
# W for k=1..k_max according to latent_method_lrt, adds W as a covariate to
# both the full and reduced models, and runs the LRT (same loop structure as
# calc_svseq_LRT). Output: {PREFIX}{k}_DESeq2_LRT_res.tsv /
# {PREFIX}_LRT_res.tsv / {PREFIX}{k}_covariates.tsv / latent_covariates.tsv.
# The latent factor is centered (column mean 0) to avoid collinearity with the intercept.
calc_latent_LRT <- function() {
  method <- latent_method_lrt   # "isva" / "ruvs" / "ruvg" / "ruv3"
  prefix <- switch(method, isva="ISVA", ruvs="RUVS", ruvg="RUVG", ruv3="RUVIII")
  sink(paste0(res_dir, "/", prefix, "_LRT_output.txt"))
  cat('--- ', prefix, ' LRT (full vs reduced + latent factors) ---\n', sep='')

  if (is.character(full_model))    full_model    <- as.formula(full_model)
  if (is.character(reduced_model)) reduced_model <- as.formula(reduced_model)
  if (!exists("continuous_vars")) continuous_vars <- character(0)
  coldata <- coerce_coldata_types(coldata, continuous_vars)
  # Backfill the 'condition' column referenced by .select_control_genes(empirical)
  # and RUV (the LRT coldata is Group+metadata and has no 'condition' column).
  # Not used in the design.
  if (!("condition" %in% colnames(coldata)))
    coldata$condition <- factor(if (exists("condition")) condition else coldata[[1]])
  cts_matrix <- round(as.matrix(cts))

  # k_max + one-time, method-specific setup
  k_max <- 2L
  scIdx <- NULL; ctl_genes <- NULL; log_mat <- NULL; Yr <- NULL; Mr <- NULL; ctl_log <- NULL
  if (method == "isva") {
    suppressMessages({library(isva); library(DESeq2)})
    k_max <- if (exists("isva_ncomp")) as.integer(isva_ncomp) else 2L
    vsd <- tryCatch(vst(dds, blind=FALSE),
                    error=function(e) varianceStabilizingTransformation(dds, blind=FALSE))
    log_mat <- assay(vsd)
  } else if (method == "ruvs") {
    suppressMessages({library(RUVSeq); library(DESeq2)})
    k_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    cond_vec <- if (exists("condition")) condition else coldata[[1]]
    cond_factor <- as.factor(cond_vec)
    unique_cond <- levels(cond_factor)
    mode <- if (exists("ruvs_scidx_mode")) ruvs_scidx_mode else "all_groups"
    if (mode == "control_only") {
      ref_use <- if (exists("ref_group")) ref_group else unique_cond[1]
      members <- which(cond_factor == ref_use)
      if (length(members) < 2) { cat('RUVs control_only: ref <2 samples\n'); sink(); return(invisible(NULL)) }
      scIdx <- matrix(members, nrow=1)
    } else {
      max_reps <- max(table(cond_factor))
      if (max_reps < 2) { cat('RUVs needs replicates\n'); sink(); return(invisible(NULL)) }
      scIdx <- matrix(-1, nrow=length(unique_cond), ncol=max_reps)
      for (i in seq_along(unique_cond)) { mm <- which(cond_factor==unique_cond[i]); scIdx[i, seq_along(mm)] <- mm }
    }
  } else if (method == "ruvg") {
    suppressMessages({library(RUVSeq); library(DESeq2)})
    k_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "empirical"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes <- .select_control_genes(cts_matrix, coldata, source=src, species=species)
    if (length(ctl_genes) < max(50, k_max*5)) { cat('RUVg: too few control genes\n'); sink(); return(invisible(NULL)) }
  } else if (method == "ruv3") {
    suppressMessages({library(ruv); library(DESeq2); library(RUVSeq)})
    k_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "ribosomal"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes <- .select_control_genes(cts_matrix, coldata, source=src, species=species)
    if (length(ctl_genes) < max(50, k_max*5)) { cat('RUV-III: too few control genes\n'); sink(); return(invisible(NULL)) }
    vsd <- tryCatch(vst(dds, blind=FALSE),
                    error=function(e) varianceStabilizingTransformation(dds, blind=FALSE))
    Yr <- t(assay(vsd)); ctl_log <- colnames(Yr) %in% ctl_genes
    cond_vec3 <- if (exists("condition")) condition else coldata[[1]]
    Mr <- model.matrix(~ 0 + factor(cond_vec3)); colnames(Mr) <- levels(factor(cond_vec3))
  }

  estimate_W <- function(k) {
    if (method == "isva") {
      obj <- DoISVA(data.m=log_mat, pheno.v=as.factor(condition), cf.m=NULL,
                    factor.log=FALSE, ncomp=k, icamethod="JADE")
      W <- obj$isv; if (is.vector(W)) W <- matrix(W, ncol=1)
      W
    } else if (method == "ruvs") {
      RUVs(cts_matrix, cIdx=rownames(cts_matrix), k=k, scIdx=scIdx, isLog=FALSE)$W
    } else if (method == "ruvg") {
      RUVg(cts_matrix, cIdx=ctl_genes, k=k, isLog=FALSE)$W
    } else if (method == "ruv3") {
      obj <- ruv::RUVIII(Y=Yr, M=Mr, ctl=ctl_log, k=k, return.info=TRUE)
      removed <- Yr - obj$newY
      sv <- svd(removed, nu=k, nv=0)
      sv$u %*% diag(sv$d[seq_len(k)], nrow=k)
    }
  }

  produced_any <- FALSE
  for (x in 1:k_max) {
    cat('\n--- ', prefix, ' LRT step k=', x, ' ---\n', sep='')
    W <- tryCatch(estimate_W(x), error=function(e){ cat(prefix,' estimate ERROR k=',x,': ',conditionMessage(e),'\n'); NULL })
    if (is.null(W) || ncol(as.matrix(W)) < 1) next
    W <- as.matrix(W)
    W <- sweep(W, 2, colMeans(W))                 # center (orthogonal to the intercept)
    colnames(W) <- paste0("LF", seq_len(ncol(W)))  # design-safe name
    rownames(W) <- colnames(cts)
    lat_coldata <- coldata
    for (i in seq_len(ncol(W))) lat_coldata[[colnames(W)[i]]] <- W[, i]
    factors <- colnames(W)
    full_str    <- paste(deparse(full_model),    collapse=" ")
    reduced_str <- paste(deparse(reduced_model), collapse=" ")
    lat_full    <- as.formula(paste0(full_str,    " + ", paste(factors, collapse=" + ")))
    lat_reduced <- as.formula(paste0(reduced_str, " + ", paste(factors, collapse=" + ")))
    cat('full: ', deparse(lat_full), ' | reduced: ', deparse(lat_reduced), '\n')
    ok <- tryCatch({
      ddsL <- DESeqDataSetFromMatrix(countData=cts_matrix, colData=lat_coldata, design=lat_full)
      ddsL <- DESeq(ddsL, test="LRT", reduced=lat_reduced)
      res  <- results(ddsL, alpha=if (exists("results_alpha")) results_alpha else 0.1,
                      independentFiltering=independentFiltering)
      cat('FDR<0.05: '); print(table(res$padj < 0.05))
      dfr <- DataFrame(res@listData, row.names=row.names(cts))
      write.table(dfr, paste0(res_dir,"/",prefix, x, "_DESeq2_LRT_res.tsv"),
                  quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
      write.table(dfr, paste0(res_dir,"/",prefix, "_LRT_res.tsv"),
                  quote=FALSE, row.names=TRUE, col.names=NA, sep='\t')
      # Write out the latent factor (already centered) for sharing, tagged with the method name
      W_out <- as.data.frame(W); colnames(W_out) <- paste0(prefix, seq_len(ncol(W)))
      write.table(W_out, paste0(res_dir,"/",prefix, x, "_covariates.tsv"),
                  sep='\t', quote=FALSE, col.names=NA)
      write.table(W_out, paste0(res_dir,"/latent_covariates.tsv"),
                  sep='\t', quote=FALSE, col.names=NA)
      TRUE
    }, error=function(e){ cat('!!! ', prefix, ' LRT k=', x, ' fit failed: ', conditionMessage(e), '\n', sep=''); FALSE })
    if (isTRUE(ok)) produced_any <- TRUE
  }
  cat('\n', prefix, ' LRT done. produced_any=', produced_any, '\n', sep='')
  sink()
  invisible(produced_any)
}


#============== additional functions
# edgeR (quasi-likelihood) implementation.
# Used by the DE_count.py combined count-DE page. As in calc_limma, runs the
# ref_group vs each other group contrast and writes DESeq2-style columns
# (<comp>.log2FC / .pvalue / .adj.pvalue) to edger_res.tsv. Testing uses
# glmQLFTest (default) or glmTreat (minimum fold-change, when
# edger_use_treat=TRUE, lfc=edger_treat_lfc).
#
# Latent factor correction behavior (parallels calc_deseq + calc_svseq / calc_isvaseq):
#   - SVA (sva=TRUE):   loop x = 1..max_sv, calling svaseq(n.sv=x) each time,
#                       adding x SVs to the design matrix -> fit -> contrast -> SVA{x}_<comp>
#                       max_sv = 2 if sva_calc, else the auto count from svaseq(NULL)
#   - iSVA (isva=TRUE): loop x = 1..isva_ncomp with DoISVA(ncomp=x) -> ISVA{x}_<comp>
#   - RUVs (ruv=TRUE):  single-call (k=ruv_k_input) extracting W -> one fit
#                       -> RUVS{k}_<comp> (parallels DESeq2's calc_ruvs_deseq.
#                       Note: the old edgeR/limma RUVs had no prefix, but a
#                       prefix was added to match DESeq2 — a column-name
#                       compatibility breaking change)
#   - None:             single fit, no prefix
calc_edger <- function() {
  suppressMessages(library(edgeR))
  options(bitmapType = "cairo")
  sink(paste0(res_dir, "/edger_output.txt"))
  cat("Running edgeR (quasi-likelihood) analysis\n")

  cts_matrix <- round(as.matrix(cts))
  coldata$condition <- factor(coldata$condition)
  coldata$condition <- relevel(coldata$condition, ref = ref_group)

  if (batch[1] != 'No batch') {
    coldata$batch <- factor(coldata$batch)
    base_design <- model.matrix(~0 + condition + batch, data = coldata)
  } else {
    base_design <- model.matrix(~0 + condition, data = coldata)
  }
  colnames(base_design) <- gsub("^condition", "", colnames(base_design))
  cat("Base design columns:\n"); print(colnames(base_design))

  # ---- which latent method is active (mutually exclusive via the Python radio) ----
  use_sva  <- exists("sva")  && isTRUE(sva)
  use_isva <- exists("isva") && isTRUE(isva)
  use_ruv  <- exists("ruv")  && isTRUE(ruv)
  use_ruvg <- exists("ruvg") && isTRUE(ruvg)
  use_ruv3 <- exists("ruv3") && isTRUE(ruv3)

  # ---- unify every latent method into a 1..N loop (calc_svseq pattern) ----
  # SVA/iSVA: keep the existing logic
  # RUVs/RUVg/RUV-III: changed from a single call to a 1..k_input loop (this commit)
  mod0 <- NULL
  loop_max <- 1L
  prefix_fn <- function(x) ""
  scIdx_pre <- NULL   # RUVs scIdx (shared across the loop)
  ctl_genes_pre <- NULL  # RUVg/RUV-III control genes (shared across the loop)
  Y_pre <- NULL; M_pre <- NULL; ctl_log_pre <- NULL  # RUV-III's Y, M, ctl

  if (use_sva) {
    suppressMessages(library(sva))
    mod0 <- model.matrix(~ 1, data = coldata)
    if (exists("sva_calc") && isTRUE(sva_calc)) {
      loop_max <- 2L
      cat("SVA loop: sva_calc=TRUE → loop 1..2\n")
    } else {
      auto_obj <- tryCatch(
        svaseq(cts_matrix, base_design, mod0, n.sv = NULL),
        error = function(e) { cat("svaseq auto-detect failed:", e$message, "\n"); NULL })
      loop_max <- if (!is.null(auto_obj) && auto_obj$n.sv > 0) as.integer(auto_obj$n.sv) else 0L
      cat("SVA loop: auto n.sv =", loop_max, "\n")
      if (loop_max < 1) { use_sva <- FALSE; loop_max <- 1L }
    }
    if (use_sva) prefix_fn <- function(x) paste0("SVA", x, "_")
  } else if (use_isva) {
    suppressMessages(library(isva))
    loop_max <- if (exists("isva_ncomp")) as.integer(isva_ncomp) else 2L
    cat("iSVA loop: 1..", loop_max, "\n", sep = "")
    prefix_fn <- function(x) paste0("ISVA", x, "_")
  } else if (use_ruv) {
    suppressMessages(library(RUVSeq))
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    mode_ <- if (exists("ruvs_scidx_mode")) ruvs_scidx_mode else "all_groups"
    cond_factor <- as.factor(coldata$condition); unique_cond <- levels(cond_factor)
    if (mode_ == "control_only") {
      ref_use <- if (exists("ref_group")) ref_group else unique_cond[1]
      members <- which(cond_factor == ref_use)
      if (length(members) >= 2) {
        scIdx_pre <- matrix(members, nrow = 1)
        cat("RUVs loop: 1..", loop_max, " control_only (ref=", ref_use, ")\n", sep="")
      } else { use_ruv <- FALSE; loop_max <- 1L }
    } else {
      max_reps <- max(table(cond_factor))
      if (max_reps >= 2) {
        scIdx_pre <- matrix(-1, nrow = length(unique_cond), ncol = max_reps)
        for (i in seq_along(unique_cond)) {
          mm <- which(cond_factor == unique_cond[i]); scIdx_pre[i, seq_along(mm)] <- mm
        }
        cat("RUVs loop: 1..", loop_max, " all_groups\n", sep="")
      } else { use_ruv <- FALSE; loop_max <- 1L }
    }
    if (use_ruv) prefix_fn <- function(x) paste0("RUVS", x, "_")
  } else if (use_ruvg) {
    suppressMessages(library(RUVSeq))
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "empirical"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes_pre <- .select_control_genes(cts_matrix, coldata, source = src, species = species)
    n_min <- max(50, loop_max * 5)
    cat("RUVg: # control genes =", length(ctl_genes_pre), "\n")
    if (length(ctl_genes_pre) < n_min) {
      cat("RUVg: too few control genes (", length(ctl_genes_pre), "<", n_min, "), skipping\n")
      use_ruvg <- FALSE; loop_max <- 1L
    } else {
      cat("RUVg loop: 1..", loop_max, " source=", src, "\n", sep="")
      prefix_fn <- function(x) paste0("RUVG", x, "_")
    }
  } else if (use_ruv3) {
    suppressMessages({library(ruv); library(edgeR)})
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "ribosomal"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes_pre <- .select_control_genes(cts_matrix, coldata, source = src, species = species)
    n_min <- max(50, loop_max * 5)
    cat("RUV-III: # control genes =", length(ctl_genes_pre), "\n")
    if (length(ctl_genes_pre) < n_min) {
      cat("RUV-III: too few control genes (", length(ctl_genes_pre), "<", n_min, "), skipping\n")
      use_ruv3 <- FALSE; loop_max <- 1L
    } else {
      log_cpm <- edgeR::cpm(cts_matrix, log = TRUE)
      Y_pre <- t(log_cpm); ctl_log_pre <- colnames(Y_pre) %in% ctl_genes_pre
      M_pre <- model.matrix(~ 0 + factor(coldata$condition))
      colnames(M_pre) <- levels(factor(coldata$condition))
      cat("RUV-III loop: 1..", loop_max, " source=", src, "\n", sep="")
      prefix_fn <- function(x) paste0("RUVIII", x, "_")
    }
  }
  k_used <- loop_max  # for backward-compat (variable slated for removal)
  k_ruv_used <- 0L    # the old single-call W_cols path is disabled
  W_cols <- NULL      #   ditto

  # ---- Common contrast setup ----
  use_treat <- exists("edger_use_treat") && isTRUE(edger_use_treat)
  treat_lfc <- if (exists("edger_treat_lfc")) edger_treat_lfc else 0.585
  use_robust_qlf <- !exists("edger_robust") || isTRUE(edger_robust)
  ref_only <- exists("ref_in") && isTRUE(ref_in)
  comb <- combn(levels(coldata$condition), m = 2)
  cat("edgeR contrasts:", ncol(comb), "pair(s) total;",
      if (ref_only) paste0("ref=", ref_group, " only (pairs including ref)") else "all pairs", "\n")
  cat("glmQLFit robust =", use_robust_qlf, "\n")
  cat("Test:", if (use_treat) paste0("glmTreat (lfc=", treat_lfc, ")") else "glmQLFTest", "\n")

  all_results <- data.frame(row.names = rownames(cts))

  # ---- Outer loop: latent factor count 1..loop_max ----
  for (x in 1:loop_max) {
    cat("\n=== edgeR step", x, "of", loop_max, "===\n")

    design <- base_design
    if (use_sva) {
      sv_obj <- tryCatch(svaseq(cts_matrix, base_design, mod0, n.sv = x),
                          error = function(e) { cat("SVA step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(sv_obj) && sv_obj$n.sv > 0) {
        sv_cols <- sv_obj$sv
        if (is.null(dim(sv_cols))) sv_cols <- matrix(sv_cols, ncol = 1)
        colnames(sv_cols) <- paste0("SV", seq_len(ncol(sv_cols)))
        design <- cbind(design, sv_cols)
        cat("Step", x, ": added", ncol(sv_cols), "SV(s)\n")
      } else {
        cat("Step", x, ": SVA returned 0 SVs — skipping iteration\n")
        next
      }
    } else if (use_isva) {
      log_cpm <- edgeR::cpm(cts_matrix, log = TRUE)
      isva_obj <- tryCatch(
        DoISVA(data.m = log_cpm,
               pheno.v = as.factor(coldata$condition),
               cf.m = NULL, factor.log = FALSE,
               ncomp = x, icamethod = "JADE"),
        error = function(e) { cat("iSVA step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(isva_obj) && !is.null(isva_obj$isv)) {
        isv_cols <- if (is.vector(isva_obj$isv)) matrix(isva_obj$isv, ncol = 1) else isva_obj$isv
        colnames(isv_cols) <- paste0("ISV", seq_len(ncol(isv_cols)))
        design <- cbind(design, isv_cols)
        cat("Step", x, ": added", ncol(isv_cols), "ISV(s)\n")
      } else {
        cat("Step", x, ": iSVA returned NULL — skipping iteration\n")
        next
      }
    } else if (use_ruv) {
      ruv_out <- tryCatch(
        RUVs(cts_matrix, cIdx = rownames(cts_matrix),
             k = x, scIdx = scIdx_pre, isLog = FALSE),
        error = function(e) { cat("RUVs step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv_out) && !is.null(ruv_out$W)) {
        Wc <- ruv_out$W; colnames(Wc) <- paste0("W", seq_len(ncol(Wc)))
        design <- cbind(design, Wc)
        cat("Step", x, ": added", ncol(Wc), "RUVs W factor(s)\n")
      } else { cat("Step", x, ": RUVs failed — skipping\n"); next }
    } else if (use_ruvg) {
      ruv_out <- tryCatch(
        RUVg(cts_matrix, cIdx = ctl_genes_pre, k = x, isLog = FALSE),
        error = function(e) { cat("RUVg step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv_out) && !is.null(ruv_out$W)) {
        Wc <- ruv_out$W; colnames(Wc) <- paste0("W", seq_len(ncol(Wc)))
        design <- cbind(design, Wc)
        cat("Step", x, ": added", ncol(Wc), "RUVg W factor(s)\n")
      } else { cat("Step", x, ": RUVg failed — skipping\n"); next }
    } else if (use_ruv3) {
      ruv3_obj <- tryCatch(
        ruv::RUVIII(Y = Y_pre, M = M_pre, ctl = ctl_log_pre, k = x,
                     return.info = TRUE),
        error = function(e) { cat("RUV-III step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv3_obj) && !is.null(ruv3_obj$newY)) {
        removed <- Y_pre - ruv3_obj$newY
        svd_obj <- svd(removed, nu = x, nv = 0)
        Wc <- svd_obj$u %*% diag(svd_obj$d[seq_len(x)], nrow = x)
        colnames(Wc) <- paste0("W", seq_len(x)); rownames(Wc) <- rownames(Y_pre)
        design <- cbind(design, Wc)
        cat("Step", x, ": added", x, "RUV-III W factor(s) via SVD\n")
      } else { cat("Step", x, ": RUV-III failed — skipping\n"); next }
    }
    if (!is.null(W_cols)) {
      design <- cbind(design, W_cols)
    }
    cat("Design columns:", paste(colnames(design), collapse = ", "), "\n")

    # Fit
    y <- DGEList(counts = cts_matrix)
    y <- normLibSizes(y)                       # TMM normalization
    y <- estimateDisp(y, design, robust = TRUE)
    fit <- glmQLFit(y, design, robust = use_robust_qlf)

    # BCV plot only on step 1 (to avoid a file collision)
    if (x == 1) {
      png(paste0(res_dir, "/edger_BCV.png"), type = "cairo")
      tryCatch(plotBCV(y), error = function(e) cat("plotBCV error:", e$message, "\n"))
      dev.off()
    }

    pref <- prefix_fn(x)

    for (i in seq_len(ncol(comb))) {
      var1 <- comb[2, i]   # same as calc_deseq: contrast = var1 vs var2
      var2 <- comb[1, i]
      if (ref_only && !(ref_group %in% c(var1, var2))) next
      contrast_name <- paste0("`", var1, "` - `", var2, "`")
      if (deseq2) {
        comp_name <- paste(var1, var2, sep = "_vs_")
      } else {
        comp_name <- paste(var2, var1, sep = "_vs_")
      }
      pref_comp <- paste0(pref, comp_name)

      tryCatch({
        contrast.matrix <- makeContrasts(contrasts = contrast_name, levels = design)
        if (use_treat) {
          qlf <- glmTreat(fit, contrast = contrast.matrix, lfc = treat_lfc)
        } else {
          qlf <- glmQLFTest(fit, contrast = contrast.matrix)
        }
        tt <- topTags(qlf, n = Inf)$table

        m <- match(rownames(all_results), rownames(tt))
        all_results[paste(pref_comp, 'log2FC',     sep = '.')] <- tt$logFC[m]
        all_results[paste(pref_comp, 'pvalue',     sep = '.')] <- tt$PValue[m]
        all_results[paste(pref_comp, 'adj.pvalue', sep = '.')] <- tt$FDR[m]

        png(paste0(res_dir, "/MD_", pref_comp, ".png"), type = "cairo")
        tryCatch(plotMD(qlf), error = function(e) cat("plotMD error:", e$message, "\n"))
        dev.off()
      }, error = function(e) {
        cat("Error processing contrast", contrast_name, ":", e$message, "\n")
      })
    }
  }

  write.table(all_results, paste0(res_dir, "/edger_res.tsv"),
              sep = "\t", quote = FALSE, row.names = TRUE, col.names = NA)
  cat("edgeR analysis completed (latent method =",
      if (use_sva) "SVA" else if (use_isva) "iSVA"
      else if (use_ruv) "RUVs" else if (use_ruvg) "RUVg"
      else if (use_ruv3) "RUV-III" else "none",
      "; loop_max =", loop_max, ")\n")
  sink()
}


# limma eBayes implementation.
# Latent factor correction mirrors calc_edger's mechanism:
#   - SVA:   loop 1..max_sv (max_sv = 2 if sva_calc, else svaseq auto-detect)
#            add x SVs to the design matrix -> voom -> lmFit -> contrast -> SVA{x}_<comp>
#   - iSVA:  loop 1..isva_ncomp -> DoISVA(ncomp=x) -> ISVA{x}_<comp>
#   - RUVs:  single-call (k=ruv_k_input) -> RUVS{k}_<comp>
#            Note: the old limma RUVs had no prefix -> a prefix was added to
#            match DESeq2 (breaking change)
#   - None:  single fit, no prefix
# The latent method is used only for count data (limma_count=TRUE);
# logit/continuous data go straight to lmFit.
calc_limma <- function() {
  suppressMessages(library(limma))
  if (limma_count) {
    suppressMessages(library(edgeR))
  }

  sink(paste0(res_dir, "/limma_output.txt"))
  cat("Running limma eBayes analysis\n")

  cts_matrix <- as.matrix(cts)

  coldata$condition <- factor(coldata$condition)
  coldata$condition <- relevel(coldata$condition, ref = ref_group)

  if (batch[1] != 'No batch') {
    coldata$batch <- factor(coldata$batch)
    base_design <- model.matrix(~0 + condition + batch, data = coldata)
  } else {
    base_design <- model.matrix(~0 + condition, data = coldata)
  }
  colnames(base_design) <- gsub("^condition", "", colnames(base_design))
  cat("Base design columns:\n"); print(colnames(base_design))

  # ---- latent method (count data only) ----
  use_sva  <- limma_count && exists("sva")  && isTRUE(sva)
  use_isva <- limma_count && exists("isva") && isTRUE(isva)
  use_ruv  <- limma_count && exists("ruv")  && isTRUE(ruv)
  use_ruvg <- limma_count && exists("ruvg") && isTRUE(ruvg)
  use_ruv3 <- limma_count && exists("ruv3") && isTRUE(ruv3)

  # ---- unify every latent method into a 1..N loop (parallels calc_edger) ----
  cts_int <- round(as.matrix(cts_matrix))
  mod0 <- NULL
  loop_max <- 1L
  prefix_fn <- function(x) ""
  scIdx_pre <- NULL; ctl_genes_pre <- NULL
  Y_pre <- NULL; M_pre <- NULL; ctl_log_pre <- NULL

  if (use_sva) {
    suppressMessages(library(sva))
    mod0 <- model.matrix(~ 1, data = coldata)
    if (exists("sva_calc") && isTRUE(sva_calc)) {
      loop_max <- 2L
      cat("SVA loop: sva_calc=TRUE → loop 1..2 SV(s)\n")
    } else {
      auto_obj <- tryCatch(
        svaseq(cts_int, base_design, mod0, n.sv = NULL),
        error = function(e) { cat("svaseq auto-detect failed:", e$message, "\n"); NULL })
      loop_max <- if (!is.null(auto_obj) && auto_obj$n.sv > 0) as.integer(auto_obj$n.sv) else 0L
      cat("SVA loop: sva_calc=FALSE → svaseq auto-detected n.sv =", loop_max, "\n")
      if (loop_max < 1) {
        cat("SVA: 0 SVs available — falling back to base (no SVA).\n")
        use_sva <- FALSE; loop_max <- 1L
      }
    }
    if (use_sva) prefix_fn <- function(x) paste0("SVA", x, "_")
  } else if (use_isva) {
    suppressMessages(library(isva))
    loop_max <- if (exists("isva_ncomp")) as.integer(isva_ncomp) else 2L
    cat("iSVA loop: 1..", loop_max, " ISV(s)\n", sep = "")
    prefix_fn <- function(x) paste0("ISVA", x, "_")
  } else if (use_ruv) {
    suppressMessages(library(RUVSeq))
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    mode_ <- if (exists("ruvs_scidx_mode")) ruvs_scidx_mode else "all_groups"
    cond_factor <- as.factor(coldata$condition); unique_cond <- levels(cond_factor)
    if (mode_ == "control_only") {
      ref_use <- if (exists("ref_group")) ref_group else unique_cond[1]
      members <- which(cond_factor == ref_use)
      if (length(members) >= 2) {
        scIdx_pre <- matrix(members, nrow = 1)
        cat("RUVs loop: 1..", loop_max, " control_only (ref=", ref_use, ")\n", sep="")
      } else { use_ruv <- FALSE; loop_max <- 1L }
    } else {
      max_reps <- max(table(cond_factor))
      if (max_reps >= 2) {
        scIdx_pre <- matrix(-1, nrow = length(unique_cond), ncol = max_reps)
        for (i in seq_along(unique_cond)) {
          mm <- which(cond_factor == unique_cond[i]); scIdx_pre[i, seq_along(mm)] <- mm
        }
        cat("RUVs loop: 1..", loop_max, " all_groups\n", sep="")
      } else { use_ruv <- FALSE; loop_max <- 1L }
    }
    if (use_ruv) prefix_fn <- function(x) paste0("RUVS", x, "_")
  } else if (use_ruvg) {
    suppressMessages(library(RUVSeq))
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "empirical"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes_pre <- .select_control_genes(cts_int, coldata, source = src, species = species)
    n_min <- max(50, loop_max * 5)
    cat("RUVg: # control genes =", length(ctl_genes_pre), "\n")
    if (length(ctl_genes_pre) < n_min) {
      cat("RUVg: too few control genes (", length(ctl_genes_pre), "<", n_min, "), skipping\n")
      use_ruvg <- FALSE; loop_max <- 1L
    } else {
      cat("RUVg loop: 1..", loop_max, " source=", src, "\n", sep="")
      prefix_fn <- function(x) paste0("RUVG", x, "_")
    }
  } else if (use_ruv3) {
    suppressMessages({library(ruv); library(edgeR)})
    loop_max <- if (exists("ruv_k_input")) as.integer(ruv_k_input) else 2L
    src     <- if (exists("ruvg_ctl_source")) ruvg_ctl_source else "ribosomal"
    species <- if (exists("ruvg_species")) ruvg_species else "mouse"
    ctl_genes_pre <- .select_control_genes(cts_int, coldata, source = src, species = species)
    n_min <- max(50, loop_max * 5)
    cat("RUV-III: # control genes =", length(ctl_genes_pre), "\n")
    if (length(ctl_genes_pre) < n_min) {
      cat("RUV-III: too few control genes (", length(ctl_genes_pre), "<", n_min, "), skipping\n")
      use_ruv3 <- FALSE; loop_max <- 1L
    } else {
      log_cpm <- edgeR::cpm(cts_int, log = TRUE)
      Y_pre <- t(log_cpm); ctl_log_pre <- colnames(Y_pre) %in% ctl_genes_pre
      M_pre <- model.matrix(~ 0 + factor(coldata$condition))
      colnames(M_pre) <- levels(factor(coldata$condition))
      cat("RUV-III loop: 1..", loop_max, " source=", src, "\n", sep="")
      prefix_fn <- function(x) paste0("RUVIII", x, "_")
    }
  }
  k_ruv_used <- 0L; W_cols <- NULL  # the old single-call W_cols path is disabled

  # ---- limma fit option (Phase 3b) ----
  voom_variant <- if (exists("limma_voom_variant")) limma_voom_variant else "voom"
  sample_weights <- exists("limma_voom_sample_weights") && isTRUE(limma_voom_sample_weights)
  use_treat <- exists("limma_use_treat") && isTRUE(limma_use_treat)
  treat_lfc <- if (exists("limma_treat_lfc")) limma_treat_lfc else log2(1.2)

  ref_only <- exists("ref_in") && isTRUE(ref_in)
  comb <- combn(levels(coldata$condition), m = 2)
  cat("limma contrasts:", ncol(comb), "pair(s) total;",
      if (ref_only) paste0("ref=", ref_group, " only (pairs including ref)") else "all pairs", "\n")
  cat("voom variant:", voom_variant,
      if (voom_variant == "voomLmFit") paste0("  sample.weights=", sample_weights) else "",
      "\n")
  cat("Test:", if (use_treat) paste0("TREAT (lfc=", treat_lfc, ")") else "eBayes", "\n")

  all_results <- data.frame(row.names = rownames(cts))

  # ---- Outer loop: latent factor count 1..loop_max ----
  for (x in 1:loop_max) {
    cat("\n=== limma step", x, "of", loop_max, "===\n")

    design <- base_design
    if (use_sva) {
      sv_obj <- tryCatch(
        svaseq(round(as.matrix(cts_matrix)), base_design, mod0, n.sv = x),
        error = function(e) { cat("SVA step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(sv_obj) && sv_obj$n.sv > 0) {
        sv_cols <- sv_obj$sv
        if (is.null(dim(sv_cols))) sv_cols <- matrix(sv_cols, ncol = 1)
        colnames(sv_cols) <- paste0("SV", seq_len(ncol(sv_cols)))
        design <- cbind(design, sv_cols)
        cat("Step", x, ": added", ncol(sv_cols), "SV(s)\n")
      } else {
        cat("Step", x, ": SVA returned 0 SVs — skipping iteration\n")
        next
      }
    } else if (use_isva) {
      log_cpm <- edgeR::cpm(round(as.matrix(cts_matrix)), log = TRUE)
      isva_obj <- tryCatch(
        DoISVA(data.m = log_cpm,
               pheno.v = as.factor(coldata$condition),
               cf.m = NULL, factor.log = FALSE,
               ncomp = x, icamethod = "JADE"),
        error = function(e) { cat("iSVA step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(isva_obj) && !is.null(isva_obj$isv)) {
        isv_cols <- if (is.vector(isva_obj$isv)) matrix(isva_obj$isv, ncol = 1) else isva_obj$isv
        colnames(isv_cols) <- paste0("ISV", seq_len(ncol(isv_cols)))
        design <- cbind(design, isv_cols)
        cat("Step", x, ": added", ncol(isv_cols), "ISV(s)\n")
      } else {
        cat("Step", x, ": iSVA returned NULL — skipping iteration\n")
        next
      }
    } else if (use_ruv) {
      ruv_out <- tryCatch(
        RUVs(cts_int, cIdx = rownames(cts_int),
             k = x, scIdx = scIdx_pre, isLog = FALSE),
        error = function(e) { cat("RUVs step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv_out) && !is.null(ruv_out$W)) {
        Wc <- ruv_out$W; colnames(Wc) <- paste0("W", seq_len(ncol(Wc)))
        design <- cbind(design, Wc)
        cat("Step", x, ": added", ncol(Wc), "RUVs W factor(s)\n")
      } else { cat("Step", x, ": RUVs failed — skipping\n"); next }
    } else if (use_ruvg) {
      ruv_out <- tryCatch(
        RUVg(cts_int, cIdx = ctl_genes_pre, k = x, isLog = FALSE),
        error = function(e) { cat("RUVg step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv_out) && !is.null(ruv_out$W)) {
        Wc <- ruv_out$W; colnames(Wc) <- paste0("W", seq_len(ncol(Wc)))
        design <- cbind(design, Wc)
        cat("Step", x, ": added", ncol(Wc), "RUVg W factor(s)\n")
      } else { cat("Step", x, ": RUVg failed — skipping\n"); next }
    } else if (use_ruv3) {
      ruv3_obj <- tryCatch(
        ruv::RUVIII(Y = Y_pre, M = M_pre, ctl = ctl_log_pre, k = x,
                     return.info = TRUE),
        error = function(e) { cat("RUV-III step", x, "failed:", e$message, "\n"); NULL })
      if (!is.null(ruv3_obj) && !is.null(ruv3_obj$newY)) {
        removed <- Y_pre - ruv3_obj$newY
        svd_obj <- svd(removed, nu = x, nv = 0)
        Wc <- svd_obj$u %*% diag(svd_obj$d[seq_len(x)], nrow = x)
        colnames(Wc) <- paste0("W", seq_len(x)); rownames(Wc) <- rownames(Y_pre)
        design <- cbind(design, Wc)
        cat("Step", x, ": added", x, "RUV-III W factor(s) via SVD\n")
      } else { cat("Step", x, ": RUV-III failed — skipping\n"); next }
    }
    if (!is.null(W_cols)) {
      design <- cbind(design, W_cols)
    }
    cat("Design columns:", paste(colnames(design), collapse = ", "), "\n")

    # ---- fit according to data type (count = voom path, else = lmFit directly) ----
    if (limma_count) {
      dge <- DGEList(counts = cts_matrix)
      dge <- calcNormFactors(dge)

      # voom plot only on step 1 (to avoid a file collision)
      do_plot <- (x == 1)
      fit <- tryCatch({
        if (voom_variant == "voomLmFit") {
          if (do_plot) {
            png(paste0(res_dir, "/voom_plot.png"))
            f <- edgeR::voomLmFit(dge, design,
                                  sample.weights = sample_weights, plot = TRUE)
            dev.off()
          } else {
            f <- edgeR::voomLmFit(dge, design,
                                  sample.weights = sample_weights, plot = FALSE)
          }
          f
        } else if (voom_variant == "voomWithQualityWeights") {
          if (do_plot) {
            png(paste0(res_dir, "/voom_plot.png"))
            v <- voomWithQualityWeights(dge, design, plot = TRUE)
            dev.off()
          } else {
            v <- voomWithQualityWeights(dge, design, plot = FALSE)
          }
          lmFit(v, design)
        } else {
          if (do_plot) {
            png(paste0(res_dir, "/voom_plot.png"))
            v <- voom(dge, design, plot = TRUE)
            dev.off()
          } else {
            v <- voom(dge, design, plot = FALSE)
          }
          lmFit(v, design)
        }
      }, error = function(e) {
        cat("Error in voom step (", voom_variant, "):", e$message,
            "\nFalling back to log2(counts+0.5) + lmFit\n")
        v <- log2(dge$counts + 0.5)
        lmFit(v, design)
      })
    } else if (apply_logit) {
      eps <- 1e-6
      cts_logit <- pmax(pmin(cts_matrix, 1 - eps), eps)
      cts_logit <- log(cts_logit / (1 - cts_logit))
      fit <- lmFit(cts_logit, design)
    } else {
      fit <- lmFit(cts_matrix, design)
    }

    # Run eBayes up front only on the standard path (skipped on the TREAT path)
    if (!use_treat) {
      fit <- eBayes(fit, trend = limma_trend, robust = limma_robust)
    }

    pref <- prefix_fn(x)

    for (i in seq_len(ncol(comb))) {
      var1 <- comb[2, i]
      var2 <- comb[1, i]
      if (ref_only && !(ref_group %in% c(var1, var2))) next
      contrast_name <- paste0("`", var1, "` - `", var2, "`")
      if (deseq2) {
        comp_name <- paste(var1, var2, sep = "_vs_")
      } else {
        comp_name <- paste(var2, var1, sep = "_vs_")
      }
      pref_comp <- paste0(pref, comp_name)

      tryCatch({
        contrast.matrix <- makeContrasts(contrasts = contrast_name, levels = design)
        fit2 <- contrasts.fit(fit, contrast.matrix)
        if (use_treat) {
          fit2 <- treat(fit2, lfc = treat_lfc,
                        trend = limma_trend, robust = limma_robust)
          top_table <- topTreat(fit2, number = Inf)
        } else {
          fit2 <- eBayes(fit2, trend = limma_trend, robust = limma_robust)
          top_table <- topTable(fit2, number = Inf)
        }

        m <- match(rownames(all_results), rownames(top_table))
        all_results[paste(pref_comp, 'log2FC',     sep = '.')] <- top_table$logFC[m]
        all_results[paste(pref_comp, 'pvalue',     sep = '.')] <- top_table$P.Value[m]
        all_results[paste(pref_comp, 'adj.pvalue', sep = '.')] <- top_table$adj.P.Val[m]

        png(paste0(res_dir, "/MA_", pref_comp, ".png"))
        limma::plotMA(fit2, main = pref_comp)
        dev.off()
      }, error = function(e) {
        cat("Error processing contrast", contrast_name, ":", e$message, "\n")
      })
    }
  }

  write.table(all_results, paste0(res_dir, "/limma_res.tsv"),
              sep = "\t", quote = FALSE, row.names = TRUE, col.names = NA)
  cat("limma eBayes analysis completed (latent method =",
      if (use_sva) "SVA" else if (use_isva) "iSVA"
      else if (use_ruv) "RUVs" else if (use_ruvg) "RUVg"
      else if (use_ruv3) "RUV-III" else "none",
      "; loop_max =", loop_max, ")\n")
  sink()
}

# limma eBayes with SVA
calc_limma_sva <- function() {
  suppressMessages(library(limma))
  suppressMessages(library(sva))

  if (limma_count) {
    suppressMessages(library(edgeR))
  }

  sink(paste0(res_dir, "/limma_sva_output.txt"))
  cat("Running limma eBayes analysis with SVA\n")
  cat("Number of surrogate variables:", sva_n_sv, "\n\n")

  # Prepare the data and the experimental design
  cts_matrix <- as.matrix(cts)

  # Set condition as a factor
  coldata$condition <- factor(coldata$condition)
  coldata$condition <- relevel(coldata$condition, ref = ref_group)

  # Build the full-model and null-model design matrices
  if (batch[1] != 'No batch') {
    coldata$batch <- factor(coldata$batch)
    mod <- model.matrix(~0 + condition + batch, data=coldata)
    mod0 <- model.matrix(~0 + batch, data=coldata)
  } else {
    mod <- model.matrix(~0 + condition, data=coldata)
    mod0 <- model.matrix(~1, data=coldata)
  }

  cat("Original design matrix column names:\n")
  print(colnames(mod))

  # Prepare the SVA input data appropriate to the data type
  if (limma_count) {
    # For RNA-seq counts, use log2CPM
    dge <- DGEList(counts = cts_matrix)
    dge <- calcNormFactors(dge)
    logCPM <- cpm(dge, log=TRUE, prior.count=0.5)
    sva_data <- logCPM
    cat("Using log2CPM for SVA estimation\n")
  } else if (apply_logit) {
    # Logit-transformed data
    eps <- 1e-6
    cts_matrix_sva <- pmax(pmin(cts_matrix, 1-eps), eps)
    sva_data <- log(cts_matrix_sva/(1-cts_matrix_sva))
    cat("Using logit-transformed data for SVA estimation\n")
  } else {
    # Regular data
    sva_data <- cts_matrix
    cat("Using raw data for SVA estimation\n")
  }

  # Estimate the surrogate variables via SVA
  cat("\n=== SVA estimation ===\n")

  # Filter out low-expression genes (for RNA-seq)
  if (limma_count) {
    idx <- rowMeans(sva_data) > 1
    sva_data_filtered <- sva_data[idx, ]
    cat("Filtered", sum(!idx), "low-expression genes for SVA\n")
  } else {
    sva_data_filtered <- sva_data
  }

  # Run SVA
  svobj <- tryCatch({
    if (limma_count) {
      svaseq(sva_data_filtered, mod, mod0, n.sv=sva_n_sv)
    } else {
      sva(sva_data_filtered, mod, mod0, n.sv=sva_n_sv)
    }
  }, error = function(e) {
    cat("SVA estimation failed:", e$message, "\n")
    cat("Continuing without SVA\n")
    return(NULL)
  })

  if (!is.null(svobj)) {
    cat("Successfully estimated", ncol(svobj$sv), "surrogate variables\n\n")

    # Visualize the SVs
    png(paste0(res_dir, "/sva_plots.png"), width=1200, height=600)
    par(mfrow=c(1, min(ncol(svobj$sv), 3)))
    for (i in 1:min(ncol(svobj$sv), 3)) {
      plot(svobj$sv[,i], pch=19, col=as.numeric(coldata$condition),
           main=paste("SV", i),
           xlab="Sample", ylab="Surrogate Variable Value")
      legend("topright", legend=levels(coldata$condition),
             col=1:nlevels(coldata$condition), pch=19, cex=0.8)
    }
    dev.off()

    # Add the SVs to the design matrix
    design <- cbind(mod, svobj$sv)
    sv_names <- paste0("SV", 1:ncol(svobj$sv))
    colnames(design) <- c(colnames(mod), sv_names)
    colnames(design) <- gsub("^condition", "", colnames(design))

    cat("Design matrix with SVs column names:\n")
    print(colnames(design))
  } else {
    # If SVA failed, use the original design
    design <- mod
    colnames(design) <- gsub("^condition", "", colnames(design))
    cat("Using original design without SVs\n")
  }

  # Run the limma analysis (same flow as calc_limma())
  if (limma_count) {
    # RNA-seq counts
    dge <- DGEList(counts = cts_matrix)
    dge <- calcNormFactors(dge)

    tryCatch({
      png(paste0(res_dir, "/voom_plot_sva.png"))
      v <- voom(dge, design, plot=TRUE)
      dev.off()
      fit <- lmFit(v, design)
    }, error = function(e) {
      cat("Error in voom:", e$message, "\n")
      cat("Using log2 counts instead\n")
      v <- log2(dge$counts + 0.5)
      fit <- lmFit(v, design)
    })
  } else if (apply_logit) {
    # Logit transform
    eps <- 1e-6
    cts_matrix <- pmax(pmin(cts_matrix, 1-eps), eps)
    cts_matrix <- log(cts_matrix/(1-cts_matrix))
    fit <- lmFit(cts_matrix, design)
  } else {
    # Regular data
    fit <- lmFit(cts_matrix, design)
  }

  # Apply eBayes
  fit <- eBayes(fit, trend=limma_trend, robust=limma_robust)

  # Initialize the results table
  all_results <- data.frame(row.names = rownames(cts))

  # Build the contrast matrix and run the comparisons
  # Create contrasts using only the group columns, excluding the SV columns
  groups <- levels(coldata$condition)
  cat("\nCreating contrasts for groups:", paste(groups, collapse=", "), "\n")

  # Compare each non-reference group against the reference group
  for (group in groups) {
    if (group != ref_group) {
      # Build the contrast
      contrast_name <- paste0(group, "-", ref_group)
      cat("Creating contrast:", contrast_name, "\n")

      tryCatch({
        # Build the contrast using only the group columns (no SV columns)
        contrast.matrix <- makeContrasts(contrasts=contrast_name, levels=design)
        cat("Contrast matrix created successfully\n")

        # Apply the contrast
        fit2 <- contrasts.fit(fit, contrast.matrix)
        fit2 <- eBayes(fit2, trend=limma_trend, robust=limma_robust)

        # Extract the results
        top_table <- topTable(fit2, number=Inf)

        # Set the comparison name format
        if (deseq2) {
          comp_name <- paste(group, ref_group, sep="_vs_")
        } else {
          comp_name <- paste(ref_group, group, sep="_vs_")
        }

        # Save the results
        all_results[paste(comp_name, 'log2FC', sep='.')] <- top_table$logFC[match(rownames(all_results), rownames(top_table))]
        all_results[paste(comp_name, 'pvalue', sep='.')] <- top_table$P.Value[match(rownames(all_results), rownames(top_table))]
        all_results[paste(comp_name, 'adj.pvalue', sep='.')] <- top_table$adj.P.Val[match(rownames(all_results), rownames(top_table))]

        # Create the MA-plot
        png(paste0(res_dir, "/MA_sva_", comp_name, ".png"))
        limma::plotMA(fit2, main=paste(comp_name, "(with SVA)"))
        dev.off()

      }, error = function(e) {
        cat("Error processing contrast", contrast_name, ":", e$message, "\n")
      })
    }
  }

  # Save the results
  write.table(all_results, paste0(res_dir, "/limma_sva_res.tsv"), sep="\t", quote=FALSE, row.names=TRUE, col.names=NA)

  cat("\nlimma eBayes analysis with SVA completed\n")
  sink()
}

#
calc_gam <- function() {
  suppressMessages(library(mgcv))
  suppressMessages(library(parallel))
  
  sink(paste0(res_dir, "/gam_output.txt"))
  cat("Running GAM analysis with", dist_short, "distribution\n")
  
  # Reliably fetch variables from the global environment
  cts <- get("cts", envir = .GlobalEnv)
  cts_matrix <- as.matrix(cts)
  cat("Dimensions of cts_matrix:", dim(cts_matrix), "\n")

  # Check coldata and ref_group
  cat("Checking coldata structure:\n")
  print(head(coldata))
  cat("Reference group:", ref_group, "\n")

  # Preprocess the data according to the distribution family
  if (dist_short == "beta") {
    # Adjust the 0-1 boundary
    cts_matrix <- pmax(pmin(cts_matrix, 1-epsilon), epsilon)
  } else if (dist_short == "poisson" || dist_short == "nb" || dist_short == "binomial") {
    # Integerize the count data
    cts_matrix <- round(cts_matrix)
  }

  # Set the distribution family
  get_family <- function() {
    if (dist_short == "beta") {
      return(betar())
    } else if (dist_short == "gaussian") {
      return(gaussian())
    } else if (dist_short == "poisson") {
      return(poisson())
    } else if (dist_short == "nb") {
      return(negbin(theta = nb_theta))
    } else if (dist_short == "binomial") {
      return(binomial(link = binomial_link))
    }
  }
  
  # Set up the parallel cluster
  cl <- makeCluster(n_cores)
  
  # Load the required package on each worker node
  clusterEvalQ(cl, {
    library(mgcv)
    NULL  # explicit return value
  })
  
  # Reliably export every variable used inside the function
  clusterExport(cl, c("cts_matrix", "coldata", "dist_short", "use_batch", "get_family", "ref_group", "deseq2"), 
                envir = environment())
  
  if (dist_short == "beta") {
    clusterExport(cl, "epsilon", envir = environment())
  } else if (dist_short == "nb") {
    clusterExport(cl, "nb_theta", envir = environment())
  } else if (dist_short == "binomial") {
    clusterExport(cl, "binomial_link", envir = environment())
  }
  
  # Extra setup to preserve coldata's factor state
  clusterEvalQ(cl, {
    if (exists("coldata")) {
      coldata$condition <- factor(coldata$condition, levels = levels(coldata$condition))
      if ("batch" %in% names(coldata)) {
        coldata$batch <- factor(coldata$batch, levels = levels(coldata$batch))
      }
    }
    NULL
  })
  
  # Per-gene processing function
  process_gene <- function(i) {
    # Build the data frame
    gene_data <- cts_matrix[i,]
    df <- data.frame(y=gene_data, condition=coldata$condition)
    if (use_batch && "batch" %in% colnames(coldata)) {
      df$batch <- coldata$batch
    }
    
    # Build the model formula
    if (use_batch && "batch" %in% colnames(df)) {
      formula_str <- "y ~ condition + batch"
    } else {
      formula_str <- "y ~ condition"
    }
    
    # Get the distribution family
    family_to_use <- get_family()
    
    # Try fitting the model
    tryCatch({
      # Fit the GAM model
      model <- gam(as.formula(formula_str), family=family_to_use, data=df, method="REML")
      
      # Extract the coefficients
      coef_summary <- summary(model)$p.table
      
      # Extract each condition's comparison result
      results <- c()
      
      # Extract results for every non-reference condition
      for (cond in levels(df$condition)) {
        if (cond != ref_group) {
          coef_name <- paste0("condition", cond)
          if (coef_name %in% rownames(coef_summary)) {
            # Extract the log fold change, p-value, etc.
            log2FC <- coef_summary[coef_name, "Estimate"]
            pvalue <- coef_summary[coef_name, "Pr(>|t|)"]
            
            # Append the result
            results <- c(results, log2FC, pvalue)
          }
        }
      }
      
      return(results)
      
    }, error=function(e) {
      # Return NA if an error occurs
      return(rep(NA, 2*(length(levels(df$condition))-1)))
    })
  }
  
  # Run the parallel processing
  cat("Processing", nrow(cts_matrix), "genes with", n_cores, "cores\n")
  results_list <- parLapply(cl, 1:nrow(cts_matrix), process_gene)
  
  # Stop the cluster
  stopCluster(cl)
  
  # Format the results
  all_results <- data.frame(row.names = rownames(cts))
  
  # Store the results for every condition combination
  comps <- c()
  for (other_cond in setdiff(levels(coldata$condition), ref_group)) {
    # Adjust the name depending on DESeq2 style vs Homer style
    if (deseq2) {
      comp_name <- paste(other_cond, ref_group, sep="_vs_")
    } else {
      comp_name <- paste(ref_group, other_cond, sep="_vs_")
    }
    comps <- c(comps, comp_name)
    
    # Compute the index
    cond_idx <- which(levels(coldata$condition) == other_cond) - 1
    
    # Extract and store the results
    log2FC_values <- sapply(results_list, function(x) {
      if (length(x) >= 2*cond_idx) return(x[2*cond_idx-1]) else return(NA)
    })
    pvalue_values <- sapply(results_list, function(x) {
      if (length(x) >= 2*cond_idx) return(x[2*cond_idx]) else return(NA)
    })
    
    all_results[paste(comp_name, 'log2FC', sep='.')] <- log2FC_values
    all_results[paste(comp_name, 'pvalue', sep='.')] <- pvalue_values
    
    # Multiple-testing correction
    all_results[paste(comp_name, 'adj.pvalue', sep='.')] <- p.adjust(pvalue_values, method="BH")
  }
  
  cat("Processed comparisons:", paste(comps, collapse=", "), "\n")
  
  # Save the results
  write.table(all_results, paste0(res_dir, "/glm_", dist_short, "_res.tsv"), sep="\t", quote=FALSE, row.names=TRUE, col.names=NA)
  
  cat("GLM analysis completed\n")
  sink()
  
  return(all_results)
}

# Beta Regression implementation
calc_betareg <- function() {
  suppressMessages(library(betareg))
  suppressMessages(library(lmtest))
  suppressMessages(library(parallel))
  
  sink(paste0(res_dir, "/betareg_output.txt"))
  cat("Running Beta Regression analysis\n")

    # Convert to a matrix
  cts_matrix <- as.matrix(cts)
  cat("Dimensions of cts_matrix:", dim(cts_matrix), "\n")
  
  # Adjust the 0-1 boundary
  cts_matrix <- pmax(pmin(cts_matrix, 1-epsilon), epsilon)
  
# Cluster setup and variable export
cl <- makeCluster(n_cores)

# Load the required packages on each worker node
clusterEvalQ(cl, {
  library(betareg)
  library(lmtest)
  NULL  # explicit return value
})

# Reliably export every variable used inside the function
# so that variables inside coldata are also handled correctly
clusterExport(cl, c("cts_matrix", "coldata", "epsilon", "use_batch", "ref_group", "deseq2"), 
              envir = environment())

# Extra setup to preserve coldata's factor state
clusterEvalQ(cl, {
  if (exists("coldata")) {
    coldata$condition <- factor(coldata$condition, levels = levels(coldata$condition))
    if ("batch" %in% names(coldata)) {
      coldata$batch <- factor(coldata$batch, levels = levels(coldata$batch))
    }
  }
  NULL
})
  # Function that processes every gene in parallel
  process_gene <- function(i) {
    # Build the data frame
    gene_data <- cts_matrix[i,]
    df <- data.frame(y=gene_data, coldata)
    
    # Build the model formula
    if (use_batch && "batch" %in% colnames(df)) {
      formula_str <- "y ~ condition + batch"
    } else {
      formula_str <- "y ~ condition"
    }
    
    # Try fitting the model
    tryCatch({
      model <- betareg(as.formula(formula_str), data=df)
      
      # Extract the coefficients
      coef_summary <- summary(model)$coefficients$mean
      
      # Extract each condition's comparison result
      results <- c()
      
      # Extract results for every non-reference condition
      for (cond in levels(df$condition)) {
        if (cond != ref_group) {
          coef_name <- paste0("condition", cond)
          if (coef_name %in% rownames(coef_summary)) {
            # Extract the log fold change, p-value, standard error, etc.
            log2FC <- coef_summary[coef_name, "Estimate"]
            pvalue <- coef_summary[coef_name, "Pr(>|z|)"]
            
            # Append the result
            results <- c(results, 
                        log2FC=log2FC, 
                        pvalue=pvalue)
          }
        }
      }
      
      return(results)
      
    }, error=function(e) {
      # Return NA if an error occurs
      return(rep(NA, 2*(length(levels(df$condition))-1)))
    })
  }
  
  # Run the parallel processing
  cat("Processing", nrow(cts_matrix), "genes with", n_cores, "cores\n")
  results_list <- parLapply(cl, 1:nrow(cts_matrix), process_gene)
  
  # Stop the cluster
  stopCluster(cl)
  
  # Format the results
  all_results <- data.frame(row.names = rownames(cts))
  
  # Store the results for every condition combination
  for (ref_cond in ref_group) {
    for (other_cond in setdiff(levels(coldata$condition), ref_cond)) {
      # Adjust the name depending on DESeq2 style vs Homer style
      if (deseq2) {
        comp_name <- paste(other_cond, ref_cond, sep="_vs_")
      } else {
        comp_name <- paste(ref_cond, other_cond, sep="_vs_")
      }
      
      # Compute the index
      cond_idx <- which(levels(coldata$condition) == other_cond)
      if (cond_idx > which(levels(coldata$condition) == ref_cond)) {
        cond_idx <- cond_idx - 1
      }
      
      # Extract and store the results
      idx_offset <- 2 * (cond_idx - 1)
      log2FC_values <- sapply(results_list, function(x) x[idx_offset + 1])
      pvalue_values <- sapply(results_list, function(x) x[idx_offset + 2])
      
      all_results[paste(comp_name, 'log2FC', sep='.')] <- log2FC_values
      all_results[paste(comp_name, 'pvalue', sep='.')] <- pvalue_values
      
      # Multiple-testing correction
      all_results[paste(comp_name, 'adj.pvalue', sep='.')] <- p.adjust(pvalue_values, method="BH")
    }
  }
  
  # Save the results
  write.table(all_results, paste0(res_dir, "/betareg_res.tsv"), sep="\t", quote=FALSE, row.names=TRUE, col.names=NA)
  
  cat("Beta Regression analysis completed\n")
  sink()
  
  return(all_results)
}
