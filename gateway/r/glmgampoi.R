# glmGamPoi backend of gateway.gate2 (file exchange; called through Rscript).
#
# Usage: Rscript glmgampoi.R <in_dir> <out_dir> <mode> [job_ids_file]
#   in_dir/counts.mtx   genes x cells (MatrixMarket), the union of all job cells
#   in_dir/genes.txt    gene names (row order)
#   in_dir/covars.csv   per cell (column order of counts.mtx): log_L [, S, G2M, batch]
#   in_dir/jobs.csv     job, cell (1-based column of counts.mtx), group [, offset]
#   in_dir/params.csv   key,value: min_detect_frac, min_cells, covariates (';'-separated) [, residual_genes_file]
#
# Model (modes "de", "fit", "defit"): y ~ group + covariates with group levels gateway (reference),
# A_flank, B_flank; offset = jobs$offset (natural log; e.g. log total counts + log TMM factor of the
# cell's group) if present, else covars$log_L; size_factors = FALSE. Constant covariates and batch
# factors with fewer than two levels among the job's cells are dropped.
#   "de":    test_de with the explicit contrasts groupA_flank and groupB_flank (quasi-likelihood F test);
#            writes job_<id>.csv: gene, lfc_A, p_A, f_A, lfc_B, p_B, f_B, overdispersion, df2
#            (lfc = log2(flank / gateway)).
#   "fit":   writes fit_<id>.csv: coefficients (Beta) and overdispersion per gene.
#   "defit": both, from one fit.
# Mode "residuals": y ~ 1 + covariates on the job's cells; writes Pearson residuals (cells x genes,
#   float64) to res_<id>.bin and the gene names to resgenes_<id>.txt.
# Gene filter (group-blind): detected in at least max(min_cells, ceiling(min_detect_frac * n)) job cells.
# Every job writes meta_<id>.txt: covariates used, fit seconds, n cells, n genes.
suppressMessages({
  library(Matrix)
  library(glmGamPoi)
})
a <- commandArgs(TRUE)
in_dir <- a[1]; out_dir <- a[2]; mode <- a[3]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
Y_all <- as(readMM(file.path(in_dir, "counts.mtx")), "CsparseMatrix")
genes <- readLines(file.path(in_dir, "genes.txt"))
rownames(Y_all) <- genes
# batch labels are read as text, so that coefficient names (batch<label>) match the labels written by Python:
# read.csv would turn "01" or "1.0" into the number 1, and the Python side would then find no matching coefficient
cov_file <- file.path(in_dir, "covars.csv")
cov_all <- read.csv(cov_file, stringsAsFactors = FALSE,
                    colClasses = if ("batch" %in% names(read.csv(cov_file, nrows = 1))) c(batch = "character") else NA)
jobs <- read.csv(file.path(in_dir, "jobs.csv"), stringsAsFactors = FALSE)
pr <- read.csv(file.path(in_dir, "params.csv"), stringsAsFactors = FALSE)
P <- setNames(pr$value, pr$key)
min_frac <- as.numeric(P[["min_detect_frac"]]); min_cells <- as.numeric(P[["min_cells"]])
covs <- if (!is.na(P[["covariates"]]) && nchar(P[["covariates"]]) > 0) strsplit(P[["covariates"]], ";")[[1]] else character(0)
job_ids <- unique(jobs$job)
if (length(a) >= 4) job_ids <- intersect(job_ids, as.integer(readLines(a[4])))
res_genes <- NULL
if ("residual_genes_file" %in% names(P) && !is.na(P[["residual_genes_file"]]) && nchar(P[["residual_genes_file"]]) > 0)
  res_genes <- readLines(file.path(in_dir, P[["residual_genes_file"]]))

build_covs <- function(cd) {
  used <- character(0)
  for (cv in covs) {
    if (!cv %in% colnames(cd)) next
    if (cv == "batch") {
      # level order as before: numeric labels in numeric order (reference = smallest), other labels sorted
      lv <- unique(cd$batch)
      num <- suppressWarnings(as.numeric(lv))
      lv <- if (!anyNA(num)) lv[order(num)] else sort(lv)
      cd$batch <- droplevels(factor(cd$batch, levels = lv))
      if (nlevels(cd$batch) >= 2) used <- c(used, "batch")
    } else {
      if (length(unique(cd[[cv]])) >= 2) used <- c(used, cv)
    }
  }
  list(cd = cd, used = used)
}

write_meta <- function(j, used, t0, n, ng) {
  writeLines(c(paste(used, collapse = ";"), sprintf("%.3f", proc.time()[["elapsed"]] - t0), as.character(n), as.character(ng)),
             file.path(out_dir, sprintf("meta_%d.txt", j)))
}

# Each job is fitted on its own cells only; genes are filtered per job.
for (j in job_ids) {
  jj <- jobs[jobs$job == j, ]
  Y <- Y_all[, jj$cell, drop = FALSE]
  cd <- cov_all[jj$cell, , drop = FALSE]
  n <- ncol(Y)
  # natural-log offset per cell; size_factors = FALSE below, so the offset alone carries the depth
  off <- if ("offset" %in% colnames(jj) && !all(is.na(jj$offset))) jj$offset else cd$log_L
  det <- Matrix::rowSums(Y > 0)
  keep <- det >= max(min_cells, ceiling(min_frac * n))
  t0 <- proc.time()[["elapsed"]]
  if (mode %in% c("de", "fit", "defit")) {
    cd$group <- factor(jj$group, levels = c("gateway", "A_flank", "B_flank"))
    bc <- build_covs(cd); cd <- bc$cd
    fml <- as.formula(paste("~", paste(c("group", bc$used), collapse = " + ")))
    Yk <- Y[keep, , drop = FALSE]
    fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
    if (mode %in% c("de", "defit")) {
      # two-sided quasi-likelihood F tests of each flank coefficient (gateway is the reference level);
      # gateway.gate2.call_genes turns them into one-sided p-values and the intersection-union test
      rA <- test_de(fit, contrast = "groupA_flank")
      rB <- test_de(fit, contrast = "groupB_flank")
      out <- data.frame(gene = rownames(Yk), lfc_A = rA$lfc, p_A = rA$pval, f_A = rA$f_statistic,
                        lfc_B = rB$lfc, p_B = rB$pval, f_B = rB$f_statistic,
                        overdispersion = fit$overdispersions, df2 = rA$df2)
      write.csv(out, file.path(out_dir, sprintf("job_%d.csv", j)), row.names = FALSE)
    }
    if (mode %in% c("fit", "defit")) {
      B <- as.data.frame(fit$Beta); B$gene <- rownames(Yk); B$overdispersion <- fit$overdispersions
      write.csv(B, file.path(out_dir, sprintf("fit_%d.csv", j)), row.names = FALSE)
    }
    write_meta(j, bc$used, t0, n, sum(keep))
  } else if (mode == "residuals") {
    bc <- build_covs(cd); cd <- bc$cd
    fml <- as.formula(paste("~", paste(c("1", bc$used), collapse = " + ")))
    g <- if (is.null(res_genes)) rownames(Y)[keep] else intersect(res_genes, rownames(Y)[keep])
    Yk <- Y[g, , drop = FALSE]
    fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
    R <- residuals(fit, type = "pearson")
    con <- file(file.path(out_dir, sprintf("res_%d.bin", j)), "wb")
    writeBin(as.vector(t(as.matrix(R))), con, size = 8)
    close(con)
    writeLines(g, file.path(out_dir, sprintf("resgenes_%d.txt", j)))
    write_meta(j, bc$used, t0, n, length(g))
  } else stop("unknown mode")
}
