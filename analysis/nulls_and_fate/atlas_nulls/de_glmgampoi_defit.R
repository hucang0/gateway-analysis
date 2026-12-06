# Copy of _lib/core/de_glmgampoi.R with one added mode, "defit": a single glm_gp fit per job writes both the
# test_de table (as mode "de") and Beta/overdispersion (as mode "fit"). Model and tests are those of the library
# script. Called by common.glmgampoi_defit (program test plus the parameters of the score tests of the nulls).
# glmGamPoi backend for _lib.core.de (file exchange; called by Rscript).
# Usage: Rscript de_glmgampoi_defit.R <in_dir> <out_dir> <mode> [job_ids_file]
#   in_dir/counts.mtx   genes x cells (MatrixMarket), the union of all job cells
#   in_dir/genes.txt    gene names (row order)
#   in_dir/covars.csv   per cell (column order): log_L [, S, G2M, batch]
#   in_dir/jobs.csv     job, cell (1-based column of counts.mtx), group
#   in_dir/params.csv   key,value: min_detect_frac, min_cells, covariates (';'-separated), residual_genes_file
# mode "de":        y ~ group + covariates, offset (below), group levels gateway (reference), A_flank, B_flank;
#                   test_de with explicit contrasts groupA_flank and groupB_flank (quasi-likelihood F test).
#                   Writes out_dir/job_<id>.csv with lfc (log2, flank vs gateway), pval, f for each contrast.
# mode "residuals": y ~ 1 + covariates (offset log_L) on the job's cells; writes Pearson residuals
#                   (cells x genes, float64, column-major) to out_dir/res_<id>.bin plus genes/dims.
# mode "fit":       y ~ group + covariates; writes Beta and overdispersion per gene (out_dir/fit_<id>.csv).
# mode "defit":     the outputs of "de" and "fit" from the same fit.
# Every mode also writes out_dir/meta_<id>.txt: covariates used, fit seconds, number of cells, genes tested.
# Offsets: column 'offset' of jobs.csv (per job and cell; natural-log scale) if present, else covars$log_L.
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
cov_all <- read.csv(file.path(in_dir, "covars.csv"), stringsAsFactors = FALSE)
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
      cd$batch <- droplevels(factor(cd$batch))
      if (nlevels(cd$batch) >= 2) used <- c(used, "batch")
    } else {
      if (length(unique(cd[[cv]])) >= 2) used <- c(used, cv)
    }
  }
  list(cd = cd, used = used)
}

for (j in job_ids) {
  jj <- jobs[jobs$job == j, ]
  Y <- Y_all[, jj$cell, drop = FALSE]
  cd <- cov_all[jj$cell, , drop = FALSE]
  n <- ncol(Y)
  off <- if ("offset" %in% colnames(jj) && !all(is.na(jj$offset))) jj$offset else cd$log_L
  det <- Matrix::rowSums(Y > 0)
  keep <- det >= max(min_cells, ceiling(min_frac * n))
  t0 <- proc.time()[["elapsed"]]
  if (mode == "de" || mode == "fit" || mode == "defit") {
    cd$group <- factor(jj$group, levels = c("gateway", "A_flank", "B_flank"))
    bc <- build_covs(cd); cd <- bc$cd
    fml <- as.formula(paste("~", paste(c("group", bc$used), collapse = " + ")))
    Yk <- Y[keep, , drop = FALSE]
    fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
    if (mode == "de" || mode == "defit") {
      rA <- test_de(fit, contrast = "groupA_flank")
      rB <- test_de(fit, contrast = "groupB_flank")
      out <- data.frame(gene = rownames(Yk), lfc_A = rA$lfc, p_A = rA$pval, f_A = rA$f_statistic,
                        lfc_B = rB$lfc, p_B = rB$pval, f_B = rB$f_statistic,
                        overdispersion = fit$overdispersions, df2 = rA$df2)
      write.csv(out, file.path(out_dir, sprintf("job_%d.csv", j)), row.names = FALSE)
    }
    if (mode == "fit" || mode == "defit") {
      B <- as.data.frame(fit$Beta); B$gene <- rownames(Yk); B$overdispersion <- fit$overdispersions
      write.csv(B, file.path(out_dir, sprintf("fit_%d.csv", j)), row.names = FALSE)
    }
    writeLines(c(paste(bc$used, collapse = ";"), sprintf("%.3f", proc.time()[["elapsed"]] - t0), as.character(n), as.character(sum(keep))),
               file.path(out_dir, sprintf("meta_%d.txt", j)))
  } else if (mode == "residuals") {
    bc <- build_covs(cd); cd <- bc$cd
    fml <- as.formula(paste("~", paste(c("1", bc$used), collapse = " + ")))
    g <- if (is.null(res_genes)) rownames(Y)[keep] else intersect(res_genes, rownames(Y)[keep])
    Yk <- Y[g, , drop = FALSE]
    fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
    R <- residuals(fit, type = "pearson")  # genes x cells
    con <- file(file.path(out_dir, sprintf("res_%d.bin", j)), "wb")
    writeBin(as.vector(t(as.matrix(R))), con, size = 8)
    close(con)
    writeLines(g, file.path(out_dir, sprintf("resgenes_%d.txt", j)))
    writeLines(c(paste(bc$used, collapse = ";"), sprintf("%.3f", proc.time()[["elapsed"]] - t0), as.character(n), as.character(length(g))),
               file.path(out_dir, sprintf("meta_%d.txt", j)))
  } else stop("unknown mode")
}
