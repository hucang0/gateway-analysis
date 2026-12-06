# Local helper (not part of _lib.core): glmGamPoi fit WITHOUT a group term, y ~ 1 + covariates, offset per cell.
# Same file-exchange layout as _lib/core/de_glmgampoi.R (counts.mtx genes x cells, genes.txt, covars.csv, jobs.csv with
# optional 'offset' column, params.csv). Writes fit_<job>.csv (Beta columns + overdispersion) and meta_<job>.txt.
# Used to fix phi/gamma for the score-statistic path from each candidate set's own population.
# Called by gastlib.fit0 (Rscript fit0_glmgampoi.R <in_dir> <out_dir> [job_ids_file]); used by nulls_and_fate/gastrulation_nulls.
suppressMessages({
  library(Matrix)
  library(glmGamPoi)
})
a <- commandArgs(TRUE)
in_dir <- a[1]; out_dir <- a[2]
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
if (length(a) >= 3) job_ids <- intersect(job_ids, as.integer(readLines(a[3])))
for (j in job_ids) {
  jj <- jobs[jobs$job == j, ]
  Y <- Y_all[, jj$cell, drop = FALSE]
  cd <- cov_all[jj$cell, , drop = FALSE]
  off <- if ("offset" %in% colnames(jj) && !all(is.na(jj$offset))) jj$offset else cd$log_L
  n <- ncol(Y)
  keep <- Matrix::rowSums(Y > 0) >= max(min_cells, ceiling(min_frac * n))
  used <- character(0)
  for (cv in covs) {
    if (!cv %in% colnames(cd)) next
    if (cv == "batch") {
      cd$batch <- droplevels(factor(cd$batch))
      if (nlevels(cd$batch) >= 2) used <- c(used, "batch")
    } else if (length(unique(cd[[cv]])) >= 2) used <- c(used, cv)
  }
  fml <- as.formula(paste("~", paste(c("1", used), collapse = " + ")))
  t0 <- proc.time()[["elapsed"]]
  Yk <- Y[keep, , drop = FALSE]
  fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
  B <- as.data.frame(fit$Beta); B$gene <- rownames(Yk); B$overdispersion <- fit$overdispersions
  write.csv(B, file.path(out_dir, sprintf("fit_%d.csv", j)), row.names = FALSE)
  writeLines(c(paste(used, collapse = ";"), sprintf("%.3f", proc.time()[["elapsed"]] - t0), as.character(n), as.character(sum(keep))),
             file.path(out_dir, sprintf("meta_%d.txt", j)))
}
