# Persistent glmGamPoi worker for the simulations (same model code as _lib/core/de_glmgampoi.R).
# Only the I/O differs, to remove the per-call R start-up and MatrixMarket cost:
#   stdin line "<in_dir> <out_dir> <mode>"  ->  processes every job in in_dir, then prints
#   "DONE <in_dir> OK" or "DONE <in_dir> ERROR <message>" (read by rbridge.py).
#   in_dir/counts.bin  int32, genes x cells, column-major (cells = union of job cells); dims.txt = "G C"
#   in_dir/genes.txt, covars.csv, jobs.csv, params.csv as written by _lib/core/de.py.
# The per-job model block below is the same as in de_glmgampoi.R (modes "de" and "fit"), including the per-job
# offset column (jobs.csv 'offset', natural log; else covars$log_L).
suppressMessages({
  library(Matrix)
  library(glmGamPoi)
})
con_in <- file("stdin", open = "r")
build_covs <- function(cd, covs) {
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
cat("READY\n"); flush(stdout())
repeat {
  line <- readLines(con_in, n = 1)
  if (length(line) == 0 || line == "QUIT") break
  a <- strsplit(line, " ", fixed = TRUE)[[1]]
  in_dir <- a[1]; out_dir <- a[2]; mode <- a[3]
  res <- tryCatch({
    dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
    dims <- scan(file.path(in_dir, "dims.txt"), quiet = TRUE)
    v <- readBin(file.path(in_dir, "counts.bin"), what = "integer", size = 4, n = dims[1] * dims[2])
    Y_all <- as(Matrix(matrix(v, nrow = dims[1], ncol = dims[2]), sparse = TRUE), "CsparseMatrix")
    rm(v)
    genes <- readLines(file.path(in_dir, "genes.txt"))
    rownames(Y_all) <- genes
    cov_all <- read.csv(file.path(in_dir, "covars.csv"), stringsAsFactors = FALSE)
    jobs <- read.csv(file.path(in_dir, "jobs.csv"), stringsAsFactors = FALSE)
    pr <- read.csv(file.path(in_dir, "params.csv"), stringsAsFactors = FALSE)
    P <- setNames(pr$value, pr$key)
    min_frac <- as.numeric(P[["min_detect_frac"]]); min_cells <- as.numeric(P[["min_cells"]])
    covs <- if (!is.na(P[["covariates"]]) && nchar(P[["covariates"]]) > 0) strsplit(P[["covariates"]], ";")[[1]] else character(0)
    for (j in unique(jobs$job)) {
      jj <- jobs[jobs$job == j, ]
      Y <- Y_all[, jj$cell, drop = FALSE]
      cd <- cov_all[jj$cell, , drop = FALSE]
      n <- ncol(Y)
      off <- if ("offset" %in% colnames(jj) && !all(is.na(jj$offset))) jj$offset else cd$log_L
      det <- Matrix::rowSums(Y > 0)
      keep <- det >= max(min_cells, ceiling(min_frac * n))
      t0 <- proc.time()[["elapsed"]]
      cd$group <- factor(jj$group, levels = c("gateway", "A_flank", "B_flank"))
      bc <- build_covs(cd, covs); cd <- bc$cd
      fml <- as.formula(paste("~", paste(c("group", bc$used), collapse = " + ")))
      Yk <- Y[keep, , drop = FALSE]
      fit <- glm_gp(Yk, design = fml, col_data = cd, offset = off, size_factors = FALSE, on_disk = FALSE, verbose = FALSE)
      if (mode == "de") {
        rA <- test_de(fit, contrast = "groupA_flank")
        rB <- test_de(fit, contrast = "groupB_flank")
        out <- data.frame(gene = rownames(Yk), lfc_A = rA$lfc, p_A = rA$pval, f_A = rA$f_statistic,
                          lfc_B = rB$lfc, p_B = rB$pval, f_B = rB$f_statistic,
                          overdispersion = fit$overdispersions, df2 = rA$df2)
        write.csv(out, file.path(out_dir, sprintf("job_%d.csv", j)), row.names = FALSE)
      } else if (mode == "fit") {
        B <- as.data.frame(fit$Beta); B$gene <- rownames(Yk); B$overdispersion <- fit$overdispersions
        write.csv(B, file.path(out_dir, sprintf("fit_%d.csv", j)), row.names = FALSE)
      } else stop("unknown mode")
      writeLines(c(paste(bc$used, collapse = ";"), sprintf("%.3f", proc.time()[["elapsed"]] - t0), as.character(n), as.character(sum(keep))),
                 file.path(out_dir, sprintf("meta_%d.txt", j)))
    }
    "OK"
  }, error = function(e) paste("ERROR", conditionMessage(e)))
  cat(sprintf("DONE %s %s\n", in_dir, gsub("\n", " ", res))); flush(stdout())
}
