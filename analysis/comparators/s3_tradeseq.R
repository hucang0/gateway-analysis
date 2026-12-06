#!/usr/bin/env Rscript
# R part of the Slingshot + tradeSeq comparison: Slingshot (start A, end B) + tradeSeq for one boundary folder written by
# s3_prep_tradeseq.py. Built-in tests (associationTest, startVsEndTest) and the interior-peak /
# interior-trough contrast (Methods, "Reference methods").
#
# Usage: Rscript s3_tradeseq.R <boundary_dir> <n_workers>
suppressPackageStartupMessages({
  library(slingshot); library(tradeSeq); library(SingleCellExperiment)
  library(BiocParallel); library(Matrix); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
bdir <- args[1]; nw <- as.integer(ifelse(length(args) > 1, args[2], 2))
t_all <- proc.time()[["elapsed"]]
prep <- fromJSON(file.path(bdir, "prep.json"))
A <- prep$a; B <- prep$b
cells <- read.csv(file.path(bdir, "cells.csv"), stringsAsFactors = FALSE, check.names = FALSE)
rd <- as.matrix(cells[, paste0("PC", 1:10)]); rownames(rd) <- cells$obs_name
meta <- list(dataset = prep$dataset, a = A, b = B, n_AB = nrow(cells), n_workers = nw,
             versions = list(R = R.version.string, slingshot = as.character(packageVersion("slingshot")),
                             tradeSeq = as.character(packageVersion("tradeSeq")), mgcv = as.character(packageVersion("mgcv"))))
status <- "ok"; err <- ""

res <- tryCatch({
  # ---------------- Slingshot on all A∪B cells
  t0 <- proc.time()[["elapsed"]]
  sds <- slingshot(rd, clusterLabels = cells$label, start.clus = A, end.clus = B)
  pt <- slingPseudotime(sds)
  meta$n_lineages <- ncol(pt)
  pt <- pt[, 1]
  meta$slingshot_seconds <- proc.time()[["elapsed"]] - t0
  meta$n_no_pseudotime <- sum(is.na(pt))
  cells$pseudotime <- pt
  write.csv(cells[, c("obs_name", "row", "label", "in_fit", "pseudotime")], file.path(bdir, "pseudotime.csv"), row.names = FALSE)
  # orientation check: mean pseudotime of A should be below that of B
  meta$mean_pt_A <- mean(pt[cells$label == A], na.rm = TRUE); meta$mean_pt_B <- mean(pt[cells$label == B], na.rm = TRUE)

  # ---------------- counts of the fitGAM cells
  fit_rows <- which(as.logical(cells$in_fit))
  genes <- readLines(file.path(bdir, "genes.txt"))
  ip <- readBin(file.path(bdir, "counts_indptr.bin"), "integer", n = length(fit_rows) + 1, size = 8)
  nnz <- ip[length(ip)]
  ii <- readBin(file.path(bdir, "counts_indices.bin"), "integer", n = nnz, size = 4)
  xx <- readBin(file.path(bdir, "counts_data.bin"), "double", n = nnz, size = 8)
  cnt <- new("dgCMatrix", i = ii, p = as.integer(ip), x = xx, Dim = c(length(genes), length(fit_rows)))
  rownames(cnt) <- make.unique(genes); colnames(cnt) <- cells$obs_name[fit_rows]
  ok <- !is.na(pt[fit_rows])
  cnt <- cnt[, ok]; fit_rows <- fit_rows[ok]
  ptm <- matrix(pt[fit_rows], ncol = 1, dimnames = list(colnames(cnt), "Lineage1"))
  cw <- matrix(1, nrow = ncol(cnt), ncol = 1, dimnames = list(colnames(cnt), "Lineage1"))
  off <- cells$logL[fit_rows]
  meta$n_fit <- ncol(cnt); meta$n_genes <- nrow(cnt)

  # ---------------- fitGAM
  t0 <- proc.time()[["elapsed"]]
  set.seed(42)
  sce <- fitGAM(counts = cnt, pseudotime = ptm, cellWeights = cw, nknots = 6, offset = off, sce = TRUE,
                parallel = nw > 1, BPPARAM = if (nw > 1) MulticoreParam(nw) else SerialParam(), verbose = FALSE)
  meta$fitGAM_seconds <- proc.time()[["elapsed"]] - t0
  conv <- rowData(sce)$tradeSeq$converged
  meta$n_not_converged <- sum(!conv, na.rm = TRUE)

  # ---------------- built-in tests
  t0 <- proc.time()[["elapsed"]]
  asso <- associationTest(sce, global = TRUE, lineages = FALSE)
  sve <- startVsEndTest(sce, global = TRUE, lineages = FALSE)
  meta$tests_seconds <- proc.time()[["elapsed"]] - t0

  # ---------------- interior peak / trough contrast
  t0 <- proc.time()[["elapsed"]]
  dm <- colData(sce)$tradeSeq$dm
  X <- colData(sce)$tradeSeq$X
  crv <- colData(sce)$crv
  pseud <- crv[, grep("pseudotime", colnames(crv)), drop = FALSE]
  grid <- seq(min(ptm), max(ptm), length.out = 100)
  Xg <- t(vapply(grid, function(tt) {
    df <- tradeSeq:::.getPredictCustomPointDf(dm, 1, pseudotime = tt)
    as.numeric(tradeSeq:::predictGAM(lpmatrix = X, df = df, pseudotime = pseud, conditions = NULL))
  }, numeric(ncol(X))))
  beta <- as.matrix(rowData(sce)$tradeSeq$beta[[1]])
  Sig <- rowData(sce)$tradeSeq$Sigma
  Fg <- beta %*% t(Xg)  # genes x 100 fitted log-means (no offset)
  interior <- 6:95
  contrast <- function(gi, ix, sgn) {
    b <- beta[gi, ]
    if (any(is.na(b)) || !(ix %in% interior)) return(c(NA, NA, NA, NA, 1))
    S <- Sig[[gi]]
    out <- c()
    for (e in c(1, 100)) {
      cc <- Xg[ix, ] - Xg[e, ]
      est <- sum(cc * b); se <- sqrt(max(as.numeric(t(cc) %*% S %*% cc), 0))
      z <- sgn * est / se
      out <- c(out, est / log(2), pnorm(z, lower.tail = FALSE))
    }
    c(out, max(out[2], out[4]))
  }
  imax <- apply(Fg, 1, which.max); imin <- apply(Fg, 1, which.min)
  pk <- t(vapply(seq_len(nrow(beta)), function(g) contrast(g, imax[g], +1), numeric(5)))
  tr <- t(vapply(seq_len(nrow(beta)), function(g) contrast(g, imin[g], -1), numeric(5)))
  meta$interior_seconds <- proc.time()[["elapsed"]] - t0
  rng <- function(v) ifelse(is.na(v), NA, v)
  out <- data.frame(gene = rownames(sce), converged = conv,
                    assoc_wald = asso$waldStat, assoc_df = asso$df, assoc_p = asso$pvalue, assoc_meanLogFC = asso$meanLogFC,
                    sve_wald = sve$waldStat, sve_df = sve$df, sve_p = sve$pvalue, sve_logFC = sve$logFClineage1,
                    peak_grid = imax, peak_pt = grid[imax], peak_frac = (imax - 1) / 99, peak_interior = imax %in% interior,
                    peak_log2FC_vs_start = pk[, 1], peak_p1_vs_start = pk[, 2], peak_log2FC_vs_end = pk[, 3], peak_p1_vs_end = pk[, 4], peak_p_iut = pk[, 5],
                    trough_grid = imin, trough_pt = grid[imin], trough_interior = imin %in% interior,
                    trough_log2FC_vs_start = tr[, 1], trough_p1_vs_start = tr[, 2], trough_log2FC_vs_end = tr[, 3], trough_p1_vs_end = tr[, 4], trough_p_iut = tr[, 5],
                    stringsAsFactors = FALSE)
  out$peak_p_iut[is.na(out$peak_p_iut)] <- 1; out$trough_p_iut[is.na(out$trough_p_iut)] <- 1
  out$assoc_q <- p.adjust(out$assoc_p, "BH"); out$sve_q <- p.adjust(out$sve_p, "BH")
  out$peak_q <- p.adjust(out$peak_p_iut, "BH"); out$trough_q <- p.adjust(out$trough_p_iut, "BH")
  out$interior_peak <- with(out, peak_interior & peak_q < 0.05 & !is.na(peak_log2FC_vs_start) & peak_log2FC_vs_start >= 0.5 & peak_log2FC_vs_end >= 0.5)
  out$interior_trough <- with(out, trough_interior & trough_q < 0.05 & !is.na(trough_log2FC_vs_start) & trough_log2FC_vs_start <= -0.5 & trough_log2FC_vs_end <= -0.5)
  write.csv(out, file.path(bdir, "tradeseq_genes.csv"), row.names = FALSE)
  # fitted curves on the grid for the called genes (for figures)
  called <- which(out$interior_peak | out$interior_trough)
  if (length(called)) {
    fc <- data.frame(gene = rep(out$gene[called], each = 100), grid = rep(1:100, length(called)), pt = rep(grid, length(called)),
                     fitted_log = as.numeric(t(Fg[called, , drop = FALSE])))
    write.csv(fc, file.path(bdir, "fitted_called_genes.csv"), row.names = FALSE)
  }
  meta$n_assoc_q05 <- sum(out$assoc_q < 0.05, na.rm = TRUE)
  meta$n_sve_q05 <- sum(out$sve_q < 0.05, na.rm = TRUE)
  meta$n_peak_interior_location <- sum(out$peak_interior)
  meta$n_interior_peak <- sum(out$interior_peak)
  meta$n_interior_trough <- sum(out$interior_trough)
  meta$not_applicable <- "patternTest, earlyDETest, diffEndTest: need >= 2 lineages (single lineage A -> B)"
  TRUE
}, error = function(e) { status <<- "failed"; err <<- conditionMessage(e); FALSE })
meta$status <- status; meta$error <- err
meta$total_seconds <- proc.time()[["elapsed"]] - t_all
write(toJSON(meta, auto_unbox = TRUE, pretty = TRUE, digits = NA), file.path(bdir, "tradeseq_meta.json"))
cat(bdir, status, err, "\n")
