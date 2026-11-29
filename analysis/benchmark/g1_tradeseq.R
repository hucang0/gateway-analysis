#!/usr/bin/env Rscript
# Benchmark against reference methods, comparator G1: Slingshot (start A, end B) + tradeSeq NB-GAM, interior-peak contrast.
#
# Usage: Rscript g1_tradeseq.R <in_dir> <out_dir> <n_workers> <nknots>
# in_dir holds:
#   counts.mtx   genes x cells (MatrixMarket, integer counts used by tradeSeq)
#   genes.txt    gene names (rows of counts.mtx)
#   rd.csv       cells x d reduced dimensions (no header) used by Slingshot
#   labels.txt   one label per cell ("A", "B", or other)
#   tested.txt   1-based row indices of the genes to fit (group-blind detection filter, set in Python)
# out_dir receives:
#   cells.csv    pseudotime per cell
#   points.csv   t_A (median pseudotime of A cells), t_star (A/B label switch), t_B (median of B cells)
#   genes.csv    per tested gene: est/se of s(t*) - s(t_A) and s(t*) - s(t_B) (natural-log scale, Wald)
#   meta.txt     timings
#
# The interior-peak contrast is built inside the same tradeSeq fit: L1 = X(t*) - X(t_A),
# L2 = X(t*) - X(t_B) from tradeSeq's own lpmatrix predictor (tradeSeq:::predictGAM with
# tradeSeq:::.getPredictCustomPointDf, as in startVsEndTest(pseudotimeValues = ...)); estimate L'beta,
# variance L' Sigma L with tradeSeq's stored beta and Sigma (the quantities waldTestFC uses).
suppressPackageStartupMessages({
  library(Matrix)
  library(slingshot)
  library(tradeSeq)
  library(SingleCellExperiment)
  library(BiocParallel)
})
args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]; out_dir <- args[2]
n_workers <- as.integer(args[3]); nknots <- as.integer(args[4])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
set.seed(1)
t0 <- Sys.time()
counts <- as(readMM(file.path(in_dir, "counts.mtx")), "CsparseMatrix")
genes <- readLines(file.path(in_dir, "genes.txt"))
rownames(counts) <- genes
colnames(counts) <- paste0("c", seq_len(ncol(counts)))
rd <- as.matrix(read.csv(file.path(in_dir, "rd.csv"), header = FALSE))
rownames(rd) <- colnames(counts)
lab <- readLines(file.path(in_dir, "labels.txt"))
tested <- as.integer(readLines(file.path(in_dir, "tested.txt")))

# Slingshot: clusters are the annotation labels; the lineage is forced from A to B.
cl <- ifelse(lab %in% c("A", "B"), lab, "other")
sds <- slingshot(rd, clusterLabels = cl, start.clus = "A", end.clus = "B")
pt <- slingPseudotime(sds, na = FALSE)
cw <- slingCurveWeights(sds)
# keep the lineage that ends in B (with only A and B there is exactly one)
lin <- slingLineages(sds)
keep <- which(vapply(lin, function(l) tail(l, 1) == "B" && l[1] == "A", logical(1)))
if (length(keep) == 0) keep <- 1
pt <- pt[, keep[1], drop = FALSE]
cw <- cw[, keep[1], drop = FALSE]
cw[cw > 0] <- 1
p1 <- pt[, 1]
t_sling <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# interface location from labels and pseudotime only: decision stump A (pt <= t) vs B (pt > t)
# maximising balanced accuracy; t* = midpoint of the optimal interval.
isA <- lab == "A"; isB <- lab == "B"
ab <- isA | isB
o <- order(p1[ab]); ps <- p1[ab][o]; yb <- isB[ab][o]
nA <- sum(!yb); nB <- sum(yb)
# threshold after position j: cells 1..j called A
cumA <- cumsum(!yb); cumB <- cumsum(yb)
bacc <- 0.5 * (cumA / nA + (nB - cumB) / nB)
best <- max(bacc)
jj <- which(bacc >= best - 1e-12)
lo <- ps[min(jj)]; hi <- ps[pmin(max(jj) + 1, length(ps))]
t_star <- 0.5 * (lo + hi)
t_A <- median(p1[isA]); t_B <- median(p1[isB])

# tradeSeq fit (default offset = log effective library size, nknots as given)
BP <- if (n_workers > 1) MulticoreParam(workers = n_workers) else SerialParam()
t1 <- Sys.time()
sce <- fitGAM(counts = counts, pseudotime = pt, cellWeights = cw, nknots = nknots, genes = tested,
              verbose = FALSE, parallel = n_workers > 1, BPPARAM = BP)
t_fit <- as.numeric(difftime(Sys.time(), t1, units = "secs"))

dm <- colData(sce)$tradeSeq$dm
X <- colData(sce)$tradeSeq$X
slingCD <- colData(sce)$crv
ptm <- slingCD[, grep("pseudotime", colnames(slingCD)), drop = FALSE]
pred_at <- function(t) {
  df <- tradeSeq:::.getPredictCustomPointDf(dm, 1, pseudotime = t)
  tradeSeq:::predictGAM(lpmatrix = X, df = df, pseudotime = ptm, conditions = NULL)
}
XA <- pred_at(t_A); XS <- pred_at(t_star); XB <- pred_at(t_B)
L1 <- as.numeric(XS - XA); L2 <- as.numeric(XS - XB)
betaAll <- rowData(sce)$tradeSeq$beta[[1]]
sigmaAll <- rowData(sce)$tradeSeq$Sigma
G <- nrow(sce)
res <- matrix(NA_real_, G, 4)
for (i in seq_len(G)) {
  b <- as.numeric(betaAll[i, ])
  S <- sigmaAll[[i]]
  if (any(is.na(b)) || is.null(S) || any(is.na(S))) next
  res[i, ] <- c(sum(L1 * b), sqrt(max(drop(t(L1) %*% S %*% L1), 0)), sum(L2 * b), sqrt(max(drop(t(L2) %*% S %*% L2), 0)))
}
out <- data.frame(gene = rownames(sce), est_A = res[, 1], se_A = res[, 2], est_B = res[, 3], se_B = res[, 4])
write.csv(out, file.path(out_dir, "genes.csv"), row.names = FALSE)
write.csv(data.frame(pseudotime = p1, weight = cw[, 1]), file.path(out_dir, "cells.csv"), row.names = FALSE)
write.csv(data.frame(t_A = t_A, t_star = t_star, t_B = t_B, bal_acc = best, n_lineages = length(lin)),
          file.path(out_dir, "points.csv"), row.names = FALSE)
writeLines(c(sprintf("slingshot_s %.2f", t_sling), sprintf("fitgam_s %.2f", t_fit),
             sprintf("total_s %.2f", as.numeric(difftime(Sys.time(), t0, units = "secs"))),
             sprintf("n_genes_fitted %d", G), sprintf("nknots %d", nknots),
             paste("tradeSeq", as.character(packageVersion("tradeSeq"))),
             paste("slingshot", as.character(packageVersion("slingshot")))),
           file.path(out_dir, "meta.txt"))
