# scran pooled-deconvolution size factors (used for the Pearson residuals of the coherence test).
# Usage: Rscript scran_sizefactors.R <in_dir>
#   in_dir/counts.mtx (genes x cells, union of job cells), in_dir/jobs.csv (job, cell 1-based)
# Per job: set.seed(1); clusters <- scran::quickCluster(Y, min.size = min(100, floor(ncol / 4)));
#          sf <- scran::calculateSumFactors(Y, clusters = clusters, min.mean = 0.1).
# Jobs with < 100 cells: no pre-clustering, pool sizes capped at ncol / 2 (minimum 2).
# Writes in_dir/sf_<job>.csv (one column 'sf', in the job's cell order).
suppressMessages({library(Matrix); library(scran)})
a <- commandArgs(TRUE)
Y_all <- as(readMM(file.path(a[1], "counts.mtx")), "CsparseMatrix")
jobs <- read.csv(file.path(a[1], "jobs.csv"))
for (j in unique(jobs$job)) {
  jj <- jobs[jobs$job == j, ]
  Y <- Y_all[, jj$cell, drop = FALSE]
  # genes without counts in this job carry no information on the size factors
  Y <- Y[Matrix::rowSums(Y) > 0, , drop = FALSE]
  n <- ncol(Y)
  set.seed(1)
  if (n >= 100) {
    cl <- scran::quickCluster(Y, min.size = min(100, floor(n / 4)))
    sf <- scran::calculateSumFactors(Y, clusters = cl, min.mean = 0.1)
  } else {
    sizes <- unique(pmax(2, pmin(seq(21, 101, 5), floor(n / 2))))
    sf <- scran::calculateSumFactors(Y, sizes = sizes, min.mean = 0.1)
  }
  write.csv(data.frame(sf = sf), file.path(a[1], sprintf("sf_%d.csv", j)), row.names = FALSE)
}
