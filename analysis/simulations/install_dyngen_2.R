# Second pass: proxyC 0.6.0 (CRAN) needs arma::fill::nan, absent from RcppArmadillo 15.0.2.1's Armadillo;
# install the archived proxyC 0.5.2, then the remaining dyngen dependencies.
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 2)
lib <- .libPaths()[1]
install.packages("https://cloud.r-project.org/src/contrib/Archive/proxyC/proxyC_0.5.2.tar.gz", repos = NULL, type = "source", lib = lib)
miss <- setdiff(c("dynutils", "GillespieSSA2", "lmds", "dyngen"), rownames(installed.packages()))
install.packages(miss, lib = lib, dependencies = FALSE)
ok <- requireNamespace("dyngen", quietly = TRUE)
cat("dyngen loads:", ok, "\n")
if (ok) for (p in c("dyngen", "GillespieSSA2", "dynutils", "proxyC", "lmds")) cat(p, as.character(packageVersion(p)), "\n")
