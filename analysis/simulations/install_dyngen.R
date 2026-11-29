# Install dyngen (CRAN 1.1.1) and its missing dependencies into the first library of .libPaths() only.
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 2)
lib <- .libPaths()[1]
cat("library:", lib, "\n")
ap <- available.packages()
deps <- tools::package_dependencies("dyngen", db = ap, which = c("Depends", "Imports", "LinkingTo"), recursive = TRUE)[["dyngen"]]
miss <- setdiff(c(deps, "dyngen"), rownames(installed.packages()))
cat("installing:", paste(miss, collapse = " "), "\n")
install.packages(miss, lib = lib, dependencies = FALSE)
ok <- requireNamespace("dyngen", quietly = TRUE)
cat("dyngen loads:", ok, "\n")
if (ok) cat("dyngen version:", as.character(packageVersion("dyngen")), "\n")
