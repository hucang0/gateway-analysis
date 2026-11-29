# dyngen run for the dwell-time experiment (Methods, "Simulations", dyngen).
# Usage: Rscript dyngen_run.R <seed> <speed> <out_dir>
# Linear backbone; the kinetics of the B-module TFs (the sB -> sC transition) are scaled by `speed`
# (transcription, splicing, translation x speed; mRNA and protein half-lives / speed), so steady-state levels
# are unchanged and the transition runs about `speed` times faster; total simulated time is fixed.
# Output: all post-burn census states (true molecule counts, mRNA = premrna + mrna) and their gold-standard
# progression; cell sampling and capture are done in Python (dyngen_data.py).
suppressMessages({ library(dyngen); library(dplyr); library(Matrix) })
a <- commandArgs(TRUE)
seed <- as.integer(a[1]); speed <- as.numeric(a[2]); out_dir <- a[3]
NUM_SIM <- 16; CENSUS <- 1; TOTAL_TIME <- 800; NUM_TARGETS <- 60; NUM_HKS <- 60
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
set.seed(seed)
t0 <- proc.time()[["elapsed"]]
bb <- backbone_linear()
sampler <- function(feature_info, feature_network, cache_dir = NULL, verbose = FALSE) {
  fi <- dyngen:::.kinetics_default_genes_sampler(feature_info, feature_network, cache_dir, verbose)
  b <- !is.na(fi$module_id) & grepl("^B[0-9]+$", fi$module_id)
  fi$transcription_rate[b] <- fi$transcription_rate[b] * speed
  fi$translation_rate[b] <- fi$translation_rate[b] * speed
  fi$splicing_rate[b] <- fi$splicing_rate[b] * speed
  fi$mrna_halflife[b] <- fi$mrna_halflife[b] / speed
  fi$protein_halflife[b] <- fi$protein_halflife[b] / speed
  fi
}
kp <- kinetics_default()
kp$sampler_tfs <- sampler
cfg <- initialise_model(
  backbone = bb, num_cells = 1000, num_tfs = nrow(bb$module_info), num_targets = NUM_TARGETS, num_hks = NUM_HKS,
  kinetics_params = kp,
  simulation_params = simulation_default(total_time = TOTAL_TIME, census_interval = CENSUS,
                                         experiment_params = simulation_type_wild_type(num_simulations = NUM_SIM),
                                         compute_dimred = FALSE),
  num_cores = 1, verbose = FALSE, download_cache_dir = out_dir)
m <- generate_tf_network(cfg)
m <- generate_feature_network(m)
m <- generate_kinetics(m)
m <- generate_gold_standard(m)
m <- generate_cells(m)
meta <- m$simulations$meta
keep <- which(meta$sim_time >= 0)
fi <- m$feature_info
C <- m$simulations$counts
mol <- C[keep, fi$mol_premrna, drop = FALSE] + C[keep, fi$mol_mrna, drop = FALSE]
colnames(mol) <- fi$feature_id
mol <- as(mol, "CsparseMatrix")
writeMM(mol, file.path(out_dir, "molecules.mtx"))
write.csv(meta[keep, c("simulation_i", "sim_time", "from", "to", "time")], file.path(out_dir, "states.csv"), row.names = FALSE)
write.csv(fi[, c("feature_id", "module_id", "is_tf", "is_hk", "transcription_rate", "mrna_halflife", "protein_halflife")],
          file.path(out_dir, "features.csv"), row.names = FALSE)
writeLines(c(sprintf("seconds %.1f", proc.time()[["elapsed"]] - t0), sprintf("total_time %s", m$simulation_params$total_time),
             sprintf("burn_time %s", m$simulation_params$burn_time), sprintf("speed %s", speed), sprintf("seed %d", seed)),
           file.path(out_dir, "info.txt"))
cat("done", proc.time()[["elapsed"]] - t0, "\n")
