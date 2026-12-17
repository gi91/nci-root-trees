#!/usr/bin/env Rscript

script <- grep("^--file=", commandArgs(), value = TRUE)
if (!length(script)) stop("Run this file with Rscript.")
root <- dirname(normalizePath(sub("^--file=", "", script[1L])))
for (module in c("data.R", "methods.R", "forecast.R", "tables.R")) {
  source(file.path(root, module), encoding = "UTF-8")
}

arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) > 2L || any(arguments %in% c("--help", "-h"))) {
  cat("Usage: Rscript R/run_checks.R [FRED-MD-CSV] [output-directory]\n")
  quit(status = if (length(arguments) > 2L) 1L else 0L)
}

repository <- dirname(root)
vintage <- if (length(arguments)) arguments[1L] else file.path(repository, "data", "fred-md", "2026", "2026-11-md.csv")
output <- if (length(arguments) >= 2L) arguments[2L] else file.path(repository, "regenerated", "r_checks")
fetch_vintage(vintage)
dir.create(output, recursive = TRUE, showWarnings = FALSE)

data <- load_vintage(vintage)
groups <- load_groups(file.path(root, "data", "fredmd_groups.csv"), colnames(data$x))
pairs <- choose_pairs(data, groups)
perturbations <- make_perturbations(data, file.path(root, "data", "near_copy_innovations.csv"))
cat("Pairs selected using the pre-evaluation period:\n")
print(pairs, row.names = FALSE)

fit <- function(n) {
  result <- fit_window(data, n, groups, pairs, perturbations)
  message("Completed the ", n, "-month window.")
  result
}
windows <- c(60L, 120L)
results <- if (.Platform$OS.type == "unix") {
  parallel::mclapply(windows, fit, mc.cores = 2L)
} else {
  lapply(windows, fit)
}
failure <- vapply(results, inherits, logical(1L), "try-error")
if (any(failure)) stop("At least one window failed: ", results[[which(failure)[1L]]])

fits <- do.call(rbind, lapply(results, `[[`, "margin_fits"))
margins <- sort_output(summarize_margins(fits), c("window", "source", "nominal_rho"))
natural <- sort_output(do.call(rbind, lapply(results, `[[`, "natural")),
                       c("window", "left", "right", "removed", "method"))
write.csv(pairs, file.path(output, "selected_pairs.csv"), row.names = FALSE)
write.csv(fits, file.path(output, "margin_by_fit.csv"), row.names = FALSE)
write.csv(margins, file.path(output, "margin_summary.csv"), row.names = FALSE, na = "")
write.csv(natural, file.path(output, "natural_pairs_summary.csv"), row.names = FALSE)
write_tables(margins, natural, output)
