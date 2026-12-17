omission_designs <- function(pairs) {
  data.frame(
    left = rep(pairs$left, each = 2L),
    right = rep(pairs$right, each = 2L),
    removed = as.vector(t(as.matrix(pairs[, c("left", "right")])))
  )
}

fit_window <- function(data, n, groups, pairs, perturbations) {
  x <- data$x
  dates <- data$dates
  names <- colnames(x)
  designs <- omission_designs(pairs)
  n_designs <- nrow(designs)
  n_methods <- length(methods)
  cells <- c(n_methods, n_designs)
  totals <- matrix(0, n_methods, n_designs)
  group_changes <- indirect_changes <- totals
  baseline_sse <- reduced_sse <- array(0, c(ncol(x), cells))
  counts <- matrix(0L, ncol(x), n_designs)
  correlations <- vector("list", n_designs)
  forecast_months <- matrix(FALSE, nrow(x), n_designs)
  margin_fits <- vector("list", nrow(x))

  for (t in seq.int(n + 1L, nrow(x) - 1L)) {
    month <- dates[t + 1L]
    if (month < first_forecast) next
    rows <- seq.int(t - n, t - 1L)
    y_all <- x[rows + 1L, , drop = FALSE]
    truth <- x[t + 1L, ]
    observed <- is.finite(y_all)
    eligible_targets <- which(is.finite(truth))
    signatures <- apply(observed[, eligible_targets, drop = FALSE], 2L, paste0, collapse = "")
    masks <- split(eligible_targets, factor(signatures, levels = unique(signatures)))
    month_fits <- vector("list", length(masks))

    for (mask_i in seq_along(masks)) {
      ids <- masks[[mask_i]]
      mask <- observed[, ids[1L]]
      train <- rows[mask]
      if (length(train) < 10L) next
      x_train <- x[train, , drop = FALSE]
      keep <- which(colSums(!is.finite(x_train)) == 0L & is.finite(x[t, ]))
      keep <- keep[vapply(keep, function(j) any(x_train[, j] != x_train[1L, j]), logical(1L))]
      if (length(keep) < 2L) next
      train_and_origin <- c(train, t)
      raw <- x[train_and_origin, keep, drop = FALSE]
      original <- distinct_columns(raw)
      reg <- raw[, original, drop = FALSE]
      eligible <- colnames(reg)
      z <- normal_scores(head(raw, -1L))
      zy <- normal_scores(y_all[mask, ids, drop = FALSE])
      base_scores <- z[, original, drop = FALSE]
      correlation <- crossprod(base_scores)
      associations <- crossprod(base_scores, zy)
      labels <- cluster_labels(correlation)
      membership <- group_membership(labels)
      base <- list(labels = labels, membership = membership,
                   fit = cluster_scores(associations, correlation, membership))

      configurations <- expand.grid(rho = seq_along(nominal_correlations),
                                    source = source_names, stringsAsFactors = FALSE)
      margin <- vapply(seq_len(nrow(configurations)), function(i) {
        source <- configurations$source[i]
        position <- match(source, eligible)
        stopifnot(!is.na(position))
        additions <- perturbations[[source]][[configurations$rho[i]]][train_and_origin, , drop = FALSE]
        margin_counts(z, zy, raw, original, base, position, additions)
      }, c(structure = 0L, certified = 0L, cluster_switches = 0L))
      month_fits[[mask_i]] <- data.frame(
        window = n, source = configurations$source,
        nominal_rho = nominal_correlations[configurations$rho], forecast_month = month,
        mask_first_target = ids[1L] - 1L, forecasts = length(ids),
        structure = as.logical(margin["structure", ]), certified = margin["certified", ],
        cluster_switches_given_structure = margin["cluster_switches", ]
      )

      matched <- which(designs$left %in% eligible & designs$right %in% eligible)
      if (!length(matched)) next
      fitted <- make_stump_fitter(head(reg, -1L), y_all[mask, ids, drop = FALSE], tail(reg, 1L))
      all_candidates <- seq_along(eligible)
      roots <- panel_roots(correlation, associations, labels, function(targets) {
        fitted$cart_roots(all_candidates, targets)
      })
      base_error <- (sweep(fitted$predict(roots), 2L, truth[ids]))^2
      root_groups <- matrix(groups[eligible[roots]], nrow = n_methods)

      for (d in matched) {
        removed <- match(designs$removed[d], eligible)
        candidates <- all_candidates[-removed]
        small_corr <- correlation[candidates, candidates, drop = FALSE]
        reduced <- panel_roots(
          small_corr, associations[candidates, , drop = FALSE], cluster_labels(small_corr),
          function(targets) fitted$cart_roots(candidates, targets)
        )
        new_roots <- matrix(candidates[reduced], nrow = n_methods)
        new_error <- (sweep(fitted$predict(new_roots), 2L, truth[ids]))^2
        group_switch <- root_groups != matrix(groups[eligible[new_roots]], nrow = n_methods)
        totals[, d] <- totals[, d] + length(ids)
        group_changes[, d] <- group_changes[, d] + rowSums(group_switch)
        indirect_changes[, d] <- indirect_changes[, d] + rowSums(group_switch & roots != removed)
        baseline_sse[ids, , d] <- baseline_sse[ids, , d] + t(base_error)
        reduced_sse[ids, , d] <- reduced_sse[ids, , d] + t(new_error)
        counts[ids, d] <- counts[ids, d] + 1L
        pair_positions <- match(c(designs$left[d], designs$right[d]), eligible)
        correlations[[d]] <- rbind(correlations[[d]], c(abs(correlation[pair_positions[1L],
                                                                      pair_positions[2L]]), length(ids)))
        forecast_months[t + 1L, d] <- TRUE
      }
    }
    margin_fits[[t + 1L]] <- do.call(rbind, month_fits)
  }

  natural <- lapply(seq_len(n_designs), function(d) {
    present <- counts[, d] > 0L
    ratios <- reduced_sse[present, , d] / baseline_sse[present, , d]
    stopifnot(all(is.finite(ratios)), all(totals[, d] == sum(counts[, d])))
    correlation <- correlations[[d]]
    data.frame(
      window = n, left = designs$left[d], right = designs$right[d], removed = designs$removed[d],
      method = methods, forecasts = totals[, d], months = sum(forecast_months[, d]),
      targets = sum(present), median_train_abs_rho = median(rep(correlation[, 1L], correlation[, 2L])),
      group_switch_share = group_changes[, d] / totals[, d],
      group_switch_without_full_root_removal = indirect_changes[, d] / totals[, d],
      median_mse_one_over_both = apply(ratios, 2L, median),
      p10_mse_one_over_both = apply(ratios, 2L, quantile, probs = .1, names = FALSE),
      p90_mse_one_over_both = apply(ratios, 2L, quantile, probs = .9, names = FALSE),
      share_targets_mse_increase_over_5pct = colMeans(ratios > 1.05)
    )
  })
  list(margin_fits = do.call(rbind, margin_fits), natural = do.call(rbind, natural))
}

summarize_margins <- function(fits) {
  keys <- c("window", "source", "nominal_rho")
  groups <- split(fits, interaction(fits[keys], drop = TRUE, lex.order = TRUE))
  do.call(rbind, lapply(groups, function(block) {
    eligible <- sum(block$forecasts[block$structure])
    certified <- sum(block$certified)
    forecasts <- sum(block$forecasts)
    data.frame(
      block[1L, keys], fits = nrow(block), fits_with_structure = sum(block$structure),
      forecasts = forecasts, forecasts_with_structure = eligible, certified_forecasts = certified,
      certified_given_structure = if (eligible) certified / eligible else NA_real_,
      certified_share_all = certified / forecasts,
      cluster_switches_given_structure = sum(block$cluster_switches_given_structure),
      row.names = NULL
    )
  }))
}

sort_output <- function(table, columns) {
  positions <- do.call(order, unname(as.list(table[columns])))
  table[positions, , drop = FALSE]
}
