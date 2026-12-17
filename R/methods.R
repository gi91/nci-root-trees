normal_scores <- function(x) {
  n <- nrow(x)
  z <- apply(x, 2L, function(column) qnorm(rank(column, ties.method = "average") / (n + 1)))
  z <- sweep(z, 2L, colMeans(z))
  norm <- sqrt(colSums(z^2))
  norm[norm == 0] <- 1
  sweep(z, 2L, norm, "/")
}

distinct_columns <- function(x) which(!duplicated(t(x), MARGIN = 1L))

cluster_labels <- function(correlation) {
  if (ncol(correlation) == 1L) return(1L)
  dissimilarity <- 1 - abs(correlation)
  dissimilarity[dissimilarity < 0] <- 0
  cutree(hclust(as.dist(dissimilarity), method = "complete"), h = 1 - cluster_cutoff)
}

group_membership <- function(labels) {
  outer(labels, unique(labels), "==")
}

cluster_scores <- function(associations, correlation, membership) {
  averages <- sweep(membership * 1, 2L, colSums(membership), "/")
  association <- crossprod(averages, abs(associations))
  links <- crossprod(averages, abs(correlation) %*% averages)
  diag(links) <- 0
  list(a = association, links = links, scores = association * (links %*% association),
       averages = averages)
}

winning_rows <- function(x) max.col(t(x), ties.method = "first")

balanced_roots <- function(associations, correlation, labels) {
  member <- group_membership(labels)
  fit <- cluster_scores(associations, correlation, member)
  winners <- winning_rows(fit$scores)
  permitted <- member[, winners, drop = FALSE]
  within <- abs(associations)
  within[!permitted] <- -Inf
  roots <- winning_rows(within)
  fallback <- colSums(fit$scores != 0) == 0
  roots[fallback] <- winning_rows(abs(associations[, fallback, drop = FALSE]))
  roots
}

margin_counts <- function(z, zy, raw, original, base, source, additions) {
  augmented <- distinct_columns(cbind(raw, additions))
  p <- length(original)
  stopifnot(identical(augmented[seq_len(p)], original))
  z_all <- cbind(z, normal_scores(head(additions, -1L)))[, augmented, drop = FALSE]
  correlation_all <- crossprod(z_all)
  labels <- cluster_labels(correlation_all)
  old <- seq_len(p)
  new <- p + seq_len(number_of_copies)
  same_partition <- identical(outer(labels[old], labels[old], "=="),
                              outer(base$labels, base$labels, "=="))
  structure <- same_partition && length(augmented) == p + number_of_copies &&
    all(labels[new] == labels[source])
  if (!structure) return(c(structure = 0L, certified = 0L, cluster_switches = 0L))

  membership <- base$membership
  group <- which(membership[source, ])
  alpha <- number_of_copies / (sum(membership[, group]) + number_of_copies)
  fit <- base$fit
  others <- seq_len(nrow(fit$links)) != group
  associations_all <- crossprod(z_all, zy)
  epsilon_a <- abs(colMeans(abs(associations_all[new, , drop = FALSE])) - fit$a[group, ])
  average_new_links <- colMeans(abs(correlation_all[new, old, drop = FALSE]))
  copy_links <- drop(average_new_links %*% fit$averages)
  epsilon_m <- max(c(0, abs(copy_links[others] - fit$links[group, others])))
  weights <- fit$a
  weights[group, ] <- colSums(weights[others, , drop = FALSE])
  bounds <- sweep(weights, 2L, alpha * (epsilon_a + epsilon_m), "*")
  winners <- winning_rows(fit$scores)
  winner_cells <- cbind(winners, seq_len(ncol(zy)))
  slack <- sweep(-fit$scores - bounds, 2L,
                 fit$scores[winner_cells] - bounds[winner_cells], "+")
  slack[winner_cells] <- Inf
  passes <- colSums(slack <= 0) == 0 & fit$scores[winner_cells] > 0
  new_roots <- balanced_roots(associations_all, correlation_all, labels)
  original_representatives <- which(!duplicated(base$labels))
  switches <- labels[new_roots] != labels[original_representatives[winners]]
  stopifnot(!any(passes & switches))
  c(structure = 1L, certified = sum(passes), cluster_switches = sum(switches))
}

methods <- c("Marginal", "NCI-D", "Balanced NCI")

panel_roots <- function(correlation, associations, labels, cart_roots) {
  absolute <- abs(associations)
  links <- abs(correlation)
  diag(links) <- 0
  roots <- rbind(
    winning_rows(absolute),
    winning_rows(absolute * (links %*% absolute)),
    balanced_roots(associations, correlation, labels)
  )
  no_signal <- colSums(absolute != 0) == 0
  if (any(no_signal)) roots[, no_signal] <- rep(cart_roots(no_signal), each = nrow(roots))
  roots
}

make_stump_fitter <- function(x, y, next_x) {
  n <- nrow(x)
  means <- colMeans(y)
  centered <- sweep(y, 2L, means)
  indices <- seq_len(ncol(y))
  positions <- seq.int(5L, n - 5L)
  gain_weight <- n / (positions * (n - positions))
  orders <- apply(x, 2L, order, method = "radix")
  cache <- matrix(NA_real_, ncol(x), ncol(y))

  split_for <- function(j, targets) {
    order_j <- orders[, j]
    sorted_x <- x[order_j, j]
    sums <- apply(centered[order_j, targets, drop = FALSE], 2L, cumsum)[positions, , drop = FALSE]
    gain <- gain_weight * sums^2
    gain[sorted_x[positions] == sorted_x[positions + 1L], ] <- -Inf
    best <- winning_rows(gain)
    cells <- cbind(best, seq_along(targets))
    left_size <- positions[best]
    left_sum <- sums[cells]
    threshold <- sorted_x[left_size] + (sorted_x[left_size + 1L] - sorted_x[left_size]) / 2
    delta <- ifelse(next_x[j] <= threshold, left_sum / left_size, -left_sum / (n - left_size))
    delta[!is.finite(gain[cells])] <- 0
    list(gain = gain[cells], forecast = means[targets] + delta)
  }

  list(
    predict = function(roots) {
      for (j in unique(as.vector(roots))) {
        targets <- indices[colSums(roots == j) > 0 & is.na(cache[j, ])]
        if (length(targets)) cache[j, targets] <<- split_for(j, targets)$forecast
      }
      matrix(cache[cbind(as.vector(roots), rep(indices, each = nrow(roots)))],
             nrow = nrow(roots))
    },
    cart_roots = function(candidates, targets) {
      target_indices <- which(targets)
      gains <- vapply(candidates, function(j) split_for(j, target_indices)$gain,
                      numeric(length(target_indices)))
      if (length(target_indices) == 1L) return(which.max(gains))
      max.col(gains, ties.method = "first")
    }
  )
}
