vintage_url <- paste0(
  "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/",
  "fred-md/monthly/2026-11-md.csv"
)
vintage_md5 <- "3174ebcd3899173df83a865e1eaa6275"
source_names <- c("PAYEMS", "HOUST")
nominal_correlations <- c(0.99, 0.95)
number_of_copies <- 10L
cluster_cutoff <- 0.95
first_forecast <- as.Date("1985-02-01")

check_vintage <- function(path) {
  if (!file.exists(path) || unname(tools::md5sum(path)) != vintage_md5) {
    stop("Expected the November 2026 FRED-MD CSV used in the paper: ", path)
  }
}

fetch_vintage <- function(path) {
  if (file.exists(path)) {
    check_vintage(path)
    return(invisible(path))
  }
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  temporary <- tempfile(tmpdir = dirname(path), fileext = ".csv")
  on.exit(unlink(temporary))
  status <- tryCatch(
    suppressWarnings(download.file(vintage_url, temporary, mode = "wb", quiet = TRUE)),
    error = function(e) 1L
  )
  curl <- Sys.which("curl")
  if (status != 0L && nzchar(curl)) {
    status <- system2(curl, c(
      "--fail", "--silent", "--show-error", "--location", "--max-time", "60",
      "--output", shQuote(temporary), shQuote(vintage_url)
    ))
  }
  if (status != 0L) stop("Download the FRED-MD CSV manually and pass its path: ", vintage_url)
  check_vintage(temporary)
  if (!file.rename(temporary, path)) stop("Unable to save the FRED-MD download.")
  invisible(path)
}

lag_difference <- function(x) c(NA_real_, diff(x))

load_vintage <- function(path) {
  check_vintage(path)
  raw <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  code <- as.integer(raw[1L, -1L])
  dates <- as.Date(raw[[1L]][-1L], format = "%m/%d/%Y")
  columns <- lapply(raw[-1L, -1L, drop = FALSE], as.numeric)
  stopifnot(identical(dates, seq(dates[1L], tail(dates, 1L), by = "month")))

  transformed <- Map(function(series, transformation) {
    if (transformation %in% 4:7 && any(series <= 0, na.rm = TRUE)) return(NULL)
    if (transformation %in% 4:6) series <- log(series)
    if (transformation %in% c(2L, 5L)) series <- lag_difference(series)
    if (transformation %in% c(3L, 6L)) series <- lag_difference(lag_difference(series))
    if (transformation == 7L) {
      growth <- c(NA_real_, series[-1L] / head(series, -1L) - 1)
      series <- lag_difference(growth)
    }
    series
  }, columns, code)
  x <- do.call(cbind, transformed[!vapply(transformed, is.null, logical(1L))])
  stopifnot(ncol(x) == 125L, tail(dates, 1L) == as.Date("2026-10-01"))
  list(x = x, dates = dates)
}

load_groups <- function(path, series) {
  mapping <- read.csv(path, stringsAsFactors = FALSE)
  groups <- setNames(mapping$economic_group, mapping$series)[series]
  stopifnot(!anyDuplicated(mapping$series), !anyNA(groups))
  groups
}

make_perturbations <- function(data, path) {
  draws <- read.csv(path, check.names = FALSE)
  stopifnot(identical(as.Date(draws$date), data$dates))
  pre_period <- data$dates >= as.Date("1964-01-01") &
    data$dates <= as.Date("1984-12-01")
  setNames(lapply(source_names, function(source) {
    innovations <- as.matrix(draws[paste0(source, "_", seq_len(number_of_copies))])
    stopifnot(all(is.finite(innovations)))
    x <- data$x[, source]
    historic_scale <- sd(x[pre_period], na.rm = TRUE)
    stopifnot(historic_scale > 0)
    lapply(nominal_correlations, function(rho) {
      x + historic_scale * sqrt(rho^(-2) - 1) * innovations
    })
  }), source_names)
}

choose_pairs <- function(data, groups) {
  pre_period <- data$dates >= as.Date("1964-01-01") &
    data$dates <= as.Date("1984-12-01")
  pre <- data$x[pre_period, , drop = FALSE]
  candidates <- combn(seq_len(ncol(pre)), 2L)
  candidates <- candidates[, groups[candidates[1L, ]] == groups[candidates[2L, ]],
                           drop = FALSE]
  stats <- vapply(seq_len(ncol(candidates)), function(i) {
    sample <- pre[, candidates[, i], drop = FALSE]
    sample <- sample[complete.cases(sample), , drop = FALSE]
    n <- nrow(sample)
    if (n < 200L) return(c(rho = NA_real_, months = n))
    z <- normal_scores(sample)
    c(rho = abs(sum(z[, 1L] * z[, 2L])), months = n)
  }, c(rho = 0, months = 0))
  names <- colnames(pre)
  pairs <- data.frame(
    pre_1985_abs_rho = stats["rho", ],
    left = names[candidates[1L, ]], right = names[candidates[2L, ]],
    economic_group = unname(groups[candidates[1L, ]]), months = stats["months", ]
  )
  pairs <- pairs[order(pairs$pre_1985_abs_rho, pairs$left, pairs$right,
                       decreasing = TRUE, na.last = NA), ]
  selected <- rbind(pairs[1L, ], pairs[which(pairs$economic_group == "Housing")[1L], ])
  rownames(selected) <- NULL
  selected
}
