latex_table <- function(path, caption, label, alignment, headings, rows) {
  writeLines(c(
    "\\begin{table}[htbp]\\centering\\small",
    paste0("\\caption{", caption, "}"),
    paste0("\\label{", label, "}"),
    paste0("\\begin{tabular}{", alignment, "}\\toprule"),
    paste0(headings, " \\\\"),
    "\\midrule",
    paste0(rows, " \\\\"),
    "\\bottomrule\\end{tabular}",
    "\\end{table}"
  ), path, useBytes = TRUE)
}

write_tables <- function(margins, natural, output) {
  count <- function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE)
  eligible <- margins[margins$nominal_rho == 0.99, ]
  margin_rows <- with(eligible, sprintf(
    "%d & %s & %d/%d & %s & %s & %.2f & %.2f",
    window, source, fits_with_structure, fits,
    count(forecasts_with_structure), count(certified_forecasts),
    100 * certified_given_structure, 100 * certified_share_all
  ))
  latex_table(
    file.path(output, "tab_cluster_margin.tex"),
    paste(
      "Coverage of the sufficient margin condition for ten near copies at",
      "$\\rho_0=0.99$ and clustering cutoff $0.95$. A fit is a forecast month and",
      "distinct set of training rows. The last two columns give the percentage",
      "of forecasts certified among those satisfying the cluster requirements and",
      "among all 62,464 forecasts in each design, respectively."
    ),
    "tab:cluster-margin", "rlrrrrr",
    "$n$ & Source & Fits with structure & Eligible forecasts & Certified & Cond. (\\%) & All (\\%)",
    margin_rows
  )

  keys <- c("window", "left", "right", "removed")
  blocks <- split(natural, interaction(natural[keys], lex.order = TRUE, drop = TRUE))
  natural_rows <- vapply(blocks, function(block) {
    block <- block[match(methods, block$method), ]
    paste(c(
      block$window[1L], block$removed[1L], sprintf("%.3f", block$median_train_abs_rho[1L]),
      sprintf("%.2f", 100 * block$group_switch_share),
      sprintf("%.4f", block$median_mse_one_over_both)
    ), collapse = " & ")
  }, character(1L))
  latex_table(
    file.path(output, "tab_fred_natural_pairs.tex"),
    paste(
      "Removing one of two similar FRED-MD predictors. The comparison uses 62,464",
      "forecasts per row and keeps the outcome and forecast dates fixed.",
      "$|\\hat\\rho|$ is the median absolute normal-score correlation of the pair",
      "across the matched forecasts. Group changes are measured against the same",
      "rule fitted with both predictors. MSE entries are medians across the 125",
      "targets of the ratio of MSE after removal to MSE with both predictors."
    ),
    "tab:fred-natural-pairs", "rlrrrrrrr",
    c(paste0("$n$ & Removed & $|\\hat\\rho|$ & \\multicolumn{3}{c}{Group changes (\\%)}",
             " & \\multicolumn{3}{c}{Median MSE ratio}"),
      " &  &  & Marg. & NCI-D & Bal. & Marg. & NCI-D & Bal."),
    natural_rows
  )
}
