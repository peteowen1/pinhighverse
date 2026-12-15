#' Field-Strength Adjusted Exponentially Decayed Strokes-Gained Skill Rating
#'
#' Computes Bayesian-shrunk, recency-weighted true Strokes Gained per round from a
#' chronological round table with columns `player_id`, `round_id`, `score`
#' (lower is better), and optional `field_strength` (default 0).
#'
#' @param rounds Chronological data frame of player-rounds.
#' @param decay Exponential decay factor per round (default 0.975, ~28-round half-life).
#' @param prior_n Equivalent prior rounds shrunk toward `prior_sg` (default 18).
#' @param prior_sg Replacement-level SG prior (default -0.50 strokes/round).
#' @return A tibble with `player_id`, `true_sg`, `raw_sg`, and `n_rounds`, sorted descending.
#' @export
calculate_golf_skill <- function(rounds, decay = 0.975, prior_n = 18, prior_sg = -0.50) {
  req <- c("player_id", "round_id", "score")
  missing_cols <- setdiff(req, names(rounds))
  if (length(missing_cols) > 0) {
    cli::cli_abort("Missing required columns: {.val {missing_cols}}")
  }
  df <- tibble::as_tibble(rounds)
  if (!"field_strength" %in% names(df)) df$field_strength <- 0

  # Round-level strokes gained relative to same-round field average + field strength
  df <- df |>
    dplyr::group_by(.data$round_id) |>
    dplyr::mutate(
      round_mean = mean(.data$score, na.rm = TRUE),
      sg_round = (.data$round_mean - .data$score) + .data$field_strength
    ) |>
    dplyr::ungroup()

  df |>
    dplyr::group_by(.data$player_id) |>
    dplyr::mutate(
      age = dplyr::n() - dplyr::row_number(),
      wt = decay^.data$age
    ) |>
    dplyr::summarise(
      n_rounds = dplyr::n(),
      eff_rounds = sum(.data$wt, na.rm = TRUE),
      raw_sg = stats::weighted.mean(.data$sg_round, .data$wt, na.rm = TRUE),
      true_sg = (sum(.data$sg_round * .data$wt, na.rm = TRUE) + prior_n * prior_sg) /
        (.data$eff_rounds + prior_n),
      .groups = "drop"
    ) |>
    dplyr::arrange(dplyr::desc(.data$true_sg))
}
