#' Load Tour & Major Round-Level Scores and Strokes-Gained Table
#'
#' @param seasons Optional integer vector of seasons to filter.
#' @param tours Optional character vector of tours (e.g. `"PGA"`, `"DPWT"`, `"MAJOR"`).
#' @param data_dir Optional local directory containing `round_scores.parquet`.
#' @return A tibble of round-level scoring and strokes-gained data.
#' @export
load_round_scores <- function(seasons = NULL, tours = NULL, data_dir = NULL) {
  df <- .read_pinhigh_parquet("round_scores.parquet", data_dir = data_dir)
  if (!is.null(seasons) && "season" %in% names(df)) {
    df <- dplyr::filter(df, .data$season %in% seasons)
  }
  if (!is.null(tours) && "tour" %in% names(df)) {
    df <- dplyr::filter(df, toupper(.data$tour) %in% toupper(tours))
  }
  df
}

#' Load Historical Broadcast Golf Swing Computer-Vision Table
#'
#' @param years Optional integer vector of years to filter.
#' @param majors Optional character vector of championships to filter.
#' @param data_dir Optional local directory containing `swing_cv.parquet`.
#' @return A tibble of broadcast swing biomechanics metrics.
#' @export
load_swing_cv <- function(years = NULL, majors = NULL, data_dir = NULL) {
  df <- .read_pinhigh_parquet("swing_cv.parquet", tag = "cv-v1", data_dir = data_dir)
  if (!is.null(years) && "year" %in% names(df)) {
    df <- dplyr::filter(df, .data$year %in% years)
  }
  if (!is.null(majors) && "tournament" %in% names(df)) {
    df <- dplyr::filter(df, tolower(.data$tournament) %in% tolower(majors))
  }
  df
}
