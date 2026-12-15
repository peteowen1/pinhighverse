test_that("calculate_golf_skill ranks lower-scoring players higher and shrinks small samples", {
  rounds <- tibble::tibble(
    player_id = c(rep("Scheffler", 6), rep("Rory", 6), rep("Rookie", 1), rep("FieldAvg", 6)),
    round_id = c(1:6, 1:6, 6, 1:6),
    score = c(67, 68, 67, 68, 67, 68, 69, 70, 69, 70, 69, 70, 67, 72, 72, 72, 72, 72, 72)
  )
  out <- calculate_golf_skill(rounds)
  expect_equal(out$player_id[[1]], "Scheffler")
  expect_true(out$true_sg[out$player_id == "Scheffler"] > out$true_sg[out$player_id == "Rookie"])
  expect_true(out$true_sg[out$player_id == "Scheffler"] > out$true_sg[out$player_id == "FieldAvg"])
})
