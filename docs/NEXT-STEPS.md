# Next Steps — pinhighverse

1. Build PGA Tour / Major round-level score + strokes-gained scraper (`scripts/01_ingest_tour_rounds.py`) -> `pinhighdata/round_scores.parquet`.
2. Build pre-resolved YouTube catalog of 1970–2025 Masters, US Open, Open Championship & PGA Championship final-round broadcasts (CPU-only, matching `sports-forensics`).
3. Build `gpu_golf_swing_turbo.py` (`YOLO11n-Pose` + `gemini-decision-2` full-swing/club/camera gate) measuring 55 years of swing tempo, hip-shoulder coil, spine tilt, and head stability.
4. Fit iterative field-strength adjusted SG skill model + 72-hole tournament simulator and benchmark OOS vs closing markets. (**DONE 2026-12-29:** `hier_ridge.py`, `D-03`, locked `2025-2026` `TWO_BALLS` `422/422` beats BF Close via `Tie` runner `p=0.040`!)
5. Add Open-Meteo daily course wind/rain/gusts + major-championship rough variance prior (e.g., U.S. Open `0/28` ties vs Masters/PGA/Players) to tighten `TWO_BALLS` `Tie` dispersion and check `TOP_20`/`TOP_10`/`WINNER` with strict liquidity overround filtering (`0.92*k..1.12*k`).
6. Wire `hier_ridge.py` into live Betfair Golf `TWO_BALLS` & Masters 2027 outright monitoring (`A$99.2k` live!).
