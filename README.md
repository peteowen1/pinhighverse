# pinhighverse <img src="man/figures/logo.png" align="right" height="139" alt="pinhigh hex logo" />

Golf analytics, field-strength adjusted strokes-gained skill ratings, Major championship simulation, and historical broadcast golf swing computer-vision biomechanics (`1960–2025`: Persimmon/Balata → Titanium/Pro V1 → Modern Launch-Monitor Era).

Built as a **hybrid single-repo** combining:
- **`pinhigh/` (R package):** Clean `piggyback` + `arrow` Parquet loaders (`load_round_scores()`, `load_swing_cv()`), field-strength adjusted strokes-gained skill ratings (`calculate_golf_skill()`), and course-fit modeling helpers.
- **`src/pinhigh_py/` + `scripts/` (Python):** Tour leaderboard/strokes-gained ingestion, RTX 5070 broadcast swing-pose CV (tempo ratio, X-factor shoulder-hip coil, head stability, spine angle), and `gemini-decision-2` shot-context tagging (driver vs iron vs putt, tee/fairway/rough/bunker, camera angle).
- **`pinhighdata/`:** Local Parquet lake (gitignored; synced via GitHub Releases & Google Drive `fptpost@gmail.com`).

## Quick Start

### R (`pinhigh`)
```r
devtools::install("C:/dev/pinhighverse/pinhigh")
library(pinhigh)

skill <- calculate_golf_skill(rounds_df)
```

### Python (`pinhigh_py`)
```powershell
pip install -e C:\dev\pinhighverse --no-deps
pytest C:\dev\pinhighverse\tests -q
```
