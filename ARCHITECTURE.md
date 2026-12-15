# Architecture — pinhighverse

```
PGA / DP World / Major Scores & ShotLink  +  Broadcast Major Final Rounds (RTX 5070 Pose + gemini-decision-2)
        │  scripts/
        ▼
pinhighdata/  (Zstd Parquet: round_scores.parquet, swing_cv.parquet, player_skill.parquet)
        ├──► GitHub Releases (peteowen1/pinhighverse)  ──► R `pinhigh::load_*()` via piggyback + arrow
        └──► Google Drive 30 TB Lake (fptpost@gmail.com) ──► Archival swing frame Parquet + 6-frame thumbs
```

## Core Pillars
1. **Field-Strength Adjusted Strokes-Gained Ratings:** Iterative ridge / Kalman true-SG estimator separating player skill, course difficulty, wave/weather bias, and exponential recency decay (SG:OTT, SG:APP, SG:ARG, SG:PUTT).
2. **55-Year Broadcast Swing Biomechanics CV (`1970–2025`):** Auto-isolates clean down-the-line & face-on golf swings from Masters / US Open / Open Championship / PGA Championship final-round broadcasts via `YOLO11n-Pose` + `gemini-decision-2` (`gd_camera_angle`, `gd_club_class`, `gd_lie_type`, `gd_is_full_swing`).
3. **72-Hole Monte Carlo Tournament Simulator:** Cut-line modeling, correlated course-fit effects, and closing-market (Polymarket / Kalshi / Pinnacle) calibration benchmarks.
