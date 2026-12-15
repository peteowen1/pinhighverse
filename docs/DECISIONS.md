# Decisions Log — pinhighverse

- **D-01 (2026-12-15):** Created `pinhighverse` as a hybrid single-repo (`pinhigh/` R package + `src/pinhigh_py/` Python stack + gitignored `pinhighdata/` Parquet lake).
- **D-02 (2026-12-15):** Standardized core skill metric on **Field-Strength Adjusted Strokes Gained per Round** (`adj_sg = field_avg_score - player_score + field_strength`, exponentially decayed across chronological rounds with shrinkage toward tour replacement level).
