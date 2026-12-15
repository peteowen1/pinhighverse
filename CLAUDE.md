# CLAUDE.md — pinhighverse

Golf ratings (PGA Tour / DP World / LIV / Majors), strokes-gained decomposition, tournament simulation, and broadcast swing-biomechanics CV (`pinhigh` R package + `pinhigh_py` Python pipeline).
Read `docs/HOME.md` first; `docs/NEXT-STEPS.md` is the queue and `docs/DECISIONS.md` the engineering log.

## Shape of the Repo
- **Hybrid single git repo.** `pinhigh/` is an installable R package; `src/pinhigh_py/` + `scripts/` is the Python ingestion/CV/modeling stack; `pinhighdata/` is a plain working directory.
- **Branch discipline:** Always commit on `dev`; merge to `main` via PR.
- **No data/models/videos in git:** Parquet lakes, DuckDB databases, and raw video stay gitignored and publish via GitHub Releases (`piggyback`) and Google Drive (`fptpost@gmail.com`).
- **Zero-leakage rule:** Every round-level strokes-gained and field-strength estimate must be computed strictly pre-tournament (never leak same-week field mean or future rounds!).
