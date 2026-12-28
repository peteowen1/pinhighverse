"""Ingest real PGA Tour & Major round-level scores (2022-2026) via ESPN public API.

Pure-CPU ingestion from ESPN's public PGA Tour scoreboard & leaderboard endpoints.
Computes iterative field-strength adjustment per round and calls
`pinhigh_py.calculate_golf_skill()` to generate Bayesian-shrunk, recency-weighted
True Strokes Gained ratings.

Writes typed Zstd Parquet files:
  - pinhighdata/round_scores.parquet  (chronological individual 18-hole stroke-play rounds)
  - pinhighdata/player_skill.parquet  (True SG rankings via pinhigh_py.calculate_golf_skill)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pinhigh_py.paths import DATA_DIR, ROOT
from pinhigh_py.ratings import calculate_golf_skill

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard"
LEADERBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/golf/leaderboard"
CACHE_DIR = ROOT / "raw_cache" / "espn_pga"

HEADERS = {"User-Agent": "pinhighverse-ingest/1.0 (+https://github.com/peteowen1/pinhighverse)"}

MAJOR_KEYWORDS = (
    "masters tournament",
    "pga championship",
    "u.s. open",
    "the open championship",
    "the open",
)

EXCLUDE_EVENT_KEYWORDS = (
    "zurich classic",
    "match play",
    "barracuda championship",
    "qbe shootout",
    "grant thornton",
    "pnc championship",
    "presidents cup",
    "ryder cup",
    "showdown",
    "the match",
    "skins",
    "q-school",
)


def make_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.headers.update(HEADERS)
    return sess


def is_major_event(name: str) -> bool:
    nl = name.lower().strip()
    if nl == "the open" or nl.startswith("the open "):
        return True
    return any(k in nl for k in MAJOR_KEYWORDS[:-1])


def is_excluded_event(name: str) -> bool:
    nl = name.lower().strip()
    return any(k in nl for k in EXCLUDE_EVENT_KEYWORDS)


def fetch_season_calendar(sess: requests.Session, season: int, refresh: bool = False) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"calendar_{season}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    resp = sess.get(SCOREBOARD_URL, params={"dates": str(season)}, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    cal = data.get("leagues", [{}])[0].get("calendar", [])
    cache_path.write_text(json.dumps(cal), encoding="utf-8")
    return cal


def fetch_event_leaderboard(
    sess: requests.Session,
    event_id: str,
    refresh: bool = False,
) -> dict[str, Any] | None:
    ev_dir = CACHE_DIR / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ev_dir / f"{event_id}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        resp = sess.get(
            LEADERBOARD_URL,
            params={"league": "pga", "event": str(event_id)},
            timeout=25,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        cache_path.write_text(json.dumps(data), encoding="utf-8")
        return data
    except Exception:
        return None


def parse_event_rounds(payload: dict[str, Any], season: int) -> list[dict[str, Any]]:
    events = payload.get("events", [])
    if not events:
        return []
    ev = events[0]
    event_id = str(ev.get("id", "")).strip()
    name = str(ev.get("name", "")).strip()
    if not event_id or not name or is_excluded_event(name):
        return []

    status_name = ev.get("status", {}).get("type", {}).get("name", "")
    if status_name not in ("STATUS_FINAL", "STATUS_IN_PROGRESS"):
        return []

    start_date_raw = str(ev.get("date", ""))[:10]
    start_dt = pd.to_datetime(start_date_raw, errors="coerce")
    if pd.isna(start_dt):
        return []

    comps = ev.get("competitions", [])
    if not comps:
        return []
    comp = comps[0]
    competitors = comp.get("competitors", [])
    if len(competitors) < 15:
        return []

    major = is_major_event(name)
    tour = "MAJOR" if major else "PGA"

    rows: list[dict[str, Any]] = []
    for c in competitors:
        athlete = c.get("athlete", {}) or {}
        player_name = str(athlete.get("displayName", "")).strip()
        espn_pid = str(c.get("id", athlete.get("id", ""))).strip()
        if not player_name or not espn_pid:
            continue
        # Skip team competitors (contain "/" in name)
        if "/" in player_name:
            continue

        pos_val = ""
        st = c.get("status", {}) or {}
        if isinstance(st, dict):
            pos_val = str(st.get("position", {}).get("displayName", st.get("displayValue", "")) or "")

        for ls in c.get("linescores", []) or []:
            period = ls.get("period")
            val = ls.get("value")
            if period not in (1, 2, 3, 4) or val is None:
                continue
            try:
                score = float(val)
            except (TypeError, ValueError):
                continue
            # Valid 18-hole stroke-play round bounds (filters incomplete/0/Stableford rounds)
            if not (55.0 <= score <= 95.0):
                continue

            rd_date = (start_dt + pd.Timedelta(days=int(period) - 1)).strftime("%Y-%m-%d")
            rows.append({
                "season": int(season),
                "tour": tour,
                "event_id": event_id,
                "tournament": name,
                "is_major": major,
                "date": rd_date,
                "round_num": int(period),
                "round_id": f"{event_id}_R{int(period)}",
                "espn_player_id": espn_pid,
                "player_id": player_name,
                "score": score,
                "finish_pos": pos_val,
            })
    return rows


def estimate_field_strength(rounds: pd.DataFrame, n_iter: int = 6) -> pd.DataFrame:
    """Iteratively estimate round-level field strength (centered around 0.0 SG/rd)."""
    df = rounds.copy()
    df["field_strength"] = 0.0

    for _ in range(n_iter):
        skill = calculate_golf_skill(df, decay=0.975, prior_n=18.0, prior_sg=-0.50)
        sg_map = skill.set_index("player_id")["true_sg"]
        player_sg = df["player_id"].map(sg_map).fillna(-0.50)
        raw_fs = player_sg.groupby(df["round_id"]).transform("mean")
        # Center field strength across all player-rounds so tour average remains 0.0
        df["field_strength"] = (raw_fs - raw_fs.mean()).round(5)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PGA Tour & Major round scores from ESPN API.")
    parser.add_argument("--start-season", type=int, default=2022, help="First PGA season year (default 2022).")
    parser.add_argument("--end-season", type=int, default=2026, help="Last PGA season year (default 2026).")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent HTTP workers (default 10).")
    parser.add_argument("--refresh", action="store_true", help="Ignore local JSON cache and re-fetch.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sess = make_session()

    event_jobs: list[tuple[int, str, str]] = []
    seen_ids: set[str] = set()
    for season in range(args.start_season, args.end_season + 1):
        cal = fetch_season_calendar(sess, season, refresh=args.refresh)
        kept = 0
        for item in cal:
            eid = str(item.get("id", "")).strip()
            label = str(item.get("label", "")).strip()
            if not eid or eid in seen_ids or is_excluded_event(label):
                continue
            seen_ids.add(eid)
            event_jobs.append((season, eid, label))
            kept += 1
        print(f"Season {season}: {len(cal)} calendar items -> {kept} individual stroke-play candidates", flush=True)

    print(f"Fetching {len(event_jobs)} PGA Tour & Major event leaderboards ({args.workers} workers)...", flush=True)
    all_rows: list[dict[str, Any]] = []
    completed_events = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(fetch_event_leaderboard, sess, eid, args.refresh): (season, eid, label)
            for season, eid, label in event_jobs
        }
        for fut in as_completed(futs):
            season, eid, _label = futs[fut]
            payload = fut.result()
            if not payload:
                continue
            rows = parse_event_rounds(payload, season=season)
            if rows:
                all_rows.extend(rows)
                completed_events += 1

    if not all_rows:
        raise RuntimeError("No valid golf round scores were parsed from ESPN API.")

    df = pd.DataFrame(all_rows)

    # Deduplicate (round_id, player_id) and require >= 15 players per round
    df = df.drop_duplicates(subset=["round_id", "player_id"], keep="first")
    rd_counts = df.groupby("round_id")["score"].transform("count")
    df = df[rd_counts >= 15].copy()

    # Strict chronological ordering for exponential decay
    df = df.sort_values(["date", "event_id", "round_num", "player_id"]).reset_index(drop=True)

    df["field_size"] = df.groupby("round_id")["score"].transform("count").astype("int32")
    df["round_mean_score"] = df.groupby("round_id")["score"].transform("mean").round(4)

    # Iterative field-strength adjustment
    df = estimate_field_strength(df, n_iter=6)

    # Enforce clean dtypes
    df["season"] = df["season"].astype("int32")
    df["round_num"] = df["round_num"].astype("int8")
    df["is_major"] = df["is_major"].astype("bool")
    df["score"] = df["score"].astype("float64")
    df["field_strength"] = df["field_strength"].astype("float64")

    rounds_pq = DATA_DIR / "round_scores.parquet"
    df.to_parquet(rounds_pq, index=False, compression="zstd")
    print(
        f"Saved {len(df):,} player-rounds across {completed_events} events & {df['round_id'].nunique():,} rounds "
        f"({df['date'].min()} to {df['date'].max()}, {df['player_id'].nunique():,} players) -> "
        f"{rounds_pq} ({rounds_pq.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )

    skill = calculate_golf_skill(df)
    # Enrich player_skill with player metadata without altering true_sg / raw_sg / eff_rounds / n_rounds
    meta = df.groupby("player_id", as_index=False).agg(
        espn_player_id=("espn_player_id", "last"),
        events=("event_id", "nunique"),
        major_rounds=("is_major", "sum"),
        scoring_avg=("score", "mean"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    meta["scoring_avg"] = meta["scoring_avg"].round(3)
    skill_full = skill.merge(meta, on="player_id", how="left")
    skill_full.insert(0, "rank", np.arange(1, len(skill_full) + 1, dtype=np.int32))

    skill_pq = DATA_DIR / "player_skill.parquet"
    skill_full.to_parquet(skill_pq, index=False, compression="zstd")
    print(
        f"Saved {len(skill_full):,} rated golfers -> {skill_pq} ({skill_pq.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )

    print("\n=== Top 20 True Strokes-Gained Golfers (Field-Strength Adjusted) ===")
    show_cols = ["rank", "player_id", "true_sg", "raw_sg", "n_rounds", "eff_rounds", "major_rounds", "scoring_avg", "last_date"]
    print(skill_full[show_cols].head(20).to_string(index=False))

    print("\n=== Strongest Tournament Fields (Mean Field Strength, SG/rd) ===")
    ev_fs = (
        df.groupby(["season", "tournament", "tour"], as_index=False)
        .agg(field_strength=("field_strength", "mean"), rounds=("round_id", "nunique"), player_rounds=("score", "count"))
        .sort_values("field_strength", ascending=False)
    )
    print(ev_fs.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
