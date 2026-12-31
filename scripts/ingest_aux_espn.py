"""Ingest Korn Ferry Tour (ESPN 'ntw') 2022-2026 rounds & PGA prior-season byathlete stats (2022-2025).

Saves strictly to gitignored cache under C:\\dev\\pinhighverse\\raw_cache\\ (single-threaded / low RAM).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, r"C:\dev\pinhighverse\src")
import pinhigh_py.hier_ridge as hr

CACHE_NTW = Path(r"C:\dev\pinhighverse\raw_cache\espn_ntw")
CACHE_STATS = Path(r"C:\dev\pinhighverse\raw_cache\espn_stats")
OUT_NTW = Path(r"C:\dev\pinhighverse\pinhighdata\ntw_rounds_2022_2026.parquet")
OUT_STATS = Path(r"C:\dev\pinhighverse\pinhighdata\pga_season_stats_2022_2025.parquet")


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8))
    s.headers["User-Agent"] = "Mozilla/5.0 pinhighverse-research/1.0"
    return s


def fetch_ntw_event(sess: requests.Session, eid: str) -> dict | None:
    ev_dir = CACHE_NTW / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    fp = ev_dir / f"{eid}.json"
    if fp.exists():
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    try:
        r = sess.get(
            "https://site.api.espn.com/apis/site/v2/sports/golf/leaderboard",
            params={"league": "ntw", "event": str(eid)},
            timeout=25,
        )
        if r.status_code != 200:
            return None
        d = r.json()
        fp.write_text(json.dumps(d), encoding="utf-8")
        return d
    except Exception:
        return None


def ingest_ntw(sess: requests.Session) -> None:
    CACHE_NTW.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, str]] = []
    seen: set[str] = set()
    for yr in range(2022, 2027):
        cp = CACHE_NTW / f"calendar_{yr}.json"
        if cp.exists():
            cal = json.loads(cp.read_text(encoding="utf-8"))
        else:
            r = sess.get(
                "https://site.api.espn.com/apis/site/v2/sports/golf/ntw/scoreboard",
                params={"dates": str(yr)},
                timeout=25,
            )
            r.raise_for_status()
            cal = r.json().get("leagues", [{}])[0].get("calendar", [])
            cp.write_text(json.dumps(cal), encoding="utf-8")
        for it in cal:
            eid = str(it.get("id", "")).strip()
            if eid and eid not in seen:
                seen.add(eid)
                jobs.append((yr, eid))
    print(f"NTW jobs: {len(jobs)}", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_ntw_event, sess, eid): (yr, eid) for yr, eid in jobs}
        for fut in as_completed(futs):
            yr, eid = futs[fut]
            d = fut.result()
            if not d or not d.get("events"):
                continue
            ev = d["events"][0]
            ev_name = str(ev.get("name", "")).strip()
            sdate = str(ev.get("date", ""))[:10]
            courses = ev.get("courses") or []
            c_name = str(courses[0].get("name", "")).strip() if courses else ev_name
            c_par = float(courses[0].get("shotsToPar") or 72.0) if courses else 72.0
            if not (68.0 <= c_par <= 74.0):
                c_par = 72.0
            comps = ev.get("competitions") or []
            if not comps:
                continue
            competitors = comps[0].get("competitors") or []
            if len(competitors) < 20:
                continue
            for ct in competitors:
                ath = ct.get("athlete") or {}
                pname = str(ath.get("displayName", "")).strip()
                pid = str(ct.get("id", ath.get("id", ""))).strip()
                if not pname or not pid or "/" in pname:
                    continue
                st = ct.get("status") or {}
                pos_txt = str((st.get("position") or {}).get("displayName", "") or "")
                try:
                    fpos = float(str(pos_txt).replace("T", ""))
                except Exception:
                    fpos = np.nan
                made = 1 if (str(st.get("type", {}).get("name", "")) != "STATUS_CUT" and len(ct.get("linescores") or []) >= 3) else 0
                for ls in ct.get("linescores") or []:
                    rn = ls.get("period")
                    val = ls.get("value")
                    if rn not in (1, 2, 3, 4) or val is None:
                        continue
                    try:
                        sc = float(val)
                    except Exception:
                        continue
                    if not (58.0 <= sc <= 93.0):
                        continue
                    rows.append({
                        "tour": "ntw",
                        "season": int(yr),
                        "event_id": str(eid),
                        "event_name": ev_name,
                        "course_name": c_name,
                        "course_par": float(c_par),
                        "start_date": sdate,
                        "player_id": pid,
                        "player_name": pname,
                        "round_num": int(rn),
                        "strokes": sc,
                        "finish_pos": fpos,
                        "pos_txt": pos_txt,
                        "made_cut": int(made),
                        "tee_time": str(ls.get("teeTime") or ""),
                    })
    df = pd.DataFrame(rows)
    OUT_NTW.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_NTW, index=False, compression="zstd")
    print(f"Saved NTW: {len(df):,} rows, {df.event_id.nunique()} events, {df.player_name.nunique()} players -> {OUT_NTW}", flush=True)


def parse_stat_num(s: str) -> float:
    if s is None:
        return np.nan
    x = str(s).replace("$", "").replace(",", "").replace("%", "").strip()
    if x in ("", "-", "--", "N/A"):
        return np.nan
    try:
        return float(x)
    except Exception:
        return np.nan


def ingest_pga_season_stats(sess: requests.Session) -> None:
    CACHE_STATS.mkdir(parents=True, exist_ok=True)
    rows = []
    for yr in (2022, 2023, 2024, 2025):
        page = 1
        while True:
            cp = CACHE_STATS / f"pga_byathlete_{yr}_p{page}.json"
            if cp.exists():
                d = json.loads(cp.read_text(encoding="utf-8"))
            else:
                r = sess.get(
                    "https://site.web.api.espn.com/apis/common/v3/sports/golf/pga/statistics/byathlete",
                    params={"season": str(yr), "limit": "100", "page": str(page)},
                    timeout=20,
                )
                if r.status_code != 200:
                    print(f"Stats {yr} p{page} HTTP {r.status_code}", flush=True)
                    break
                d = r.json()
                cp.write_text(json.dumps(d), encoding="utf-8")
            cats = d.get("categories") or []
            names = cats[0].get("names", []) if cats else []
            aths = d.get("athletes") or []
            for a in aths:
                ath = a.get("athlete") or {}
                pname = str(ath.get("displayName", "")).strip()
                pid = str(ath.get("id", "")).strip()
                acats = a.get("categories") or []
                totals = acats[0].get("totals", []) if acats else []
                rec = {"season": yr, "player_id": pid, "player_name": pname, "pnorm": hr.canon_player_name(pname)}
                for k, v in zip(names, totals):
                    rec[k] = parse_stat_num(v)
                rows.append(rec)
            pg = d.get("pagination") or {}
            if page >= int(pg.get("pages") or 1):
                break
            page += 1
        print(f"Stats {yr}: fetched {page} pages", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_STATS, index=False, compression="zstd")
    print(f"Saved PGA season stats: {len(df):,} rows, cols={list(df.columns)} -> {OUT_STATS}", flush=True)


def main() -> None:
    sess = make_session()
    ingest_pga_season_stats(sess)
    ingest_ntw(sess)


if __name__ == "__main__":
    main()
