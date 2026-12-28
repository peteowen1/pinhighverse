"""Pure-CPU YouTube Pre-Resolver for 60 Years of Golf Major Final-Round Broadcasts (1966-2025).

Resolves full final-round broadcasts of The Masters, U.S. Open, The Open Championship, and
PGA Championship via `uvx yt-dlp --flat-playlist` (ZERO GPU, ZERO video downloads!), strictly
filtering out highlights, PGA 2K video games, podcasts, and shot compilations.

Saves `C:/dev/pinhighverse/pinhighdata/golf_majors_resolved.csv` (and tracks a lightweight
catalog summary under `docs/`).
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

YTDLP_CMD = ["uvx", "yt-dlp"]
OUT_CSV = Path("C:/dev/pinhighverse/pinhighdata/golf_majors_resolved.csv")

BANNED_GOLF = re.compile(
    r"\b("
    r"highlights?|extended\s+highlights|every\s+shot|all\s+birdies|best\s+shots|top\s+\d+|"
    r"official\s+film|chronicle|documentary|recap|review|preview|press\s+conf|interview|"
    r"podcast|reaction|breakdown|lesson|tips|drill|swing\s+analysis|compilation|tribute|"
    r"pga\s*tour\s*2k|2k2[1-6]|ea\s+sports\s+pga|tiger\s+woods\s+pga|golf\s+clash|gameplay|"
    r"watchalong|watch\s+along|radio|audio\s+only|short\s+game|par\s+3\s+contest|practice\s+round|"
    r"ceremony|green\s+jacket\s+ceremony|trophy\s+presentation|featured\s+group\s+highlights"
    r")\b",
    re.I,
)


def norm_ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def ytdlp_flat_search(query: str, max_results: int = 8, timeout_s: int = 35) -> List[Dict]:
    cmd = [
        *YTDLP_CMD, "--flat-playlist", "--dump-json", "--no-warnings",
        "--socket-timeout", "20", f"ytsearch{max_results}:{query}",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="ignore")
        if proc.returncode != 0:
            return []
        out = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
        return out
    except Exception:
        return []


def era_for_year(y: int) -> str:
    if y <= 1989:
        return "Persimmon & Balata (1966-1989)"
    if y <= 2004:
        return "Early Metalwood & Tiger Boom (1990-2004)"
    if y <= 2015:
        return "460cc & Pro V1 Era (2005-2015)"
    return "Modern Launch-Monitor Era (2016-2025)"


def build_queries() -> List[Dict]:
    rows = []
    # Official Masters YouTube uploads full Final Round broadcasts back to 1968!
    for y in range(1968, 2026):
        rows.append({
            "year": y,
            "tournament": "The Masters",
            "slug": "masters",
            "course_type": "Augusta Parkland",
            "query": f"{y} Masters Tournament Final Round Broadcast",
            "req_keys": ["masters"],
        })
    # Selected iconic U.S. Open, Open Championship & PGA Championship final rounds across every decade!
    for y in [
        1966, 1970, 1972, 1973, 1975, 1977, 1978, 1980, 1982, 1984, 1986, 1988,
        1990, 1992, 1994, 1995, 1997, 1999, 2000, 2001, 2002, 2004, 2005, 2006,
        2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019,
        2020, 2021, 2022, 2023, 2024, 2025,
    ]:
        rows.append({
            "year": y,
            "tournament": "U.S. Open",
            "slug": "usopen",
            "course_type": "US Open Rough",
            "query": f"{y} U.S. Open golf final round full broadcast",
            "req_keys": ["u.s. open", "us open"],
        })
    for y in [
        1970, 1973, 1977, 1978, 1980, 1982, 1984, 1986, 1988, 1990, 1992, 1993,
        1995, 1998, 1999, 2000, 2002, 2005, 2006, 2007, 2009, 2010, 2012, 2013,
        2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025,
    ]:
        rows.append({
            "year": y,
            "tournament": "The Open Championship",
            "slug": "theopen",
            "course_type": "Coastal Links",
            "query": f"{y} Open Championship final round full broadcast golf",
            "req_keys": ["open championship", "british open", "the open"],
        })
    for y in [1986, 1991, 1993, 1996, 1999, 2000, 2004, 2007, 2009, 2012, 2014, 2015, 2018, 2020, 2021, 2022, 2023, 2024, 2025]:
        rows.append({
            "year": y,
            "tournament": "PGA Championship",
            "slug": "pgachamp",
            "course_type": "Championship Parkland",
            "query": f"{y} PGA Championship final round full broadcast",
            "req_keys": ["pga championship"],
        })
    return rows


def resolve_one(spec: Dict) -> Dict | None:
    yr = int(spec["year"])
    entries = ytdlp_flat_search(spec["query"], max_results=8, timeout_s=30)
    best, best_sc = None, -1.0
    for e in entries:
        vid = str(e.get("id") or "")
        if len(vid) != 11:
            continue
        title = str(e.get("title") or "")
        tl = norm_ascii(title)
        if BANNED_GOLF.search(tl):
            continue
        # Reject LPGA/Senior/Women's/Junior/Tennis US Open!
        if any(bad in tl for bad in ("lpga", "women", "senior", "champions tour", "amateur", "tennis", "wta", "atp", "djokovic", "federer", "nadal", "serena", "alcaraz")):
            continue
        dur = e.get("duration")
        if dur is None or not (2400.0 <= float(dur) <= 21600.0):
            continue
        if not any(k in tl for k in spec["req_keys"]):
            continue
        yrs = [int(y) for y in re.findall(r"\b(19[6-9]\d|20[0-2]\d)\b", tl)]
        if str(yr) not in tl or (yrs and yr not in yrs):
            continue

        sc = 10.0
        ch = norm_ascii(e.get("channel") or e.get("uploader") or "")
        if "final round" in tl:
            sc += 8.0
        if "broadcast" in tl or "full" in tl:
            sc += 6.0
        if any(official in ch for official in ("the masters", "usga", "the open", "pga tour", "pga of america")):
            sc += 10.0
        views = float(e.get("view_count") or 0)
        if views > 0:
            sc += min(4.0, float(np.log10(views + 1.0)))
        if sc > best_sc:
            best_sc, best = sc, e

    if best is None:
        return None
    return {
        "broadcast_id": f"{yr}_{spec['slug']}_r4",
        "year": yr,
        "decade": (yr // 10) * 10,
        "era": era_for_year(yr),
        "tournament": spec["tournament"],
        "course_type": spec["course_type"],
        "round": "Final Round",
        "youtube_id": str(best["id"]),
        "youtube_url": f"https://www.youtube.com/watch?v={best['id']}",
        "yt_title": str(best.get("title") or ""),
        "yt_channel": str(best.get("channel") or best.get("uploader") or ""),
        "yt_duration_s": round(float(best.get("duration") or 0.0), 1),
        "match_score": round(best_sc, 1),
    }


def main() -> None:
    t0 = time.time()
    specs = build_queries()
    print(f"=== GOLF MAJORS CPU PRE-RESOLVER === Checking {len(specs)} Major broadcasts (1966-2025)...", flush=True)
    hits = []
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(resolve_one, s) for s in specs]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                hits.append(res)
            if done % 25 == 0 or done == len(specs):
                print(f"  [{done:>3}/{len(specs)}] {len(hits)} full Major broadcasts found ({time.time()-t0:.0f}s)", flush=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(hits).drop_duplicates(subset=["youtube_id"]).sort_values(["year", "broadcast_id"]).reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    hrs = float(df["yt_duration_s"].sum() / 3600.0) if len(df) else 0.0
    decs = (df["year"] // 10 * 10).value_counts().sort_index().to_dict() if len(df) else {}
    tours = df["tournament"].value_counts().to_dict() if len(df) else {}
    print(f"\n==> SAVED {len(df)} UNIQUE FULL MAJOR BROADCASTS ({hrs:.1f} hrs) -> {OUT_CSV}", flush=True)
    print(f"    By decade: {decs}", flush=True)
    print(f"    By Major:  {tours}", flush=True)


if __name__ == "__main__":
    main()
