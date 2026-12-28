"""Sync verified 60-year Golf Major swing CV CSVs from sports-forensics into typed Zstd Parquet."""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pinhigh_py.paths import DATA_DIR

FORENSICS_GOLF = Path("C:/dev/sports-forensics/studies/24-golf-60yr-major-swings/data")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    master_csv = FORENSICS_GOLF / "golf_60yr_master.csv"
    segs_csv = FORENSICS_GOLF / "golf_60yr_segments.csv"

    if not master_csv.exists():
        print(f"Upstream golf master not yet generated ({master_csv}) — run golf GPU scrape first!")
        return

    df = pd.read_csv(master_csv)
    if "cv_valid" in df.columns:
        df = df[df["cv_valid"] == True].reset_index(drop=True)
    pq = DATA_DIR / "swing_cv.parquet"
    df.to_parquet(pq, index=False, compression="zstd")
    print(f"Synced {len(df):,} valid Golf Major broadcasts -> {pq} ({pq.stat().st_size / 1024:.1f} KB)")

    if segs_csv.exists():
        segs = pd.read_csv(segs_csv)
        if "broadcast_id" in segs.columns:
            segs = segs[segs["broadcast_id"].isin(set(df["broadcast_id"]))].reset_index(drop=True)
        spq = DATA_DIR / "swing_cv_segments.parquet"
        segs.to_parquet(spq, index=False, compression="zstd")
        print(f"Synced {len(segs):,} golf segments -> {spq} ({spq.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
