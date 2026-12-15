"""Field-strength adjusted exponentially decayed SG skill estimator (mirrors R pinhigh::calculate_golf_skill)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_golf_skill(
    rounds: pd.DataFrame,
    decay: float = 0.975,
    prior_n: float = 18.0,
    prior_sg: float = -0.50,
) -> pd.DataFrame:
    df = rounds.copy()
    if "field_strength" not in df.columns:
        df["field_strength"] = 0.0
    round_mean = df.groupby("round_id")["score"].transform("mean")
    df["sg_round"] = (round_mean - df["score"]) + df["field_strength"]

    rows = []
    for pid, grp in df.groupby("player_id", sort=False):
        n = len(grp)
        ages = np.arange(n - 1, -1, -1, dtype=float)
        wts = decay ** ages
        sg = grp["sg_round"].to_numpy(dtype=float)
        eff_n = float(wts.sum())
        raw_sg = float(np.sum(sg * wts) / eff_n)
        true_sg = float((np.sum(sg * wts) + prior_n * prior_sg) / (eff_n + prior_n))
        rows.append({
            "player_id": pid,
            "n_rounds": n,
            "eff_rounds": round(eff_n, 3),
            "raw_sg": round(raw_sg, 4),
            "true_sg": round(true_sg, 4),
        })
    return pd.DataFrame(rows).sort_values("true_sg", ascending=False).reset_index(drop=True)
