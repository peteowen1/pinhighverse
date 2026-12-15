import pandas as pd
from pinhigh_py import calculate_golf_skill


def test_golf_skill_ranking_and_bayesian_shrinkage():
    df = pd.DataFrame({
        "player_id": ["Scheffler"] * 6 + ["Rory"] * 6 + ["Rookie"] + ["FieldAvg"] * 6,
        "round_id": [1, 2, 3, 4, 5, 6] * 2 + [6] + [1, 2, 3, 4, 5, 6],
        "score": [67, 68, 67, 68, 67, 68, 69, 70, 69, 70, 69, 70, 67, 72, 72, 72, 72, 72, 72],
    })
    out = calculate_golf_skill(df)
    assert out.iloc[0]["player_id"] == "Scheffler"
    scheff = float(out.loc[out["player_id"] == "Scheffler", "true_sg"].iloc[0])
    rookie = float(out.loc[out["player_id"] == "Rookie", "true_sg"].iloc[0])
    assert scheff > rookie
