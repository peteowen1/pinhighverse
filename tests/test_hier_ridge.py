from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pinhigh_py import (
    canon_player_name,
    clean_espn_rounds,
    fit_hier_ridge_snapshot,
    infer_tournament_format,
    invert_winner_odds_to_mu_crn,
    load_rounds_with_ntw,
    predict_threeball_dh,
    predict_twoball_3way,
    simulate_tournament_dh,
)


def _synthetic_rounds() -> pd.DataFrame:
    """Deterministic multi-tour fixture with bridge players, debutants, and a WD partial round."""
    rng = np.random.default_rng(7)
    rows = []
    # Latent skill (lower = better)
    pga_players = {f"pga_{i}": -1.8 + 0.45 * i for i in range(8)}
    eur_players = {f"eur_{i}": -0.8 + 0.45 * i for i in range(8)}
    liv_players = {f"liv_{i}": -1.2 + 0.45 * i for i in range(6)}
    all_skill = {**pga_players, **eur_players, **liv_players}

    def add_event(eid, tour, course, par, sdate, roster, n_rounds=4):
        for rn in range(1, n_rounds + 1):
            for p in roster:
                rows.append(
                    {
                        "tour": tour,
                        "season": pd.Timestamp(sdate).year,
                        "event_id": eid,
                        "event_name": f"Event {eid}",
                        "course_name": course,
                        "course_par": float(par),
                        "start_date": sdate,
                        "player_id": p,
                        "player_name": p,
                        "round_num": rn,
                        "strokes": float(np.clip(np.rint(par + all_skill[p] + rng.normal(0, 2.2)), 58, 90)),
                        "finish_pos": 10.0,
                        "pos_txt": "T10",
                        "made_cut": 1,
                    }
                )

    for w in range(8):
        dt = (pd.Timestamp("2024-01-04") + pd.Timedelta(days=14 * w)).strftime("%Y-%m-%d")
        add_event(f"P{w}", "pga", "CourseA" if w % 2 == 0 else "CourseB", 72, dt, list(pga_players.keys()))
        add_event(f"E{w}", "eur", "CourseE", 71, dt, list(eur_players.keys()))
        add_event(f"L{w}", "liv", "CourseL", 70, dt, list(liv_players.keys()), n_rounds=3)
    # Bridge Major linking all 3 tours
    bridge_roster = list(pga_players.keys())[:4] + list(eur_players.keys())[:4] + list(liv_players.keys())[:4]
    add_event("MAJ1", "pga", "Augusta", 72, "2024-04-11", bridge_roster)

    # Incomplete WD partial round + playoff round 5 (must be dropped by clean_espn_rounds)
    rows.append(
        {
            "tour": "pga", "season": 2024, "event_id": "P0", "event_name": "Event P0",
            "course_name": "CourseA", "course_par": 72.0, "start_date": "2024-01-04",
            "player_id": "wd_p", "player_name": "WD Player", "round_num": 2,
            "strokes": 52.0, "finish_pos": np.nan, "pos_txt": "-", "made_cut": 0,
        }
    )
    rows.append(
        {
            "tour": "pga", "season": 2024, "event_id": "P0", "event_name": "Event P0",
            "course_name": "CourseA", "course_par": 72.0, "start_date": "2024-01-04",
            "player_id": "po_p", "player_name": "PO Player", "round_num": 5,
            "strokes": 68.0, "finish_pos": 1.0, "pos_txt": "1", "made_cut": 1,
        }
    )
    # Future rounds on/after cutoff for causality test
    add_event("FUT1", "pga", "CourseA", 72, "2024-06-01", list(pga_players.keys()))
    return pd.DataFrame(rows)


def test_clean_and_canon_names():
    df = _synthetic_rounds()
    cl = clean_espn_rounds(df)
    assert (cl["round_num"] <= 4).all()
    assert "wd_p" not in set(cl["player_id"])
    assert canon_player_name("Nicolai Højgaard") == "nicolai hojgaard"
    assert canon_player_name("JT Poston") == "j t poston"
    assert canon_player_name("Cameron Davis") == "cam davis"
    assert canon_player_name("Samuel Stevens") == "sam stevens"
    assert canon_player_name("Kris Ventura") == "kristoffer ventura"
    assert canon_player_name("Richard Hoey") == "rico hoey"
    assert canon_player_name("Matthias Schmid") == "matti schmid"
    assert canon_player_name("Kyoung-Hoon Lee") == "k h lee"


def test_strict_causality_future_mutation():
    df = _synthetic_rounds()
    st1 = fit_hier_ridge_snapshot(df, "2024-06-01")
    df_mut = df.copy()
    fut = df_mut["start_date"] >= "2024-06-01"
    df_mut.loc[fut, "strokes"] = 90.0
    st2 = fit_hier_ridge_snapshot(df_mut, "2024-06-01")
    for k in st1.theta_fast:
        assert abs(st1.theta_fast[k] - st2.theta_fast[k]) == 0.0
    assert st1.theta_fast["pga 0"] < st1.theta_fast["pga 7"]


def test_twoball_symmetry_and_physics():
    st = fit_hier_ridge_snapshot(_synthetic_rounds(), "2024-06-01")
    for rn in (1, 2, 3, 4):
        p_ab = predict_twoball_3way(st, "pga_0", "pga_6", rn, tour="pga", course_name="CourseA")
        p_ba = predict_twoball_3way(st, "pga_6", "pga_0", rn, tour="pga", course_name="CourseA")
        assert abs(sum(p_ab) - 1.0) < 1e-12
        assert abs(p_ab[0] - p_ba[2]) < 1e-12
        assert abs(p_ab[1] - p_ba[1]) < 1e-12
        assert abs(p_ab[2] - p_ba[0]) < 1e-12
        assert p_ab[0] > p_ab[2]

    # R3/R4 post-cut Bayesian slope compresses favorite margin vs R1
    p_r1 = predict_twoball_3way(st, "pga_0", "pga_6", 1, tour="pga", course_name="CourseA")
    p_r4 = predict_twoball_3way(st, "pga_0", "pga_6", 4, tour="pga", course_name="CourseA")
    assert p_r1[0] > p_r4[0]

    # R1 rust penalizes rusty player vs sharp player; R4 ignores gap
    p_sharp = predict_twoball_3way(st, "pga_2", "pga_2", 1, gap_days_a=7, gap_days_b=60)
    assert p_sharp[0] > p_sharp[2]
    p_r4_eq = predict_twoball_3way(st, "pga_2", "pga_2", 4, gap_days_a=7, gap_days_b=60)
    assert abs(p_r4_eq[0] - p_r4_eq[2]) < 1e-12

    # Unknown debutant / course cold-start safety
    p_unk = predict_twoball_3way(st, "brand_new_guy", "pga_0", 1, course_name="NewCourse")
    assert np.all(np.isfinite(p_unk)) and p_unk[2] > p_unk[0]

    # Major rough/links variance boost lowers Tie prob cleanly vs regular tour
    p_reg = predict_twoball_3way(st, "pga_2", "pga_2", 3, course_name="CourseA", event_name="Regular PGA Event")
    p_uso = predict_twoball_3way(st, "pga_2", "pga_2", 3, course_name="CourseA", event_name="U.S. Open")
    assert p_uso[1] < p_reg[1]

    # Market-Anchored WINNER inversion preserves exact swap symmetry and maps higher p_win to better mu
    from pinhigh_py.hier_ridge import invert_winner_odds_to_mu
    w_probs = {f"pga_{i}": 0.25 / (i + 1.5) for i in range(8)}
    w_probs.update({f"eur_{i}": 0.12 / (i + 2.0) for i in range(8)})
    mkt_mu = invert_winner_odds_to_mu(st, w_probs, tour="pga", course_name="CourseA")
    assert mkt_mu["pga 0"] < mkt_mu["pga 7"]
    pm_ab = predict_twoball_3way(st, "pga_0", "pga_6", 3, market_mu=mkt_mu, market_weight=0.50)
    pm_ba = predict_twoball_3way(st, "pga_6", "pga_0", 3, market_mu=mkt_mu, market_weight=0.50)
    assert abs(pm_ab[0] - pm_ba[2]) < 1e-12
    assert abs(pm_ab[1] - pm_ba[1]) < 1e-12

    # Causal R1->R2 EB within-tournament update: swap-symmetric, active only on R2,
    # and shifts low-eff_n rookies more strongly than established regulars.
    r2_base = predict_twoball_3way(st, "pga_2", "pga_2", 2, course_name="CourseA")
    r2_eb_ab = predict_twoball_3way(st, "pga_2", "pga_2", 2, course_name="CourseA", r1_res_a=-4.0, r1_res_b=2.0)
    r2_eb_ba = predict_twoball_3way(st, "pga_2", "pga_2", 2, course_name="CourseA", r1_res_a=2.0, r1_res_b=-4.0)
    assert r2_eb_ab[0] > r2_base[0] + 0.03
    assert abs(r2_eb_ab[0] - r2_eb_ba[2]) < 1e-12
    assert abs(r2_eb_ab[1] - r2_eb_ba[1]) < 1e-12
    r1_ign = predict_twoball_3way(st, "pga_2", "pga_2", 1, course_name="CourseA", r1_res_a=-4.0, r1_res_b=2.0)
    r3_ign = predict_twoball_3way(st, "pga_2", "pga_2", 3, course_name="CourseA", r1_res_a=-4.0, r1_res_b=2.0)
    assert abs(r1_ign[0] - r1_ign[2]) < 1e-12
    assert abs(r3_ign[0] - r3_ign[2]) < 1e-12
    # Rookie (eff_n=0) updates strictly more than veteran (pga_2)
    rk_eb = predict_twoball_3way(st, "new_rookie", "pga_2", 2, r1_res_a=-5.0, r1_res_b=0.0)
    rk_no = predict_twoball_3way(st, "new_rookie", "pga_2", 2)
    vt_eb = predict_twoball_3way(st, "pga_2", "new_rookie", 2, r1_res_a=-5.0, r1_res_b=0.0)
    vt_no = predict_twoball_3way(st, "pga_2", "new_rookie", 2)
    assert (rk_eb[0] - rk_no[0]) > (vt_eb[0] - vt_no[0])


def test_ntw_4tour_bridge_ranking():
    df = _synthetic_rounds()
    # Add synthetic Korn Ferry (ntw) tour with a bridge player plus a strong vs weak rookie
    rng = np.random.default_rng(19)
    ntw_rows = []
    ntw_skill = {"pga_4": 0.0, "ntw_star": -1.5, "ntw_weak": 1.8, "ntw_f0": 0.3, "ntw_f1": 0.8}
    for w in range(6):
        dt = (pd.Timestamp("2024-02-01") + pd.Timedelta(days=14 * w)).strftime("%Y-%m-%d")
        for rn in (1, 2, 3, 4):
            for p, sk in ntw_skill.items():
                ntw_rows.append(
                    {
                        "tour": "ntw", "season": 2024, "event_id": f"N{w}", "event_name": f"KFT {w}",
                        "course_name": "CourseN", "course_par": 71.0, "start_date": dt,
                        "player_id": p, "player_name": p, "round_num": rn,
                        "strokes": float(np.clip(np.rint(71.0 + sk + rng.normal(0, 2.0)), 58, 90)),
                        "finish_pos": 10.0, "pos_txt": "T10", "made_cut": 1,
                    }
                )
    st4 = fit_hier_ridge_snapshot(pd.concat([df, pd.DataFrame(ntw_rows)], ignore_index=True), "2024-06-01")
    assert "ntw" in st4.tour_means
    assert st4.theta_fast["ntw star"] < st4.theta_fast["ntw weak"] - 1.0


def test_tournament_format_inference():
    assert infer_tournament_format("pga", "Masters Tournament", 89, 2025) == (4, 50)
    assert infer_tournament_format("pga", "U.S. Open", 156, 2025) == (4, 60)
    assert infer_tournament_format("pga", "PGA Championship", 156, 2025) == (4, 70)
    assert infer_tournament_format("pga", "The Open", 156, 2025) == (4, 70)
    assert infer_tournament_format("pga", "BMW PGA Championship", 138, 2025) == (4, 65)
    assert infer_tournament_format("pga", "RBC Heritage", 72, 2025) == (4, None)
    assert infer_tournament_format("pga", "Regular Open", 144, 2025) == (4, 65)
    assert infer_tournament_format("liv", "LIV Golf Adelaide", 54, 2025) == (3, None)
    assert infer_tournament_format("liv", "LIV Golf Adelaide", 57, 2026) == (4, None)


def test_dead_heat_mc_invariants():
    st = fit_hier_ridge_snapshot(_synthetic_rounds(), "2024-06-01")
    field = [f"pga_{i}" for i in range(8)] + [f"eur_{i}" for i in range(4)]
    w = simulate_tournament_dh(st, field, top_k=1, n_sim=2000, seed=11)
    assert abs(w["p_dh"].sum() - 1.0) < 1e-4
    assert (w["p_dh"] > 0.0).all()
    t5 = simulate_tournament_dh(st, field, top_k=5, n_sim=2000, seed=11)
    assert abs(t5["p_dh"].sum() - 5.0) < 1e-3
    assert t5["p_dh"].between(0.0, 1.0).all()

    # Partial-field padding reduces priced-runner mass below top_k (fixes partial-field inflation)
    t5_pad = simulate_tournament_dh(st, field, top_k=5, n_sim=2000, seed=11, field_size=30)
    assert len(t5_pad) == len(field)
    assert t5_pad["p_dh"].sum() < 4.9

    # LIV 3-round no-cut sets p_make_cut == 1.0 for every player
    liv_t5 = simulate_tournament_dh(st, field, top_k=5, tour="liv", n_sim=1000, seed=11, event_date="2025-03-01")
    assert (liv_t5["p_make_cut"] == 1.0).all()

    # Pre-R1 WINNER CRN fixed-point anchoring boosts favorite Top 5 share cleanly
    big_field = [f"pga_{i}" for i in range(8)] + [f"eur_{i}" for i in range(8)]
    wp = {f"pga_{i}": 0.05 for i in range(8)}
    wp.update({f"eur_{i}": 0.025 for i in range(8)})
    wp["pga_7"] = 0.40  # give weakest synthetic player huge market-implied winner odds
    t5_pure = simulate_tournament_dh(st, big_field, top_k=5, n_sim=2000, seed=11)
    t5_anc = simulate_tournament_dh(
        st, big_field, top_k=5, n_sim=2000, seed=11, winner_fair_probs=wp, market_weight=0.75
    )
    p7_pure = float(t5_pure.loc[t5_pure["player"] == "pga_7", "p_dh"].iloc[0])
    p7_anc = float(t5_anc.loc[t5_anc["player"] == "pga_7", "p_dh"].iloc[0])
    assert p7_anc > p7_pure + 0.10


def test_threeball_dh_symmetry_sum_and_physics():
    st = fit_hier_ridge_snapshot(_synthetic_rounds(), "2024-06-01")
    trio = ("pga_0", "pga_3", "pga_7")
    gaps = (7.0, 21.0, 45.0)
    behs = (0.0, 4.0, 9.0)
    r1_map = {"pga_0": 1.5, "pga_3": -3.5, "pga_7": 2.0}

    # (a) Exact 6-permutation symmetry (< 1e-12) & (b) dead-heat win equity sums to 1.000000
    for rn in (1, 2, 3, 4):
        base = predict_threeball_dh(
            st,
            trio,
            rn,
            tour="pga",
            course_name="CourseA",
            gap_days=gaps,
            behind_lead=behs,
            r1_res_map=r1_map,
            event_name="U.S. Open" if rn == 3 else "Regular PGA Event",
        )
        assert abs(sum(base) - 1.0) < 1e-12
        assert all(0.0 < x < 1.0 for x in base)
        for perm in permutations(range(3)):
            p_perm = predict_threeball_dh(
                st,
                [trio[i] for i in perm],
                rn,
                tour="pga",
                course_name="CourseA",
                gap_days=[gaps[i] for i in perm],
                behind_lead=[behs[i] for i in perm],
                r1_res_map=r1_map,
                event_name="U.S. Open" if rn == 3 else "Regular PGA Event",
            )
            assert abs(sum(p_perm) - 1.0) < 1e-12
            reordered = tuple(p_perm[perm.index(i)] for i in range(3))
            assert max(abs(base[i] - reordered[i]) for i in range(3)) < 1e-12

    # (e) Skew-t favors stronger player monotonically (pga_0 < pga_3 < pga_7 in theta => p0 > p1 > p2)
    p_mono = predict_threeball_dh(st, trio, 1, tour="pga", course_name="CourseA", gap_days=(14.0, 14.0, 14.0))
    assert p_mono[0] > p_mono[1] > p_mono[2]

    # Major rough/links SD multiplier (U.S. Open / The Open) compresses favorite edge toward 1/3
    p_reg = predict_threeball_dh(st, trio, 1, tour="pga", course_name="CourseA", event_name="Regular PGA Event")
    p_uso = predict_threeball_dh(st, trio, 1, tour="pga", course_name="CourseA", event_name="U.S. Open")
    p_open = predict_threeball_dh(st, trio, 1, tour="pga", course_name="CourseA", event_name="The Open")
    assert p_uso[0] < p_reg[0]
    assert p_open[0] < p_reg[0]

    # Input length validation
    with pytest.raises(ValueError):
        predict_threeball_dh(st, ["pga_0", "pga_1"], 1)


def test_threeball_dh_r2_only_eb():
    st = fit_hier_ridge_snapshot(_synthetic_rounds(), "2024-06-01")
    trio = ("pga_2", "pga_2", "pga_2")
    r1_map = {"pga_2": 0.0}
    # Distinct players for R2-only EB check
    trio_d = ("pga_2", "pga_3", "pga_4")
    r1_strong_mid = {"pga_2": 3.0, "pga_3": -5.0, "pga_4": 2.0}

    # (c) R2-only EB moves R2 predictions cleanly
    p_r2_no = predict_threeball_dh(st, trio_d, 2, tour="pga", course_name="CourseA")
    p_r2_eb = predict_threeball_dh(st, trio_d, 2, tour="pga", course_name="CourseA", r1_res_map=r1_strong_mid)
    assert p_r2_eb[1] > p_r2_no[1] + 0.02
    assert p_r2_eb[0] < p_r2_no[0]

    # Partial r1_res_map (only 2 of 3 players) is ignored to avoid partial-update bias
    p_r2_part = predict_threeball_dh(
        st, trio_d, 2, tour="pga", course_name="CourseA", r1_res_map={"pga_2": 3.0, "pga_3": -5.0}
    )
    assert max(abs(p_r2_part[i] - p_r2_no[i]) for i in range(3)) == 0.0

    # R1, R3, and R4 MUST ignore r1_res_map completely (zero shift)
    for rn in (1, 3, 4):
        p_no = predict_threeball_dh(st, trio_d, rn, tour="pga", course_name="CourseA")
        p_with = predict_threeball_dh(st, trio_d, rn, tour="pga", course_name="CourseA", r1_res_map=r1_strong_mid)
        assert max(abs(p_with[i] - p_no[i]) for i in range(3)) == 0.0

    # Rookie (eff_n=0) updates strictly more than veteran on R2
    rk_no = predict_threeball_dh(st, ("new_rookie", "pga_2", "pga_3"), 2)
    rk_eb = predict_threeball_dh(
        st, ("new_rookie", "pga_2", "pga_3"), 2, r1_res_map={"new_rookie": -5.0, "pga_2": 0.0, "pga_3": 0.0}
    )
    vt_no = predict_threeball_dh(st, ("pga_2", "new_rookie", "pga_3"), 2)
    vt_eb = predict_threeball_dh(
        st, ("pga_2", "new_rookie", "pga_3"), 2, r1_res_map={"pga_2": -5.0, "new_rookie": 0.0, "pga_3": 0.0}
    )
    assert (rk_eb[0] - rk_no[0]) > (vt_eb[0] - vt_no[0])
    assert abs(sum(predict_threeball_dh(st, trio, 2, r1_res_map=r1_map)) - 1.0) < 1e-12


def test_threeball_dh_all3_priced_guard_and_crn_inversion():
    st = fit_hier_ridge_snapshot(_synthetic_rounds(), "2024-06-01")
    trio = ("pga_0", "pga_3", "pga_7")

    # Full 16-player WINNER book giving weakest synthetic player (pga_7) massive market-implied winner odds
    wp_full = {f"pga_{i}": 0.04 for i in range(8)}
    wp_full.update({f"eur_{i}": 0.03 for i in range(8)})
    wp_full["pga_7"] = 0.44

    # (d) Partial winner_fair_probs (only 2 of 3 priced, even with >=15 total players!) MUST be ignored
    wp_partial = dict(wp_full)
    del wp_partial["pga_3"]
    assert len(wp_partial) == 15
    p_pure = predict_threeball_dh(st, trio, 1, tour="pga", course_name="CourseA")
    p_part_crn = predict_threeball_dh(
        st, trio, 1, tour="pga", course_name="CourseA", winner_fair_probs=wp_partial, market_weight=0.50
    )
    p_part_lin = predict_threeball_dh(
        st,
        trio,
        1,
        tour="pga",
        course_name="CourseA",
        winner_fair_probs=wp_partial,
        market_weight=0.50,
        anchor_method="linear",
    )
    assert max(abs(p_part_crn[i] - p_pure[i]) for i in range(3)) == 0.0
    assert max(abs(p_part_lin[i] - p_pure[i]) for i in range(3)) == 0.0

    # Partial precomputed market_mu (2 of 3 present) MUST also be ignored
    p_part_mu = predict_threeball_dh(
        st, trio, 1, tour="pga", course_name="CourseA", market_mu={"pga_0": -1.0, "pga_7": -3.0}, market_weight=0.50
    )
    assert max(abs(p_part_mu[i] - p_pure[i]) for i in range(3)) == 0.0

    # Full all-3-priced CRN inversion boosts pga_7 strongly and stays exact 6-permutation symmetric (< 1e-12)
    crn_mu = invert_winner_odds_to_mu_crn(st, wp_full, tour="pga", course_name="CourseA", n_sim=2000, seed=42)
    assert len(crn_mu) == 16
    assert crn_mu["pga 7"] < crn_mu["pga 0"]
    p_anc = predict_threeball_dh(
        st,
        trio,
        1,
        tour="pga",
        course_name="CourseA",
        winner_fair_probs=wp_full,
        market_weight=0.50,
        crn_n_sim=2000,
    )
    assert abs(sum(p_anc) - 1.0) < 1e-12
    assert p_anc[2] > p_pure[2] + 0.15
    for perm in permutations(range(3)):
        p_perm = predict_threeball_dh(
            st,
            [trio[i] for i in perm],
            1,
            tour="pga",
            course_name="CourseA",
            winner_fair_probs=wp_full,
            market_weight=0.50,
            crn_n_sim=2000,
        )
        reordered = tuple(p_perm[perm.index(i)] for i in range(3))
        assert max(abs(p_anc[i] - reordered[i]) for i in range(3)) < 1e-12


def test_real_espn_lake_e2e():
    lake = Path(r"C:\dev\local_odds_cache\golf\espn_golf_rounds_2022_2026.parquet")
    if not lake.exists():
        pytest.skip("local ESPN golf lake absent")
    df = pd.read_parquet(lake)
    st = fit_hier_ridge_snapshot(df, "2025-01-01")
    top = st.ranking_frame().head(10)["player"].tolist()
    assert "scottie scheffler" in top
    assert "rory mcilroy" in top
    assert "xander schauffele" in top
