"""Two-scale hierarchical cross-tour Ridge golf ratings & heteroscedastic Student-t / Skew-t 2-ball, 3-ball & dead-heat simulator.

Strictly causal (``start_date < as_of_date``) with zero market-odds inputs by default. All default
hyperparameters and variance weights were fitted strictly on pre-holdout ``2022-2024``
ESPN PGA / DP World Tour / LIV / Korn Ferry rounds (zero ``2025-2026`` Betfair peeking).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats

TOUR_ORDER = ("pga", "eur", "liv", "ntw")
TOUR_TO_CODE = {t: i for i, t in enumerate(TOUR_ORDER)}

_PLAYER_ALIASES: dict[str, str] = {
    "callum hill": "calum hill",
    "cameron davis": "cam davis",
    "jt poston": "j t poston",
    "nicolas echavarria": "nico echavarria",
    "matthew fitzpatrick": "matt fitzpatrick",
    "alex noren": "alexander noren",
    "ben an": "byeong hun an",
    "samuel stevens": "sam stevens",
    "kris ventura": "kristoffer ventura",
    "richard hoey": "rico hoey",
    "matthias schmid": "matti schmid",
    "dan brown": "daniel brown",
    "frankie capan": "frankie capan iii",
    "kyoung hoon lee": "k h lee",
    "alexander frances": "alexander george frances",
    "toto thimba jnr": "toto thimba jr",
    "andres german gallegos": "andres gallegos",
    "frederik schott": "freddy schott",
    "trevor fisher jnr": "trevor fisher jr",
    "cam smith": "cameron smith",
    "max kieffer": "maximilian kieffer",
    "sampson yunhe zheng": "sampson zheng",
    "m j viljoen": "mj viljoen",
    "c j du plessis": "cj du plessis",
    "matthew nesmith": "matt nesmith",
    "charles reiter": "charlie reiter",
    "benjamin james": "ben james",
    "john keefer": "johnny keefer",
}


def canon_player_name(name: str) -> str:
    """Normalize player name across ESPN and Betfair feeds (handles Nordic ø/æ/ł)."""
    s = str(name or "")
    s = (
        s.replace("ø", "o")
        .replace("Ø", "O")
        .replace("ł", "l")
        .replace("Ł", "L")
        .replace("ß", "ss")
        .replace("æ", "ae")
        .replace("Æ", "AE")
    )
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    norm = re.sub(r"\s+", " ", s).strip()
    return _PLAYER_ALIASES.get(norm, norm)


def clean_espn_rounds(rounds: pd.DataFrame) -> pd.DataFrame:
    """Filter playoff holes (>R4) and incomplete WD partial rounds (<60 with pos '-')."""
    df = rounds.copy()
    df = df[df["round_num"].isin([1, 2, 3, 4])].copy()
    df = df[~((df["pos_txt"] == "-") & (df["strokes"] < 60))].copy()
    df = df[df["strokes"].between(58, 93)].copy()
    df["score_rel"] = df["strokes"] - df["course_par"]
    df["sdate"] = pd.to_datetime(df["start_date"]).dt.normalize()
    df["round_id"] = df["event_id"].astype(str) + "_R" + df["round_num"].astype(str)
    df["pnorm"] = df["player_name"].map(canon_player_name)
    return df.sort_values(["sdate", "event_id", "round_num", "player_id"]).reset_index(drop=True)


def load_rounds_with_ntw(base_rounds: pd.DataFrame, ntw_rounds_path: str | object) -> pd.DataFrame:
    """Append Korn Ferry Tour (``ntw``) rounds if the local Parquet exists (4-tour bridge, D-05)."""
    from pathlib import Path

    p = Path(str(ntw_rounds_path))
    base = clean_espn_rounds(base_rounds) if "score_rel" not in base_rounds.columns or "pnorm" not in base_rounds.columns else base_rounds
    if not p.exists():
        return base
    ntw = clean_espn_rounds(pd.read_parquet(p))
    cols = [c for c in base.columns if c in ntw.columns]
    return pd.concat([base[cols], ntw[cols]], ignore_index=True)


@dataclass(frozen=True)
class HierRidgeConfig:
    """Frozen pre-holdout (2022-2024) parameters for cross-tour Golf Ridge + Student-t physics."""

    slow_hl_days: float = 1095.0
    slow_lam: float = 4.5
    fast_hl_days: float = 90.0
    fast_lam: float = 20.0
    debutant_offset: float = 0.95
    course_hist_lam: float = 80.0
    course_sd_prior: float = 2.90
    course_sd_prior_n: float = 150.0
    player_sd_prior_n: float = 40.0
    df_single: float = 17.79
    rho_wave: float = 0.05
    default_log_gap: float = float(np.log1p(30.0))
    slope_by_round: dict[int, float] = field(
        default_factory=lambda: {1: 1.00, 2: 1.00, 3: 0.8255, 4: 0.8111}
    )
    gap_by_round: dict[int, float] = field(
        default_factory=lambda: {1: 0.20, 2: 0.20, 3: 0.0, 4: 0.0}
    )
    # Korn Ferry Tour (ntw) lower-tier cross-tour Ridge observation weight (D-05, 2023-2024 TUNE)
    ntw_weight: float = 0.70
    # Causal R1->R2 Empirical Bayes within-tournament updating (D-05, 2023->2024 OOS R2 RMSE -0.0226):
    # w_r2(eff_n) = tau_r2^2 / (tau_r2^2 + eb_r2_rd_var), tau_r2^2 = base^2 + ep^2 / (eff_n + k)
    eb_r2_tau_base: float = 0.45
    eb_r2_tau_ep: float = 2.80
    eb_r2_tau_ep_k: float = 4.0
    eb_r2_rd_var: float = 8.0
    # Exact pre-holdout (2023-2024 HIER OOS) Student-t log_sig MLE weights:
    # [int, is_eur, is_liv, is_R34, par-71, pc_sd-2.90, p_sd_eb-2.85,
    #  clip(theta,-2.5,2.5), log1p(eff_n)-3.5, R4_beh_prev/10]
    log_sig_weights: tuple[float, ...] = (
        1.0950,
        0.0052,
        -0.0226,
        -0.0379,
        0.0077,
        0.1415,
        0.0896,
        0.0438,
        -0.0260,
        0.0249,
    )
    # In-sample-to-OOS residual variance inflation factor (2023-2024 TUNE)
    oos_var_inflation: float = 1.0378
    # Reference baseline mean log_gap (2023-2024 TUNE) for 72h simulator centering
    ref_log_gap: float = 2.60
    # Strictly pre-2025 (2022-2024) Major brutal-rough / links-wind log-SD boosts:
    # US Open mean round SD = 3.183 vs regular 2.918 (+0.0869); The Open = 3.169 (+0.0825).
    us_open_log_sd_boost: float = 0.0869
    the_open_log_sd_boost: float = 0.0825
    # Strictly pre-2025 (2023-2024 TUNE, 198 events / 24,078 player-tournaments) 72h/54h
    # tournament simulator physics: right-skewed Azzalini skew-normal (thin left tail, fat
    # blow-up right tail), calibrated between-round correlation tau_u(eff_n), heteroscedastic
    # per-player scale multipliers, and mild Laplace floor to eliminate MC zero-hit blowups.
    sim_skew_alpha: float = 1.5
    sim_tau_base: float = 0.30
    sim_tau_ep: float = 1.5
    sim_tau_ep_k: float = 6.0
    sim_sd_mult: float = 1.06
    sim_r34_sd_mult: float = 0.97
    sim_mc_laplace_prior: float = 0.25
    # D-05 (2023-2024 TUNE + locked 2025-2026 TOP_5/10/20 p=0.004-0.014): heavy-tailed Skew-t
    # per-round shocks (variance-normalized chisquare scale mixture) & updated R1/R2 rust coef.
    sim_t_df: float | None = 14.0
    sim_gap_coef: float = 0.20

    @property
    def df_diff(self) -> float:
        return 2.0 * self.df_single - 2.0


@dataclass
class HierRidgeState:
    """Strictly causal point-in-time rating snapshot valid for events starting >= as_of_date."""

    as_of_date: pd.Timestamp
    config: HierRidgeConfig
    theta_slow: dict[str, float]
    theta_fast: dict[str, float]
    eff_n_slow: dict[str, float]
    tour_means: dict[str, float]
    player_sd_eb: dict[str, float]
    course_sd_eb: dict[str, float]
    course_hist_adj: dict[tuple[str, str], float]
    last_event_date: dict[str, pd.Timestamp]
    global_var: float

    def expected_score_rel(self, player_key: str, tour: str, course_name: str | None = None) -> tuple[float, float, float]:
        """Return ``(theta_rel, eff_n, p_sd_eb)`` for a player (lower theta = better)."""
        pk = player_key if player_key in self.eff_n_slow else canon_player_name(player_key)
        if pk not in self.eff_n_slow or self.eff_n_slow[pk] < 1e-6:
            t_mu = self.tour_means.get(tour, 0.0)
            theta = t_mu + self.config.debutant_offset
            return float(theta), 0.0, float(np.sqrt(self.global_var))
        theta = self.theta_fast[pk]
        if course_name is not None:
            theta += self.course_hist_adj.get((pk, course_name), 0.0)
        eff_n = self.eff_n_slow[pk]
        p_sd = self.player_sd_eb.get(pk, float(np.sqrt(self.global_var)))
        return float(theta), float(eff_n), float(p_sd)

    def gap_days(self, player_key: str, event_date: pd.Timestamp | None = None) -> float:
        pk = player_key if player_key in self.last_event_date else canon_player_name(player_key)
        ref = self.as_of_date if event_date is None else pd.Timestamp(event_date).normalize()
        prev = self.last_event_date.get(pk)
        if prev is None:
            return 30.0
        return float(np.clip((ref - prev).days, 0.0, 120.0))

    def ranking_frame(self) -> pd.DataFrame:
        """Human-readable leaderboard sorted by Strokes Gained (``-theta_fast``) descending."""
        rows = [
            {
                "player": k,
                "sg_fast": round(-self.theta_fast[k], 4),
                "sg_slow": round(-self.theta_slow[k], 4),
                "eff_n_slow": round(self.eff_n_slow[k], 2),
                "player_sd": round(self.player_sd_eb.get(k, float(np.sqrt(self.global_var))), 3),
            }
            for k in self.theta_fast
        ]
        return pd.DataFrame(rows).sort_values("sg_fast", ascending=False).reset_index(drop=True)


def _solve_ridge_als(
    y: np.ndarray,
    p_idx: np.ndarray,
    r_idx: np.ndarray,
    w: np.ndarray,
    lam_p: float,
    n_p: int,
    n_r: int,
    mu_p: float | np.ndarray = 0.0,
    init_theta: np.ndarray | None = None,
    max_iter: int = 45,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact alternating Gauss-Seidel solver for ``y ~ alpha_r + theta_p`` with Ridge prior."""
    theta = np.zeros(n_p, dtype=np.float64) if init_theta is None else init_theta.copy()
    denom_p = np.bincount(p_idx, weights=w, minlength=n_p) + lam_p
    denom_r = np.maximum(np.bincount(r_idx, weights=w, minlength=n_r), 1e-12)
    rhs_prior = lam_p * mu_p
    alpha = np.zeros(n_r, dtype=np.float64)
    for _ in range(max_iter):
        alpha = np.bincount(r_idx, weights=w * (y - theta[p_idx]), minlength=n_r) / denom_r
        th_new = (np.bincount(p_idx, weights=w * (y - alpha[r_idx]), minlength=n_p) + rhs_prior) / denom_p
        if np.max(np.abs(th_new - theta)) < tol:
            theta = th_new
            break
        theta = th_new
    eff_n = np.bincount(p_idx, weights=w, minlength=n_p)
    return theta, eff_n, alpha


def fit_hier_ridge_snapshot(
    rounds: pd.DataFrame,
    as_of_date: str | pd.Timestamp,
    config: HierRidgeConfig | None = None,
    key_col: str = "pnorm",
) -> HierRidgeState:
    """Fit a strictly causal cross-tour rating snapshot using only ``start_date < as_of_date``."""
    cfg = config or HierRidgeConfig()
    cutoff = pd.Timestamp(as_of_date).normalize()
    df = clean_espn_rounds(rounds) if "score_rel" not in rounds.columns or "pnorm" not in rounds.columns else rounds.copy()
    if "sdate" not in df.columns:
        df["sdate"] = pd.to_datetime(df["start_date"]).dt.normalize()
    hist = df[df["sdate"] < cutoff].copy()
    if hist.empty:
        raise ValueError(f"No golf rounds strictly before {cutoff.date()}")

    p_codes, p_uniques = pd.factorize(hist[key_col], sort=False)
    r_codes, _ = pd.factorize(hist["round_id"], sort=False)
    n_p, n_r = len(p_uniques), int(r_codes.max()) + 1
    y = hist["score_rel"].to_numpy(dtype=np.float64)
    ages = np.maximum(0.0, (cutoff - hist["sdate"]).dt.days.to_numpy(dtype=np.float64))
    tcode = hist["tour"].map(lambda t: TOUR_TO_CODE.get(str(t).lower(), 0)).to_numpy(dtype=np.int32)
    ntw_code = TOUR_TO_CODE["ntw"]
    tour_wt = np.where(tcode == ntw_code, cfg.ntw_weight, 1.0)

    ws = np.power(0.5, ages / cfg.slow_hl_days) * tour_wt
    tw = np.zeros((n_p, len(TOUR_ORDER)), dtype=np.float64)
    np.add.at(tw, (p_codes, tcode), ws)

    th0, _, _ = _solve_ridge_als(y, p_codes, r_codes, ws, cfg.slow_lam, n_p, n_r, max_iter=30)
    t_mu = np.zeros(len(TOUR_ORDER), dtype=np.float64)
    for t_i in range(len(TOUR_ORDER)):
        mt = tw[:, t_i] > 0.1
        if np.any(mt):
            t_mu[t_i] = float(np.sum(tw[mt, t_i] * th0[mt]) / np.maximum(np.sum(tw[mt, t_i]), 1e-9))
    dtw = tw.sum(axis=1)
    mu_p = np.where(dtw > 0, (tw @ t_mu) / np.maximum(dtw, 1e-9), 0.0)
    th_s, en_s, al_s = _solve_ridge_als(y, p_codes, r_codes, ws, cfg.slow_lam, n_p, n_r, mu_p=mu_p, init_theta=th0)

    wf = np.power(0.5, ages / cfg.fast_hl_days) * tour_wt
    th_f, _, _ = _solve_ridge_als(y, p_codes, r_codes, wf, cfg.fast_lam, n_p, n_r, mu_p=th_s, init_theta=th_s)

    # Historical residuals strictly < cutoff for volatility & course-history EB
    # Use slow-class residual scaled to OOS variance to avoid in-sample variance compression
    res = y - (th_s[p_codes] + al_s[r_codes])
    global_var = float(np.mean(res ** 2) * cfg.oos_var_inflation) if len(res) else cfg.course_sd_prior ** 2
    sum_r2 = np.bincount(p_codes, weights=(res ** 2) * cfg.oos_var_inflation, minlength=n_p)
    cnt_r = np.bincount(p_codes, minlength=n_p)
    p_sd_arr = np.sqrt((sum_r2 + cfg.player_sd_prior_n * global_var) / (cnt_r + cfg.player_sd_prior_n))

    hist_res = hist[[key_col, "course_name", "round_id", "sdate", "score_rel"]].copy()
    hist_res["res"] = res
    hist_res["y_c"] = hist_res["score_rel"] - hist_res.groupby("round_id")["score_rel"].transform("mean")

    # Course SD EB
    ev_sd = hist_res.groupby(["course_name", "round_id"])["y_c"].agg(["std", "size"]).reset_index()
    course_sd_eb: dict[str, float] = {}
    for cn, grp in ev_sd.dropna(subset=["std"]).groupby("course_name"):
        w_c = grp["size"].to_numpy(dtype=np.float64)
        csd = float(np.sum(grp["std"].to_numpy(dtype=np.float64) * w_c) / np.sum(w_c))
        tot_n = float(np.sum(w_c))
        course_sd_eb[str(cn)] = (csd * tot_n + cfg.course_sd_prior * cfg.course_sd_prior_n) / (
            tot_n + cfg.course_sd_prior_n
        )

    # Player-course affinity EB
    pc = hist_res.groupby([key_col, "course_name"])["res"].agg(["sum", "size"]).reset_index()
    course_hist_adj = {
        (str(r[0]), str(r[1])): float(r[2] / (r[3] + cfg.course_hist_lam))
        for r in pc.itertuples(index=False, name=None)
    }

    last_ev = hist_res.groupby(key_col)["sdate"].max().to_dict()

    return HierRidgeState(
        as_of_date=cutoff,
        config=cfg,
        theta_slow={str(k): float(th_s[i]) for i, k in enumerate(p_uniques)},
        theta_fast={str(k): float(th_f[i]) for i, k in enumerate(p_uniques)},
        eff_n_slow={str(k): float(en_s[i]) for i, k in enumerate(p_uniques)},
        tour_means={t: float(t_mu[i]) for i, t in enumerate(TOUR_ORDER)},
        player_sd_eb={str(k): float(p_sd_arr[i]) for i, k in enumerate(p_uniques)},
        course_sd_eb=course_sd_eb,
        course_hist_adj=course_hist_adj,
        last_event_date={str(k): pd.Timestamp(v) for k, v in last_ev.items()},
        global_var=global_var,
    )


def _player_t_scale(
    cfg: HierRidgeConfig,
    tour: str,
    round_num: int,
    course_par: float,
    pc_sd: float,
    p_sd_eb: float,
    theta: float,
    eff_n: float,
    behind_lead: float,
) -> float:
    vec = np.array(
        [
            1.0,
            float(tour.lower() == "eur"),
            float(tour.lower() == "liv"),
            float(round_num >= 3),
            float(course_par) - 71.0,
            float(pc_sd) - 2.90,
            float(p_sd_eb) - 2.85,
            float(np.clip(theta, -2.5, 2.5)),
            float(np.log1p(max(eff_n, 0.0))) - 3.5,
            float(np.clip(behind_lead, 0.0, 20.0)) / 10.0 if round_num == 4 else 0.0,
        ],
        dtype=np.float64,
    )
    return float(np.exp(np.clip(np.dot(cfg.log_sig_weights, vec), 0.4, 2.0)))


def _major_sd_multiplier(cfg: HierRidgeConfig, event_name: str | None) -> float:
    n = str(event_name or "").lower()
    if "u.s. open" in n or "us open" in n:
        return float(np.exp(cfg.us_open_log_sd_boost))
    if "the open" in n or "open championship" in n:
        return float(np.exp(cfg.the_open_log_sd_boost))
    return 1.0


def invert_winner_odds_to_mu(
    state: HierRidgeState,
    winner_fair_probs: dict[str, float],
    tour: str = "pga",
    course_name: str | None = None,
    min_players: int = 15,
) -> dict[str, float]:
    """Invert pre-tournament Betfair WINNER fair probabilities into market-implied skill offsets.

    Maps ``-log(p_win)`` linearly to the exact field mean & SD of ``state.expected_score_rel``
    across the observed players (lower ``mu`` = stronger golfer). Strictly zero-leakage when fed
    pre-Round-1 ``WINNER`` prices.
    """
    tour_l = str(tour).lower()
    canon_probs: dict[str, float] = {}
    for k, v in (winner_fair_probs or {}).items():
        try:
            vf = float(v)
        except Exception:
            continue
        if np.isfinite(vf) and vf > 1e-4:
            canon_probs[canon_player_name(k)] = vf
    if len(canon_probs) < min_players:
        return {}
    players = list(canon_probs.keys())
    raw_mu = np.array([state.expected_score_rel(p, tour_l, course_name)[0] for p in players], dtype=np.float64)
    lp = np.log(np.array([canon_probs[p] for p in players], dtype=np.float64))
    lp_sd = float(np.std(lp))
    mu_sd = float(np.std(raw_mu))
    if lp_sd < 1e-6 or mu_sd < 1e-6:
        return {}
    mu_mkt = float(np.mean(raw_mu)) - (lp - float(np.mean(lp))) / max(0.2, lp_sd) * max(0.3, mu_sd)
    return {players[i]: float(mu_mkt[i]) for i in range(len(players))}


def predict_twoball_3way(
    state: HierRidgeState,
    player_a: str,
    player_b: str,
    round_num: int,
    tour: str = "pga",
    course_name: str | None = None,
    course_par: float = 72.0,
    gap_days_a: float | None = None,
    gap_days_b: float | None = None,
    behind_lead_a: float = 0.0,
    behind_lead_b: float = 0.0,
    event_date: str | pd.Timestamp | None = None,
    event_name: str | None = None,
    market_mu: dict[str, float] | None = None,
    market_weight: float = 0.50,
    r1_res_a: float | None = None,
    r1_res_b: float | None = None,
) -> tuple[float, float, float]:
    """Return exact swap-symmetric ``(p_a_win, p_tie, p_b_win)`` for a 3-way round 2-ball.

    When ``round_num == 2`` and both players' strictly completed R1 residuals
    (``r1_res = (score_rel - field_mean_score_rel) - (theta - field_mean_theta)``) are supplied,
    applies a causal Empirical Bayes within-tournament skill update weighted by ``eff_n``.
    """
    cfg = state.config
    tour_l = str(tour).lower()
    rn = int(round_num)
    ev_dt = pd.Timestamp(event_date).normalize() if event_date is not None else state.as_of_date

    th_a, en_a, psd_a = state.expected_score_rel(player_a, tour_l, course_name)
    th_b, en_b, psd_b = state.expected_score_rel(player_b, tour_l, course_name)
    if market_mu and market_weight > 0.0:
        pa_k = player_a if player_a in market_mu else canon_player_name(player_a)
        pb_k = player_b if player_b in market_mu else canon_player_name(player_b)
        if pa_k in market_mu and pb_k in market_mu:
            w_m = float(np.clip(market_weight, 0.0, 1.0))
            th_a = (1.0 - w_m) * th_a + w_m * float(market_mu[pa_k])
            th_b = (1.0 - w_m) * th_b + w_m * float(market_mu[pb_k])

    if (
        rn == 2
        and r1_res_a is not None
        and r1_res_b is not None
        and np.isfinite(float(r1_res_a))
        and np.isfinite(float(r1_res_b))
    ):
        t2_a = cfg.eb_r2_tau_base ** 2 + (cfg.eb_r2_tau_ep ** 2) / (max(en_a, 0.0) + cfg.eb_r2_tau_ep_k)
        t2_b = cfg.eb_r2_tau_base ** 2 + (cfg.eb_r2_tau_ep ** 2) / (max(en_b, 0.0) + cfg.eb_r2_tau_ep_k)
        th_a += (t2_a / (t2_a + cfg.eb_r2_rd_var)) * float(r1_res_a)
        th_b += (t2_b / (t2_b + cfg.eb_r2_rd_var)) * float(r1_res_b)

    ga = state.gap_days(player_a, ev_dt) if gap_days_a is None else float(np.clip(gap_days_a, 0.0, 120.0))
    gb = state.gap_days(player_b, ev_dt) if gap_days_b is None else float(np.clip(gap_days_b, 0.0, 120.0))

    mu = cfg.slope_by_round.get(rn, 1.0) * (th_a - th_b) + cfg.gap_by_round.get(rn, 0.0) * (
        np.log1p(ga) - np.log1p(gb)
    )
    pc_sd = state.course_sd_eb.get(course_name or "", cfg.course_sd_prior)
    m_mult = _major_sd_multiplier(cfg, event_name)
    sa = _player_t_scale(cfg, tour_l, rn, course_par, pc_sd, psd_a, th_a, en_a, behind_lead_a) * m_mult
    sb = _player_t_scale(cfg, tour_l, rn, course_par, pc_sd, psd_b, th_b, en_b, behind_lead_b) * m_mult

    df_s = cfg.df_single
    df_d = cfg.df_diff
    var_diff = (sa ** 2 + sb ** 2) * (df_s / (df_s - 2.0)) * (1.0 - cfg.rho_wave)
    sc = float(np.sqrt(var_diff * (df_d - 2.0) / df_d))

    p_a = float(stats.t.cdf(-0.5, df=df_d, loc=mu, scale=sc))
    p_t = float(stats.t.cdf(0.5, df=df_d, loc=mu, scale=sc) - p_a)
    p_b = float(1.0 - stats.t.cdf(0.5, df=df_d, loc=mu, scale=sc))
    arr = np.clip(np.array([p_a, p_t, p_b], dtype=np.float64), 1e-6, 1.0)
    arr /= arr.sum()
    return float(arr[0]), float(arr[1]), float(arr[2])


_THREEBALL_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


@lru_cache(maxsize=16)
def _threeball_crn_tables(
    n_base: int,
    seed: int,
    skew_alpha: float,
    t_df: float | None,
    df_single: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 6-permutation CRN noise and U(-0.5, 0.5) phase tables for exact 3-ball symmetry."""
    if n_base < 1:
        raise ValueError("n_base must be >= 1")
    rng = np.random.default_rng(seed)
    if abs(skew_alpha) < 1e-6:
        df_use = float(t_df if (t_df is not None and t_df > 2.5) else df_single)
        z0 = stats.t.rvs(df=df_use, size=(n_base, 3), random_state=rng).astype(np.float64)
        var_fac = 1.0
    else:
        z0 = _sample_skew_normal_f32(rng, (n_base, 3), float(skew_alpha), t_df=t_df).astype(np.float64)
        df_ref = float(t_df if (t_df is not None and t_df > 2.5) else df_single)
        var_fac = float(np.sqrt(df_ref / (df_ref - 2.0)))
    z_sym = np.concatenate([z0[:, p] for p in _THREEBALL_PERMS], axis=0) * var_fac
    u0 = rng.uniform(-0.5, 0.5, size=(n_base, 1))
    u_phase = np.tile(u0, (6, 1))
    z_sym.setflags(write=False)
    u_phase.setflags(write=False)
    return z_sym, u_phase


def invert_winner_odds_to_mu_crn(
    state: HierRidgeState,
    winner_fair_probs: Mapping[str, float],
    tour: str = "pga",
    course_name: str | None = None,
    *,
    field_players: Sequence[str] | None = None,
    course_par: float = 72.0,
    event_name: str | None = None,
    event_date: str | pd.Timestamp | None = None,
    n_sim: int = 6000,
    seed: int = 42,
    min_players: int = 15,
) -> dict[str, float]:
    """Invert pre-Round-1 Betfair WINNER fair probabilities via exact CRN tournament fixed-point.

    Uses ``simulate_tournament_dh(..., top_k=1, market_weight=1.0)`` over a canonically sorted
    field so inverted skill offsets ``mu_mkt = -sg_pred`` are deterministic, order-invariant,
    and returned strictly for players actually priced in ``winner_fair_probs``.
    """
    canon_probs: dict[str, float] = {}
    for k, v in (winner_fair_probs or {}).items():
        try:
            vf = float(v)
        except Exception:
            continue
        if np.isfinite(vf) and vf > 1e-4:
            canon_probs[canon_player_name(k)] = vf
    if len(canon_probs) < max(int(min_players), 15):
        return {}

    sim_set = set(canon_probs.keys())
    if field_players is not None:
        sim_set.update(canon_player_name(p) for p in field_players)
    sim_players = sorted(sim_set)

    sim_df = simulate_tournament_dh(
        state,
        sim_players,
        top_k=1,
        tour=str(tour).lower(),
        course_name=course_name,
        n_sim=int(n_sim),
        seed=int(seed),
        event_date=event_date,
        course_par=float(course_par),
        event_name=event_name,
        winner_fair_probs=canon_probs,
        market_weight=1.0,
    )
    return {
        str(r.player): float(-r.sg_pred)
        for r in sim_df.itertuples(index=False)
        if str(r.player) in canon_probs
    }


def predict_threeball_dh(
    state: HierRidgeState,
    players: Sequence[str],
    round_num: int,
    tour: str = "pga",
    course_name: str | None = None,
    course_par: float = 72.0,
    gap_days: Sequence[float | None] | None = None,
    behind_lead: Sequence[float] | None = None,
    event_date: str | pd.Timestamp | None = None,
    event_name: str | None = None,
    r1_res_map: Mapping[str, float] | None = None,
    winner_fair_probs: Mapping[str, float] | None = None,
    market_mu: Mapping[str, float] | None = None,
    market_weight: float = 0.50,
    *,
    field_players: Sequence[str] | None = None,
    anchor_method: str = "crn",
    n_base: int = 2500,
    seed: int = 2026,
    crn_n_sim: int = 6000,
    crn_seed: int = 42,
) -> tuple[float, float, float]:
    """Return exact 6-permutation symmetric Betfair dead-heat win equities ``(p0, p1, p2)`` for a 3-ball.

    Implements Wave 5 verified Golf 3-ball physics (strictly tuned pre-2025, locked on 2025-2026):
      - 4-tour causal state (PGA / DPWT / LIV / Korn Ferry ``ntw`` bridge via ``load_rounds_with_ntw``).
      - Exact CRN fixed-point pre-R1 ``WINNER`` anchoring (``anchor_method="crn"``, or ``"linear"``
        via ``invert_winner_odds_to_mu``, or precomputed ``market_mu``) with a strict **all-3-priced
        guard** so partial 1-of-3 or 2-of-3 market coverage never corrupts relative 3-ball means.
      - R2-only causal Empirical Bayes residual updating (active ONLY when ``round_num == 2`` and all
        3 golfers have finite completed R1 residuals in ``r1_res_map``; strictly ignored on R1/R3/R4).
      - Heteroscedastic per-player scale with Major brutal-rough / links-wind SD multiplier
        (U.S. Open / The Open) and wave correlation ``rho_wave`` (default ``0.05``).
      - Right-skewed Skew-t round shocks (default ``sim_skew_alpha=1.5``, ``sim_t_df=14.0``),
        translation-invariant ``U(-0.5, 0.5)`` integer stroke rounding, and exact 6-permutation CRN
        guaranteeing ``max_err < 1e-12`` across all 6 player permutations and ``sum(p) == 1.0``.
    """
    if len(players) != 3:
        raise ValueError(f"predict_threeball_dh requires exactly 3 players, got {len(players)}")
    if gap_days is not None and len(gap_days) != 3:
        raise ValueError(f"gap_days must have length 3 when provided, got {len(gap_days)}")
    if behind_lead is not None and len(behind_lead) != 3:
        raise ValueError(f"behind_lead must have length 3 when provided, got {len(behind_lead)}")

    cfg = state.config
    tour_l = str(tour).lower()
    rn = int(round_num)
    ev_dt = pd.Timestamp(event_date).normalize() if event_date is not None else state.as_of_date
    pkeys = [canon_player_name(p) for p in players]

    th_model: list[float] = []
    ens: list[float] = []
    psds: list[float] = []
    for p in players:
        th, en, psd = state.expected_score_rel(p, tour_l, course_name)
        th_model.append(th)
        ens.append(en)
        psds.append(psd)

    # Resolve optional pre-R1 WINNER anchor under strict all-3-priced guard
    mkt_mu: dict[str, float] = {}
    if market_weight > 0.0:
        if market_mu is not None:
            for k, v in market_mu.items():
                try:
                    vf = float(v)
                except Exception:
                    continue
                if np.isfinite(vf):
                    mkt_mu[canon_player_name(k)] = vf
        elif winner_fair_probs:
            canon_wp: dict[str, float] = {}
            for k, v in winner_fair_probs.items():
                try:
                    vf = float(v)
                except Exception:
                    continue
                if np.isfinite(vf) and vf > 1e-4:
                    canon_wp[canon_player_name(k)] = vf
            # All-3-priced guard BEFORE running CRN fixed-point inversion
            if all(pk in canon_wp for pk in pkeys):
                method = str(anchor_method).lower()
                if method == "crn":
                    mkt_mu = invert_winner_odds_to_mu_crn(
                        state,
                        canon_wp,
                        tour=tour_l,
                        course_name=course_name,
                        field_players=field_players,
                        course_par=course_par,
                        event_name=event_name,
                        event_date=ev_dt,
                        n_sim=crn_n_sim,
                        seed=crn_seed,
                    )
                elif method == "linear":
                    mkt_mu = invert_winner_odds_to_mu(
                        state,
                        canon_wp,
                        tour=tour_l,
                        course_name=course_name,
                    )
                else:
                    raise ValueError(f"Unsupported anchor_method={anchor_method!r}; expected 'crn' or 'linear'")

    if mkt_mu and market_weight > 0.0 and all(pk in mkt_mu for pk in pkeys):
        w_m = float(np.clip(market_weight, 0.0, 1.0))
        th_use = [(1.0 - w_m) * th_model[i] + w_m * float(mkt_mu[pkeys[i]]) for i in range(3)]
    else:
        th_use = list(th_model)

    # Strictly R2-only causal Empirical Bayes residual update (never R3/R4!)
    th_sig = list(th_model)
    if rn == 2 and r1_res_map:
        canon_r1: dict[str, float] = {}
        for k, v in r1_res_map.items():
            if v is None:
                continue
            try:
                vf = float(v)
            except Exception:
                continue
            if np.isfinite(vf):
                canon_r1[canon_player_name(k)] = vf
        if all(pk in canon_r1 for pk in pkeys):
            for i in range(3):
                tau2 = cfg.eb_r2_tau_base ** 2 + (cfg.eb_r2_tau_ep ** 2) / (
                    max(ens[i], 0.0) + cfg.eb_r2_tau_ep_k
                )
                w_eb = tau2 / (tau2 + cfg.eb_r2_rd_var)
                eb_adj = w_eb * canon_r1[pkeys[i]]
                th_use[i] += eb_adj
                th_sig[i] += eb_adj

    gaps = [
        state.gap_days(players[i], ev_dt)
        if (gap_days is None or gap_days[i] is None)
        else float(np.clip(float(gap_days[i]), 0.0, 120.0))
        for i in range(3)
    ]
    behs = [0.0, 0.0, 0.0] if behind_lead is None else [float(behind_lead[i]) for i in range(3)]

    pc_sd = state.course_sd_eb.get(course_name or "", cfg.course_sd_prior)
    m_mult = _major_sd_multiplier(cfg, event_name)
    slope = cfg.slope_by_round.get(rn, 1.0)
    gap_coef = cfg.gap_by_round.get(rn, 0.0)

    mus = np.empty(3, dtype=np.float64)
    sigs = np.empty(3, dtype=np.float64)
    for i in range(3):
        mus[i] = slope * th_use[i] + gap_coef * np.log1p(gaps[i])
        sigs[i] = (
            _player_t_scale(cfg, tour_l, rn, course_par, pc_sd, psds[i], th_sig[i], ens[i], behs[i]) * m_mult
        )

    z_sym, u_phase = _threeball_crn_tables(
        n_base=int(n_base),
        seed=int(seed),
        skew_alpha=float(cfg.sim_skew_alpha),
        t_df=None if cfg.sim_t_df is None else float(cfg.sim_t_df),
        df_single=float(cfg.df_single),
    )
    ind_s = sigs * np.sqrt(max(0.01, 1.0 - float(cfg.rho_wave)))
    # Sort before mean so centering is bit-for-bit identical across all 6 player permutations
    m_c = mus - float(np.sort(mus).mean())
    sc = np.rint(m_c[None, :] + ind_s[None, :] * z_sym + u_phase)
    mn = sc.min(axis=1, keepdims=True)
    wm = (sc == mn).astype(np.float64)
    p = (wm / wm.sum(axis=1, keepdims=True)).mean(axis=0)
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    p /= float(np.sort(p).sum())
    return float(p[0]), float(p[1]), float(p[2])


def infer_tournament_format(
    tour: str,
    event_name: str | None = None,
    n_players: int = 144,
    season: int | None = None,
) -> tuple[int, int | None]:
    """Strictly pre-tournament format inference returning ``(n_rounds, cut_size)``.

    ``cut_size=None`` denotes a no-cut event (LIV, Signature/Playoff limited fields ``<= 82``).
    LIV switched from 54-hole (3-round) to 72-hole (4-round) stroke play in 2026.
    """
    tl = str(tour or "pga").lower()
    en = str(event_name or "").lower()
    if tl == "liv":
        return (4 if (season is not None and int(season) >= 2026) else 3), None
    if "masters" in en and not any(
        w in en for w in ("british", "czech", "european", "qatar", "andaluc", "australian")
    ):
        return 4, 50
    if "u.s. open" in en or "us open" in en:
        return 4, 60
    if "pga championship" in en and "australian" not in en and "bmw" not in en:
        return 4, 70
    if en.strip() == "the open" or "open championship" in en:
        return 4, 70
    if int(n_players) <= 82:
        return 4, None
    return 4, 65


def _sample_skew_normal_f32(
    rng: np.random.Generator,
    shape: tuple[int, int],
    alpha: float,
    t_df: float | None = None,
) -> np.ndarray:
    """Zero-mean, unit-variance Azzalini skew-normal (or variance-normalized skew-t) draws in float32."""
    if abs(alpha) < 1e-6:
        z = rng.standard_normal(size=shape, dtype=np.float32)
    else:
        delta = np.float32(alpha / np.sqrt(1.0 + alpha * alpha))
        c2 = np.float32(np.sqrt(1.0 - float(delta) ** 2))
        mean = np.float32(float(delta) * np.sqrt(2.0 / np.pi))
        inv_sd = np.float32(1.0 / np.sqrt(1.0 - 2.0 * float(delta) ** 2 / np.pi))
        u0 = np.abs(rng.standard_normal(size=shape, dtype=np.float32))
        u1 = rng.standard_normal(size=shape, dtype=np.float32)
        z = (delta * u0 + c2 * u1 - mean) * inv_sd
    if t_df is not None and t_df > 2.5:
        g = rng.chisquare(df=float(t_df), size=shape).astype(np.float32)
        z = z * np.sqrt(np.float32(float(t_df) - 2.0) / np.maximum(g, np.float32(0.1)))
    return z


def simulate_tournament_dh(
    state: HierRidgeState,
    players: list[str],
    top_k: int,
    tour: str = "pga",
    course_name: str | None = None,
    n_sim: int = 10000,
    seed: int = 42,
    event_date: str | pd.Timestamp | None = None,
    *,
    course_par: float = 72.0,
    event_name: str | None = None,
    n_rounds: int | None = None,
    cut_size: int | None | str = "auto",
    field_size: int | None = None,
    winner_fair_probs: dict[str, float] | None = None,
    market_weight: float = 0.0,
) -> pd.DataFrame:
    """Cut-aware, format-aware per-round heteroscedastic Skew-Normal MC returning Betfair dead-heat shares.

    Upgrades over v1 (validated strictly on pre-holdout 2023-2024 TUNE, n=198 events / 24,078 rows):
      - Format & cut rules via ``infer_tournament_format`` (3-round pre-2026 LIV, 4-round 2026+ LIV,
        no-cut limited-field Signature/Playoff events, Masters 50 / US Open 60 / PGA & Open 70 / reg 65).
      - Per-player, per-round heteroscedastic scale via ``_player_t_scale * _major_sd_multiplier``
        and right-skewed Azzalini skew-normal noise (thin left tail, fat blow-up right tail).
      - Calibrated between-round correlation ``tau_u(eff_n)`` and mild Laplace prior smoothing so
        zero-hit MC longshots never trigger ``log(1e-6)`` blowups while preserving exact ``sum(p_dh)``.
      - Optional ``field_size`` padding when callers only supply a partial Betfair runner subset
        (prevents the partial-field probability inflation bug), and optional zero-leakage pre-R1
        ``winner_fair_probs`` CRN fixed-point anchoring for derivative placement markets.
    """
    cfg = state.config
    rng = np.random.default_rng(seed)
    tour_l = str(tour).lower()
    n_req = len(players)
    if n_req == 0 or top_k < 1:
        raise ValueError("players must be non-empty and top_k >= 1")
    ev_dt = pd.Timestamp(event_date).normalize() if event_date is not None else state.as_of_date
    season = int(ev_dt.year)

    # Pad unpriced tail field players when a partial Betfair runner subset is passed with field_size
    n_pad = max(0, int(field_size) - n_req) if field_size is not None else 0
    sim_players = list(players) + [f"__unpriced_field_{j}__" for j in range(n_pad)]
    n_pl = len(sim_players)

    inferred_rounds, inferred_cut = infer_tournament_format(tour_l, event_name, n_pl, season)
    nr = int(inferred_rounds if n_rounds is None else n_rounds)
    if nr < 2:
        raise ValueError("n_rounds must be >= 2")
    cs: int | None = inferred_cut if cut_size == "auto" else (None if cut_size is None else int(cut_size))

    mu = np.empty(n_pl, dtype=np.float32)
    eff_n = np.empty(n_pl, dtype=np.float32)
    log_gap = np.empty(n_pl, dtype=np.float32)
    s12_tot = np.empty(n_pl, dtype=np.float32)
    s34_tot = np.empty(n_pl, dtype=np.float32)

    pc_sd = state.course_sd_eb.get(course_name or "", cfg.course_sd_prior)
    m_mult = _major_sd_multiplier(cfg, event_name)
    r34_rn = 3 if cs is not None else 1
    df_fac = float(np.sqrt(cfg.df_single / (cfg.df_single - 2.0)))

    for i, pk in enumerate(sim_players):
        th, en, ps = state.expected_score_rel(pk, tour_l, course_name)
        mu[i] = th
        eff_n[i] = en
        log_gap[i] = np.log1p(state.gap_days(pk, ev_dt))
        s12_tot[i] = _player_t_scale(cfg, tour_l, 1, course_par, pc_sd, ps, th, en, 0.0) * m_mult * df_fac
        s34_tot[i] = _player_t_scale(cfg, tour_l, r34_rn, course_par, pc_sd, ps, th, en, 0.0) * m_mult * df_fac

    tau_u = np.sqrt(
        np.float32(cfg.sim_tau_base ** 2)
        + np.float32(cfg.sim_tau_ep ** 2) / (np.maximum(eff_n, np.float32(0.0)) + np.float32(cfg.sim_tau_ep_k))
    )
    sd12 = np.sqrt(np.maximum(np.float32(1.5), s12_tot ** 2 - tau_u ** 2)) * np.float32(cfg.sim_sd_mult)
    sd34 = np.sqrt(np.maximum(np.float32(1.5), s34_tot ** 2 - tau_u ** 2)) * np.float32(
        cfg.sim_sd_mult * cfg.sim_r34_sd_mult
    )

    z_u = rng.standard_normal(size=(n_sim, n_pl), dtype=np.float32) * tau_u[None, :]
    alpha = float(cfg.sim_skew_alpha)
    t_df = cfg.sim_t_df
    e1 = _sample_skew_normal_f32(rng, (n_sim, n_pl), alpha, t_df=t_df) * sd12[None, :]
    e2 = _sample_skew_normal_f32(rng, (n_sim, n_pl), alpha, t_df=t_df) * sd12[None, :]
    e_rem = [_sample_skew_normal_f32(rng, (n_sim, n_pl), alpha, t_df=t_df) * sd34[None, :] for _ in range(nr - 2)]

    def _run_sim(mu_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_r12 = mu_vec + np.float32(cfg.sim_gap_coef) * (log_gap - np.float32(cfg.ref_log_gap))
        s12 = np.rint(mu_r12[None, :] + z_u + e1) + np.rint(mu_r12[None, :] + z_u + e2)
        if cs is None:
            made_m = np.ones((n_sim, n_pl), dtype=bool)
        else:
            k_cut = min(cs, n_pl)
            cut_score = np.partition(s12, k_cut - 1, axis=1)[:, k_cut - 1]
            made_m = s12 <= cut_score[:, None]
        rem_sum = np.zeros_like(s12)
        for e_r in e_rem:
            rem_sum += np.rint(mu_vec[None, :] + z_u + e_r)
        tot_m = np.where(made_m, s12 + rem_sum, np.float32(999.0) + s12)
        return tot_m, made_m

    mu_use = mu.copy()
    if winner_fair_probs and market_weight > 0.0:
        canon_wp = {
            canon_player_name(k): float(v)
            for k, v in winner_fair_probs.items()
            if np.isfinite(float(v)) and float(v) > 1e-4
        }
        idx_pr = [i for i, p in enumerate(sim_players) if canon_player_name(p) in canon_wp]
        if len(idx_pr) >= 15:
            ia = np.array(idx_pr, dtype=np.int64)
            pt = np.array([canon_wp[canon_player_name(sim_players[i])] for i in idx_pr], dtype=np.float64)
            mm = mu.copy()
            for _ in range(7):
                tt, _ = _run_sim(mm)
                mn = tt.min(axis=1, keepdims=True)
                wm = tt == mn
                pw = (wm / wm.sum(axis=1, keepdims=True)).mean(axis=0)
                um = np.ones(n_pl, dtype=bool)
                um[ia] = False
                ts = pt * max(0.5, 1.0 - float(pw[um].sum())) / max(1e-9, float(pt.sum()))
                delta = np.clip(0.55 * (np.log(np.maximum(pw[ia], 0.5 / n_sim)) - np.log(ts)), -1.5, 1.5)
                mm[ia] += delta.astype(np.float32)
                mm[ia] -= np.float32(mm[ia].mean() - mu[ia].mean())
            w_m = np.float32(np.clip(market_weight, 0.0, 1.0))
            mu_use = (np.float32(1.0) - w_m) * mu + w_m * mm

    tot, made = _run_sim(mu_use)

    eff_k = min(top_k, n_pl)
    if eff_k == 1:
        mn = tot.min(axis=1, keepdims=True)
        win_m = tot == mn
        share = win_m / win_m.sum(axis=1, keepdims=True)
    else:
        k_val = np.partition(tot, eff_k - 1, axis=1)[:, eff_k - 1 : eff_k]
        strict = tot < k_val
        tied = tot == k_val
        slots_left = np.maximum(0.0, float(eff_k) - strict.sum(axis=1, keepdims=True))
        n_tied = np.maximum(1.0, tied.sum(axis=1, keepdims=True))
        share = strict.astype(np.float64) + tied.astype(np.float64) * np.minimum(1.0, slots_left / n_tied)

    p_raw = share.mean(axis=0)
    lp = float(cfg.sim_mc_laplace_prior)
    if lp > 0.0:
        p_dh = (p_raw * float(n_sim) + lp * (float(eff_k) / float(n_pl))) / (float(n_sim) + lp)
    else:
        p_dh = p_raw

    return pd.DataFrame(
        {
            "player": players,
            "sg_pred": np.round(-mu_use[:n_req].astype(np.float64), 4),
            "eff_n_slow": np.round(eff_n[:n_req].astype(np.float64), 2),
            "p_make_cut": np.round(made[:, :n_req].mean(axis=0), 5),
            "p_dh": np.round(p_dh[:n_req], 6),
        }
    ).sort_values("p_dh", ascending=False).reset_index(drop=True)
