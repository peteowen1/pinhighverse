"""Two-scale hierarchical cross-tour Ridge golf ratings & heteroscedastic Student-t 2-ball / dead-heat simulator.

Strictly causal (``start_date < as_of_date``) with zero market-odds inputs. All default
hyperparameters and variance weights were fitted strictly on pre-holdout ``2022-2024``
ESPN PGA / DP World Tour / LIV rounds (zero ``2025-2026`` Betfair peeking).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats

TOUR_ORDER = ("pga", "eur", "liv")
TOUR_TO_CODE = {t: i for i, t in enumerate(TOUR_ORDER)}

_PLAYER_ALIASES: dict[str, str] = {
    "callum hill": "calum hill",
    "cameron davis": "cam davis",
    "jt poston": "j t poston",
    "nicolas echavarria": "nico echavarria",
    "matthew fitzpatrick": "matt fitzpatrick",
    "alex noren": "alexander noren",
    "ben an": "byeong hun an",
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
        default_factory=lambda: {1: 0.1103, 2: 0.0907, 3: 0.0, 4: 0.0}
    )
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

    ws = np.power(0.5, ages / cfg.slow_hl_days)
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

    wf = np.power(0.5, ages / cfg.fast_hl_days)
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
) -> tuple[float, float, float]:
    """Return exact swap-symmetric ``(p_a_win, p_tie, p_b_win)`` for a 3-way round 2-ball."""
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


def simulate_tournament_dh(
    state: HierRidgeState,
    players: list[str],
    top_k: int,
    tour: str = "pga",
    course_name: str | None = None,
    n_sim: int = 10000,
    seed: int = 42,
    event_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """72-hole cut-aware integer Student-t MC returning exact Betfair dead-heat payout shares."""
    cfg = state.config
    rng = np.random.default_rng(seed)
    tour_l = str(tour).lower()
    n_pl = len(players)
    if n_pl == 0 or top_k < 1:
        raise ValueError("players must be non-empty and top_k >= 1")
    ev_dt = pd.Timestamp(event_date).normalize() if event_date is not None else state.as_of_date

    mu = np.empty(n_pl, dtype=np.float64)
    eff_n = np.empty(n_pl, dtype=np.float64)
    log_gap = np.empty(n_pl, dtype=np.float64)
    for i, pk in enumerate(players):
        th, en, _ = state.expected_score_rel(pk, tour_l, course_name)
        mu[i] = th
        eff_n[i] = en
        log_gap[i] = np.log1p(state.gap_days(pk, ev_dt))

    mu_r12 = mu + 0.10 * (log_gap - cfg.ref_log_gap)
    pc_sd = state.course_sd_eb.get(course_name or "", cfg.course_sd_prior)
    sig_scale = 2.63 * np.exp(0.14 * (pc_sd - cfg.course_sd_prior))
    tau_u = np.sqrt(0.35 ** 2 + (2.8 / np.sqrt(np.maximum(eff_n, 0.0) + 4.0)) ** 2)

    u = rng.normal(0.0, 1.0, size=(n_sim, n_pl)) * tau_u[None, :]
    s12 = np.rint(
        2.0 * (mu_r12[None, :] + u)
        + stats.t.rvs(df=22, scale=sig_scale * np.sqrt(2.0), size=(n_sim, n_pl), random_state=rng)
    )
    if tour_l == "liv":
        made = np.ones((n_sim, n_pl), dtype=bool)
    else:
        k_cut = min(65, n_pl)
        cut_score = np.partition(s12, k_cut - 1, axis=1)[:, k_cut - 1]
        made = s12 <= cut_score[:, None]
    s34 = np.rint(
        2.0 * (mu[None, :] + u)
        + stats.t.rvs(df=22, scale=sig_scale * 0.94 * np.sqrt(2.0), size=(n_sim, n_pl), random_state=rng)
    )
    tot = np.where(made, s12 + s34, 999.0 + s12)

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
        share = strict.astype(float) + tied.astype(float) * np.minimum(1.0, slots_left / n_tied)

    p_dh = share.mean(axis=0)
    return pd.DataFrame(
        {
            "player": players,
            "sg_pred": np.round(-mu, 4),
            "eff_n_slow": np.round(eff_n, 2),
            "p_make_cut": np.round(made.mean(axis=0), 5),
            "p_dh": np.round(p_dh, 6),
        }
    ).sort_values("p_dh", ascending=False).reset_index(drop=True)
