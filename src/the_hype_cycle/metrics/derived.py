"""Chỉ số dẫn xuất từ một RunResult (§48-49). Mẫu số 0 trả về None (N/A)."""

from __future__ import annotations

import math

from ..config import SimulationConfig
from .collector import RunResult


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def external_share(u_private: float, u_social: float, u_event: float, u_scarcity: float) -> float | None:
    """§25: U_ext / (U_private + U_ext); None khi mẫu số không dương."""
    u_ext = u_social + u_event + u_scarcity
    den = u_private + u_ext
    return u_ext / den if den > 0 else None


def max_drawdown(prices: list[float]) -> float:
    peak, dd = -math.inf, 0.0
    for p in prices:
        peak = max(peak, p)
        dd = max(dd, 1.0 - p / peak)
    return dd


def derive(result: RunResult, cfg: SimulationConfig) -> dict[str, float | int | bool | None]:
    n = cfg.population.n_agents
    ticks = result.ticks
    t_e = result.t_e if result.t_e is not None else cfg.shock.end_tick
    lc = cfg.lifecycle
    out: dict[str, float | int | bool | None] = {"block_seed": result.block_seed}

    # --- adoption và active ---
    out["cumulative_adoption_end"] = ticks[-1].cumulative_adopters / n
    out["cumulative_adoption_te"] = ticks[t_e].cumulative_adopters / n if t_e < len(ticks) else None
    active_share = [t.active_close / n for t in ticks]
    peak_active = max(active_share)
    out["peak_active_share"] = peak_active
    t_peak = active_share.index(peak_active)
    out["t_peak_active"] = t_peak

    # --- vòng đời (§38-43, §48) ---
    out["formed"] = result.formation_tick is not None
    out["formation_tick"] = result.formation_tick
    out["death_tick"] = result.death_tick
    out["right_censored"] = result.formation_tick is not None and result.death_tick is None
    if result.formation_tick is not None:
        post = active_share[result.formation_tick :]
        out["time_to_peak"] = post.index(max(post))  # đỉnh tính từ formation, không âm
    else:
        out["time_to_peak"] = None
    out["trend_lifetime"] = (
        result.death_tick - result.formation_tick
        if result.formation_tick is not None and result.death_tick is not None
        else None
    )

    # --- post-shock (§48) ---
    k_window = lc.post_shock_auc_window
    if t_e + k_window <= len(ticks):
        out["post_shock_active_auc"] = sum(t.active_open for t in ticks[t_e : t_e + k_window]) / n
    else:
        out["post_shock_active_auc"] = None
    for lag in lc.post_shock_retention_lags:
        if result.cohort_size > 0 and lag < len(result.cohort_active):
            out[f"retention_lag_{lag}"] = result.cohort_active[lag] / result.cohort_size
        else:
            out[f"retention_lag_{lag}"] = None
    out["cohort_te_size"] = result.cohort_size

    # --- giao dịch, FOMO, đầu cơ ---
    trades = result.trades
    n_tr = len(trades)
    out["trades_total"] = n_tr
    out["fomo_rate"] = _ratio(sum(1 for t in trades if t.fomo_dependent), n_tr)
    out["speculation_rate"] = _ratio(sum(1 for t in trades if t.purpose == "speculative"), n_tr)

    use_pre = [t for t in trades if t.purpose == "use" and t.tick < t_e]
    out["fomo_rate_use_pre_te"] = _ratio(sum(1 for t in use_pre if t.fomo_dependent), len(use_pre))
    shares = [
        s
        for t in use_pre
        if (s := external_share(t.u_private, t.u_social, t.u_event, t.u_scarcity)) is not None
    ]
    out["external_share_use_pre_te"] = sum(shares) / len(shares) if shares else None

    spec_buyers = {t.buyer_id for t in trades if t.purpose == "speculative"}
    resellers = {t.seller_id for t in trades if t.source == "secondary" and t.seller_id is not None}
    out["spec_buyers"] = len(spec_buyers)
    out["reseller_conversion"] = _ratio(len(spec_buyers & resellers), len(spec_buyers))
    resale_pnl = [t.realized_pnl for t in trades if t.realized_pnl is not None]
    out["resale_pnl_mean"] = sum(resale_pnl) / len(resale_pnl) if resale_pnl else None

    # --- giá ---
    fv = ticks[0].fair_value
    prices = [t.price_open for t in ticks]
    out["peak_price"] = max(prices)
    out["peak_price_premium"] = max(prices) / fv - 1.0
    out["price_drawdown"] = max_drawdown(prices)
    out["unfilled_bids_total"] = sum(t.unfilled_bids for t in ticks)
    return out
