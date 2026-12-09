"""Derive run metrics and return None for ratios with nonpositive denominators"""

from __future__ import annotations

import math
from statistics import median

from ..config import SimulationConfig
from .collector import RunResult


MIN_ELIGIBLE_FOR_BREAKPOINT = 10


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def external_share(u_private: float, u_social: float, u_event: float, u_scarcity: float) -> float | None:
    # Return the external utility share when total utility is positive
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

    out["cumulative_adoption_end"] = ticks[-1].cumulative_adopters / n
    # Opening t_e metrics use the close of t_e - 1, before any trades at t_e.
    if t_e == 0:
        out["cumulative_adoption_te"] = 0.0
    elif t_e <= len(ticks):
        out["cumulative_adoption_te"] = ticks[t_e - 1].cumulative_adopters / n
    else:
        out["cumulative_adoption_te"] = None
    active_share = [t.active_close / n for t in ticks]
    peak_active = max(active_share)
    out["peak_active_share"] = peak_active
    t_peak = active_share.index(peak_active)
    out["t_peak_active"] = t_peak

    out["formed"] = result.formation_tick is not None
    out["formation_tick"] = result.formation_tick
    out["death_tick"] = result.death_tick
    out["right_censored"] = result.formation_tick is not None and result.death_tick is None
    if result.formation_tick is not None:
        post = active_share[result.formation_tick :]
        out["time_to_peak"] = post.index(max(post))
    else:
        out["time_to_peak"] = None
    out["trend_lifetime"] = (
        result.death_tick - result.formation_tick
        if result.formation_tick is not None and result.death_tick is not None
        else None
    )

    k_window = lc.post_shock_auc_window
    post_shock = ticks[t_e : t_e + k_window] if t_e + k_window <= len(ticks) else []
    active_auc = sum(t.active_open for t in post_shock) / n if post_shock else None
    out["post_shock_active_auc"] = active_auc
    if post_shock:
        win_prices = [t.price_open for t in post_shock]
        out["post_shock_price_drawdown"] = max_drawdown(win_prices)
        out["post_shock_price_start"] = win_prices[0]
        out["post_shock_price_min"] = min(win_prices)
        out["post_shock_price_max"] = max(win_prices)
        # Maximum increase relative to an earlier low in the same window.
        low, runup = math.inf, 0.0
        for px in win_prices:
            low = min(low, px)
            runup = max(runup, px / low - 1.0)
        out["post_shock_price_runup"] = runup
    else:
        for key in (
            "post_shock_price_drawdown", "post_shock_price_start",
            "post_shock_price_min", "post_shock_price_max", "post_shock_price_runup",
        ):
            out[key] = None

    # Both components are tracked independently from total opening activity.
    if (
        active_auc is not None
        and len(result.cohort_active) >= k_window
        and len(result.new_adopter_active) >= k_window
    ):
        auc_c = sum(result.cohort_active[:k_window]) / n
        auc_n = sum(result.new_adopter_active[:k_window]) / n
        out["auc_cohort_te"] = auc_c
        out["auc_new_adopters"] = auc_n
        out["auc_decomp_residual"] = auc_c + auc_n - active_auc
        out["cohort_share_of_auc"] = _ratio(auc_c, auc_c + auc_n)
    else:
        out["auc_cohort_te"] = out["auc_new_adopters"] = out["auc_decomp_residual"] = out["cohort_share_of_auc"] = None
    out["cohort_matches_active_open_te"] = (
        ticks[t_e].active_open == result.cohort_size if t_e < len(ticks) else None
    )
    out["new_adopters_post_te"] = sum(t.new_adopters for t in ticks[t_e:])
    out["price_at_te"] = ticks[t_e].price_open if t_e < len(ticks) else None
    out["primary_stock_at_te"] = ticks[t_e].primary_stock_open if t_e < len(ticks) else None
    out["secondary_stock_at_te"] = ticks[t_e].secondary_stock_open if t_e < len(ticks) else None
    out["spec_held_at_te"] = ticks[t_e].spec_held_open if t_e < len(ticks) else None
    for lag in lc.post_shock_retention_lags:
        if result.cohort_size > 0 and lag < len(result.cohort_active):
            out[f"retention_lag_{lag}"] = result.cohort_active[lag] / result.cohort_size
        else:
            out[f"retention_lag_{lag}"] = None
    out["cohort_te_size"] = result.cohort_size

    # giao dịch, FOMO, đầu cơ
    trades = result.trades
    n_tr = len(trades)
    out["trades_total"] = n_tr
    out["fomo_rate"] = _ratio(sum(1 for t in trades if t.fomo_dependent), n_tr)
    out["speculation_rate"] = _ratio(sum(1 for t in trades if t.purpose == "speculative"), n_tr)

    use_pre = [t for t in trades if t.purpose == "use" and t.tick < t_e]
    out["median_adoption_tick_pre_te"] = median(t.tick for t in use_pre) if use_pre else None
    cohort_ids = result.cohort_ids or set()
    cohort_trades = [t for t in use_pre if t.buyer_id in cohort_ids]
    out["cohort_fomo_share_te"] = (
        _ratio(sum(t.fomo_dependent for t in cohort_trades), len(cohort_trades))
        if len(cohort_trades) == result.cohort_size else None
    )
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

    # giá
    fv = ticks[0].fair_value
    prices = [t.price_open for t in ticks]
    out["price_end"] = ticks[-1].price_close
    prices_traded = [t.price for t in trades]
    out["mean_trade_price"] = sum(prices_traded) / len(prices_traded) if prices_traded else None
    out["peak_price"] = max(prices)
    out["peak_price_premium"] = max(prices) / fv - 1.0
    out["price_drawdown"] = max_drawdown(prices)
    out["unfilled_bids_total"] = sum(t.unfilled_bids for t in ticks)

    # mốc pilot
    ms = result.milestones
    chain = [
        ("stockout", ms.t_stockout_primary),
        ("roi_pass", ms.t_first_roi_pass),
        ("spec_fill", ms.t_first_spec_fill),
        ("resale_fill", ms.t_first_resale_fill),
    ]
    for name, tick_value in chain:
        out[f"t_{name}"] = tick_value
    # Mắt xích đầu tiên chưa đạt, trả lời "vì sao resale ít". None nghĩa là đủ cả bốn mốc
    out["first_unreached_milestone"] = next((name for name, v in chain if v is None), None)
    out["secondary_trades_total"] = sum(t.trades_secondary for t in ticks)
    out["spec_trades_total"] = sum(t.trades_spec for t in ticks)
    out["listings_total"] = sum(t.new_listings for t in ticks)
    out["peak_spec_held"] = max(t.spec_held_close for t in ticks)

    cash_blk = sum(t.blocked_cash for t in ticks)
    cost_blk = sum(t.blocked_price_cost for t in ticks)
    eligible = sum(t.demand_total + t.blocked_cash + t.blocked_price_cost for t in ticks)
    out["blocked_cash_total"] = cash_blk
    out["blocked_price_cost_total"] = cost_blk
    out["blocked_cash_share"] = _ratio(cash_blk, eligible)
    out["blocked_price_cost_share"] = _ratio(cost_blk, eligible)
    out["eligible_ex_price_total"] = eligible
    out["t_first_cash_block"] = next((t.tick for t in ticks if t.blocked_cash > 0), None)
    out["t_first_price_cost_block"] = next((t.tick for t in ticks if t.blocked_price_cost > 0), None)
    brk = next(
        (
            t
            for t in ticks
            if (t.demand_total + t.blocked_cash + t.blocked_price_cost) >= MIN_ELIGIBLE_FOR_BREAKPOINT
            and t.blocked_cash >= 0.5 * (t.demand_total + t.blocked_cash + t.blocked_price_cost)
        ),
        None,
    )
    out["t_cash_breakpoint"] = brk.tick if brk else None
    out["price_at_cash_breakpoint"] = brk.price_open if brk else None

    # Report cash-blocking rates even when no tick reaches the breakpoint.
    measurable = [
        (t, t.blocked_cash / (t.demand_total + t.blocked_cash + t.blocked_price_cost))
        for t in ticks
        if (t.demand_total + t.blocked_cash + t.blocked_price_cost) >= MIN_ELIGIBLE_FOR_BREAKPOINT
    ]
    first10 = next(((t, sh) for t, sh in measurable if sh >= 0.10), None)
    out["t_cash_block_10pct"] = first10[0].tick if first10 else None
    out["price_at_cash_block_10pct"] = first10[0].price_open if first10 else None
    peak = max(measurable, key=lambda x: x[1]) if measurable else None
    out["peak_cash_block_share"] = peak[1] if peak else None
    out["t_peak_cash_block"] = peak[0].tick if peak else None
    out["price_at_peak_cash_block"] = peak[0].price_open if peak else None
    return out
