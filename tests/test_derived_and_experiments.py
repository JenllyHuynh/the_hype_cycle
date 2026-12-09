"""Tests for derived metrics, cohort timing, and experiment scenarios"""

from __future__ import annotations

import math

from conftest import make_agent, make_tiny_config

from the_hype_cycle.experiments import cluster4_same_adoption  # noqa: F401
from the_hype_cycle.analysis import agent_features, bootstrap_ci, cluster_agents, interaction_contrast
from the_hype_cycle.config import SimulationConfig
from the_hype_cycle.experiments import (
    cluster1_social_x_celebrity,
    cluster2_scarcity_x_reseller,
    cluster3_hype_vs_quality,
    cluster4_same_adoption,
)
from the_hype_cycle.metrics import derive, external_share, max_drawdown
from the_hype_cycle.simulation.engine import SimulationEngine


def _run(cfg: SimulationConfig):
    return SimulationEngine(cfg).run()


def test_cluster_builders_have_expected_cells() -> None:
    assert len(cluster1_social_x_celebrity(0)) == 4
    assert len(cluster2_scarcity_x_reseller(0)) == 4
    assert len(cluster3_hype_vs_quality(0)) == 4
    assert set(cluster4_same_adoption(0)) == {"H_preference", "H_shock"}


def test_cluster1_cells_share_population_and_differ_only_in_channels() -> None:
    cells = cluster1_social_x_celebrity(5)
    pops = {c.population for c in cells.values()}
    assert len(pops) == 1
    assert not cells["A_baseline"].shock.enabled and cells["D_media_celebrity"].shock.enabled
    assert not cells["C_celebrity"].diffusion.media_enabled


def test_cohort_te_retention_is_monotone_and_starts_at_one() -> None:
    cfg = cluster1_social_x_celebrity(1)["D_media_celebrity"]
    res = _run(cfg)
    assert res.t_e == cfg.shock.end_tick
    assert res.cohort_size > 0
    assert res.cohort_active[0] == res.cohort_size
    assert all(b <= a for a, b in zip(res.cohort_active, res.cohort_active[1:]))


def test_derive_metrics_are_consistent() -> None:
    cfg = cluster2_scarcity_x_reseller(2)["normal_reseller_on"]
    res = _run(cfg)
    d = derive(res, cfg)
    assert 0.0 <= d["cumulative_adoption_end"] <= 1.0
    assert d["trades_total"] == len(res.trades)
    if d["spec_buyers"]:
        assert 0.0 <= d["reseller_conversion"] <= 1.0
    assert d["price_drawdown"] >= 0.0
    if d["time_to_peak"] is not None:
        assert d["time_to_peak"] >= 0


def test_na_when_denominator_is_zero() -> None:
    cfg = cluster2_scarcity_x_reseller(2)["normal_reseller_off"]
    d = derive(_run(cfg), cfg)
    assert d["spec_buyers"] == 0 and d["reseller_conversion"] is None


def test_external_share_and_drawdown_helpers() -> None:
    assert external_share(0.0, 0.0, 0.0, 0.0) is None
    assert math.isclose(external_share(0.5, 0.2, 0.2, 0.1), 0.5)
    assert math.isclose(max_drawdown([100, 150, 75, 100]), 0.5)


def test_stats_helpers() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, None])
    assert ci["n"] == 3 and ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    inter = interaction_contrast([1.0], [2.0], [3.0], [6.0])
    assert math.isclose(inter["mean"], (6 - 3) - (2 - 1))


def test_clustering_runs_on_pre_te_features() -> None:
    cfg = cluster2_scarcity_x_reseller(3)["normal_reseller_on"]
    res = _run(cfg)
    feats = agent_features(res, cfg.population.n_agents)
    out = cluster_agents(feats)
    assert out["n_buyers"] + out["n_never_bought"] == cfg.population.n_agents
    assert out["status"] in {"ok", "too_few_buyers", "no_variance", "no_valid_k"}


def test_celebrity_raises_adoption_above_baseline() -> None:
    cells = cluster1_social_x_celebrity(0)
    a = _run(cells["A_baseline"]).ticks[-1].cumulative_adopters
    c = _run(cells["C_celebrity"]).ticks[-1].cumulative_adopters
    assert c > a


from dataclasses import replace  # noqa: E402

from the_hype_cycle.agents.agent import TradeRecord  # noqa: E402
from the_hype_cycle.config import ShockConfig  # noqa: E402
from the_hype_cycle.metrics.collector import RunResult, TickMetrics  # noqa: E402


def _tm(tick: int, cum: int) -> TickMetrics:
    return TickMetrics(
        tick=tick, aware_count=0, active_open=0, active_close=0, new_adopters=0, cumulative_adopters=cum,
        shock_strength=0.0, demand_use=0, demand_spec=0, demand_total=0, unfilled_bids=0, blocked_cash=0,
        blocked_price_cost=0, primary_stock_open=0, secondary_stock_open=0, supply_open=0, spec_held_close=0,
        new_listings=0, trades_total=0, trades_primary=0, trades_secondary=0, trades_use=0, trades_spec=0,
        trades_fomo=0, price_open=75.0, price_close=75.0, fair_value=75.0, demand_pressure=0.0, scarcity_open=0.0,
    )


def _use_trade(tick: int, fomo: bool) -> TradeRecord:
    return TradeRecord(
        tick=tick, unit_id=tick, buyer_id=tick, seller_id=None, source="primary", purpose="use", price=75.0,
        fee=0.0, fomo_dependent=fomo, u_private=0.5, u_social=0.1, u_event=0.1, u_scarcity=0.0, c_price=0.1,
    )


def test_te_convention_excludes_trade_exactly_at_te() -> None:
    """Verify that opening t_e metrics exclude trades at t_e."""
    cfg = SimulationConfig(
        population=SimulationConfig().population.__class__(n_agents=10),
        shock=ShockConfig(enabled=True, start_tick=0, duration=2),
        horizon=4,
    )
    res = RunResult(block_seed=0)
    res.ticks = [_tm(0, 1), _tm(1, 2), _tm(2, 3), _tm(3, 3)]
    res.trades = [_use_trade(0, False), _use_trade(1, False), _use_trade(2, True)]
    res.t_e = 2
    d = derive(res, cfg)
    assert d["cumulative_adoption_te"] == 0.2
    assert d["fomo_rate_use_pre_te"] == 0.0
    assert d["cumulative_adoption_end"] == 0.3


def test_te_adoption_matches_engine_cohort_convention() -> None:
    cfg = cluster1_social_x_celebrity(1)["D_media_celebrity"]
    res = _run(cfg)
    t_e = cfg.shock.end_tick
    n_before = sum(1 for tr in res.trades if tr.purpose == "use" and tr.tick < t_e)
    assert derive(res, cfg)["cumulative_adoption_te"] == n_before / cfg.population.n_agents


def test_post_shock_drawdown_uses_only_opening_prices_inside_window() -> None:
    cfg = make_tiny_config(horizon=5)
    cfg = cfg.with_updates(lifecycle=replace(cfg.lifecycle, post_shock_auc_window=3))
    result = RunResult(block_seed=0, t_e=1)
    result.ticks = [
        replace(_tm(tick, 0), price_open=price)
        for tick, price in enumerate((200.0, 80.0, 100.0, 90.0, 40.0))
    ]

    metrics = derive(result, cfg)
    assert math.isclose(metrics["post_shock_price_drawdown"], 0.10)
    assert math.isclose(metrics["price_drawdown"], 0.80)
    assert "auc_new_adopters" in metrics and metrics["auc_new_adopters"] is None
    assert derive(result, cfg.with_updates(
        lifecycle=replace(cfg.lifecycle, post_shock_auc_window=5),
    ))["post_shock_price_drawdown"] is None


def test_auc_decomposition_counts_tick_te_buyers_from_the_next_opening() -> None:
    cfg = make_tiny_config(s_init=1, horizon=3, resellers_enabled=False)
    cfg = cfg.with_updates(
        shock=replace(cfg.shock, start_tick=0, duration=1),
        supply=replace(cfg.supply, restock_schedule=((1, 1),)),
        pricing=replace(cfg.pricing, alpha=0.0),
        retention=replace(cfg.retention, h_min=0.0, h_max=0.0),
        lifecycle=replace(cfg.lifecycle, post_shock_auc_window=2),
    )
    agents = [make_agent(0), make_agent(1)]
    result = SimulationEngine(cfg, agents=agents, neighbors=[(), ()]).run()
    metrics = derive(result, cfg)

    assert [trade.tick for trade in result.trades] == [0, 1]
    assert result.cohort_active == [1, 1]
    assert result.new_adopter_active == [0, 1]
    assert metrics["cohort_te_size"] == 1
    assert metrics["auc_cohort_te"] == 1.0
    assert metrics["auc_new_adopters"] == 0.5
    assert metrics["post_shock_active_auc"] == 1.5
    assert metrics["auc_decomp_residual"] == 0.0


def test_pilot_milestones_and_block_rates_exported() -> None:
    cfg = cluster2_scarcity_x_reseller(2)["normal_reseller_on"]
    d = derive(_run(cfg), cfg)
    for key in ("t_stockout", "t_roi_pass", "t_spec_fill", "t_resale_fill", "first_unreached_milestone",
                "blocked_cash_share", "blocked_price_cost_share", "t_cash_breakpoint", "secondary_trades_total"):
        assert key in d
    assert d["t_resale_fill"] is not None and d["first_unreached_milestone"] is None
    cfg_off = cluster2_scarcity_x_reseller(2)["normal_reseller_off"]
    d_off = derive(_run(cfg_off), cfg_off)
    assert d_off["t_spec_fill"] is None and d_off["first_unreached_milestone"] in {"stockout", "roi_pass", "spec_fill"}


def test_w_intrinsic_switches_at_te_only_when_post_value_set() -> None:
    base = cluster4_same_adoption(0)["H_shock"]
    eng = SimulationEngine(base.with_updates(horizon=3))
    eng.step(0)
    assert eng._w_int == base.utility.w_intrinsic
    cfg_eq = cluster4_same_adoption(0, w_i_post_common=1.1)["H_shock"]
    eng2 = SimulationEngine(cfg_eq)
    eng2.step(cfg_eq.shock.end_tick - 1)
    assert eng2._w_int == cfg_eq.utility.w_intrinsic
    eng2.step(cfg_eq.shock.end_tick)
    assert eng2._w_int == 1.1


def test_eqw_branch_identical_before_te() -> None:
    from the_hype_cycle.experiments import cluster4_locked_branches

    locked = dict(w_i_preference=1.4, c0_preference=0.3, w_i_shock=0.8, c0_shock=0.85, w_i_common=1.1)
    cells = cluster4_locked_branches(0, locked)
    a = _run(cells["H_shock"].with_updates(horizon=cells["H_shock"].shock.end_tick))
    b = _run(cells["H_shock_eqw"].with_updates(horizon=cells["H_shock"].shock.end_tick))
    assert a.trades == b.trades
