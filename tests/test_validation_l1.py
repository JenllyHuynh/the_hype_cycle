"""Level 1 logical validation checks"""

from __future__ import annotations

import math
from dataclasses import replace

from conftest import make_agent, make_tiny_config

from the_hype_cycle.agents.agent import InventoryLot
from the_hype_cycle.config import SimulationConfig
from the_hype_cycle.market.pricing import (
    expected_buy_roi,
    fair_value,
    forecast_next_price,
)
from the_hype_cycle.simulation.engine import SimulationEngine


def test_1_zero_supply_positive_demand() -> None:
    # Verify bounded price pressure and no fills with zero supply
    cfg = make_tiny_config(s_init=0, s_ref=10, initial_price=75.0, resellers_enabled=False)
    agents = [make_agent(0, intrinsic=0.95, budget=500.0, threshold=0.2)]
    engine = SimulationEngine(cfg, agents=agents, neighbors=[()])

    m, trades = engine.step(0)

    assert m.supply_open == 0
    assert m.demand_total == 1
    assert len(trades) == 0
    assert 0.0 < m.demand_pressure < 1.0
    assert math.isfinite(m.price_close) and m.price_close > m.price_open


def test_2_equilibrium_and_mean_reversion() -> None:
    # Verify price equilibrium and reversion toward fair value
    cfg_eq = make_tiny_config(s_init=1, s_ref=10, initial_price=75.0, resellers_enabled=False)
    agents_eq = [make_agent(0, intrinsic=0.95, budget=500.0, threshold=0.2)]
    engine_eq = SimulationEngine(cfg_eq, agents=agents_eq, neighbors=[()])
    m_eq, _ = engine_eq.step(0)
    assert m_eq.demand_total == m_eq.supply_open == 1
    assert math.isclose(m_eq.demand_pressure, 0.0, abs_tol=1e-12)
    assert math.isclose(m_eq.price_close, m_eq.fair_value, rel_tol=1e-12)

    cfg_rev = make_tiny_config(s_init=0, s_ref=10, initial_price=120.0, resellers_enabled=False)
    agents_rev = [make_agent(0, intrinsic=0.0, budget=500.0, threshold=0.9)]
    engine_rev = SimulationEngine(cfg_rev, agents=agents_rev, neighbors=[()])
    m_rev, _ = engine_rev.step(0)
    assert m_rev.demand_total == 0 and m_rev.supply_open == 0
    assert m_rev.fair_value < m_rev.price_close < m_rev.price_open


def test_3_flat_history_forecast_and_listing() -> None:
    # Verify flat-price forecasts and cash-neutral listings with no demand
    cfg = make_tiny_config(s_init=0, s_ref=10, initial_price=100.0, resellers_enabled=True)
    seller = make_agent(0, intrinsic=0.0, budget=500.0, threshold=0.9)
    lot = InventoryLot(unit_id=999, owner_id=0, cost_basis=90.0, acquired_tick=-1)
    seller.spec_held.append(lot)

    p_hat = forecast_next_price(100.0, 100.0, seller.traits.lambda_trend, cfg.pricing.r_max)
    assert math.isclose(p_hat, 100.0, rel_tol=1e-12)
    assert math.isclose(expected_buy_roi(100.0, p_hat, cfg.pricing.fee_rate), -cfg.pricing.fee_rate, rel_tol=1e-12)

    engine = SimulationEngine(cfg, agents=[seller], neighbors=[()])
    cash_before = seller.cash
    m, trades = engine.step(0)

    assert m.new_listings == 1
    assert m.secondary_stock_open == 1
    assert len(trades) == 0
    assert len(seller.spec_held) == 0
    assert len(seller.spec_listed) == 1
    assert math.isclose(seller.cash, cash_before, rel_tol=1e-12)


def test_4_secondary_fill_accounting_and_no_same_tick_resale() -> None:
    # Verify secondary settlement and the ban on same-tick relisting
    cfg = make_tiny_config(s_init=0, s_ref=10, initial_price=100.0, resellers_enabled=True)
    seller = make_agent(0, intrinsic=0.0, budget=200.0, threshold=0.9)
    lot = InventoryLot(unit_id=77, owner_id=0, cost_basis=80.0, acquired_tick=-1)
    seller.spec_held.append(lot)

    buyer = make_agent(
        1,
        intrinsic=0.0,
        speculation=0.9,
        budget=500.0,
        threshold=0.1,
        has_used=True,
    )
    engine = SimulationEngine(cfg, agents=[seller, buyer], neighbors=[(), ()])
    # Rising prices would otherwise keep the seller's lot off the market.
    seller.spec_held.clear()
    seller.spec_listed.append(lot)
    engine.market.add_listing(lot, tick=0)
    engine.market.prev_price = 85.0  # Set momentum high enough to clear the ROI threshold.
    engine.market.price = 100.0

    m, trades = engine.step(0)

    assert len(trades) == 1
    tr = trades[0]
    assert tr.source == "secondary"
    assert tr.purpose == "speculative"
    assert tr.buyer_id == 1 and tr.seller_id == 0
    assert math.isclose(buyer.cash, 400.0, rel_tol=1e-12)
    assert math.isclose(seller.cash, 200.0 + 95.0, rel_tol=1e-12)
    assert math.isclose(engine.market.fee_revenue, 5.0, rel_tol=1e-12)
    assert len(buyer.spec_held) == 1 and len(buyer.spec_listed) == 0
    assert buyer.spec_held[0].acquired_tick == 0


def test_market_can_prioritize_primary_and_fall_back_to_secondary() -> None:
    cfg = make_tiny_config(s_init=1, resellers_enabled=False)
    for secondary_first, expected_sources in (
        (True, ["secondary", "primary"]),
        (False, ["primary", "secondary"]),
    ):
        case = cfg.with_updates(supply=replace(cfg.supply, secondary_first=secondary_first))
        seller = make_agent(0)
        lot = InventoryLot(unit_id=77, owner_id=0, cost_basis=60.0, acquired_tick=-1)
        seller.spec_listed.append(lot)
        buyers = [make_agent(i, intrinsic=0.95, threshold=0.3) for i in (1, 2)]
        engine = SimulationEngine(case, agents=[seller, *buyers], neighbors=[(), (), ()])
        engine.market.add_listing(lot, tick=0)

        _, trades = engine.step(0)

        assert [trade.source for trade in trades] == expected_sources
        assert engine.market.listed_units == 0
        assert math.isclose(engine.market.fee_revenue, case.pricing.initial_price * case.pricing.fee_rate)


def test_5_quality_bounds_and_split() -> None:
    # Verify that retention quality lowers hazard while fair value stays fixed
    cfg_low = make_tiny_config(q_ret=0.2, q_value=0.5)
    cfg_high = make_tiny_config(q_ret=0.9, q_value=0.5)
    agent = make_agent(0, intrinsic=0.4)

    eng_low = SimulationEngine(cfg_low, agents=[agent], neighbors=[()])
    eng_high = SimulationEngine(cfg_high, agents=[agent], neighbors=[()])

    assert eng_high.hazard_rate(agent) < eng_low.hazard_rate(agent)
    assert math.isclose(fair_value(cfg_low.pricing), fair_value(cfg_high.pricing), rel_tol=1e-12)


def test_6_cash_use_once_and_price_cost_blocking() -> None:
    # Verify cash, prior use, and price cost as distinct gates on use bids
    cfg = make_tiny_config(s_init=10, s_ref=10, initial_price=100.0, resellers_enabled=False, w_price=0.50)
    a_poor = make_agent(0, intrinsic=0.95, budget=100.0, cash=50.0, threshold=0.2)
    a_used = make_agent(1, intrinsic=0.95, budget=500.0, cash=500.0, threshold=0.2, has_used=True)
    # This agent can afford the unit, but price cost pushes utility below the threshold.
    a_price_blocked = make_agent(2, intrinsic=0.55, budget=120.0, cash=120.0, threshold=0.30)

    engine = SimulationEngine(cfg, agents=[a_poor, a_used, a_price_blocked], neighbors=[(), (), ()])
    m, trades = engine.step(0)

    assert m.demand_total == 0
    assert len(trades) == 0
    assert m.blocked_cash == 1
    assert m.blocked_price_cost == 1


def test_7_conservation_one_unit_limit_and_reproducibility() -> None:
    # Verify conservation, the per-tick purchase limit, and seeded reproducibility
    cfg = SimulationConfig(horizon=25, block_seed=123)
    cfg = cfg.with_updates(
        population=cfg.population.__class__(n_agents=120),
        supply=cfg.supply.__class__.multi_wave(total_supply=60, wave_ticks=(0, 5, 10, 15)),
        diffusion=cfg.diffusion.__class__(media_enabled=True),
        shock=cfg.shock.__class__(enabled=True, start_tick=4, duration=12),
        utility=cfg.utility.__class__(resellers_enabled=True),
    )

    eng1 = SimulationEngine(cfg)
    res1 = eng1.run()
    eng2 = SimulationEngine(cfg)
    res2 = eng2.run()

    assert eng1.market.count_conserved_units(eng1.agents) == eng1.market.total_issued_units
    assert math.isclose(
        eng1.market.total_conserved_cash(eng1.agents),
        eng1.initial_total_cash,
        rel_tol=1e-9,
        abs_tol=1e-6,
    )
    seen: set[tuple[int, int]] = set()
    for tr in res1.trades:
        key = (tr.tick, tr.buyer_id)
        assert key not in seen
        seen.add(key)

    assert res1.trades == res2.trades


def test_8_fomo_counterfactual_and_strict_threshold() -> None:
    # Verify the strict bid threshold and FOMO classification with awareness fixed
    cfg_eq = make_tiny_config(s_init=5, s_ref=5, initial_price=75.0, resellers_enabled=False, w_price=0.0)
    a_tie = make_agent(0, intrinsic=0.50, scarcity=0.0, threshold=0.50)
    eng_tie = SimulationEngine(cfg_eq, agents=[a_tie], neighbors=[()])
    m_tie, _ = eng_tie.step(0)
    assert m_tie.demand_total == 0

    cfg_sc = make_tiny_config(s_init=1, s_ref=5, initial_price=75.0, resellers_enabled=False, w_price=0.0)
    a_fomo = make_agent(0, intrinsic=0.30, scarcity=1.0, threshold=0.50)
    a_int = make_agent(0, intrinsic=0.70, scarcity=1.0, threshold=0.50)

    eng_fomo = SimulationEngine(cfg_sc, agents=[a_fomo], neighbors=[()])
    _, trades_fomo = eng_fomo.step(0)
    assert len(trades_fomo) == 1 and trades_fomo[0].fomo_dependent is True

    eng_int = SimulationEngine(cfg_sc, agents=[a_int], neighbors=[()])
    _, trades_int = eng_int.step(0)
    assert len(trades_int) == 1 and trades_int[0].fomo_dependent is False
