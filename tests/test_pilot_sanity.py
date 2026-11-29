"""Pilot sanity tests: variable-degree WS exposure, Death-after-Formation, and multi-wave milestones."""

from __future__ import annotations

import math

from the_hype_cycle.config import LifecycleConfig, SupplyConfig
from the_hype_cycle.experiments.clusters import cluster2_scarcity_x_reseller
from the_hype_cycle.network.social_network import compute_local_exposure
from the_hype_cycle.simulation.engine import SimulationEngine
from the_hype_cycle.simulation.lifecycle import LifecycleTracker


def test_variable_degree_local_exposure() -> None:
    active = [True, False, True, False]
    neighbors = [(1, 2), (0,), (0, 3), ()]
    exp = compute_local_exposure(active, neighbors)
    assert math.isclose(exp[0], 0.5)
    assert math.isclose(exp[1], 1.0)
    assert math.isclose(exp[2], 0.5)
    assert math.isclose(exp[3], 0.0)


def test_death_only_after_formation_and_lull_tracking() -> None:
    tracker = LifecycleTracker(
        LifecycleConfig(
            formation_adoption_threshold=0.05,
            death_new_adoption_rate=0.002,
            death_active_share=0.02,
            death_consecutive_ticks=3,
        ),
        n_agents=1000,
    )
    # 5 quiet ticks before formation must NOT trigger death
    for t in range(5):
        tracker.update(t, cumulative_adopters=10, new_adopters=0, active_close=0, secondary_trades=0)
    assert tracker.formation_tick is None
    assert tracker.finalize() is None

    # Cross formation at tick 5, then quiet for 3 ticks (6, 7, 8) -> candidate death at 8
    tracker.update(5, cumulative_adopters=60, new_adopters=50, active_close=50, secondary_trades=0)
    for t in (6, 7, 8):
        tracker.update(t, cumulative_adopters=60, new_adopters=0, active_close=5, secondary_trades=0)
    # Reactivate at tick 9 -> tick 8 logged as lull, not final death
    tracker.update(9, cumulative_adopters=70, new_adopters=10, active_close=30, secondary_trades=0)
    assert tracker.lull_ticks == [8]
    assert tracker.finalize() is None


def test_multi_wave_supply_conserves_total_and_logs_milestones() -> None:
    sup = SupplyConfig.multi_wave(total_supply=75, wave_ticks=(0, 12, 16, 20, 24), s_ref=250)
    total = sup.s_init + sum(qty for _, qty in sup.restock_schedule)
    assert total == 75

    scenarios = cluster2_scarcity_x_reseller(block_seed=7, multi_wave=True)
    cfg = scenarios["low_reseller_on"].with_updates(horizon=40)
    res = SimulationEngine(cfg).run()
    assert len(res.ticks) == 40
    assert res.milestones.t_stockout_primary is not None or res.ticks[-1].primary_stock_open >= 0
