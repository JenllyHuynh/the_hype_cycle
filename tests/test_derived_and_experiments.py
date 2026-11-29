"""Kiểm tra cấu trúc package, chỉ số dẫn xuất, cohort t_e và các cụm thí nghiệm."""

from __future__ import annotations

import math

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
    assert res.cohort_active[0] == res.cohort_size  # active đầu tick t_e theo định nghĩa
    assert all(b <= a for a, b in zip(res.cohort_active, res.cohort_active[1:]))  # attrition là trạng thái cuối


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
