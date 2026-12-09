from dataclasses import replace
import sys

import pandas as pd

from the_hype_cycle import experiment_i
from the_hype_cycle.agents import generate_population
from the_hype_cycle.config import SimulationConfig
from the_hype_cycle.main import main
from the_hype_cycle.rng import BlockRNG


def test_experiment_i_axes_preserve_non_price_traits() -> None:
    base = SimulationConfig(block_seed=300)
    budget = experiment_i.apply_axis(base, "budget", 0.5)
    w_price = experiment_i.apply_axis(base, "w_price", 0.0)

    assert budget == base.with_updates(
        population=replace(base.population, budget_low=25.0, budget_high=250.0)
    )
    assert w_price == base.with_updates(utility=replace(base.utility, w_price=0.0))
    original = generate_population(base.population, BlockRNG(base.block_seed))
    scaled = generate_population(budget.population, BlockRNG(budget.block_seed))
    for a, b in zip(original, scaled, strict=True):
        assert a.traits == replace(b.traits, budget=a.traits.budget)
        assert a.aware == b.aware
        assert b.cash == a.cash * 0.5


def test_experiment_i_cli_exports_and_combines_paired_reports(tmp_path, monkeypatch) -> None:
    def small_axis(axis):
        baseline = experiment_i.BASELINE[axis]
        rows = []
        for value, measurements in ((baseline, [(301, 0.6), (300, 0.3)]),
                                    (baseline / 2, [(300, 0.2), (301, 0.5)])):
            for seed, adoption in measurements:
                rows.append({
                    **dict.fromkeys(experiment_i.SUMMARY_METRICS, 0.0),
                    "axis": axis, "value": value, "cell": "low_reseller_on", "block_seed": seed,
                    "cumulative_adoption_end": adoption,
                    "blocked_cash_total": 5, "blocked_price_cost_total": 3,
                    "t_cash_breakpoint": None, "price_at_cash_breakpoint": None,
                    "t_cash_block_10pct": 5, "price_at_cash_block_10pct": 100,
                })
        return pd.DataFrame(rows)

    monkeypatch.setattr(experiment_i, "run_axis", small_axis)
    for axis in ("budget", "w_price"):
        monkeypatch.setattr(sys, "argv", ["hype-cycle", "--pilot", "i", "--axis", axis,
                                         "--out", str(tmp_path)])
        main()

    summary = pd.read_csv(tmp_path / "i_summary.csv")
    contrasts = pd.read_csv(tmp_path / "i_contrasts.csv")
    adoption = contrasts[contrasts["metric"] == "cumulative_adoption_end"]
    assert set(summary["axis"]) == {"budget", "w_price"}
    assert len(summary) == 4
    assert (summary["n_runs_measurable"] == 2).all()
    assert (summary["n_breakpoint_half"] == 0).all()
    assert summary["price_at_breakpoint_median"].isna().all()
    assert len(adoption) == 2
    assert (adoption["n"] == 2).all()
    assert (adoption["mean"].sub(-0.1).abs() < 1e-12).all()
    assert (adoption["ci_low"].sub(-0.1).abs() < 1e-12).all()
    assert (adoption["ci_high"].sub(-0.1).abs() < 1e-12).all()
