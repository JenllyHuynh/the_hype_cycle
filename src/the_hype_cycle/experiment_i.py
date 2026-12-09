"""Paired price-sensitivity sweeps for the four E–F cells."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .analysis.statistics import paired_contrast
from .config import SimulationConfig
from .experiments.clusters import cluster2_scarcity_x_reseller
from .metrics import derive
from .simulation.engine import SimulationEngine

I_SEEDS = tuple(range(300, 315))  # tách khỏi pilot (100-114) và đánh giá H (200-214)
AXES: dict[str, tuple[float, ...]] = {
    "budget": (0.5, 0.75, 1.0, 1.5, 2.0),
    "w_price": (0.0, 0.175, 0.35, 0.70, 1.05),
}
BASELINE = {"budget": 1.0, "w_price": 0.35}


def apply_axis(cfg: SimulationConfig, axis: str, value: float) -> SimulationConfig:
    if axis == "budget":
        pop = replace(
            cfg.population,
            budget_low=cfg.population.budget_low * value,
            budget_high=cfg.population.budget_high * value,
        )
        return cfg.with_updates(population=pop)
    if axis == "w_price":
        return cfg.with_updates(utility=replace(cfg.utility, w_price=value))
    raise ValueError(axis)


def cells_for(seed: int, axis: str, value: float) -> dict[str, SimulationConfig]:
    base = cluster2_scarcity_x_reseller(seed)  # multi-wave, w_spec = 30
    return {name: apply_axis(cfg, axis, value) for name, cfg in base.items()}


def run_axis(
    axis: str,
    seeds: Sequence[int] = I_SEEDS,
    values: Sequence[float] | None = None,
) -> pd.DataFrame:
    rows = []
    for value in values if values is not None else AXES[axis]:
        for seed in seeds:
            for cell, cfg in cells_for(seed, axis, value).items():
                d = derive(SimulationEngine(cfg).run(), cfg)
                rows.append({"axis": axis, "value": value, "cell": cell, **d})
    return pd.DataFrame(rows)


SUMMARY_METRICS = [
    "cumulative_adoption_end", "trades_total", "secondary_trades_total", "spec_buyers",
    "mean_trade_price", "peak_price", "price_end", "unfilled_bids_total",
    "blocked_cash_share", "blocked_price_cost_share", "peak_cash_block_share", "price_at_peak_cash_block",
]
CONTRAST_METRICS = [
    "cumulative_adoption_end", "trades_total", "secondary_trades_total", "mean_trade_price", "peak_price",
    "blocked_cash_share", "blocked_price_cost_share", "peak_cash_block_share",
]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # A sweep can miss the breakpoint in every run, leaving this column all None.
    g = df.assign(price_at_cash_breakpoint=df["price_at_cash_breakpoint"].astype(float)).groupby(
        ["axis", "value", "cell"]
    )
    out = g[SUMMARY_METRICS].median()
    out.insert(0, "n", g.size())
    out["n_runs_measurable"] = g["peak_cash_block_share"].count()
    blk = g[["blocked_cash_total", "blocked_price_cost_total"]].sum()
    out["cash_share_of_blocked"] = blk["blocked_cash_total"] / (
        blk["blocked_cash_total"] + blk["blocked_price_cost_total"]
    )
    out["reach_breakpoint_half"] = g["t_cash_breakpoint"].apply(lambda s: float(s.notna().mean()))
    out["n_breakpoint_half"] = g["t_cash_breakpoint"].count()
    out["price_at_breakpoint_median"] = g["price_at_cash_breakpoint"].median()
    out["price_at_breakpoint_q25"] = g["price_at_cash_breakpoint"].quantile(0.25)
    out["price_at_breakpoint_q75"] = g["price_at_cash_breakpoint"].quantile(0.75)
    out["reach_cash_block_10pct"] = g["t_cash_block_10pct"].apply(lambda s: float(s.notna().mean()))
    out["t_cash_block_10pct_median"] = g["t_cash_block_10pct"].median()
    out["price_at_cash_block_10pct_median"] = g["price_at_cash_block_10pct"].median()
    return out.reset_index()


def contrasts_vs_baseline(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for axis, sub in df.groupby("axis"):
        base_v = BASELINE[axis]
        for cell, csub in sub.groupby("cell"):
            base = csub[csub["value"] == base_v].set_index("block_seed")
            if base.empty:
                raise ValueError(f"Experiment I requires baseline {base_v} for {axis}, {cell}")
            for value, vsub in csub.groupby("value"):
                if value == base_v:
                    continue
                cur = vsub.set_index("block_seed")
                seeds = sorted(set(base.index) & set(cur.index))
                for m in CONTRAST_METRICS:
                    a = [None if pd.isna(cur.at[s, m]) else float(cur.at[s, m]) for s in seeds]
                    b = [None if pd.isna(base.at[s, m]) else float(base.at[s, m]) for s in seeds]
                    rows.append({"axis": axis, "value": value, "baseline": base_v, "cell": cell, "metric": m,
                                 **paired_contrast(a, b)})
    return pd.DataFrame(rows)


def run_experiment_i(out: Path, axes: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {axis: out / f"i_runs_{axis}.csv" for axis in AXES}
    for axis in axes:
        run_axis(axis).to_csv(paths[axis], index=False)

    runs = pd.concat(
        [pd.read_csv(path) for path in paths.values() if path.is_file()],
        ignore_index=True,
    )
    summary = summarize(runs)
    contrasts = contrasts_vs_baseline(runs)
    summary.to_csv(out / "i_summary.csv", index=False)
    contrasts.to_csv(out / "i_contrasts.csv", index=False)
    return summary, contrasts
