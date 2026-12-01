"""Compare Cluster 2 supply schedules and evaluate Experiment H on held-out seeds"""

from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.statistics import bootstrap_ci, paired_contrast
from .experiments.clusters import (
    cluster2_scarcity_x_reseller,
    cluster4_locked_branches,
    cluster4_same_adoption,
)
from .metrics import derive
from .simulation.engine import SimulationEngine

PILOT_SEEDS = tuple(range(100, 115))
EVAL_SEEDS = tuple(range(200, 215))

H_ADOPTION_TOL = 0.02
H_MIN_FOMO_GAP = 0.30


def _derive_run(cfg) -> dict:
    return derive(SimulationEngine(cfg).run(), cfg)


def pilot_cluster2(seeds: Sequence[int] = PILOT_SEEDS, w_specs: Sequence[float] = (12.0, 30.0)) -> pd.DataFrame:
    # Compare one-shot and multi-wave releases across speculation weights
    rows = []
    for multi_wave, w_spec, seed in product((False, True), w_specs, seeds):
        schedule = "multi_wave" if multi_wave else "one_shot"
        for cell, cfg in cluster2_scarcity_x_reseller(seed, multi_wave=multi_wave, w_spec=w_spec).items():
            rows.append({"schedule": schedule, "w_spec": w_spec, "cell": cell, **_derive_run(cfg)})
    return pd.DataFrame(rows)


def summarize_cluster2(df: pd.DataFrame) -> pd.DataFrame:
    # Summarize secondary trades and milestone attainment across seed blocks
    g = df.groupby(["schedule", "w_spec", "cell"])
    out = g.agg(
        n=("block_seed", "size"),
        secondary_min=("secondary_trades_total", "min"),
        secondary_median=("secondary_trades_total", "median"),
        secondary_max=("secondary_trades_total", "max"),
        spec_buyers_median=("spec_buyers", "median"),
        blocked_cash_share=("blocked_cash_share", "median"),
        blocked_price_cost_share=("blocked_price_cost_share", "median"),
        peak_price_premium=("peak_price_premium", "median"),
        t_cash_breakpoint_median=("t_cash_breakpoint", "median"),
        peak_cash_block_share=("peak_cash_block_share", "median"),
        price_at_peak_cash_block=("price_at_peak_cash_block", "median"),
        t_cash_block_10pct_median=("t_cash_block_10pct", "median"),
        price_at_cash_block_10pct=("price_at_cash_block_10pct", "median"),
    )
    for m in ("stockout", "roi_pass", "spec_fill", "resale_fill"):
        out[f"reach_{m}"] = g[f"t_{m}"].apply(lambda s: float(s.notna().mean()))
        out[f"t_{m}_median"] = g[f"t_{m}"].median()
    out["reach_cash_block_10pct"] = g["t_cash_block_10pct"].apply(lambda x: float(x.notna().mean()))
    out["breakpoint_reach"] = g["t_cash_breakpoint"].apply(lambda s: float(s.notna().mean()))
    out["bottleneck_modal"] = g["first_unreached_milestone"].apply(
        lambda s: s.fillna("none").mode().iat[0]
    )
    return out.reset_index()


def _profile_stats(cfg_by_seed: dict[int, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"seed": s, **_derive_run(c)} for s, c in cfg_by_seed.items()]
    )


def match_h_grid(
    seeds: Sequence[int] = PILOT_SEEDS,
    w_i_preference: Sequence[float] = (1.2, 1.4, 1.6),
    c0_preference: Sequence[float] = (0.2, 0.3),
    w_i_shock: Sequence[float] = (0.6, 0.8, 1.0),
    c0_shock: Sequence[float] = (0.75, 0.80, 0.85, 0.90, 0.95),
) -> pd.DataFrame:
    # Screen Experiment H profile pairs for similar adoption and higher FOMO under shock
    def run_profile(w_i: float, c0: float, which: str) -> pd.DataFrame:
        rows = []
        for s in seeds:
            kw = {"w_i_preference": w_i, "c0_preference": c0} if which == "pref" else {"w_i_shock": w_i, "c0_shock": c0}
            cell = "H_preference" if which == "pref" else "H_shock"
            rows.append({"seed": s, **_derive_run(cluster4_same_adoption(s, **kw)[cell])})
        return pd.DataFrame(rows).set_index("seed")

    prefs = {(w, c): run_profile(w, c, "pref") for w, c in product(w_i_preference, c0_preference)}
    shocks = {(w, c): run_profile(w, c, "shock") for w, c in product(w_i_shock, c0_shock)}

    out = []
    for (wp, cp), a in prefs.items():
        for (ws, cs), b in shocks.items():
            gap = (b["cumulative_adoption_te"] - a["cumulative_adoption_te"])
            fomo_gap = (b["fomo_rate_use_pre_te"] - a["fomo_rate_use_pre_te"]).mean()
            ext_gap = (b["external_share_use_pre_te"] - a["external_share_use_pre_te"]).mean()
            out.append(
                {
                    "w_i_preference": wp, "c0_preference": cp, "w_i_shock": ws, "c0_shock": cs,
                    "adoption_pref": a["cumulative_adoption_te"].mean(),
                    "adoption_shock": b["cumulative_adoption_te"].mean(),
                    "adoption_gap_mean": gap.mean(),
                    "adoption_gap_abs_mean": gap.abs().mean(),
                    "adoption_gap_max_abs": gap.abs().max(),
                    "fomo_gap": fomo_gap,
                    "external_share_gap": ext_gap,
                    "ok_adoption": abs(gap.mean()) <= H_ADOPTION_TOL,
                    "ok_motivation": fomo_gap >= H_MIN_FOMO_GAP,
                }
            )
    df = pd.DataFrame(out)
    df["feasible"] = df["ok_adoption"] & df["ok_motivation"]
    return df.sort_values(["feasible", "adoption_gap_abs_mean"], ascending=[False, True]).reset_index(drop=True)


def lock_h_pair(grid: pd.DataFrame, path: Path) -> dict[str, float]:
    """Save the feasible pair with the smallest mean absolute adoption gap."""
    feas = grid[grid["feasible"]]
    if feas.empty:
        raise RuntimeError("No profile pair meets both adoption and FOMO criteria.")
    best = feas.iloc[0]
    locked = {
        "w_i_preference": float(best["w_i_preference"]),
        "c0_preference": float(best["c0_preference"]),
        "w_i_shock": float(best["w_i_shock"]),
        "c0_shock": float(best["c0_shock"]),
        "w_i_common": float((best["w_i_preference"] + best["w_i_shock"]) / 2.0),
        "pilot_adoption_gap_mean": float(best["adoption_gap_mean"]),
        "pilot_fomo_gap": float(best["fomo_gap"]),
        "criteria": {"adoption_tol": H_ADOPTION_TOL, "min_fomo_gap": H_MIN_FOMO_GAP},
    }
    path.write_text(json.dumps(locked, indent=2))
    return locked


def evaluate_h(locked: dict[str, float], seeds: Sequence[int] = EVAL_SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Evaluate the locked pair on held-out seeds with both post-shock weight branches
    rows = []
    for s in seeds:
        for cell, cfg in cluster4_locked_branches(s, locked).items():
            rows.append({"cell": cell, **_derive_run(cfg)})
    runs = pd.DataFrame(rows)

    def per_seed(cell: str, col: str) -> list[float | None]:
        sub = runs[runs["cell"] == cell].sort_values("block_seed")
        return [None if pd.isna(v) else float(v) for v in sub[col]]

    metrics = [
        "cumulative_adoption_te", "fomo_rate_use_pre_te", "external_share_use_pre_te",
        "post_shock_active_auc", "retention_lag_10", "retention_lag_20", "price_drawdown",
        "trend_lifetime", "cumulative_adoption_end",
    ]
    out = []
    for branch, (shock_cell, pref_cell) in {
        "own_w_I": ("H_shock", "H_preference"),
        "same_w_I_from_te": ("H_shock_eqw", "H_preference_eqw"),
    }.items():
        for m in metrics:
            if branch == "same_w_I_from_te" and m in ("cumulative_adoption_te", "fomo_rate_use_pre_te", "external_share_use_pre_te"):
                continue  # Both branches are identical before t_e.
            ci = paired_contrast(per_seed(shock_cell, m), per_seed(pref_cell, m))
            out.append({"branch": branch, "metric": m, "contrast": "shock - preference", **ci})
    return runs, pd.DataFrame(out)


def run_h_pipeline(out: Path, pilot_seeds: Sequence[int] = PILOT_SEEDS, eval_seeds: Sequence[int] = EVAL_SEEDS):
    out.mkdir(parents=True, exist_ok=True)
    grid = match_h_grid(pilot_seeds)
    grid.to_csv(out / "h_match_grid.csv", index=False)
    locked = lock_h_pair(grid, out / "h_locked_pair.json")
    runs, contrast = evaluate_h(locked, eval_seeds)
    runs.to_csv(out / "h_eval_runs.csv", index=False)
    contrast.to_csv(out / "h_eval_contrasts.csv", index=False)
    return grid, locked, runs, contrast
