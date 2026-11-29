"""Sweep độ nhạy một trục và ghép profile cho Experiment H (§57, §58, §62)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from ..config import SimulationConfig
from ..experiments.clusters import cluster4_same_adoption
from ..metrics.derived import derive
from ..simulation.engine import SimulationEngine


def one_at_a_time(
    base_for_seed: Callable[[int], SimulationConfig],
    setter: Callable[[SimulationConfig, float], SimulationConfig],
    values: Sequence[float],
    seeds: Sequence[int],
    metrics: Sequence[str],
) -> list[dict[str, float | None]]:
    """Thay một tham số, giữ nguyên cùng seed block. Trả một dòng cho mỗi (giá trị, seed)."""
    rows: list[dict[str, float | None]] = []
    for v in values:
        for seed in seeds:
            cfg = setter(base_for_seed(seed), v)
            res = SimulationEngine(cfg).run()
            d = derive(res, cfg)
            row: dict[str, float | None] = {"value": v, "seed": seed}
            row.update({m: d.get(m) for m in metrics})  # type: ignore[arg-type]
            rows.append(row)
    return rows


def match_h_profiles(
    seeds: Sequence[int],
    c0_grid: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
    tolerance: float = 0.02,
    **profile_kwargs: float,
) -> dict[str, float | bool]:
    """Pilot sweep: giữ profile 'preference' cố định, chọn C_0 của profile 'shock' sao cho chênh lệch
    adoption trung bình tại t_e nhỏ nhất. Dùng seed pilot, tách khỏi seed đánh giá (§60).
    """
    n_cfg = cluster4_same_adoption(0, **profile_kwargs)

    def adoption(cfg: SimulationConfig) -> float:
        d = derive(SimulationEngine(cfg).run(), cfg)
        return float(d["cumulative_adoption_te"])  # type: ignore[arg-type]

    pref = np.mean(
        [adoption(cluster4_same_adoption(s, **profile_kwargs)["H_preference"]) for s in seeds]
    )
    best: tuple[float, float, float] | None = None
    for c0 in c0_grid:
        kwargs = dict(profile_kwargs, c0_shock=c0)
        shock = np.mean([adoption(cluster4_same_adoption(s, **kwargs)["H_shock"]) for s in seeds])
        gap = abs(float(shock - pref))
        if best is None or gap < best[0]:
            best = (gap, c0, float(shock))
    assert best is not None
    return {
        "c0_shock": float(best[1]),
        "adoption_gap": best[0],
        "adoption_preference": float(pref),
        "adoption_shock": best[2],
        "within_tolerance": best[0] <= tolerance,
    }
