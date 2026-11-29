"""Thống kê theo block seed (§53, §61): contrast theo cặp, tương tác 2x2 và bootstrap block."""

from __future__ import annotations

import numpy as np


def _clean(values: list[float | None]) -> np.ndarray:
    return np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)


def bootstrap_ci(
    per_block: list[float | None],
    n_boot: int = 4000,
    level: float = 0.95,
    seed: int = 12345,
) -> dict[str, float]:
    """Trung bình, khoảng tin cậy bootstrap (lấy lại cả block) và n block hợp lệ."""
    x = _clean(per_block)
    if x.size == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"n": int(x.size), "mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def paired_contrast(
    treated: list[float | None], control: list[float | None], **kw: float
) -> dict[str, float]:
    """Contrast theo từng block (cùng index = cùng seed), rồi tổng hợp. Block thiếu giá trị bị bỏ."""
    diffs = [
        (a - b) if (a is not None and b is not None) else None for a, b in zip(treated, control)
    ]
    return bootstrap_ci(diffs, **kw)


def interaction_contrast(
    y_a: list[float | None],
    y_b: list[float | None],
    y_c: list[float | None],
    y_d: list[float | None],
    **kw: float,
) -> dict[str, float]:
    """Delta_interaction = (Y_D - Y_C) - (Y_B - Y_A), tính trong từng block (§53)."""
    vals: list[float | None] = []
    for a, b, c, d in zip(y_a, y_b, y_c, y_d):
        vals.append(None if None in (a, b, c, d) else (d - c) - (b - a))
    return bootstrap_ci(vals, **kw)
