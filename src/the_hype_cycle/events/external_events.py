"""Celebrity shock decay and social exposure calculation (§10, §13)."""

from __future__ import annotations

import math

from ..config import DiffusionConfig, ShockConfig


def celebrity_shock(tick: int, cfg: ShockConfig) -> float:
    if not cfg.enabled:
        return 0.0
    if cfg.start_tick <= tick < cfg.end_tick:
        return cfg.strength * math.exp(-cfg.decay_rate * (tick - cfg.start_tick))
    return 0.0


def social_exposure(local_l: float, global_g: float, cfg: DiffusionConfig) -> float:
    m = 1.0 if cfg.media_enabled else 0.0
    return cfg.g_local * local_l + m * cfg.g_media * global_g
