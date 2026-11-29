"""Heterogeneous population generator (§7)."""

from __future__ import annotations

import numpy as np

from ..config import PopulationConfig
from ..rng import BlockRNG
from .agent import AgentState, AgentTraits


def generate_population(cfg: PopulationConfig, rng: BlockRNG) -> list[AgentState]:
    gen = rng.stream("population")
    n = cfg.n_agents

    intrinsic = gen.beta(cfg.intrinsic_alpha, cfg.intrinsic_beta, size=n)
    social = gen.beta(cfg.social_alpha, cfg.social_beta, size=n)
    scarcity = gen.beta(cfg.scarcity_alpha, cfg.scarcity_beta, size=n)
    speculation = gen.beta(cfg.speculation_alpha, cfg.speculation_beta, size=n)
    budgets = gen.uniform(cfg.budget_low, cfg.budget_high, size=n)
    thresholds = np.clip(
        gen.normal(cfg.threshold_mean, cfg.threshold_std, size=n),
        cfg.threshold_min,
        cfg.threshold_max,
    )

    n_aware = int(round(cfg.aware_init_frac * n))
    aware_ids: set[int] = set()
    if n_aware > 0:
        aware_ids = set(gen.choice(n, size=min(n_aware, n), replace=False).tolist())

    agents: list[AgentState] = []
    for i in range(n):
        traits = AgentTraits(
            agent_id=i,
            intrinsic_interest=float(intrinsic[i]),
            social_susceptibility=float(social[i]),
            scarcity_sensitivity=float(scarcity[i]),
            speculation_tendency=float(speculation[i]),
            budget=float(budgets[i]),
            purchase_threshold=float(thresholds[i]),
            roi_threshold=cfg.roi_threshold,
            lambda_trend=cfg.lambda_trend,
            hold_threshold=cfg.hold_threshold,
        )
        agents.append(
            AgentState(
                traits=traits,
                cash=traits.budget,
                aware=(i in aware_ids),
            )
        )
    return agents
