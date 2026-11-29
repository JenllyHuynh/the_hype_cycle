"""Shared factories for small, hand-verifiable Level-1 validation tests (§73)."""

from __future__ import annotations

from the_hype_cycle.agents.agent import AgentState, AgentTraits
from the_hype_cycle.config import (
    DiffusionConfig,
    NetworkConfig,
    PopulationConfig,
    PricingConfig,
    RetentionConfig,
    ShockConfig,
    SimulationConfig,
    SupplyConfig,
    UtilityConfig,
)


def make_agent(
    agent_id: int,
    *,
    intrinsic: float = 0.8,
    social: float = 0.5,
    scarcity: float = 0.5,
    speculation: float = 0.5,
    budget: float = 500.0,
    cash: float | None = None,
    threshold: float = 0.5,
    roi_threshold: float = 0.03,
    lambda_trend: float = 1.0,
    hold_threshold: float = 0.0,
    aware: bool = True,
    has_used: bool = False,
    active: bool = False,
) -> AgentState:
    traits = AgentTraits(
        agent_id=agent_id,
        intrinsic_interest=intrinsic,
        social_susceptibility=social,
        scarcity_sensitivity=scarcity,
        speculation_tendency=speculation,
        budget=budget,
        purchase_threshold=threshold,
        roi_threshold=roi_threshold,
        lambda_trend=lambda_trend,
        hold_threshold=hold_threshold,
    )
    return AgentState(
        traits=traits,
        cash=budget if cash is None else cash,
        aware=aware,
        has_used=has_used,
        active=active,
    )


def make_tiny_config(
    *,
    s_init: int = 10,
    s_ref: int = 10,
    initial_price: float = 75.0,
    q_value: float = 0.5,
    q_ret: float = 0.5,
    resellers_enabled: bool = True,
    w_price: float = 0.35,
    horizon: int = 5,
    block_seed: int = 42,
) -> SimulationConfig:
    return SimulationConfig(
        horizon=horizon,
        block_seed=block_seed,
        population=PopulationConfig(n_agents=2),
        network=NetworkConfig(k_neighbors=0, rewire_prob=0.0),
        diffusion=DiffusionConfig(p0_discovery=0.0, a_exposure=0.0, a_celebrity=0.0),
        shock=ShockConfig(enabled=False),
        supply=SupplyConfig(s_ref=s_ref, s_init=s_init),
        pricing=PricingConfig(q_value=q_value, initial_price=initial_price),
        utility=UtilityConfig(resellers_enabled=resellers_enabled, w_price=w_price),
        retention=RetentionConfig(q_ret=q_ret),
    )
