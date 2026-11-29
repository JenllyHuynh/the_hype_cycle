"""Agent traits, mutable state, inventory lots, bids, and trade records (§5, §17)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Purpose = Literal["use", "speculative"]
SupplySource = Literal["primary", "secondary"]


@dataclass(frozen=True, slots=True)
class AgentTraits:
    agent_id: int
    intrinsic_interest: float
    social_susceptibility: float
    scarcity_sensitivity: float
    speculation_tendency: float
    budget: float
    purchase_threshold: float
    roi_threshold: float = 0.03
    lambda_trend: float = 1.0
    hold_threshold: float = 0.0


@dataclass(slots=True)
class InventoryLot:
    unit_id: int
    owner_id: int
    cost_basis: float
    acquired_tick: int
    listed_tick: int | None = None


@dataclass(slots=True)
class AgentState:
    traits: AgentTraits
    cash: float
    aware: bool = False
    has_used: bool = False
    active: bool = False
    spec_held: list[InventoryLot] = field(default_factory=list)
    spec_listed: list[InventoryLot] = field(default_factory=list)
    use_unit_id: int | None = None
    first_spec_buy_tick: int | None = None
    resale_count: int = 0

    @property
    def agent_id(self) -> int:
        return self.traits.agent_id

    @property
    def is_active_seller(self) -> bool:
        return len(self.spec_listed) > 0

    @property
    def total_spec_units(self) -> int:
        return len(self.spec_held) + len(self.spec_listed)


@dataclass(frozen=True, slots=True)
class Bid:
    agent_id: int
    purpose: Purpose
    utility: float
    u_private: float
    u_social: float
    u_event: float
    u_scarcity: float
    c_price: float
    fomo_dependent: bool
    quantity: int = 1


@dataclass(frozen=True, slots=True)
class TradeRecord:
    tick: int
    unit_id: int
    buyer_id: int
    seller_id: int | None  # None for primary market
    source: SupplySource
    purpose: Purpose
    price: float
    fee: float
    fomo_dependent: bool
    u_private: float
    u_social: float
    u_event: float
    u_scarcity: float
    c_price: float
    unit_age: int | None = None
    realized_pnl: float | None = None
