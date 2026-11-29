"""Per-tick metrics, 4-milestone diagnostic tracker, and run results (§47-48)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..agents.agent import TradeRecord


@dataclass(frozen=True, slots=True)
class TickMetrics:
    tick: int
    aware_count: int
    active_open: int
    active_close: int
    new_adopters: int
    cumulative_adopters: int
    shock_strength: float
    demand_use: int
    demand_spec: int
    demand_total: int
    unfilled_bids: int
    blocked_cash: int
    blocked_price_cost: int
    primary_stock_open: int
    secondary_stock_open: int
    supply_open: int
    spec_held_close: int
    new_listings: int
    trades_total: int
    trades_primary: int
    trades_secondary: int
    trades_use: int
    trades_spec: int
    trades_fomo: int
    price_open: float
    price_close: float
    fair_value: float
    demand_pressure: float
    scarcity_open: float


@dataclass(slots=True)
class MilestoneTracker:
    """Tracks the 4 diagnostic milestone ticks per seed block."""

    t_stockout_primary: int | None = None
    t_first_roi_pass: int | None = None
    t_first_spec_fill: int | None = None
    t_first_resale_fill: int | None = None


@dataclass(slots=True)
class RunResult:
    block_seed: int
    ticks: list[TickMetrics] = field(default_factory=list)
    trades: list[TradeRecord] = field(default_factory=list)
    milestones: MilestoneTracker = field(default_factory=MilestoneTracker)
    formation_tick: int | None = None
    death_tick: int | None = None
    lull_ticks: list[int] = field(default_factory=list)
    # Cohort active tại đầu tick t_e (§48, §56): kích thước và số người còn active ở t_e + k.
    t_e: int | None = None
    cohort_size: int = 0
    cohort_active: list[int] = field(default_factory=list)
    # Số tick active (đầu tick) của từng agent trước t_e, dùng cho phân cụm (§64).
    active_ticks_pre: list[int] = field(default_factory=list)
