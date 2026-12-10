"""Market ledger, 4-state unit conservation, secondary FIFO matching, and settlement"""

from __future__ import annotations

from ..agents.agent import AgentState, Bid, InventoryLot, TradeRecord
from ..config import PricingConfig, SupplyConfig
from ..rng import BlockRNG
from .pricing import demand_pressure, fair_value, scarcity, update_price


class Market:
    # Single-quote market with primary inventory and secondary FIFO listings

    def __init__(self, supply_cfg: SupplyConfig, pricing_cfg: PricingConfig) -> None:
        self.supply_cfg = supply_cfg
        self.pricing_cfg = pricing_cfg
        self.restock_map: dict[int, int] = dict(supply_cfg.restock_schedule)

        self.fv: float = fair_value(pricing_cfg)
        p0 = self.fv if pricing_cfg.initial_price is None else pricing_cfg.initial_price
        if p0 <= 0.0:
            raise ValueError("Initial price must be positive.")
        self.price: float = p0
        self.prev_price: float = p0

        self._next_unit_id: int = 0
        self.primary_unit_ids: list[int] = []
        self.secondary_listings: list[InventoryLot] = []

        self.total_issued_units: int = 0
        self.primary_revenue: float = 0.0
        self.fee_revenue: float = 0.0

        self._issue_primary_units(supply_cfg.s_init)

    def _issue_primary_units(self, count: int) -> int:
        if count <= 0:
            return 0
        if self.supply_cfg.primary_cap is not None:
            room = max(0, self.supply_cfg.primary_cap - len(self.primary_unit_ids))
            count = min(count, room)
        for _ in range(count):
            self.primary_unit_ids.append(self._next_unit_id)
            self._next_unit_id += 1
            self.total_issued_units += 1
        return count

    def restock(self, tick: int) -> int:
        qty = self.restock_map.get(tick, 0)
        return self._issue_primary_units(qty)

    @property
    def primary_stock(self) -> int:
        return len(self.primary_unit_ids)

    @property
    def secondary_stock(self) -> int:
        return len(self.secondary_listings)

    @property
    def listed_units(self) -> int:
        return self.primary_stock + self.secondary_stock

    def current_scarcity(self) -> float:
        return scarcity(self.listed_units, self.supply_cfg.s_ref)

    def add_listing(self, lot: InventoryLot, tick: int) -> None:
        # List a speculative lot for resale
        lot.listed_tick = tick
        self.secondary_listings.append(lot)
        self.secondary_listings.sort(key=lambda item: (item.listed_tick or 0, item.unit_id))

    def match_and_settle(
        self,
        tick: int,
        bids: list[Bid],
        agents: list[AgentState],
        rng: BlockRNG,
    ) -> list[TradeRecord]:
        # Fill shuffled bids using the configured source priority and FIFO listings.
        if not bids or self.listed_units == 0:
            return []

        order = list(range(len(bids)))
        rng.stream("allocation", tick).shuffle(order)

        trades: list[TradeRecord] = []
        quote = self.price
        fee_rate = self.pricing_cfg.fee_rate

        for idx in order:
            if self.listed_units == 0:
                break
            bid = bids[idx]
            buyer = agents[bid.agent_id]
            if buyer.cash < quote:
                continue

            if self.secondary_listings and (self.supply_cfg.secondary_first or not self.primary_unit_ids):
                lot = self.secondary_listings.pop(0)
                seller = agents[lot.owner_id]
                seller.spec_listed.remove(lot)

                fee = fee_rate * quote
                net_proceeds = quote - fee
                buyer.cash -= quote
                seller.cash += net_proceeds
                self.fee_revenue += fee
                seller.resale_count += 1

                unit_age = tick - lot.acquired_tick
                pnl = net_proceeds - lot.cost_basis

                self._deliver_to_buyer(buyer, lot.unit_id, bid.purpose, quote, tick)
                trades.append(
                    TradeRecord(
                        tick=tick,
                        unit_id=lot.unit_id,
                        buyer_id=buyer.agent_id,
                        seller_id=seller.agent_id,
                        source="secondary",
                        purpose=bid.purpose,
                        price=quote,
                        fee=fee,
                        fomo_dependent=bid.fomo_dependent,
                        u_private=bid.u_private,
                        u_social=bid.u_social,
                        u_event=bid.u_event,
                        u_scarcity=bid.u_scarcity,
                        c_price=bid.c_price,
                        unit_age=unit_age,
                        realized_pnl=pnl,
                    )
                )
            else:
                unit_id = self.primary_unit_ids.pop(0)
                buyer.cash -= quote
                self.primary_revenue += quote

                self._deliver_to_buyer(buyer, unit_id, bid.purpose, quote, tick)
                trades.append(
                    TradeRecord(
                        tick=tick,
                        unit_id=unit_id,
                        buyer_id=buyer.agent_id,
                        seller_id=None,
                        source="primary",
                        purpose=bid.purpose,
                        price=quote,
                        fee=0.0,
                        fomo_dependent=bid.fomo_dependent,
                        u_private=bid.u_private,
                        u_social=bid.u_social,
                        u_event=bid.u_event,
                        u_scarcity=bid.u_scarcity,
                        c_price=bid.c_price,
                    )
                )

        return trades

    @staticmethod
    def _deliver_to_buyer(
        buyer: AgentState,
        unit_id: int,
        purpose: str,
        price: float,
        tick: int,
    ) -> None:
        if purpose == "use":
            buyer.has_used = True
            buyer.use_unit_id = unit_id
        else:
            if buyer.first_spec_buy_tick is None:
                buyer.first_spec_buy_tick = tick
            buyer.spec_held.append(
                InventoryLot(
                    unit_id=unit_id,
                    owner_id=buyer.agent_id,
                    cost_basis=price,
                    acquired_tick=tick,
                )
            )

    def step_price(self, demand: int, supply: int) -> tuple[float, float]:
        pi_t = demand_pressure(demand, supply, self.pricing_cfg.gamma, self.supply_cfg.s_ref)
        next_p = update_price(
            current_price=self.price,
            fv=self.fv,
            pi_t=pi_t,
            alpha=self.pricing_cfg.alpha,
            beta=self.pricing_cfg.beta,
        )
        self.prev_price = self.price
        self.price = next_p
        return pi_t, next_p

    def count_conserved_units(self, agents: list[AgentState]) -> int:
        held = sum(len(a.spec_held) for a in agents)
        listed = sum(len(a.spec_listed) for a in agents)
        used = sum(1 for a in agents if a.use_unit_id is not None)
        return self.primary_stock + held + listed + used

    def total_conserved_cash(self, agents: list[AgentState]) -> float:
        return sum(a.cash for a in agents) + self.primary_revenue + self.fee_revenue
