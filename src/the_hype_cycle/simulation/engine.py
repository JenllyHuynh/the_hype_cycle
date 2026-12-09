"""Main 6-step tick simulation engine"""

from __future__ import annotations

from dataclasses import dataclass

from ..agents.agent import AgentState, Bid, Purpose
from ..agents.population import generate_population
from ..config import SimulationConfig
from ..events.external_events import celebrity_shock, social_exposure
from ..market.market import Market
from ..market.pricing import expected_buy_roi, expected_hold_gain, forecast_next_price
from ..metrics.collector import MilestoneTracker, RunResult, TickMetrics
from ..network.social_network import build_small_world, compute_local_exposure
from ..rng import BlockRNG
from .lifecycle import LifecycleTracker


@dataclass(frozen=True, slots=True)
class _DecisionEval:
    purpose: Purpose | None
    utility: float
    u_private: float


class SimulationEngine:
    # Executes one deterministic simulation run for a given SimulationConfig

    def __init__(
        self,
        cfg: SimulationConfig,
        agents: list[AgentState] | None = None,
        neighbors: list[tuple[int, ...]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.rng = BlockRNG(cfg.block_seed)
        self.agents = (
            agents if agents is not None else generate_population(cfg.population, self.rng)
        )
        self.neighbors = (
            neighbors
            if neighbors is not None
            else build_small_world(len(self.agents), cfg.network, self.rng)
        )
        self.market = Market(cfg.supply, cfg.pricing)
        self.milestones = MilestoneTracker()
        self.lifecycle = LifecycleTracker(cfg.lifecycle, len(self.agents))
        self.initial_total_cash = self.market.total_conserved_cash(self.agents)
        # Use the same t_e reference even when the shock is disabled.
        self.t_e: int = cfg.shock.end_tick
        self._w_int: float = cfg.utility.w_intrinsic
        self.cohort_te: set[int] = set()
        self.cohort_active: list[int] = []
        self.post_te_adopters: set[int] = set()
        self.new_adopter_active: list[int] = []
        self.active_ticks_pre: list[int] = [0] * len(self.agents)

    def hazard_rate(self, agent: AgentState) -> float:
        ret = self.cfg.retention
        s_i = ret.w_q * ret.q_ret + (1.0 - ret.w_q) * agent.traits.intrinsic_interest
        return ret.h_max - (ret.h_max - ret.h_min) * s_i

    def _evaluate_choice(
        self,
        agent: AgentState,
        cash: float,
        price: float,
        u_social: float,
        u_event: float,
        u_scarcity: float,
        roi_buy: float,
        u_spec: float,
        ignore_price: bool = False,
    ) -> _DecisionEval:
        u_cfg = self.cfg.utility
        t = agent.traits
        if not ignore_price and cash < price:
            return _DecisionEval(None, float("-inf"), 0.0)

        c_price = 0.0 if ignore_price else u_cfg.w_price * (price / t.budget)
        u_ext = u_social + u_event + u_scarcity

        best_purpose: Purpose | None = None
        best_v = float("-inf")
        best_private = 0.0

        # Option 1: Consumption (valid if never used)
        if not agent.has_used:
            u_int = self._w_int * t.intrinsic_interest
            v_use = u_int + u_ext - c_price
            if v_use > t.purchase_threshold:
                best_purpose = "use"
                best_v = v_use
                best_private = u_int

        # Option 2: Speculative buy (strictly beats use on ties -> use wins ties, §22)
        if (
            u_cfg.resellers_enabled
            and agent.total_spec_units < self.cfg.population.spec_inventory_cap
            and roi_buy > t.roi_threshold
            and u_spec > 0.0
        ):
            v_flip = u_spec + u_ext - c_price
            if v_flip > t.purchase_threshold and v_flip > best_v:
                best_purpose = "speculative"
                best_v = v_flip
                best_private = u_spec

        return _DecisionEval(best_purpose, best_v, best_private)

    def step(self, tick: int) -> tuple[TickMetrics, list]:
        cfg = self.cfg
        n = len(self.agents)

        u_post = cfg.utility.w_intrinsic_post
        self._w_int = u_post if (u_post is not None and tick >= self.t_e) else cfg.utility.w_intrinsic

        # 1. Open tick: restock primary, compute shock, snapshot opening state
        self.market.restock(tick)
        shock_t = celebrity_shock(tick, cfg.shock)
        p_open = self.market.price
        p_prev = self.market.prev_price
        active_open_flags = [a.active for a in self.agents]
        cash_open = [a.cash for a in self.agents]
        active_open_count = sum(1 for flag in active_open_flags if flag)
        global_g = (active_open_count / n) if n > 0 else 0.0

        if tick < self.t_e:
            for i, flag in enumerate(active_open_flags):
                if flag:
                    self.active_ticks_pre[i] += 1
        elif tick == self.t_e:
            self.cohort_te = {i for i, flag in enumerate(active_open_flags) if flag}
        if tick >= self.t_e:
            self.cohort_active.append(sum(1 for i in self.cohort_te if active_open_flags[i]))
            self.new_adopter_active.append(sum(1 for i in self.post_te_adopters if active_open_flags[i]))

        # 2. Listings: evaluate aged speculative lots via hold gain (§28)
        new_listings = 0
        spec_held_open = 0
        for agent in self.agents:
            if not agent.spec_held:
                continue
            spec_held_open += len(agent.spec_held)
            p_hat = forecast_next_price(
                p_open, p_prev, agent.traits.lambda_trend, cfg.pricing.r_max
            )
            g_hold = expected_hold_gain(p_open, p_hat, cfg.pricing.fee_rate)
            if g_hold <= agent.traits.hold_threshold:
                aged = [lot for lot in agent.spec_held if lot.acquired_tick < tick]
                if aged:
                    agent.spec_held = [lot for lot in agent.spec_held if lot.acquired_tick >= tick]
                    for lot in aged:
                        agent.spec_listed.append(lot)
                        self.market.add_listing(lot, tick)
                        new_listings += 1

        primary_stock_open = self.market.primary_stock
        secondary_stock_open = self.market.secondary_stock
        supply_open = self.market.listed_units
        scarcity_open = self.market.current_scarcity()

        # 3. Collect valid bids (awareness update + utility + affordability brake + FOMO counterfactual)
        local_l = compute_local_exposure(active_open_flags, self.neighbors)
        bids: list[Bid] = []
        blocked_cash = 0
        blocked_price_cost = 0
        roi_passed_any = False

        for i, agent in enumerate(self.agents):
            e_it = social_exposure(local_l[i], global_g, cfg.diffusion)
            if not agent.aware:
                prob = min(
                    1.0,
                    max(
                        0.0,
                        cfg.diffusion.p0_discovery
                        + cfg.diffusion.a_exposure * e_it
                        + cfg.diffusion.a_celebrity * shock_t,
                    ),
                )
                if self.rng.draw_uniform("discovery", tick, i) < prob:
                    agent.aware = True

            if not agent.aware or agent.is_active_seller:
                continue

            t = agent.traits
            p_hat = forecast_next_price(p_open, p_prev, t.lambda_trend, cfg.pricing.r_max)
            roi_buy = expected_buy_roi(p_open, p_hat, cfg.pricing.fee_rate)
            if roi_buy > t.roi_threshold:
                roi_passed_any = True

            u_social = cfg.utility.w_social * t.social_susceptibility * e_it
            u_event = cfg.utility.w_event * t.social_susceptibility * shock_t
            u_scarcity = cfg.utility.w_scarcity * t.scarcity_sensitivity * scarcity_open
            u_spec = (
                cfg.utility.w_spec
                * t.speculation_tendency
                * min(cfg.utility.r_roi_max, max(0.0, roi_buy))
            )

            decision = self._evaluate_choice(
                agent=agent,
                cash=cash_open[i],
                price=p_open,
                u_social=u_social,
                u_event=u_event,
                u_scarcity=u_scarcity,
                roi_buy=roi_buy,
                u_spec=u_spec,
                ignore_price=False,
            )

            if decision.purpose is None:
                # Measure affordability brake (§19)
                no_price_eval = self._evaluate_choice(
                    agent=agent,
                    cash=cash_open[i],
                    price=p_open,
                    u_social=u_social,
                    u_event=u_event,
                    u_scarcity=u_scarcity,
                    roi_buy=roi_buy,
                    u_spec=u_spec,
                    ignore_price=True,
                )
                if no_price_eval.purpose is not None:
                    if cash_open[i] < p_open:
                        blocked_cash += 1
                    else:
                        blocked_price_cost += 1
                continue

            # Local FOMO counterfactual (§26) on the exact opening snapshot
            cf_eval = self._evaluate_choice(
                agent=agent,
                cash=cash_open[i],
                price=p_open,
                u_social=0.0,
                u_event=0.0,
                u_scarcity=0.0,
                roi_buy=roi_buy,
                u_spec=u_spec,
                ignore_price=False,
            )
            fomo_dep = cf_eval.purpose is None
            c_price = cfg.utility.w_price * (p_open / t.budget)
            bids.append(
                Bid(
                    agent_id=i,
                    purpose=decision.purpose,
                    utility=decision.utility,
                    u_private=decision.u_private,
                    u_social=u_social,
                    u_event=u_event,
                    u_scarcity=u_scarcity,
                    c_price=c_price,
                    fomo_dependent=fomo_dep,
                )
            )

        if roi_passed_any and self.milestones.t_first_roi_pass is None:
            self.milestones.t_first_roi_pass = tick

        demand_use = sum(1 for b in bids if b.purpose == "use")
        demand_spec = sum(1 for b in bids if b.purpose == "speculative")
        demand_total = len(bids)

        # 4. Match & settle at opening quote P_t
        trades = self.market.match_and_settle(tick, bids, self.agents, self.rng)

        # 5. Update attention: attrition on opening-active users, new use-buyers active next tick
        for i, was_active in enumerate(active_open_flags):
            if was_active:
                if self.rng.draw_uniform("attrition", tick, i) < self.hazard_rate(self.agents[i]):
                    self.agents[i].active = False

        new_adopters = 0
        for tr in trades:
            if tr.purpose == "use":
                self.agents[tr.buyer_id].active = True
                new_adopters += 1
                if tick >= self.t_e:
                    self.post_te_adopters.add(tr.buyer_id)
            elif self.milestones.t_first_spec_fill is None:
                self.milestones.t_first_spec_fill = tick
            if tr.source == "secondary" and self.milestones.t_first_resale_fill is None:
                self.milestones.t_first_resale_fill = tick

        if self.market.primary_stock == 0 and self.milestones.t_stockout_primary is None:
            self.milestones.t_stockout_primary = tick

        # 6. Update price using locked D_t, S_t and record metrics
        pi_t, p_close = self.market.step_price(demand_total, supply_open)

        cum_adopters = sum(1 for a in self.agents if a.has_used)
        active_close = sum(1 for a in self.agents if a.active)
        trades_secondary = sum(1 for tr in trades if tr.source == "secondary")

        self.lifecycle.update(
            tick=tick,
            cumulative_adopters=cum_adopters,
            new_adopters=new_adopters,
            active_close=active_close,
            secondary_trades=trades_secondary,
        )

        metrics = TickMetrics(
            tick=tick,
            aware_count=sum(1 for a in self.agents if a.aware),
            active_open=active_open_count,
            active_close=active_close,
            new_adopters=new_adopters,
            cumulative_adopters=cum_adopters,
            shock_strength=shock_t,
            demand_use=demand_use,
            demand_spec=demand_spec,
            demand_total=demand_total,
            unfilled_bids=demand_total - len(trades),
            blocked_cash=blocked_cash,
            blocked_price_cost=blocked_price_cost,
            primary_stock_open=primary_stock_open,
            secondary_stock_open=secondary_stock_open,
            supply_open=supply_open,
            spec_held_close=sum(len(a.spec_held) for a in self.agents),
            new_listings=new_listings,
            trades_total=len(trades),
            trades_primary=len(trades) - trades_secondary,
            trades_secondary=trades_secondary,
            trades_use=sum(1 for tr in trades if tr.purpose == "use"),
            trades_spec=sum(1 for tr in trades if tr.purpose == "speculative"),
            trades_fomo=sum(1 for tr in trades if tr.fomo_dependent),
            price_open=p_open,
            price_close=p_close,
            fair_value=self.market.fv,
            demand_pressure=pi_t,
            scarcity_open=scarcity_open,
            spec_held_open=spec_held_open,
        )
        return metrics, trades

    def run(self) -> RunResult:
        result = RunResult(block_seed=self.cfg.block_seed, milestones=self.milestones)
        for tick in range(self.cfg.horizon):
            tick_metrics, tick_trades = self.step(tick)
            result.ticks.append(tick_metrics)
            result.trades.extend(tick_trades)
        self.lifecycle.finalize()
        result.formation_tick = self.lifecycle.formation_tick
        result.death_tick = self.lifecycle.death_tick
        result.lull_ticks = list(self.lifecycle.lull_ticks)
        result.t_e = self.t_e
        result.cohort_size = len(self.cohort_te)
        result.cohort_active = list(self.cohort_active)
        result.cohort_ids = {self.agents[i].agent_id for i in self.cohort_te}
        result.new_adopter_active = list(self.new_adopter_active)
        result.active_ticks_pre = list(self.active_ticks_pre)
        return result
