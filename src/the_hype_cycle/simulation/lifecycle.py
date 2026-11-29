"""Trend Formation and Total Death tracker (§38-43)."""

from __future__ import annotations

from ..config import LifecycleConfig


class LifecycleTracker:
    """Checks Total Death strictly after Formation and logs temporary lulls."""

    def __init__(self, cfg: LifecycleConfig, n_agents: int) -> None:
        self.cfg = cfg
        self.n_agents = n_agents
        self.formation_tick: int | None = None
        self.death_tick: int | None = None
        self.lull_ticks: list[int] = []
        self._quiet_streak: int = 0
        self._candidate_death_tick: int | None = None

    def update(
        self,
        tick: int,
        cumulative_adopters: int,
        new_adopters: int,
        active_close: int,
        secondary_trades: int,
    ) -> None:
        if self.n_agents <= 0:
            return

        cum_share = cumulative_adopters / self.n_agents
        if self.formation_tick is None and cum_share >= self.cfg.formation_adoption_threshold:
            self.formation_tick = tick

        if self.formation_tick is None:
            return

        new_rate = new_adopters / self.n_agents
        active_share = active_close / self.n_agents
        is_quiet = (
            new_rate < self.cfg.death_new_adoption_rate
            and active_share < self.cfg.death_active_share
            and secondary_trades == 0
        )

        if is_quiet:
            self._quiet_streak += 1
            if self._quiet_streak >= self.cfg.death_consecutive_ticks and self._candidate_death_tick is None:
                self._candidate_death_tick = tick
        else:
            if self._candidate_death_tick is not None:
                # Market reactivated (e.g. after a new wave or shock): record as temporary lull.
                self.lull_ticks.append(self._candidate_death_tick)
                self._candidate_death_tick = None
            self._quiet_streak = 0

    def finalize(self) -> int | None:
        self.death_tick = self._candidate_death_tick
        return self.death_tick
