"""Biểu đồ theo §63. Dùng backend Agg để chạy được trên máy không có màn hình."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config import SimulationConfig  # noqa: E402
from ..metrics.collector import RunResult  # noqa: E402


def _shock_span(ax, cfg: SimulationConfig) -> None:
    if cfg.shock.enabled:
        ax.axvspan(cfg.shock.start_tick, cfg.shock.end_tick, alpha=0.12, label="celebrity shock")


def plot_diffusion(result: RunResult, cfg: SimulationConfig, path: str, title: str = "") -> None:
    """Cumulative consumer adoption và active share trên hai chuỗi riêng (§63)."""
    n = cfg.population.n_agents
    t = [m.tick for m in result.ticks]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, [m.cumulative_adopters / n for m in result.ticks], label="cumulative adoption")
    ax.plot(t, [m.active_close / n for m in result.ticks], label="active share")
    _shock_span(ax, cfg)
    if result.formation_tick is not None:
        ax.axvline(result.formation_tick, ls=":", c="gray", label="formation")
    if result.death_tick is not None:
        ax.axvline(result.death_tick, ls="--", c="gray", label="death")
    ax.set(xlabel="tick", ylabel="share of population", title=title or "Diffusion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_market(result: RunResult, cfg: SimulationConfig, path: str, title: str = "") -> None:
    """Giá niêm yết cạnh Fair Value, kèm cầu, cung và lượng khớp (§63)."""
    t = [m.tick for m in result.ticks]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    a1.plot(t, [m.price_open for m in result.ticks], label="listed price")
    a1.plot(t, [m.fair_value for m in result.ticks], ls="--", label="fair value")
    _shock_span(a1, cfg)
    a1.set(ylabel="price", title=title or "Market")
    a1.legend()
    a2.plot(t, [m.demand_total for m in result.ticks], label="demand (valid bids)")
    a2.plot(t, [m.supply_open for m in result.ticks], label="supply listed")
    a2.plot(t, [m.trades_total for m in result.ticks], label="trades")
    a2.plot(t, [m.spec_held_close for m in result.ticks], label="speculative inventory held")
    _shock_span(a2, cfg)
    a2.set(xlabel="tick", ylabel="units")
    a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_retention(results: dict[str, RunResult], path: str, title: str = "") -> None:
    """Đường retention của cohort active tại t_e, so nhiều ô trên cùng mốc (§63)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, res in results.items():
        if res.cohort_size > 0:
            ax.plot(
                range(len(res.cohort_active)),
                [c / res.cohort_size for c in res.cohort_active],
                label=name,
            )
    ax.set(xlabel="ticks since t_e", ylabel="share of t_e cohort still active",
           title=title or "Post-shock cohort retention")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
