"""Build scenarios for the four experiment clusters"""

from __future__ import annotations

from dataclasses import replace

from ..config import SimulationConfig, SupplyConfig

CLUSTER1_SUPPLY = 700  # Avoid a supply ceiling that biases the interaction contrast.


def cluster1_social_x_celebrity(
    block_seed: int = 0, supply_total: int = CLUSTER1_SUPPLY
) -> dict[str, SimulationConfig]:
    # Cross media exposure with celebrity shock in a 2x2 design
    base = SimulationConfig(
        block_seed=block_seed,
        supply=SupplyConfig(s_ref=supply_total, s_init=supply_total),
    )
    return {
        "A_baseline": base,
        "B_media": base.with_updates(diffusion=replace(base.diffusion, media_enabled=True)),
        "C_celebrity": base.with_updates(shock=replace(base.shock, enabled=True)),
        "D_media_celebrity": base.with_updates(
            diffusion=replace(base.diffusion, media_enabled=True),
            shock=replace(base.shock, enabled=True),
        ),
    }


def cluster2_scarcity_x_reseller(
    block_seed: int = 0,
    multi_wave: bool = True,
    wave_ticks: tuple[int, ...] = (0, 12, 16, 20, 24),
    w_spec: float = 30.0,
) -> dict[str, SimulationConfig]:
    # Cross primary supply levels with reseller participation
    # Waves keep stock available when ROI clears the threshold, and w_spec=30 supports speculation.
    sim0 = SimulationConfig()
    base = SimulationConfig(
        block_seed=block_seed,
        diffusion=replace(sim0.diffusion, media_enabled=True),
        shock=replace(sim0.shock, enabled=True),
        utility=replace(sim0.utility, w_spec=w_spec),
    )

    def _supply(total: int) -> SupplyConfig:
        if multi_wave:
            return SupplyConfig.multi_wave(total_supply=total, wave_ticks=wave_ticks, s_ref=250)
        return SupplyConfig(s_ref=250, s_init=total)

    cells = {
        "normal_reseller_off": (250, False),
        "normal_reseller_on": (250, True),
        "low_reseller_off": (75, False),
        "low_reseller_on": (75, True),
    }
    return {
        name: base.with_updates(
            supply=_supply(total),
            utility=replace(base.utility, resellers_enabled=on),
        )
        for name, (total, on) in cells.items()
    }


def cluster3_hype_vs_quality(
    block_seed: int = 0,
    q_low: float = 0.20,
    q_high: float = 0.90,
) -> dict[str, SimulationConfig]:
    # Cross retention and fair-value quality at a shared initial price
    sim0 = SimulationConfig()
    base = SimulationConfig(
        block_seed=block_seed,
        diffusion=replace(sim0.diffusion, media_enabled=True),
        shock=replace(sim0.shock, enabled=True),
    )
    cells = {
        "control_low_low": (q_low, q_low),
        "ret_only_high_low": (q_high, q_low),
        "fv_only_low_high": (q_low, q_high),
        "full_high_high": (q_high, q_high),
    }
    return {
        name: base.with_updates(
            retention=replace(base.retention, q_ret=qr),
            pricing=replace(base.pricing, q_value=qv, initial_price=75.0),
        )
        for name, (qr, qv) in cells.items()
    }


def cluster4_same_adoption(
    block_seed: int = 0,
    w_i_preference: float = 1.60,
    w_i_shock: float = 1.00,
    c0_preference: float = 0.30,
    c0_shock: float = 0.75,
    supply_total: int = CLUSTER1_SUPPLY,
    w_i_post_common: float | None = None,
) -> dict[str, SimulationConfig]:
    # Build Experiment H profiles for matching adoption at t_e
    sim0 = SimulationConfig()
    base = SimulationConfig(
        block_seed=block_seed,
        supply=SupplyConfig(s_ref=supply_total, s_init=supply_total),
        diffusion=replace(sim0.diffusion, media_enabled=True),
    )
    return {
        "H_preference": base.with_updates(
            utility=replace(base.utility, w_intrinsic=w_i_preference, w_intrinsic_post=w_i_post_common),
            shock=replace(base.shock, enabled=True, strength=c0_preference),
        ),
        "H_shock": base.with_updates(
            utility=replace(base.utility, w_intrinsic=w_i_shock, w_intrinsic_post=w_i_post_common),
            shock=replace(base.shock, enabled=True, strength=c0_shock),
        ),
    }


H_LOCKED_KEYS = ("w_i_preference", "c0_preference", "w_i_shock", "c0_shock", "w_i_common")


def cluster4_locked_branches(block_seed: int, locked: dict[str, float]) -> dict[str, SimulationConfig]:
    # Build locked H profiles with their own or a shared intrinsic weight from t_e
    # Equalizing weights isolates the effect of state accumulated before t_e.
    kw = {k: locked[k] for k in ("w_i_preference", "c0_preference", "w_i_shock", "c0_shock")}
    cells = dict(cluster4_same_adoption(block_seed, **kw))
    eq = cluster4_same_adoption(block_seed, w_i_post_common=locked["w_i_common"], **kw)
    cells["H_preference_eqw"] = eq["H_preference"]
    cells["H_shock_eqw"] = eq["H_shock"]
    return cells
