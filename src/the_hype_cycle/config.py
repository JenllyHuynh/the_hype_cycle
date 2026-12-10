"""Typed configuration and baseline defaults for the simulation"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True, slots=True)
class PopulationConfig:
    n_agents: int = 1000
    aware_init_frac: float = 0.01
    intrinsic_alpha: float = 2.0
    intrinsic_beta: float = 5.0
    social_alpha: float = 3.0
    social_beta: float = 4.0
    scarcity_alpha: float = 2.0
    scarcity_beta: float = 6.0
    speculation_alpha: float = 1.0
    speculation_beta: float = 10.0
    budget_low: float = 50.0
    budget_high: float = 500.0
    threshold_mean: float = 0.50
    threshold_std: float = 0.15
    threshold_min: float = 0.15
    threshold_max: float = 0.90
    roi_threshold: float = 0.03
    lambda_trend: float = 1.0
    hold_threshold: float = 0.0
    spec_inventory_cap: int = 3


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    k_neighbors: int = 10
    rewire_prob: float = 0.10


@dataclass(frozen=True, slots=True)
class DiffusionConfig:
    g_local: float = 0.60
    g_media: float = 0.40
    media_enabled: bool = False
    p0_discovery: float = 0.005
    a_exposure: float = 0.35
    a_celebrity: float = 0.30


@dataclass(frozen=True, slots=True)
class ShockConfig:
    enabled: bool = False
    start_tick: int = 10
    duration: int = 20
    strength: float = 0.80
    decay_rate: float = 0.10

    @property
    def end_tick(self) -> int:
        return self.start_tick + self.duration


@dataclass(frozen=True, slots=True)
class SupplyConfig:
    s_ref: int = 250
    s_init: int = 250
    # An empty schedule releases all s_init units at tick 0.
    restock_schedule: tuple[tuple[int, int], ...] = ()
    primary_cap: int | None = None
    secondary_first: bool = True

    @classmethod
    def multi_wave(
        cls,
        total_supply: int,
        wave_ticks: tuple[int, ...] = (0, 12, 16, 20, 24),
        s_ref: int = 250,
    ) -> SupplyConfig:
        # Split total_supply across wave_ticks, keeping total supply and s_ref fixed
        if not wave_ticks or wave_ticks[0] != 0:
            raise ValueError("wave_ticks must be non-empty and start at tick 0.")
        n_waves = len(wave_ticks)
        base_qty, rem = divmod(total_supply, n_waves)
        wave_sizes = [base_qty + (1 if idx < rem else 0) for idx in range(n_waves)]
        schedule = tuple((tick, qty) for tick, qty in zip(wave_ticks[1:], wave_sizes[1:]))
        return cls(s_ref=s_ref, s_init=wave_sizes[0], restock_schedule=schedule)


@dataclass(frozen=True, slots=True)
class PricingConfig:
    base_price: float = 100.0
    f_min: float = 0.50
    q_value: float = 0.50
    initial_price: float | None = 75.0
    gamma: float = 2.5
    alpha: float = 0.14
    beta: float = 0.10
    r_max: float = 0.25
    fee_rate: float = 0.05


@dataclass(frozen=True, slots=True)
class UtilityConfig:
    w_intrinsic: float = 1.00
    # Experiment H uses this override to equalize intrinsic weights from t_e.
    w_intrinsic_post: float | None = None
    w_social: float = 0.80
    w_event: float = 0.60
    w_scarcity: float = 0.60
    w_spec: float = 12.0
    r_roi_max: float = 0.25
    w_price: float = 0.35
    resellers_enabled: bool = False


@dataclass(frozen=True, slots=True)
class RetentionConfig:
    q_ret: float = 0.50
    w_q: float = 0.60
    h_min: float = 0.02
    h_max: float = 0.25


@dataclass(frozen=True, slots=True)
class LifecycleConfig:
    formation_adoption_threshold: float = 0.05
    death_new_adoption_rate: float = 0.002
    death_active_share: float = 0.02
    death_consecutive_ticks: int = 10
    post_shock_retention_lags: tuple[int, ...] = (10, 20)
    post_shock_auc_window: int = 40


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    horizon: int = 120
    block_seed: int = 0
    population: PopulationConfig = field(default_factory=PopulationConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    shock: ShockConfig = field(default_factory=ShockConfig)
    supply: SupplyConfig = field(default_factory=SupplyConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    utility: UtilityConfig = field(default_factory=UtilityConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)

    def with_updates(self, **kwargs: object) -> SimulationConfig:
        return replace(self, **kwargs)
