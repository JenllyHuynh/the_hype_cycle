"""Scenario builders cho 4 cụm thí nghiệm của paper (§50-58)."""

from __future__ import annotations

from dataclasses import replace

from ..config import SimulationConfig, SupplyConfig

# Cụm 1 dùng kho đủ lớn để adoption không bị chặn bởi trần cung. Với kho 250-500 trên 1.000 agent,
# ô C và D cùng chạm trần nên contrast tương tác bị méo (xem §53, §74).
CLUSTER1_SUPPLY = 700


def cluster1_social_x_celebrity(
    block_seed: int = 0, supply_total: int = CLUSTER1_SUPPLY
) -> dict[str, SimulationConfig]:
    """Thiết kế 2x2 A-D: Media (OFF/ON) x Celebrity Shock (OFF/ON)."""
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
    """Thiết kế 2x2 E-F: Supply (normal=250, low=75) x Resellers (OFF/ON).

    Mặc định dùng multi-wave: nếu mở bán một lần, kho hết trước khi đà giá tăng nên đầu cơ gần như
    không thể khớp lệnh. w_spec=30 để có đủ giao dịch đầu cơ cho thống kê (w_spec=12 chỉ ra ~10 lệnh/run).
    """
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
    """Thiết kế 2x2 G: q_ret (thấp/cao) x q_value (thấp/cao), cùng P_0 = 75."""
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
    w_i_preference: float = 1.40,
    w_i_shock: float = 0.80,
    c0_preference: float = 0.30,
    c0_shock: float = 0.85,
    supply_total: int = CLUSTER1_SUPPLY,
) -> dict[str, SimulationConfig]:
    """Experiment H (§57): hai profile cần được ghép adoption tại t_e bằng pilot sweep.

    Cả hai profile cùng I_i, quality, market, thời điểm shock. Chúng chỉ khác w_I và C_0.
    Từ t_e, C_t = 0 theo §13 và mỗi profile giữ w_I của mình. Mặc định c0_shock=0.85 được ghép bằng pilot (seed 100-103, chênh adoption tại t_e < 0.2 điểm %) và chỉ là điểm xuất phát
    cho pilot; dùng ``analysis.sensitivity.match_h_profiles`` để chọn C_0 thỏa dung sai ghép.
    """
    sim0 = SimulationConfig()
    base = SimulationConfig(
        block_seed=block_seed,
        supply=SupplyConfig(s_ref=supply_total, s_init=supply_total),
        diffusion=replace(sim0.diffusion, media_enabled=True),
    )
    return {
        "H_preference": base.with_updates(
            utility=replace(base.utility, w_intrinsic=w_i_preference),
            shock=replace(base.shock, enabled=True, strength=c0_preference),
        ),
        "H_shock": base.with_updates(
            utility=replace(base.utility, w_intrinsic=w_i_shock),
            shock=replace(base.shock, enabled=True, strength=c0_shock),
        ),
    }
