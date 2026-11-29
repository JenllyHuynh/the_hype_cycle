"""Pricing, scarcity, forecast, ROI, and hold-gain equations (§16, §18.4, §28, §33-35)."""

from __future__ import annotations

import math

from ..config import PricingConfig


def fair_value(cfg: PricingConfig) -> float:
    return cfg.base_price * (cfg.f_min + (1.0 - cfg.f_min) * cfg.q_value)


def scarcity(available_supply: int, s_ref: int) -> float:
    if s_ref <= 0:
        raise ValueError("s_ref must be strictly positive.")
    raw = 1.0 - (available_supply / s_ref)
    return min(1.0, max(0.0, raw))


def demand_pressure(demand: int, supply: int, gamma: float, s_ref: int) -> float:
    if s_ref <= 0:
        raise ValueError("s_ref must be strictly positive.")
    return math.tanh(gamma * ((demand - supply) / s_ref))


def update_price(
    current_price: float,
    fv: float,
    pi_t: float,
    alpha: float,
    beta: float,
) -> float:
    x_t = math.log(current_price / fv)
    x_next = (1.0 - beta) * x_t + alpha * pi_t
    p_next = fv * math.exp(x_next)
    if not math.isfinite(p_next) or p_next <= 0.0:
        raise FloatingPointError(f"Invalid updated price: {p_next}")
    return p_next


def forecast_next_price(
    current_price: float,
    prev_price: float,
    lambda_trend: float,
    r_max: float,
) -> float:
    r_t = math.log(current_price / prev_price)
    clipped = min(r_max, max(-r_max, lambda_trend * r_t))
    return current_price * math.exp(clipped)


def expected_buy_roi(
    current_price: float,
    forecast_price: float,
    fee_rate: float,
) -> float:
    return ((1.0 - fee_rate) * forecast_price - current_price) / current_price


def expected_hold_gain(
    current_price: float,
    forecast_price: float,
    fee_rate: float,
) -> float:
    return ((1.0 - fee_rate) * forecast_price - (1.0 - fee_rate) * current_price) / current_price
