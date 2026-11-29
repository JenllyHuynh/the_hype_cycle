"""The Hype Cycle: Agent-Based Simulation of FOMO, Trend Diffusion & Speculative Resale."""

from .config import SimulationConfig
from .simulation.engine import SimulationEngine

__all__ = ["SimulationConfig", "SimulationEngine"]
