"""Keyed deterministic RNG streams for paired seed blocks (§60)."""

from __future__ import annotations

import hashlib
import numpy as np


def _derive_uint64(block_seed: int, *keys: int | str) -> int:
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(str(block_seed).encode("utf-8"))
    for key in keys:
        hasher.update(b"|")
        hasher.update(str(key).encode("utf-8"))
    return int.from_bytes(hasher.digest(), "little", signed=False)


class BlockRNG:
    """Provides isolated RNG streams so scenario branching avoids RNG drift."""

    def __init__(self, block_seed: int) -> None:
        self.block_seed = block_seed

    def stream(self, name: str, tick: int = -1) -> np.random.Generator:
        seed = _derive_uint64(self.block_seed, name, tick)
        return np.random.default_rng(seed)

    def draw_uniform(self, decision_type: str, tick: int, agent_id: int) -> float:
        seed = _derive_uint64(self.block_seed, decision_type, tick, agent_id)
        return float(np.random.default_rng(seed).random())
