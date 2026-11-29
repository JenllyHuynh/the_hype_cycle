"""Watts-Strogatz small-world network and variable-degree local exposure (§9, §10)."""

from __future__ import annotations

from ..config import NetworkConfig
from ..rng import BlockRNG


def build_small_world(n_agents: int, cfg: NetworkConfig, rng: BlockRNG) -> list[tuple[int, ...]]:
    """Return undirected adjacency list; uses NetworkX when installed, else exact fallback."""
    if n_agents <= 1 or cfg.k_neighbors <= 0:
        return [() for _ in range(n_agents)]

    k = min(cfg.k_neighbors, n_agents - 1)
    if k % 2 == 1:
        k -= 1
    if k <= 0:
        return [() for _ in range(n_agents)]

    gen = rng.stream("network")
    nx_seed = int(gen.integers(0, 2**31 - 1))

    try:
        import networkx as nx  # type: ignore[import-untyped]

        graph = nx.watts_strogatz_graph(n=n_agents, k=k, p=cfg.rewire_prob, seed=nx_seed)
        return [tuple(sorted(graph.neighbors(i))) for i in range(n_agents)]
    except ModuleNotFoundError:
        # Pure-Python Watts-Strogatz fallback preserving exact mean degree k.
        adj: list[set[int]] = [set() for _ in range(n_agents)]
        half_k = k // 2
        for u in range(n_agents):
            for offset in range(1, half_k + 1):
                v = (u + offset) % n_agents
                adj[u].add(v)
                adj[v].add(u)

        for offset in range(1, half_k + 1):
            for u in range(n_agents):
                if float(gen.random()) < cfg.rewire_prob:
                    v = (u + offset) % n_agents
                    if v not in adj[u]:
                        continue
                    candidates = [w for w in range(n_agents) if w != u and w not in adj[u]]
                    if not candidates:
                        continue
                    new_w = int(candidates[int(gen.integers(0, len(candidates)))])
                    adj[u].remove(v)
                    adj[v].remove(u)
                    adj[u].add(new_w)
                    adj[new_w].add(u)

        return [tuple(sorted(nbrs)) for nbrs in adj]


def compute_local_exposure(
    active_flags: list[bool],
    neighbors: list[tuple[int, ...]],
) -> list[float]:
    """Compute L_{i,t} dividing by each agent's actual degree |N(i)| (§10)."""
    local_exposure: list[float] = []
    for nbrs in neighbors:
        deg = len(nbrs)
        if deg == 0:
            local_exposure.append(0.0)
        else:
            active_nbrs = sum(1 for j in nbrs if active_flags[j])
            local_exposure.append(active_nbrs / deg)
    return local_exposure
