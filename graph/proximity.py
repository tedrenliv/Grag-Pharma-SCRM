"""
Graph proximity functions for G-RAG (Equations 2 and 3).
ρ(σ(c), v, G) measures structural closeness of chunk source node to anchor.
"""
from __future__ import annotations
import math
import networkx as nx
from config import PPR_DAMPING, EXP_LAMBDA, PROXIMITY_DEFAULT_UNATTRIBUTED


def personalized_pagerank(
    G: nx.DiGraph,
    anchor_node: str,
    damping: float = PPR_DAMPING,
) -> dict[str, float]:
    """
    Equation (2): p_PPR(u, v, G) = π^v(u)
    Stationary distribution of random walk restarting at v with probability (1-d).
    Uses NetworkX pagerank with personalization vector concentrated on anchor.
    Returns dict mapping each node → PPR score from anchor perspective.
    """
    if anchor_node not in G:
        return {}
    # Reverse graph so the walk explores upstream neighbours (suppliers) of the anchor.
    # Edges are upstream→downstream; reversing lets the walker reach T3, T4 from a T0 anchor.
    G_rev = G.reverse(copy=False)
    personalization = {n: 0.0 for n in G_rev.nodes()}
    personalization[anchor_node] = 1.0
    try:
        scores = nx.pagerank(
            G_rev,
            alpha=damping,
            personalization=personalization,
            max_iter=200,
            tol=1e-6,
        )
    except nx.PowerIterationFailedConvergence:
        # Fall back to uniform distribution
        scores = {n: 1.0 / G.number_of_nodes() for n in G.nodes()}
    return scores


def exponential_shortest_path(
    G: nx.DiGraph,
    anchor_node: str,
    lambda_: float = EXP_LAMBDA,
) -> dict[str, float]:
    """
    Equation (3): p_EXP(u, v, G) = exp(-λ · d_G(u, v))
    d_G is the unweighted shortest-path distance in the undirected projection.
    Nodes unreachable receive score 0.
    """
    if anchor_node not in G:
        return {}
    G_undirected = G.to_undirected()
    try:
        lengths = nx.single_source_shortest_path_length(G_undirected, anchor_node)
    except Exception:
        return {anchor_node: 1.0}
    return {node: math.exp(-lambda_ * dist) for node, dist in lengths.items()}


def get_proximity(
    source_node: str | None,
    anchor_node: str,
    G: nx.DiGraph,
    ppr_scores: dict[str, float] | None = None,
    exp_scores: dict[str, float] | None = None,
    method: str = "ppr",
) -> float:
    """
    Return ρ(σ(c), v, G) for a chunk with source node σ(c).
    If σ(c) = ⊥ (unattributed), returns ρ_⊥ = PROXIMITY_DEFAULT_UNATTRIBUTED.
    Pre-computed score dicts may be passed to avoid recomputation per chunk.
    """
    if source_node is None:
        return PROXIMITY_DEFAULT_UNATTRIBUTED

    if method == "ppr":
        if ppr_scores is None:
            ppr_scores = personalized_pagerank(G, anchor_node)
        return ppr_scores.get(source_node, 0.0)
    else:
        if exp_scores is None:
            exp_scores = exponential_shortest_path(G, anchor_node)
        return exp_scores.get(source_node, 0.0)
