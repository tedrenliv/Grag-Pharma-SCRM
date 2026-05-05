"""
Cascade propagation operator (CI Skill core).
Implements Equations (4) and (5) from the paper.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import networkx as nx
from dempster_shafer.bpa import BPA, THETA
from dempster_shafer.combination import ds_combine_local_and_upstream
from config import CASCADE_DEPTH_BUDGET, CASCADE_CONVERGENCE_EPS, FRAME


@dataclass
class PropagationTrace:
    """Auditable record of one cascade propagation run (for Skill Trace)."""
    anchor_node: str
    depth_reached: int
    edge_firings: list[dict] = field(default_factory=list)
    node_bpas: dict[str, dict] = field(default_factory=dict)


def attenuate_e(m: BPA, mu_att: float) -> BPA:
    """
    Equation (5): attenuate_e(m, e) = μ_att(e) · m + (1 − μ_att(e)) · m_Θ
    High attenuation (μ_att small) transfers mass to ignorance.
    μ_att ∈ [0, 1].
    """
    mu_att = max(0.0, min(1.0, mu_att))
    m_theta = BPA.vacuous()
    attenuated_masses = {}

    for focal_elem, mass_val in m.masses.items():
        attenuated_masses[focal_elem] = attenuated_masses.get(focal_elem, 0.0) + mu_att * mass_val

    for focal_elem, mass_val in m_theta.masses.items():
        attenuated_masses[focal_elem] = attenuated_masses.get(focal_elem, 0.0) + (1.0 - mu_att) * mass_val

    return BPA(attenuated_masses)


def cascade_propagate(
    anchor_node: str,
    G: nx.DiGraph,
    local_ia_bpas: dict[str, BPA],
    mu_att_fn,
    depth_budget: int = CASCADE_DEPTH_BUDGET,
    eps: float = CASCADE_CONVERGENCE_EPS,
) -> tuple[BPA, PropagationTrace]:
    """
    Recursive cascade propagation implementing Equation (4).

    m_IA(v) = DS_combine(
        m_IA^local(v),
        ⊕_{u ∈ N_in(v)} attenuate_e(m_IA(u), e_{u,v})
    )

    Parameters
    ----------
    anchor_node   : risk-factor anchor node v
    G             : supplier graph (DiGraph, edges upstream→downstream)
    local_ia_bpas : {node: BPA} — local IA assessments for all nodes
    mu_att_fn     : callable(u, v, edge_data) → float — firing strength
    depth_budget  : K — max propagation depth
    eps           : L1 convergence threshold

    Returns
    -------
    (propagated_BPA_at_anchor, PropagationTrace)
    """
    trace = PropagationTrace(anchor_node=anchor_node, depth_reached=0)
    computed: dict[str, BPA] = {}

    def _propagate(node: str, depth: int, visited: set) -> BPA:
        if node in computed:
            return computed[node]
        if depth >= depth_budget or node in visited:
            result = local_ia_bpas.get(node, BPA.vacuous())
            computed[node] = result
            return result

        visited = visited | {node}
        trace.depth_reached = max(trace.depth_reached, depth)

        # Upstream predecessors (N_in(v))
        predecessors = list(G.predecessors(node))
        if not predecessors:
            result = local_ia_bpas.get(node, BPA.vacuous())
            computed[node] = result
            trace.node_bpas[node] = result.to_dict()
            return result

        # Recursively compute upstream BPAs and attenuate
        attenuated_upstream = []
        for u in predecessors:
            edge_data = G.edges[u, node]
            m_upstream = _propagate(u, depth + 1, visited)
            mu_att = mu_att_fn(u, node, edge_data)
            m_att = attenuate_e(m_upstream, mu_att)
            attenuated_upstream.append(m_att)

            trace.edge_firings.append({
                "from": u,
                "to": node,
                "mu_att": mu_att,
                "upstream_label": m_upstream.most_likely_label(),
                "attenuated_label": m_att.most_likely_label(),
            })

        m_local = local_ia_bpas.get(node, BPA.vacuous())
        result = ds_combine_local_and_upstream(m_local, attenuated_upstream)
        computed[node] = result
        trace.node_bpas[node] = result.to_dict()
        return result

    anchor_bpa = _propagate(anchor_node, 0, set())
    return anchor_bpa, trace
