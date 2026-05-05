"""
Skill-Aware Query Formulator (Layer 2).
Implements prompt templates B.1.1–B.1.6 from Supplementary B.
Produces structured query specs for each Skill type.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import json
import networkx as nx
from graph.supplier_graph import get_upstream_neighbourhood
from config import ALPHA_DEFAULT, BETA_DEFAULT, OMEGA_DEFAULT


@dataclass
class QuerySpec:
    query_text: str
    metadata_filters: dict = field(default_factory=dict)
    retrieval_weights: dict = field(default_factory=dict)
    anchor_node: str = ""
    skill_type: str = ""
    upstream_nodes: list[str] = field(default_factory=list)


class SkillAwareQueryFormulator:
    """
    Generates retrieval query specs per (risk_factor, Skill, anchor_node).
    Weights α, β, ω are adjusted per Skill type: IA and CI get higher β
    (graph-proximity), LA gets higher ω (freshness).
    """

    SKILL_WEIGHT_PROFILES = {
        "LA": {"alpha": 0.50, "beta": 0.20, "omega": 0.30},  # freshness important
        "IA": {"alpha": 0.55, "beta": 0.35, "omega": 0.10},  # graph proximity important
        "VA": {"alpha": 0.60, "beta": 0.30, "omega": 0.10},
        "ME": {"alpha": 0.65, "beta": 0.25, "omega": 0.10},
        "RP": {"alpha": 0.70, "beta": 0.20, "omega": 0.10},
        "CI": {"alpha": 0.45, "beta": 0.45, "omega": 0.10},  # highest graph proximity weight
    }

    def formulate(
        self,
        risk_factor_name: str,
        skill_type: str,
        anchor_node: str,
        anchor_tier: int,
        G: nx.DiGraph | None = None,
        enable_grag: bool = True,
        sub_context: str = "Both",
    ) -> QuerySpec:
        weights = self.SKILL_WEIGHT_PROFILES.get(skill_type, {
            "alpha": ALPHA_DEFAULT, "beta": BETA_DEFAULT, "omega": OMEGA_DEFAULT,
        })
        if not enable_grag:
            weights = {"alpha": 1.0, "beta": 0.0, "omega": 0.0}

        upstream_nodes = []
        if G is not None and enable_grag:
            upstream_nodes = get_upstream_neighbourhood(G, anchor_node, depth=2)

        upstream_summary = (
            f"Upstream nodes (depth ≤ 2): {', '.join(upstream_nodes[:8])}"
            if upstream_nodes else ""
        )

        query_text = self._build_query_text(
            risk_factor_name, skill_type, anchor_node, anchor_tier, upstream_summary
        )

        metadata_filters = {
            "sub_context": [sub_context, "Both"] if sub_context != "Both" else ["UK", "Thailand", "Both"],
        }

        return QuerySpec(
            query_text=query_text,
            metadata_filters=metadata_filters,
            retrieval_weights=weights,
            anchor_node=anchor_node,
            skill_type=skill_type,
            upstream_nodes=upstream_nodes,
        )

    def _build_query_text(
        self,
        risk_factor: str,
        skill_type: str,
        anchor_node: str,
        anchor_tier: int,
        upstream_summary: str,
    ) -> str:
        base = f"{risk_factor} at {anchor_node} (tier {anchor_tier})"
        evidence_needs = {
            "LA": "incident frequency, historical disruption records, trend analyses",
            "IA": "case studies of downstream consequences, loss records, severity benchmarks",
            "VA": "buffer inventory, second-source contracts, GMP audit findings, regulatory gaps",
            "ME": "mitigation strategy evaluations, implementation records, comparative effectiveness",
            "RP": "aggregate severity benchmarks, cross-factor coupling indicators",
            "CI": ("per-edge attributes (buffer inventory, second-source, regulatory approval), "
                   "historical propagation evidence on similar supply edges"),
        }.get(skill_type, "evidence relevant to the risk factor")

        query = f"{skill_type} assessment: {base}. Evidence needed: {evidence_needs}."
        if upstream_summary:
            query += f" {upstream_summary}."
        return query

    def formulate_ci_query(
        self,
        risk_factor_name: str,
        anchor_node: str,
        anchor_tier: int,
        G: nx.DiGraph,
        inbound_edges: list[tuple[str, str, dict]],
    ) -> QuerySpec:
        """CI-specific query with inbound edge focus (B.1.6)."""
        spec = self.formulate(risk_factor_name, "CI", anchor_node, anchor_tier, G)
        edge_desc = "; ".join(
            f"{u}→{v} [{d.get('edge_type','?')}, κ={d.get('kappa','?')}, b={d.get('b','?')}]"
            for u, v, d in inbound_edges[:5]
        )
        spec.query_text += f" Inbound edges: {edge_desc}."
        return spec
