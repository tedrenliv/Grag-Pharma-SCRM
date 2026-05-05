"""
Skill Router (Layer 3).
Routes each extracted risk factor to the appropriate Skill.
Invokes S_CI for risk factors with upstream anchor nodes at depth >= 1.
"""
from __future__ import annotations
import networkx as nx
from data.risk_factors import RiskFactor
from config import SKILL_TYPES


class SkillRouter:
    """
    Routes risk factors to Skills based on their evidence profile.
    The CI Skill is invoked when:
    - The risk factor has upstream anchor nodes at depth >= 1 in the graph, AND
    - The variant has CI Skill enabled (V2 or V3).
    """

    def __init__(self, G: nx.DiGraph, enable_ci_skill: bool = True):
        self.G = G
        self.enable_ci_skill = enable_ci_skill

    def route(self, risk_factor: RiskFactor) -> list[str]:
        """
        Return ordered list of Skill types to invoke for this risk factor.
        Standard Skills: LA, IA, VA, ME, RP.
        CI Skill added when upstream depth >= 1 and enabled.
        """
        skills = ["LA", "IA", "VA", "ME"]

        if self.enable_ci_skill and self._has_upstream_neighbours(risk_factor):
            skills.append("CI")

        skills.append("RP")
        return skills

    def _has_upstream_neighbours(self, risk_factor: RiskFactor) -> bool:
        """True if any anchor node has predecessors in the supplier graph."""
        for anchor in risk_factor.anchor_nodes:
            if anchor in self.G and list(self.G.predecessors(anchor)):
                return True
        return False

    def primary_skill(self, decision_type: str) -> str:
        """Map a decision type string to canonical Skill τ."""
        mapping = {
            "likelihood": "LA",
            "impact": "IA",
            "vulnerability": "VA",
            "mitigation": "ME",
            "prioritisation": "RP",
            "cascade": "CI",
        }
        return mapping.get(decision_type.lower(), "IA")

    def get_decision_question(self, skill_type: str, risk_factor_name: str, anchor_node: str) -> str:
        questions = {
            "LA": f"What is the likelihood of '{risk_factor_name}' occurring at {anchor_node}?",
            "IA": f"What is the impact severity of '{risk_factor_name}' at {anchor_node}?",
            "VA": f"How vulnerable is {anchor_node} to '{risk_factor_name}'?",
            "ME": f"How effective are mitigation strategies for '{risk_factor_name}' at {anchor_node}?",
            "RP": f"What is the risk priority of '{risk_factor_name}' relative to other factors?",
            "CI": (f"Given upstream disruptions, what is the propagated impact of "
                   f"'{risk_factor_name}' at {anchor_node} through the supplier network?"),
        }
        return questions.get(skill_type, f"Assess '{risk_factor_name}' at {anchor_node}.")
